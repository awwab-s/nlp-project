import json
import re
import time
from pathlib import Path
from typing import Any

from src.config import (
    GEMINI_MODEL,
    GROQ_MODEL,
    RESULTS_DIR,
    call_gemini,
    call_groq,
    ensure_dirs,
)
from src.retrieve_evidence import default_evidence_path


def default_verdicts_path() -> Path:
    return RESULTS_DIR / "claim_verdicts.jsonl"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _extract_json_obj(raw: str) -> dict[str, Any]:
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    parsed = json.loads(cleaned.strip())
    if not isinstance(parsed, dict):
        raise ValueError("Expected JSON object")
    return parsed


def _call_model(
    provider: str,
    model: str,
    prompt: str,
    max_tokens: int = 180,
    temperature: float = 0.0,
    retries: int = 4,
) -> tuple[str, dict[str, int], str]:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            if provider == "gemini":
                return call_gemini(
                    prompt=prompt,
                    model=model,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
            if provider == "groq":
                return call_groq(
                    prompt=prompt,
                    model=model,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
            raise ValueError(f"Unsupported provider: {provider}")
        except RuntimeError as exc:
            last_err = exc
            if "429" in str(exc) and attempt < retries - 1:
                wait_s = 12.0 * (attempt + 1)
                print(f"  [rate limit 429] sleeping {wait_s:.1f}s (retry {attempt + 1}/{retries - 1})")
                time.sleep(wait_s)
                continue
            raise
    raise RuntimeError(f"Model call failed: {last_err}")


def verify_single_claim(
    provider: str,
    model: str,
    claim: str,
    evidences: list[dict[str, str]],
) -> tuple[str, str, dict[str, int]]:
    if not evidences:
        return "UNSUPPORTED", "No Wikipedia evidence retrieved.", {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }

    ev_block = "\n\n".join(
        f"[{i + 1}] {ev.get('title', 'Untitled')}: {ev.get('snippet', '')}"
        for i, ev in enumerate(evidences)
    )
    prompt = (
        "Check whether the claim is supported by the Wikipedia evidence.\n"
        "Return ONLY ONE verdict label:\n"
        "- SUPPORTED: Clearly supported by the evidence.\n"
        "- UNSUPPORTED: Not supported or not clearly established by the evidence.\n\n"
        "Respond ONLY with valid JSON:\n"
        '{"verdict": "SUPPORTED|UNSUPPORTED", "rationale": "brief 1-sentence reason"}\n\n'
        f"Claim: {claim}\n\n"
        f"Evidence:\n{ev_block}"
    )
    raw, tokens, _ = _call_model(
        provider=provider,
        model=model,
        prompt=prompt,
        max_tokens=180,
        temperature=0.0,
    )
    try:
        parsed = _extract_json_obj(raw)
        verdict = str(parsed.get("verdict", "UNSUPPORTED")).strip().upper()
        if verdict not in {"SUPPORTED", "UNSUPPORTED"}:
            verdict = "UNSUPPORTED"
        rationale = str(parsed.get("rationale", "")).strip()
        return verdict, rationale, tokens
    except Exception:
        upper_raw = raw.upper()
        if "SUPPORTED" in upper_raw and "UNSUPPORTED" not in upper_raw:
            return "SUPPORTED", raw.strip()[:200], tokens
        return "UNSUPPORTED", raw.strip()[:200], tokens


def verify_all_claims(
    evidence_path: Path | None = None,
    out_path: Path | None = None,
    delay_seconds: float = 1.0,
) -> list[dict[str, Any]]:
    src_path = evidence_path or default_evidence_path()
    target = out_path or default_verdicts_path()
    ensure_dirs()

    ev_rows = _load_jsonl(src_path)
    existing = _load_jsonl(target)
    done_ids = {str(r.get("run_id")) for r in existing if r.get("run_id")}

    print(
        f"Loaded {len(ev_rows)} evidence records from {src_path} "
        f"({len(done_ids)} already verified)."
    )

    all_rows = list(existing)
    new_count = 0

    with target.open("a", encoding="utf-8") as f_out:
        for idx, row in enumerate(ev_rows, start=1):
            run_id = str(row.get("run_id", f"row_{idx}"))
            if run_id in done_ids:
                continue

            provider = str(row["provider"])
            model = str(row.get("model") or (GEMINI_MODEL if provider == "gemini" else GROQ_MODEL))
            raw_claims = row.get("claims", [])

            t0 = time.perf_counter()
            verified_claims: list[dict[str, Any]] = []
            judge_tokens = {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            }

            for c_item in raw_claims:
                claim_id = str(c_item.get("claim_id", ""))
                claim_text = str(c_item.get("claim", ""))
                evidences = c_item.get("evidence", [])

                verdict, rationale, c_tokens = verify_single_claim(
                    provider=provider,
                    model=model,
                    claim=claim_text,
                    evidences=evidences,
                )
                for k in judge_tokens:
                    judge_tokens[k] += int(c_tokens.get(k, 0))

                verified_claims.append(
                    {
                        "claim_id": claim_id,
                        "claim": claim_text,
                        "query": c_item.get("query", ""),
                        "verdict": verdict,
                        "rationale": rationale,
                        "evidence": evidences,
                    }
                )
                if delay_seconds > 0:
                    time.sleep(delay_seconds)

            latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            supported_count = sum(
                1 for c in verified_claims if c["verdict"] == "SUPPORTED"
            )
            fact_score = (
                round(supported_count / len(verified_claims), 4)
                if verified_claims
                else 0.0
            )

            record: dict[str, Any] = {
                "run_id": run_id,
                "prompt_id": row["prompt_id"],
                "category": row["category"],
                "topic": row["topic"],
                "provider": provider,
                "model": model,
                "baseline_response": row["baseline_response"],
                "claims": verified_claims,
                "baseline_fact_score": fact_score,
                "supported_claims": supported_count,
                "total_claims": len(verified_claims),
                "verify_llm_calls": len(verified_claims),
                "verify_tokens": judge_tokens,
                "verify_latency_ms": latency_ms,
            }
            f_out.write(json.dumps(record, ensure_ascii=False) + "\n")
            f_out.flush()
            all_rows.append(record)
            done_ids.add(run_id)
            new_count += 1

            print(
                f"[{idx}/{len(ev_rows)}] {run_id} | supported={supported_count}/"
                f"{len(verified_claims)} ({fact_score:.2f}) | "
                f"tokens={judge_tokens['total_tokens']} | {latency_ms}ms"
            )

    print(
        f"\nDone. Newly verified: {new_count} | "
        f"Total in {target}: {len(all_rows)}"
    )
    return all_rows


if __name__ == "__main__":
    verify_all_claims()