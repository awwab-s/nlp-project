import json
import re
import time
from pathlib import Path
from typing import Any

from src.config import (
    GEMINI_MODEL,
    GROQ_MODEL,
    RESULTS_DIR,
    TOP_K,
    call_gemini,
    call_groq,
    ensure_dirs,
)
from src.retrieve_evidence import fetch_wikipedia_evidence


def default_revisions_path() -> Path:
    return RESULTS_DIR / "revisions.jsonl"


def default_revised_verdicts_path() -> Path:
    return RESULTS_DIR / "revised_claim_verdicts.jsonl"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _empty_token_usage() -> dict[str, int]:
    return {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }


def _add_token_usage(target: dict[str, int], usage: dict[str, Any] | None) -> None:
    if not usage:
        return
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        target[key] = int(target.get(key, 0)) + int(usage.get(key, 0) or 0)


def _extract_json_list(raw: str) -> list[str]:
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    match = re.search(r"\[.*\]", cleaned, flags=re.DOTALL)
    target = match.group(0) if match else cleaned.strip()
    parsed = json.loads(target)
    if not isinstance(parsed, list):
        raise ValueError("Expected JSON list of claims")
    return [str(item).strip() for item in parsed if str(item).strip()]


def _extract_json_obj(raw: str) -> dict[str, Any]:
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    target = match.group(0) if match else cleaned.strip()
    parsed = json.loads(target)
    if not isinstance(parsed, dict):
        raise ValueError("Expected JSON object")
    return parsed


def _call_model(
    provider: str,
    model: str,
    prompt: str,
    max_tokens: int = 300,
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


def extract_revised_claims(
    provider: str,
    model: str,
    revised_text: str,
) -> tuple[list[str], dict[str, int], float]:
    t0 = time.perf_counter()
    prompt = (
        "Extract standalone, factual atomic claims from the revised text below.\n"
        "Resolve pronouns where helpful so each claim is self-contained.\n"
        "Return ONLY a JSON array of strings, e.g. [\"Claim 1.\", \"Claim 2.\"].\n\n"
        f"Revised Text:\n{revised_text}"
    )
    raw, tokens, _ = _call_model(
        provider=provider,
        model=model,
        prompt=prompt,
        max_tokens=300,
        temperature=0.0,
    )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    norm_tokens = _empty_token_usage()
    _add_token_usage(norm_tokens, tokens)
    try:
        claims = _extract_json_list(raw)
    except Exception:
        lines = [
            re.sub(r"^[\-\*\d\.\)\s]+", "", line).strip()
            for line in raw.splitlines()
            if line.strip() and not line.strip().startswith("```")
        ]
        claims = [c for c in lines if c]
    return claims, norm_tokens, latency_ms


def verify_single_revised_claim(
    provider: str,
    model: str,
    claim: str,
    evidences: list[dict[str, str]],
) -> tuple[str, str, dict[str, int]]:
    if not evidences:
        return "UNSUPPORTED", "No Wikipedia evidence retrieved.", _empty_token_usage()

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
    norm_tokens = _empty_token_usage()
    _add_token_usage(norm_tokens, tokens)
    try:
        parsed = _extract_json_obj(raw)
        verdict = str(parsed.get("verdict", "UNSUPPORTED")).strip().upper()
        if verdict not in {"SUPPORTED", "UNSUPPORTED"}:
            verdict = "UNSUPPORTED"
        rationale = str(parsed.get("rationale", "")).strip()
        return verdict, rationale, norm_tokens
    except Exception:
        upper_raw = raw.upper()
        if "SUPPORTED" in upper_raw and "UNSUPPORTED" not in upper_raw:
            return "SUPPORTED", raw.strip()[:200], norm_tokens
        return "UNSUPPORTED", raw.strip()[:200], norm_tokens


def verify_all_revised(
    revisions_path: Path | None = None,
    out_path: Path | None = None,
    top_k: int = TOP_K,
    retrieve_delay: float = 0.25,
    verify_delay: float = 1.0,
) -> list[dict[str, Any]]:
    src_path = revisions_path or default_revisions_path()
    target = out_path or default_revised_verdicts_path()
    ensure_dirs()

    rev_rows = _load_jsonl(src_path)
    existing = _load_jsonl(target)
    done_ids = {str(r.get("run_id")) for r in existing if r.get("run_id")}

    print(
        f"Loaded {len(rev_rows)} revision records from {src_path} "
        f"({len(done_ids)} already post-verified)."
    )

    all_rows = list(existing)
    new_count = 0

    with target.open("a", encoding="utf-8") as f_out:
        for idx, row in enumerate(rev_rows, start=1):
            run_id = str(row.get("run_id", f"row_{idx}"))
            if run_id in done_ids:
                continue

            provider = str(row.get("provider", "gemini"))
            model = str(
                row.get("model") or (GEMINI_MODEL if provider == "gemini" else GROQ_MODEL)
            )
            topic = str(row.get("topic") or row.get("prompt_id") or "")
            revised_text = str(
                row.get("revised_response")
                or row.get("revised_answer")
                or row.get("revised_text")
                or ""
            ).strip()
            if not revised_text:
                print(f"[{idx}/{len(rev_rows)}] {run_id} skipped (empty revised text)")
                continue

            claims, ext_tokens, ext_ms = extract_revised_claims(
                provider=provider,
                model=model,
                revised_text=revised_text,
            )

            verified_claims: list[dict[str, Any]] = []
            ret_ms_total = 0.0
            ver_ms_total = 0.0
            retrieval_calls = 0
            verify_calls = 0
            ver_tokens = _empty_token_usage()

            for c_idx, claim_text in enumerate(claims, start=1):
                query = f"{topic} {claim_text}".strip()[:220]
                t_ret = time.perf_counter()
                evidences = fetch_wikipedia_evidence(query=query, top_k=top_k)
                ret_ms_total += (time.perf_counter() - t_ret) * 1000.0
                retrieval_calls += 1
                if retrieve_delay > 0:
                    time.sleep(retrieve_delay)

                t_ver = time.perf_counter()
                verdict, rationale, c_tokens = verify_single_revised_claim(
                    provider=provider,
                    model=model,
                    claim=claim_text,
                    evidences=evidences,
                )
                ver_ms_total += (time.perf_counter() - t_ver) * 1000.0
                verify_calls += 1
                _add_token_usage(ver_tokens, c_tokens)

                verified_claims.append(
                    {
                        "claim_id": f"{run_id}__rev_c{c_idx}",
                        "claim": claim_text,
                        "query": query,
                        "verdict": verdict,
                        "rationale": rationale,
                        "evidence": evidences,
                    }
                )
                if verify_delay > 0:
                    time.sleep(verify_delay)

            supported_count = sum(
                1 for c in verified_claims if c["verdict"] == "SUPPORTED"
            )
            total_c = len(verified_claims)
            rev_score = round(supported_count / total_c, 4) if total_c else 0.0

            total_tokens_all = _empty_token_usage()
            _add_token_usage(total_tokens_all, ext_tokens)
            _add_token_usage(total_tokens_all, ver_tokens)
            total_latency_ms = round(ext_ms + ret_ms_total + ver_ms_total, 1)

            compute_overhead = {
                "calls": {
                    "extract_llm_calls": 1,
                    "retrieve_calls": retrieval_calls,
                    "verify_llm_calls": verify_calls,
                    "total_llm_calls": 1 + verify_calls,
                },
                "tokens": {
                    "extract": ext_tokens,
                    "verify": ver_tokens,
                    "total": total_tokens_all,
                },
                "latency_ms": {
                    "extract": ext_ms,
                    "retrieve": round(ret_ms_total, 1),
                    "verify": round(ver_ms_total, 1),
                    "total": total_latency_ms,
                },
            }

            record: dict[str, Any] = {
                "run_id": run_id,
                "prompt_id": row.get("prompt_id"),
                "category": row.get("category"),
                "topic": topic,
                "provider": provider,
                "model": model,
                "revised_response": revised_text,
                "claims": verified_claims,
                "baseline_fact_score": row.get("baseline_fact_score"),
                "revised_fact_score": rev_score,
                "supported_claims": supported_count,
                "total_claims": total_c,
                "extract_tokens": ext_tokens,
                "verify_llm_calls": verify_calls,
                "verify_tokens": ver_tokens,
                "extract_latency_ms": ext_ms,
                "retrieve_latency_ms": round(ret_ms_total, 1),
                "verify_latency_ms": round(ver_ms_total, 1),
                "compute_overhead": compute_overhead,
            }
            f_out.write(json.dumps(record, ensure_ascii=False) + "\n")
            f_out.flush()
            all_rows.append(record)
            done_ids.add(run_id)
            new_count += 1

            print(
                f"[{idx}/{len(rev_rows)}] {run_id} | supported={supported_count}/{total_c} "
                f"({rev_score:.2f}) | tokens={total_tokens_all['total_tokens']} | "
                f"latency={total_latency_ms}ms"
            )

    print(f"\nDone. Newly verified: {new_count} | Total in {target}: {len(all_rows)}")
    return all_rows


if __name__ == "__main__":
    verify_all_revised()