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
from src.generate_baseline import default_baseline_path


def default_claims_path() -> Path:
    return RESULTS_DIR / "atomic_claims.jsonl"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _extract_json_array(raw: str) -> list[str]:
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    parsed = json.loads(cleaned.strip())
    if not isinstance(parsed, list):
        raise ValueError("Expected JSON list of claims")
    return [str(item).strip() for item in parsed if str(item).strip()]


def _call_model(
    provider: str,
    model: str,
    prompt: str,
    max_tokens: int = 400,
    temperature: float = 0.0,
) -> tuple[str, dict[str, int], str]:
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


def decompose_response_claims(
    provider: str,
    model: str,
    topic: str,
    response_text: str,
) -> tuple[list[str], dict[str, int]]:
    prompt = (
        "Split the passage into short, standalone atomic factual claims. "
        "Resolve pronouns ('he', 'she', 'it', 'they', 'the event', etc.) to the "
        f"specific subject ({topic}) so each claim makes sense on its own. "
        "Return ONLY a JSON array of strings with no markdown.\n\n"
        f"Passage:\n{response_text}"
    )
    raw, tokens, _ = _call_model(
        provider=provider,
        model=model,
        prompt=prompt,
        max_tokens=400,
        temperature=0.0,
    )
    try:
        claims = _extract_json_array(raw)
        if claims:
            return claims, tokens
    except Exception:
        pass

    fallback = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+", response_text.strip())
        if s.strip()
    ]
    return fallback, tokens


def extract_all_claims(
    baseline_path: Path | None = None,
    out_path: Path | None = None,
    delay_seconds: float = 0.5,
) -> list[dict[str, Any]]:
    src_path = baseline_path or default_baseline_path()
    target = out_path or default_claims_path()
    ensure_dirs()

    baselines = _load_jsonl(src_path)
    existing = _load_jsonl(target)
    done_ids = {str(r.get("run_id")) for r in existing if r.get("run_id")}

    print(
        f"Loaded {len(baselines)} baseline records from {src_path} "
        f"({len(done_ids)} already decomposed)."
    )

    all_rows = list(existing)
    new_count = 0

    with target.open("a", encoding="utf-8") as f_out:
        for idx, row in enumerate(baselines, start=1):
            run_id = str(row.get("run_id", f"row_{idx}"))
            if run_id in done_ids:
                continue

            provider = str(row["provider"])
            model = str(row.get("model") or (GEMINI_MODEL if provider == "gemini" else GROQ_MODEL))
            topic = str(row["topic"])
            response_text = str(row["baseline_response"])

            t0 = time.perf_counter()
            claim_texts, tokens = decompose_response_claims(
                provider=provider,
                model=model,
                topic=topic,
                response_text=response_text,
            )
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            claims = [
                {
                    "claim_id": f"{run_id}__c{c_idx}",
                    "claim": c_text,
                }
                for c_idx, c_text in enumerate(claim_texts, start=1)
            ]

            record: dict[str, Any] = {
                "run_id": run_id,
                "prompt_id": row["prompt_id"],
                "category": row["category"],
                "topic": topic,
                "provider": provider,
                "model": model,
                "baseline_response": response_text,
                "claims": claims,
                "claim_count": len(claims),
                "claim_llm_calls": 1,
                "claim_tokens": tokens,
                "claim_latency_ms": latency_ms,
            }
            f_out.write(json.dumps(record, ensure_ascii=False) + "\n")
            f_out.flush()
            all_rows.append(record)
            done_ids.add(run_id)
            new_count += 1

            print(
                f"[{idx}/{len(baselines)}] {run_id} | claims={len(claims)} | "
                f"tokens={tokens.get('total_tokens', 0)} | {latency_ms}ms"
            )

            if delay_seconds > 0:
                time.sleep(delay_seconds)

    print(
        f"\nDone. Newly decomposed: {new_count} | "
        f"Total in {target}: {len(all_rows)}"
    )
    return all_rows


if __name__ == "__main__":
    extract_all_claims()