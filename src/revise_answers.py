import difflib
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
from src.verify_claims import default_verdicts_path


def default_revisions_path() -> Path:
    return RESULTS_DIR / "revisions.jsonl"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _call_model_with_retry(
    provider: str,
    model: str,
    prompt: str,
    max_tokens: int = 350,
    temperature: float = 0.2,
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
                print(
                    f"  [rate limit 429] sleeping {wait_s:.1f}s "
                    f"(retry {attempt + 1}/{retries - 1})"
                )
                time.sleep(wait_s)
                continue
            raise
    raise RuntimeError(f"Revision call failed: {last_err}")


def _edit_metrics(original: str, revised: str) -> dict[str, float]:
    orig_words = re.findall(r"\w+", original.lower())
    rev_words = re.findall(r"\w+", revised.lower())
    seq_ratio = difflib.SequenceMatcher(None, orig_words, rev_words).ratio()
    orig_set = set(orig_words)
    rev_set = set(rev_words)
    jaccard = (len(orig_set & rev_set) / len(orig_set | rev_set)) if (orig_set | rev_set) else 1.0
    len_ratio = (len(rev_words) / len(orig_words)) if orig_words else 1.0
    return {
        "word_sequence_similarity": round(seq_ratio, 4),
        "word_edit_distance_approx": round(1.0 - seq_ratio, 4),
        "token_jaccard_preservation": round(jaccard, 4),
        "length_ratio": round(len_ratio, 4),
    }


def _build_revision_prompt(
    topic: str,
    baseline_text: str,
    flagged_claims: list[dict[str, Any]],
) -> str:
    flagged_lines: list[str] = []
    evidence_blocks: list[str] = []
    seen_ev: set[tuple[str, str]] = set()

    for idx, c in enumerate(flagged_claims, start=1):
        flagged_lines.append(
            f"- [UNSUPPORTED] {c.get('claim', '')} "
            f"(Note: {c.get('rationale', '')})"
        )
        for ev in c.get("evidence") or []:
            key = (str(ev.get("title", "")), str(ev.get("snippet", "")))
            if key not in seen_ev and any(key):
                seen_ev.add(key)
                evidence_blocks.append(
                    f"Source ({ev.get('title', 'Wikipedia')}): {ev.get('snippet', '')}"
                )

    flagged_str = "\n".join(flagged_lines) if flagged_lines else "None"
    ev_str = "\n\n".join(evidence_blocks[:12]) if evidence_blocks else "No retrieved evidence."

    return (
        f"You are revising a short passage about '{topic}' to improve grounding in the "
        "provided Wikipedia evidence.\n"
        "Rules:\n"
        "1. Keep accurate parts of the original passage and preserve its concise style.\n"
        "2. Revise or remove claims marked UNSUPPORTED when they are not supported "
        "by the evidence.\n"
        "3. Do not invent facts or external citations.\n"
        "4. Return ONLY the revised passage text.\n\n"
        f"Original Passage:\n{baseline_text}\n\n"
        f"Flagged Claims:\n{flagged_str}\n\n"
        f"Retrieved Evidence:\n{ev_str}"
    )


def revise_all_answers(
    verdicts_path: Path | None = None,
    out_path: Path | None = None,
    delay_seconds: float = 1.0,
) -> list[dict[str, Any]]:
    src_path = verdicts_path or default_verdicts_path()
    target = out_path or default_revisions_path()
    ensure_dirs()

    verdict_rows = _load_jsonl(src_path)
    existing = _load_jsonl(target)
    done_ids = {str(r.get("run_id")) for r in existing if r.get("run_id")}

    print(
        f"Loaded {len(verdict_rows)} verified records from {src_path} "
        f"({len(done_ids)} already revised)."
    )

    all_rows = list(existing)
    new_count = 0

    with target.open("a", encoding="utf-8") as f_out:
        for idx, row in enumerate(verdict_rows, start=1):
            run_id = str(row.get("run_id", f"row_{idx}"))
            if run_id in done_ids:
                continue

            provider = str(row["provider"])
            model = str(
                row.get("model")
                or (GEMINI_MODEL if provider == "gemini" else GROQ_MODEL)
            )
            topic = str(row["topic"])
            baseline_text = str(row["baseline_response"])
            claims = row.get("claims", [])

            flagged = [
                c
                for c in claims
                if str(c.get("verdict", "")).upper() != "SUPPORTED"
            ]

            t0 = time.perf_counter()
            if not flagged:
                revised_text = baseline_text
                tokens = {
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                }
                calls = 0
                was_revised = False
            else:
                prompt = _build_revision_prompt(topic, baseline_text, flagged)
                revised_text, tokens, _ = _call_model_with_retry(
                    provider=provider,
                    model=model,
                    prompt=prompt,
                    max_tokens=350,
                    temperature=0.2,
                )
                calls = 1
                was_revised = revised_text.strip() != baseline_text.strip()

            latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            edit_stats = _edit_metrics(baseline_text, revised_text)

            record: dict[str, Any] = {
                "run_id": run_id,
                "prompt_id": row["prompt_id"],
                "category": row["category"],
                "topic": topic,
                "provider": provider,
                "model": model,
                "baseline_response": baseline_text,
                "revised_response": revised_text,
                "was_revised": was_revised,
                "flagged_claims_count": len(flagged),
                "total_claims_count": len(claims),
                "baseline_fact_score": row.get("baseline_fact_score", 0.0),
                "edit_metrics": edit_stats,
                "revision_llm_calls": calls,
                "revision_tokens": tokens,
                "revision_latency_ms": latency_ms,
            }
            f_out.write(json.dumps(record, ensure_ascii=False) + "\n")
            f_out.flush()
            all_rows.append(record)
            done_ids.add(run_id)
            new_count += 1

            print(
                f"[{idx}/{len(verdict_rows)}] {run_id} | flagged={len(flagged)}/{len(claims)} | "
                f"revised={was_revised} | sim={edit_stats['word_sequence_similarity']:.2f} | "
                f"tokens={tokens.get('total_tokens', 0)} | {latency_ms}ms"
            )

            if calls > 0 and delay_seconds > 0:
                time.sleep(delay_seconds)

    print(
        f"\nDone. Newly revised: {new_count} | "
        f"Total in {target}: {len(all_rows)}"
    )
    return all_rows


if __name__ == "__main__":
    revise_all_answers()