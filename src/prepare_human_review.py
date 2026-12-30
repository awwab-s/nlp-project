import json
import random
from pathlib import Path
from typing import Any

from src.config import RESULTS_DIR, ensure_dirs
from src.verify_claims import default_verdicts_path


def build_human_review(
    verdicts_path: Path | None = None,
    sample_size: int = 40,
    seed: int = 42,
) -> tuple[Path, Path]:
    src = verdicts_path or default_verdicts_path()
    ensure_dirs()

    rows = []
    for line in src.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))

    pool: list[dict[str, Any]] = []
    for r in rows:
        for c in r.get("claims", []):
            ev_list = c.get("evidence") or []
            top_ev = ev_list[0] if ev_list else {}
            pool.append(
                {
                    "claim_id": c.get("claim_id", ""),
                    "run_id": r.get("run_id", ""),
                    "prompt_id": r.get("prompt_id", ""),
                    "category": r.get("category", ""),
                    "topic": r.get("topic", ""),
                    "provider": r.get("provider", ""),
                    "model": r.get("model", ""),
                    "claim": c.get("claim", ""),
                    "llm_verdict": str(c.get("verdict", "UNSUPPORTED")).upper(),
                    "llm_rationale": c.get("rationale", ""),
                    "top_evidence_title": top_ev.get("title", ""),
                    "top_evidence_snippet": top_ev.get("snippet", "") or "",
                    "human_verdict": "",
                    "issue": "",
                    "notes": "",
                }
            )

    rng = random.Random(seed)
    by_label: dict[str, list[dict[str, Any]]] = {}
    for item in pool:
        by_label.setdefault(item["llm_verdict"], []).append(item)
    for items in by_label.values():
        rng.shuffle(items)

    selected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    labels = sorted(by_label.keys())

    while len(selected) < min(sample_size, len(pool)):
        progressed = False
        for lbl in labels:
            bucket = by_label[lbl]
            while bucket and bucket[-1]["claim_id"] in seen_ids:
                bucket.pop()
            if bucket:
                pick = bucket.pop()
                selected.append(pick)
                seen_ids.add(pick["claim_id"])
                progressed = True
                if len(selected) >= sample_size:
                    break
        if not progressed:
            break

    out_txt = RESULTS_DIR / f"human_review_{len(selected)}.txt"
    out_jsonl = RESULTS_DIR / f"human_review_{len(selected)}.jsonl"

    lines: list[str] = [
        f"HUMAN FACTUALITY REVIEW ({len(selected)} CLAIMS)",
        "Verdicts: SUPPORTED | UNSUPPORTED",
        "Issues: none | retrieval_miss | over_correction",
        "=" * 72,
        "",
    ]

    for idx, item in enumerate(selected, start=1):
        lines.extend(
            [
                f"[{idx}/{len(selected)}] claim_id: {item['claim_id']} | run_id: {item['run_id']}",
                f"Category: {item['category']} | Topic: {item['topic']} | Provider: {item['provider']} ({item['model']})",
                f"Claim: {item['claim']}",
                f"Top Evidence Title: {item['top_evidence_title'] or '(none)'}",
                f"Top Evidence Snippet: {item['top_evidence_snippet'] or '(none)'}",
                f"LLM Verdict: {item['llm_verdict']}",
                f"LLM Rationale: {item['llm_rationale']}",
                f"Human Verdict: {item['human_verdict']}",
                f"Issue: {item['issue']}",
                f"Notes: {item['notes']}",
                "-" * 72,
                "",
            ]
        )

    out_txt.write_text("\n".join(lines), encoding="utf-8")
    out_jsonl.write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in selected) + "\n",
        encoding="utf-8",
    )

    print(f"Wrote {len(selected)} claims to {out_txt} and {out_jsonl}")
    return out_txt, out_jsonl


if __name__ == "__main__":
    build_human_review(sample_size=40)