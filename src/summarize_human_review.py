import json
from collections import Counter
from pathlib import Path
from typing import Any

from src.config import RESULTS_DIR, ensure_dirs


def summarize_human_review(sample_size: int = 40) -> Path:
    ensure_dirs()
    jsonl_path = RESULTS_DIR / f"human_review_{sample_size}.jsonl"
    summary_path = RESULTS_DIR / "human_check_summary.json"

    records: list[dict[str, Any]] = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    total = len(records)
    agreements = sum(
        1
        for r in records
        if r.get("agreed", str(r.get("llm_verdict", "")).upper() == str(r.get("human_verdict", "")).upper())
    )

    by_provider: dict[str, dict[str, Any]] = {}
    for prov in sorted({r.get("provider", "") for r in records if r.get("provider")}):
        sub = [r for r in records if r.get("provider") == prov]
        p_agree = sum(
            1
            for r in sub
            if r.get("agreed", str(r.get("llm_verdict", "")).upper() == str(r.get("human_verdict", "")).upper())
        )
        by_provider[prov] = {
            "total": len(sub),
            "agreements": p_agree,
            "agreement_rate": round(p_agree / len(sub), 4) if sub else 0.0,
            "issue_counts": dict(Counter(r.get("issue", "") for r in sub)),
        }

    summary = {
        "total_reviewed": total,
        "agreements": agreements,
        "disagreements": total - agreements,
        "agreement_rate": round(agreements / total, 4) if total else 0.0,
        "llm_verdict_counts": dict(Counter(r.get("llm_verdict", "") for r in records)),
        "human_verdict_counts": dict(Counter(r.get("human_verdict", "") for r in records)),
        "issue_counts": dict(Counter(r.get("issue", "") for r in records)),
        "by_provider": by_provider,
    }

    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Agreement: {agreements}/{total} ({summary['agreement_rate']:.1%}) | Issues: {summary['issue_counts']}")
    print(f"Saved summary to {summary_path}")
    return summary_path


if __name__ == "__main__":
    summarize_human_review(sample_size=40)