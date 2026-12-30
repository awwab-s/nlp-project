import difflib
import json
from pathlib import Path
from typing import Any

from src.config import RESULTS_DIR, ensure_dirs


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing expected file: {path}")
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def export_rarr_examples(examples_per_category: int = 2) -> Path:
    ensure_dirs()

    revisions_path = RESULTS_DIR / "revisions.jsonl"
    verdicts_path = RESULTS_DIR / "claim_verdicts.jsonl"
    summary_path = RESULTS_DIR / "revision_summary.json"

    revision_rows = _load_jsonl(revisions_path)
    verdict_rows = _load_jsonl(verdicts_path) if verdicts_path.exists() else []
    rev_summary = json.loads(summary_path.read_text(encoding="utf-8"))

    verdicts_by_run = {r["run_id"]: r for r in verdict_rows if "run_id" in r}
    revs_by_run = {r["run_id"]: r for r in revision_rows if "run_id" in r}

    all_run_ids = sorted(revs_by_run.keys())
    edit_pres = rev_summary.get("edit_preservation", {})

    lines: list[str] = [
        "RARR BEFORE-AND-AFTER REVISION SUMMARY & EXAMPLES",
        "=" * 72,
        "",
        "1. OVERALL & PER-MODEL METRICS",
        f"- Total Runs Revised: {rev_summary.get('runs_revised')}/{rev_summary.get('total_runs')} (Rate: {rev_summary.get('revision_rate')})",
        f"- Mean Baseline Fact Score: {rev_summary.get('mean_baseline_fact_score')}",
        f"- Mean Word Sequence Similarity: {edit_pres.get('mean_word_sequence_similarity')}",
        f"- Mean Word Edit Distance (approx): {edit_pres.get('mean_word_edit_distance_approx')}",
        f"- Mean Token Jaccard Preservation: {edit_pres.get('mean_token_jaccard_preservation')}",
        f"- Mean Length Ratio (revised / baseline): {edit_pres.get('mean_length_ratio')}",
    ]

    for model_key, stats in rev_summary.get("by_model", {}).items():
        lines.append(
            f"  * {model_key}: runs={stats.get('runs')}, "
            f"seq_sim={stats.get('mean_word_sequence_similarity')}, "
            f"edit_dist={stats.get('mean_word_edit_distance_approx')}"
        )

    lines.extend(["", "2. ALL 30 RUNS AT A GLANCE", "-" * 72])
    for run_id in all_run_ids:
        r_row = revs_by_run[run_id]
        v_row = verdicts_by_run.get(run_id, {})
        claims = v_row.get("claims", [])

        sup = sum(1 for c in claims if str(c.get("verdict", "")).upper() == "SUPPORTED")
        unsup = sum(1 for c in claims if str(c.get("verdict", "")).upper() != "SUPPORTED")

        total_claims = r_row.get("total_claims_count", len(claims))
        flagged_count = r_row.get("flagged_claims_count", unsup)
        score = r_row.get(
            "baseline_fact_score",
            round(sup / total_claims, 4) if total_claims else 0.0,
        )

        orig_text = (r_row.get("baseline_response") or "").strip()
        rev_text = (r_row.get("revised_response") or "").strip()
        sim = (r_row.get("edit_metrics") or {}).get("word_sequence_similarity")
        sim_str = f"{sim:.1%}" if isinstance(sim, (int, float)) else "n/a"

        lines.append(
            f"{run_id:<14} | cat={r_row.get('category', ''):<18} | "
            f"claims={total_claims:>2} (S={sup}, U={unsup}, flagged={flagged_count:>2}, score={float(score):.3f}) | "
            f"words: {len(orig_text.split()):>3} -> {len(rev_text.split()):>3} | sim={sim_str}"
        )

    lines.extend(["", "3. CURATED BEFORE-AND-AFTER DIFF EXAMPLES", "=" * 72, ""])

    by_cat: dict[str, list[str]] = {}
    for run_id in all_run_ids:
        cat = revs_by_run[run_id].get("category", "uncategorized")
        by_cat.setdefault(cat, []).append(run_id)

    selected_runs: list[str] = []
    for cat in sorted(by_cat.keys()):
        candidates = by_cat[cat]
        gem = [rid for rid in candidates if "__gemini" in rid]
        grq = [rid for rid in candidates if "__groq" in rid]
        picks = (gem[:1] + grq[:1])[:examples_per_category]
        if len(picks) < examples_per_category:
            for rid in candidates:
                if rid not in picks:
                    picks.append(rid)
                if len(picks) >= examples_per_category:
                    break
        selected_runs.extend(picks)

    for idx, run_id in enumerate(selected_runs, start=1):
        r_row = revs_by_run[run_id]
        v_row = verdicts_by_run.get(run_id, {})
        claims = v_row.get("claims", [])
        flagged = [
            c
            for c in claims
            if str(c.get("verdict", "")).upper() != "SUPPORTED"
        ]

        orig_text = (r_row.get("baseline_response") or "").strip()
        rev_text = (r_row.get("revised_response") or "").strip()
        flagged_count = r_row.get("flagged_claims_count", len(flagged))
        sim = (r_row.get("edit_metrics") or {}).get("word_sequence_similarity")
        sim_str = f"{sim:.1%}" if isinstance(sim, (int, float)) else "n/a"

        lines.extend(
            [
                f"ENTITY/TOPIC: {r_row.get('topic', '')} ({run_id}) | Flagged: {flagged_count} | "
                f"Words: {len(orig_text.split())} -> {len(rev_text.split())} | Similarity: {sim_str}",
                "-" * 72,
            ]
        )

        if flagged:
            lines.append("Flagged claims:")
            for c in flagged[:5]:
                lines.append(f"  - [UNSUPPORTED] {c.get('claim')}")
            if len(flagged) > 5:
                lines.append(f"  - ... (+{len(flagged) - 5} more)")
            lines.append("")

        diff_lines = list(
            difflib.unified_diff(
                orig_text.splitlines(),
                rev_text.splitlines(),
                fromfile="baseline",
                tofile="revised_rarr",
                lineterm="",
                n=1,
            )
        )
        if diff_lines:
            lines.extend(diff_lines)
        else:
            lines.append("(No line-level diff)")

        lines.extend(["", "=" * 72, ""])

    out_path = RESULTS_DIR / "rarr_before_after_examples.txt"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {len(selected_runs)} examples to {out_path}")
    return out_path


if __name__ == "__main__":
    export_rarr_examples(examples_per_category=2)