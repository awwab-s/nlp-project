import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.config import RESULTS_DIR, ensure_dirs
from src.generate_baseline import default_baseline_path
from src.revise_answers import default_revisions_path
from src.verify_claims import default_verdicts_path


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _avg(vals: list[float]) -> float:
    return round(sum(vals) / len(vals), 4) if vals else 0.0


def summarize_revisions() -> dict[str, Any]:
    ensure_dirs()
    rev_rows = _load_jsonl(default_revisions_path())
    verdict_rows = _load_jsonl(default_verdicts_path())
    base_rows = _load_jsonl(default_baseline_path())

    verdict_by_id = {str(r.get("run_id")): r for r in verdict_rows if r.get("run_id")}
    base_by_id = {str(r.get("run_id")): r for r in base_rows if r.get("run_id")}

    sim_all: list[float] = []
    edit_all: list[float] = []
    jacc_all: list[float] = []
    len_all: list[float] = []
    base_scores: list[float] = []

    by_model_sim: dict[str, list[float]] = defaultdict(list)
    by_model_edit: dict[str, list[float]] = defaultdict(list)

    revised_count = 0
    total_calls = 0
    in_tok = 0
    out_tok = 0
    tot_tok = 0
    total_latency_ms = 0.0

    for r in rev_rows:
        rid = str(r.get("run_id", ""))
        provider = str(r.get("provider", "unknown"))
        em = r.get("edit_metrics") or {}

        if r.get("was_revised"):
            revised_count += 1

        sim = float(em.get("word_sequence_similarity", 1.0))
        ed = float(em.get("word_edit_distance_approx", 0.0))
        jc = float(em.get("token_jaccard_preservation", 1.0))
        lr = float(em.get("length_ratio", 1.0))

        sim_all.append(sim)
        edit_all.append(ed)
        jacc_all.append(jc)
        len_all.append(lr)
        by_model_sim[provider].append(sim)
        by_model_edit[provider].append(ed)

        v_row = verdict_by_id.get(rid)
        if v_row is not None and "baseline_fact_score" in v_row:
            base_scores.append(float(v_row["baseline_fact_score"]))
        elif "baseline_fact_score" in r:
            base_scores.append(float(r["baseline_fact_score"]))

        total_calls += int(r.get("revision_llm_calls", 0))
        tok = r.get("revision_tokens") or {}
        in_tok += int(tok.get("prompt_tokens", 0))
        out_tok += int(tok.get("completion_tokens", 0))
        tot_tok += int(tok.get("total_tokens", 0))
        total_latency_ms += float(r.get("revision_latency_ms", 0.0))

    base_total_tokens = sum(
        int((b.get("tokens") or {}).get("total_tokens", 0)) for b in base_rows
    )

    summary: dict[str, Any] = {
        "total_runs": len(rev_rows),
        "runs_revised": revised_count,
        "revision_rate": round(revised_count / len(rev_rows), 4) if rev_rows else 0.0,
        "mean_baseline_fact_score": _avg(base_scores),
        "edit_preservation": {
            "mean_word_sequence_similarity": _avg(sim_all),
            "mean_word_edit_distance_approx": _avg(edit_all),
            "mean_token_jaccard_preservation": _avg(jacc_all),
            "mean_length_ratio": _avg(len_all),
        },
        "by_model": {
            m: {
                "runs": len(by_model_sim[m]),
                "mean_word_sequence_similarity": _avg(by_model_sim[m]),
                "mean_word_edit_distance_approx": _avg(by_model_edit[m]),
            }
            for m in sorted(by_model_sim.keys())
        },
        "revision_overhead": {
            "calls": total_calls,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "total_tokens": tot_tok,
            "latency_ms": round(total_latency_ms, 2),
            "revision_tokens_vs_baseline_multiplier": (
                round(tot_tok / base_total_tokens, 2) if base_total_tokens else 0.0
            ),
        },
    }

    out_path = RESULTS_DIR / "revision_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"Runs: {summary['total_runs']} | Revised: {revised_count} "
        f"({summary['revision_rate']:.1%}) | Mean similarity: "
        f"{summary['edit_preservation']['mean_word_sequence_similarity']:.3f}"
    )
    print(
        f"Revision overhead -> calls: {total_calls} | tokens: {tot_tok} | "
        f"latency_ms: {round(total_latency_ms, 1)}"
    )
    print(f"Saved: {out_path}")
    return summary


if __name__ == "__main__":
    summarize_revisions()