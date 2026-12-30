import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.config import RESULTS_DIR, ensure_dirs
from src.extract_claims import default_claims_path
from src.generate_baseline import default_baseline_path
from src.retrieve_evidence import default_evidence_path
from src.verify_claims import default_verdicts_path

LABELS = ("SUPPORTED", "UNSUPPORTED")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _empty_counts() -> dict[str, int]:
    return {lbl: 0 for lbl in LABELS}


def _sum_token_dicts(rows: list[dict[str, Any]], token_key: str) -> dict[str, int]:
    in_tok = 0
    out_tok = 0
    tot_tok = 0
    for r in rows:
        t = r.get(token_key) or {}
        in_tok += int(t.get("prompt_tokens", 0))
        out_tok += int(t.get("completion_tokens", 0))
        tot_tok += int(t.get("total_tokens", 0))
    return {
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "total_tokens": tot_tok,
    }


def summarize_verdicts() -> dict[str, Any]:
    ensure_dirs()
    baseline_rows = _load_jsonl(default_baseline_path())
    claim_rows = _load_jsonl(default_claims_path())
    evidence_rows = _load_jsonl(default_evidence_path())
    verdict_rows = _load_jsonl(default_verdicts_path())

    overall_counts = _empty_counts()
    by_model: dict[str, dict[str, int]] = defaultdict(_empty_counts)
    by_category: dict[str, dict[str, int]] = defaultdict(_empty_counts)
    model_scores: dict[str, list[float]] = defaultdict(list)
    category_scores: dict[str, list[float]] = defaultdict(list)
    per_run_summary: list[dict[str, Any]] = []

    total_claims = 0
    for row in verdict_rows:
        provider = str(row.get("provider", "unknown"))
        category = str(row.get("category", "unknown"))
        claims = row.get("claims", [])
        run_counts = _empty_counts()

        for c in claims:
            lbl = str(c.get("verdict", "UNSUPPORTED")).upper()
            if lbl not in overall_counts:
                lbl = "UNSUPPORTED"
            overall_counts[lbl] += 1
            by_model[provider][lbl] += 1
            by_category[category][lbl] += 1
            run_counts[lbl] += 1
            total_claims += 1

        n_c = len(claims)
        score = (run_counts["SUPPORTED"] / n_c) if n_c else 0.0
        model_scores[provider].append(score)
        category_scores[category].append(score)

        per_run_summary.append(
            {
                "run_id": row.get("run_id"),
                "prompt_id": row.get("prompt_id"),
                "category": category,
                "provider": provider,
                "model": row.get("model"),
                "total_claims": n_c,
                "SUPPORTED": run_counts["SUPPORTED"],
                "UNSUPPORTED": run_counts["UNSUPPORTED"],
                "fact_score": round(score, 4),
                "verify_llm_calls": int(row.get("verify_llm_calls", n_c)),
                "verify_tokens": int((row.get("verify_tokens") or {}).get("total_tokens", 0)),
            }
        )

    def _rates(cnts: dict[str, int]) -> dict[str, Any]:
        denom = sum(cnts.values())
        return {
            **cnts,
            "total_claims": denom,
            "supported_rate": round(cnts["SUPPORTED"] / denom, 4) if denom else 0.0,
            "unsupported_rate": round(cnts["UNSUPPORTED"] / denom, 4) if denom else 0.0,
        }

    base_tok = _sum_token_dicts(baseline_rows, "tokens")
    claim_tok = _sum_token_dicts(claim_rows, "claim_tokens")
    verify_tok = _sum_token_dicts(verdict_rows, "verify_tokens")

    overhead_by_stage = {
        "baseline": {
            "calls": len(baseline_rows),
            **base_tok,
            "latency_ms": round(
                sum(float(r.get("latency_ms", 0.0)) for r in baseline_rows), 2
            ),
        },
        "atomic_claims": {
            "calls": sum(int(r.get("claim_llm_calls", 1)) for r in claim_rows),
            **claim_tok,
            "latency_ms": round(
                sum(float(r.get("claim_latency_ms", 0.0)) for r in claim_rows), 2
            ),
        },
        "retrieve": {
            "calls": sum(int(r.get("retrieval_queries", 0)) for r in evidence_rows),
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "latency_ms": round(
                sum(float(r.get("retrieval_latency_ms", 0.0)) for r in evidence_rows), 2
            ),
        },
        "verify": {
            "calls": sum(int(r.get("verify_llm_calls", 0)) for r in verdict_rows),
            **verify_tok,
            "latency_ms": round(
                sum(float(r.get("verify_latency_ms", 0.0)) for r in verdict_rows), 2
            ),
        },
    }

    decomp_plus_verify = claim_tok["total_tokens"] + verify_tok["total_tokens"]
    base_total = base_tok["total_tokens"]
    multiplier = round(decomp_plus_verify / base_total, 2) if base_total else 0.0

    summary = {
        "total_runs": len(verdict_rows),
        "total_claims": total_claims,
        "overall": _rates(overall_counts),
        "by_model": {
            m: {
                **_rates(cnts),
                "mean_run_fact_score": round(
                    sum(model_scores[m]) / len(model_scores[m]), 4
                )
                if model_scores[m]
                else 0.0,
            }
            for m, cnts in sorted(by_model.items())
        },
        "by_category": {
            cat: {
                **_rates(cnts),
                "mean_run_fact_score": round(
                    sum(category_scores[cat]) / len(category_scores[cat]), 4
                )
                if category_scores[cat]
                else 0.0,
            }
            for cat, cnts in sorted(by_category.items())
        },
        "overhead_by_stage": overhead_by_stage,
        "token_overhead_vs_baseline": {
            "baseline_tokens": base_total,
            "decomposition_plus_verify_tokens": decomp_plus_verify,
            "multiplier": multiplier,
        },
        "per_run": per_run_summary,
    }

    json_out = RESULTS_DIR / "verification_summary.json"
    json_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    ov = summary["overall"]
    print(f"Runs: {len(verdict_rows)} | Total claims: {total_claims}")
    print(
        f"Overall -> SUPPORTED: {ov['SUPPORTED']} ({ov['supported_rate']:.1%}) | "
        f"UNSUPPORTED: {ov['UNSUPPORTED']} ({ov['unsupported_rate']:.1%})"
    )
    print(
        f"Token overhead vs baseline -> baseline={base_total} | "
        f"decomp+verify={decomp_plus_verify} | multiplier={multiplier}x"
    )
    print(f"Saved: {json_out}")
    return summary


if __name__ == "__main__":
    summarize_verdicts()