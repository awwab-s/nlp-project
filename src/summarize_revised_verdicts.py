import json
from pathlib import Path
from typing import Any

from src.config import RESULTS_DIR, ensure_dirs


def default_revised_verdicts_path() -> Path:
    return RESULTS_DIR / "revised_claim_verdicts.jsonl"


def default_revised_summary_path() -> Path:
    return RESULTS_DIR / "revised_verification_summary.json"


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


def _extract_stage_metrics(row: dict[str, Any]) -> tuple[dict[str, int], dict[str, int], dict[str, int], dict[str, float]]:
    overhead = row.get("compute_overhead") or {}
    calls_src = overhead.get("calls") or {}
    tokens_src = overhead.get("tokens") or {}
    lat_src = overhead.get("latency_ms") or {}

    total_c = int(row.get("total_claims", 0) or 0)
    verify_calls = int(calls_src.get("verify_llm_calls", row.get("verify_llm_calls", total_c)) or 0)
    extract_calls = int(calls_src.get("extract_llm_calls", 1) or 0)
    retrieve_calls = int(calls_src.get("retrieve_calls", total_c) or 0)

    calls = {
        "extract_llm_calls": extract_calls,
        "retrieve_calls": retrieve_calls,
        "verify_llm_calls": verify_calls,
        "total_llm_calls": int(calls_src.get("total_llm_calls", extract_calls + verify_calls) or 0),
    }

    ext_tok = _empty_token_usage()
    _add_token_usage(ext_tok, tokens_src.get("extract") or row.get("extract_tokens"))

    ver_tok = _empty_token_usage()
    _add_token_usage(ver_tok, tokens_src.get("verify") or row.get("verify_tokens"))

    tot_tok = _empty_token_usage()
    if tokens_src.get("total"):
        _add_token_usage(tot_tok, tokens_src.get("total"))
    else:
        _add_token_usage(tot_tok, ext_tok)
        _add_token_usage(tot_tok, ver_tok)

    ext_ms = float(lat_src.get("extract", row.get("extract_latency_ms", 0.0)) or 0.0)
    ret_ms = float(lat_src.get("retrieve", row.get("retrieve_latency_ms", 0.0)) or 0.0)
    ver_ms = float(lat_src.get("verify", row.get("verify_latency_ms", 0.0)) or 0.0)
    tot_ms = float(lat_src.get("total", ext_ms + ret_ms + ver_ms) or 0.0)

    latency_ms = {
        "extract": round(ext_ms, 1),
        "retrieve": round(ret_ms, 1),
        "verify": round(ver_ms, 1),
        "total": round(tot_ms, 1),
    }
    return calls, ext_tok, ver_tok, tot_tok, latency_ms


def _summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total_claims = sum(int(r.get("total_claims", 0) or 0) for r in rows)
    supported = sum(int(r.get("supported_claims", 0) or 0) for r in rows)
    unsupported = total_claims - supported

    rev_scores = [
        float(r["revised_fact_score"])
        for r in rows
        if r.get("revised_fact_score") is not None
    ]
    base_scores = [
        float(r["baseline_fact_score"])
        for r in rows
        if r.get("baseline_fact_score") is not None
    ]
    mean_rev = round(sum(rev_scores) / len(rev_scores), 4) if rev_scores else 0.0
    mean_base = round(sum(base_scores) / len(base_scores), 4) if base_scores else None

    total_calls = {
        "extract_llm_calls": 0,
        "retrieve_calls": 0,
        "verify_llm_calls": 0,
        "total_llm_calls": 0,
    }
    ext_tokens = _empty_token_usage()
    ver_tokens = _empty_token_usage()
    all_tokens = _empty_token_usage()
    total_latency = {
        "extract": 0.0,
        "retrieve": 0.0,
        "verify": 0.0,
        "total": 0.0,
    }

    for row in rows:
        calls, r_ext_tok, r_ver_tok, r_tot_tok, lat = _extract_stage_metrics(row)
        for k in total_calls:
            total_calls[k] += calls[k]
        _add_token_usage(ext_tokens, r_ext_tok)
        _add_token_usage(ver_tokens, r_ver_tok)
        _add_token_usage(all_tokens, r_tot_tok)
        for k in total_latency:
            total_latency[k] = round(total_latency[k] + lat[k], 1)

    return {
        "runs": len(rows),
        "total_claims": total_claims,
        "SUPPORTED": supported,
        "UNSUPPORTED": unsupported,
        "supported_rate": round(supported / total_claims, 4) if total_claims else 0.0,
        "mean_baseline_fact_score": mean_base,
        "mean_revised_fact_score": mean_rev,
        "delta_run_fact_score": round(mean_rev - mean_base, 4) if mean_base is not None else None,
        "compute_overhead": {
            "calls": total_calls,
            "tokens": {
                "extract": ext_tokens,
                "verify": ver_tokens,
                "total": all_tokens,
            },
            "latency_ms": total_latency,
        },
    }


def summarize_revised_verdicts(
    verdicts_path: Path | None = None,
    summary_path: Path | None = None,
) -> dict[str, Any]:
    src_path = verdicts_path or default_revised_verdicts_path()
    out_file = summary_path or default_revised_summary_path()
    ensure_dirs()

    rows = _load_jsonl(src_path)
    summary = {
        "total_runs": len(rows),
        "overall": _summarize_rows(rows),
        "by_model": {
            m: _summarize_rows([r for r in rows if r.get("provider") == m])
            for m in ("gemini", "groq")
        },
        "by_category": {
            cat: _summarize_rows([r for r in rows if r.get("category") == cat])
            for cat in ("biography", "historical_event", "scientific_concept")
        },
    }
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved revised verification summary to {out_file} ({len(rows)} runs)")
    return summary


if __name__ == "__main__":
    summarize_revised_verdicts()