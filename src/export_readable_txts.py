import json
from pathlib import Path
from typing import Any

from src.config import RESULTS_DIR, ensure_dirs


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _find_file(candidates: list[str]) -> Path | None:
    for name in candidates:
        p = RESULTS_DIR / name
        if p.exists():
            return p
    return None


def export_baseline_txt(src: Path) -> Path:
    rows = sorted(_load_jsonl(src), key=lambda r: r.get("run_id", ""))
    lines = [
        f"BASELINE UNVERIFIED GENERATIONS ({len(rows)} RUNS)",
        "=" * 76,
        "",
    ]
    for idx, r in enumerate(rows, start=1):
        prompt_text = r.get("prompt") or r.get("question") or r.get("query") or ""
        answer_text = (
            r.get("baseline_response")
            or r.get("response")
            or r.get("answer")
            or r.get("text")
            or ""
        ).strip()
        lines.extend(
            [
                f"[{idx}/{len(rows)}] run_id: {r.get('run_id', '')} | Category: {r.get('category', '')} | Topic: {r.get('topic', '')}",
                f"Provider: {r.get('provider', '')} ({r.get('model', '')}) | Words: {len(answer_text.split())}",
                f"Prompt: {prompt_text}" if prompt_text else "Prompt: (see prompt_id)",
                "",
                "Baseline Answer:",
                answer_text,
                "-" * 76,
                "",
            ]
        )
    out = RESULTS_DIR / "baseline_generations.txt"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def export_claims_txt(src: Path) -> Path:
    rows = sorted(_load_jsonl(src), key=lambda r: r.get("run_id", ""))
    total_claims = sum(len(r.get("claims", [])) for r in rows)
    lines = [
        f"EXTRACTED ATOMIC CLAIMS ({total_claims} CLAIMS ACROSS {len(rows)} RUNS)",
        "=" * 76,
        "",
    ]
    for r in rows:
        claims = r.get("claims", [])
        lines.extend(
            [
                f"run_id: {r.get('run_id', '')} | Category: {r.get('category', '')} | Topic: {r.get('topic', '')} | Claims: {len(claims)}",
                "-" * 76,
            ]
        )
        for i, c in enumerate(claims, start=1):
            if isinstance(c, dict):
                cid = c.get("claim_id", f"c{i}")
                text = c.get("claim", "")
                lines.append(f"  {i:>2}. [{cid}] {text}")
            else:
                lines.append(f"  {i:>2}. {c}")
        lines.append("")
    out = RESULTS_DIR / "atomic_claims.txt"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def export_evidence_txt(src: Path) -> Path:
    rows = sorted(_load_jsonl(src), key=lambda r: r.get("run_id", ""))
    lines = [
        f"RETRIEVED WIKIPEDIA EVIDENCE ({len(rows)} RUNS)",
        "=" * 76,
        "",
    ]
    for r in rows:
        lines.extend(
            [
                f"run_id: {r.get('run_id', '')} | Category: {r.get('category', '')} | Topic: {r.get('topic', '')}",
                "=" * 76,
            ]
        )
        for c in r.get("claims", []):
            cid = c.get("claim_id", "")
            ctext = c.get("claim", "")
            ev_list = c.get("evidence") or []
            lines.append(f"Claim [{cid}]: {ctext}")
            if not ev_list:
                lines.append("  Evidence: (none retrieved)")
            else:
                for j, ev in enumerate(ev_list, start=1):
                    title = ev.get("title", "(untitled)")
                    score = ev.get("score")
                    score_str = f" (score={score:.3f})" if isinstance(score, (int, float)) else ""
                    snippet = (ev.get("snippet") or ev.get("text") or "").strip()
                    lines.append(f"  Evidence {j} [{title}]{score_str}: {snippet}")
            lines.append("-" * 76)
        lines.append("")
    out = RESULTS_DIR / "claim_evidence.txt"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def export_verdicts_txt(src: Path) -> Path:
    rows = sorted(_load_jsonl(src), key=lambda r: r.get("run_id", ""))
    lines = [
        f"CLAIM VERIFICATION VERDICTS & RATIONALES ({len(rows)} RUNS)",
        "=" * 76,
        "",
    ]
    for r in rows:
        claims = r.get("claims", [])
        sup = sum(1 for c in claims if str(c.get("verdict", "")).upper() == "SUPPORTED")
        unsup = sum(1 for c in claims if str(c.get("verdict", "")).upper() != "SUPPORTED")
        lines.extend(
            [
                f"run_id: {r.get('run_id', '')} | Topic: {r.get('topic', '')} | "
                f"S={sup}, U={unsup} (Total={len(claims)})",
                "=" * 76,
            ]
        )
        for c in claims:
            cid = c.get("claim_id", "")
            verdict = "SUPPORTED" if str(c.get("verdict", "")).upper() == "SUPPORTED" else "UNSUPPORTED"
            ctext = c.get("claim", "")
            rationale = (c.get("rationale") or "").strip()
            ev_list = c.get("evidence") or []
            top_title = ev_list[0].get("title", "(none)") if ev_list else "(none)"
            lines.extend(
                [
                    f"[{verdict:<11}] ({cid}) {ctext}",
                    f"  Top Source: {top_title}",
                    f"  Rationale : {rationale}",
                    "-" * 76,
                ]
            )
        lines.append("")
    out = RESULTS_DIR / "claim_verdicts.txt"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def main() -> None:
    ensure_dirs()

    base_src = _find_file(["baseline_generations.jsonl", "generations.jsonl", "baselines.jsonl"])
    claims_src = _find_file(["atomic_claims.jsonl", "claims.jsonl"])
    ev_src = _find_file(["claim_evidence.jsonl", "evidence.jsonl", "retrieved_evidence.jsonl"])
    verdicts_src = _find_file(["claim_verdicts.jsonl", "verdicts.jsonl"])

    if base_src:
        print("Wrote:", export_baseline_txt(base_src))
    if claims_src:
        print("Wrote:", export_claims_txt(claims_src))
    if ev_src:
        print("Wrote:", export_evidence_txt(ev_src))
    if verdicts_src:
        print("Wrote:", export_verdicts_txt(verdicts_src))


if __name__ == "__main__":
    main()