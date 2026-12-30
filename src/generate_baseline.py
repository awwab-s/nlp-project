import json
import time
from pathlib import Path
from typing import Any

from src.config import (
    DEFAULT_MAX_OUTPUT_TOKENS,
    GEMINI_MODEL,
    GROQ_MODEL,
    RESULTS_DIR,
    call_gemini,
    call_groq,
    ensure_dirs,
)
from src.prompts import load_prompts

BASELINE_SYSTEM_HINT = (
    "Answer accurately and concisely based on your knowledge. "
    "Do not invent sources or URLs."
)


def default_baseline_path() -> Path:
    return RESULTS_DIR / "baseline_generations.jsonl"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def generate_baselines(
    out_path: Path | None = None,
    max_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    delay_seconds: float = 1.0,
) -> list[dict[str, Any]]:
    target = out_path or default_baseline_path()
    ensure_dirs()

    prompts = load_prompts()
    existing = _load_jsonl(target)
    done_keys = {
        (
            str(r.get("prompt_id")),
            str(r.get("provider")),
            str(r.get("model")),
        )
        for r in existing
        if r.get("prompt_id") and r.get("provider") and r.get("model")
    }

    models_to_run = [
        ("gemini", GEMINI_MODEL, call_gemini),
        ("groq", GROQ_MODEL, call_groq),
    ]

    total_expected = len(prompts) * len(models_to_run)
    print(
        f"Loaded {len(prompts)} prompts across {len(models_to_run)} models "
        f"({total_expected} total baseline runs; {len(done_keys)} already cached)."
    )

    all_rows = list(existing)
    new_count = 0

    with target.open("a", encoding="utf-8") as f_out:
        for p_idx, item in enumerate(prompts, start=1):
            pid = item["prompt_id"]
            full_prompt = f"{BASELINE_SYSTEM_HINT}\n\n{item['prompt']}"

            for provider, model_name, caller in models_to_run:
                key = (pid, provider, model_name)
                if key in done_keys:
                    continue

                t0 = time.perf_counter()
                text, tokens, used_model = caller(
                    prompt=full_prompt,
                    model=model_name,
                    max_tokens=max_tokens,
                    temperature=0.2,
                )
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

                record: dict[str, Any] = {
                    "run_id": f"{pid}__{provider}",
                    "prompt_id": pid,
                    "category": item["category"],
                    "topic": item["topic"],
                    "provider": provider,
                    "model": used_model,
                    "prompt": item["prompt"],
                    "baseline_response": text,
                    "tokens": tokens,
                    "latency_ms": latency_ms,
                }
                f_out.write(json.dumps(record, ensure_ascii=False) + "\n")
                f_out.flush()
                all_rows.append(record)
                done_keys.add(key)
                new_count += 1

                print(
                    f"[{p_idx}/{len(prompts)}] {pid} | {provider} ({used_model}) | "
                    f"tokens={tokens.get('total_tokens', 0)} | {latency_ms}ms"
                )

                if delay_seconds > 0:
                    time.sleep(delay_seconds)

    print(
        f"\nDone. Newly generated: {new_count} | "
        f"Total cached in {target}: {len(all_rows)}"
    )
    return all_rows


if __name__ == "__main__":
    generate_baselines()