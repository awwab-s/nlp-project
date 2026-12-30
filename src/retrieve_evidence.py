import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from src.config import RESULTS_DIR, TOP_K, WIKIPEDIA_USER_AGENT, ensure_dirs
from src.extract_claims import default_claims_path


def default_evidence_path() -> Path:
    return RESULTS_DIR / "claim_evidence.jsonl"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _http_get_json(url: str, headers: dict[str, str], retries: int = 4) -> dict[str, Any]:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=20) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code == 429 and attempt < retries - 1:
                retry_after = e.headers.get("Retry-After")
                try:
                    wait_s = max(2.0, float(retry_after)) if retry_after else 5.0 * (attempt + 1)
                except ValueError:
                    wait_s = 5.0 * (attempt + 1)
                print(f"  [wiki 429] sleeping {wait_s:.1f}s (retry {attempt + 1}/{retries - 1})")
                time.sleep(wait_s)
                continue
            raise
        except Exception as e:
            last_err = e
            if attempt < retries - 1:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise
    raise RuntimeError(f"GET failed for {url}: {last_err}")


def fetch_wikipedia_evidence(
    query: str,
    top_k: int = TOP_K,
) -> list[dict[str, str]]:
    search_params = urllib.parse.urlencode(
        {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": top_k,
            "format": "json",
            "utf8": 1,
        }
    )
    search_url = f"https://en.wikipedia.org/w/api.php?{search_params}"
    headers = {"User-Agent": WIKIPEDIA_USER_AGENT}

    search_data = _http_get_json(search_url, headers=headers)
    hits = search_data.get("query", {}).get("search", [])
    evidences: list[dict[str, str]] = []

    for hit in hits[:top_k]:
        title = str(hit.get("title", "")).strip()
        if not title:
            continue
        encoded_title = urllib.parse.quote(title.replace(" ", "_"))
        summary_url = (
            f"https://en.wikipedia.org/api/rest_v1/page/summary/{encoded_title}"
        )
        try:
            s_data = _http_get_json(summary_url, headers=headers, retries=3)
            extract = (s_data.get("extract") or "").strip()
            page_url = (
                s_data.get("content_urls", {})
                .get("desktop", {})
                .get("page", f"https://en.wikipedia.org/wiki/{encoded_title}")
            )
            if extract:
                evidences.append(
                    {
                        "title": title,
                        "url": page_url,
                        "snippet": extract[:900],
                    }
                )
        except Exception:
            snippet = re.sub(r"<[^>]+>", "", hit.get("snippet", "")).strip()
            if snippet:
                evidences.append(
                    {
                        "title": title,
                        "url": f"https://en.wikipedia.org/wiki/{encoded_title}",
                        "snippet": snippet,
                    }
                )

    return evidences


def retrieve_all_evidence(
    claims_path: Path | None = None,
    out_path: Path | None = None,
    top_k: int = TOP_K,
    delay_seconds: float = 0.25,
) -> list[dict[str, Any]]:
    src_path = claims_path or default_claims_path()
    target = out_path or default_evidence_path()
    ensure_dirs()

    claim_rows = _load_jsonl(src_path)
    existing = _load_jsonl(target)
    done_ids = {str(r.get("run_id")) for r in existing if r.get("run_id")}

    print(
        f"Loaded {len(claim_rows)} claim records from {src_path} "
        f"({len(done_ids)} already retrieved)."
    )

    all_rows = list(existing)
    new_count = 0

    with target.open("a", encoding="utf-8") as f_out:
        for idx, row in enumerate(claim_rows, start=1):
            run_id = str(row.get("run_id", f"row_{idx}"))
            if run_id in done_ids:
                continue

            topic = str(row["topic"])
            raw_claims = row.get("claims", [])

            t0 = time.perf_counter()
            enriched_claims: list[dict[str, Any]] = []
            retrieval_queries = 0

            for c_idx, c_item in enumerate(raw_claims, start=1):
                claim_id = str(c_item.get("claim_id") or f"{run_id}__c{c_idx}")
                claim_text = str(c_item.get("claim", "")).strip()
                query = f"{topic} {claim_text}"[:220]
                evidences = fetch_wikipedia_evidence(query=query, top_k=top_k)
                retrieval_queries += 1

                enriched_claims.append(
                    {
                        "claim_id": claim_id,
                        "claim": claim_text,
                        "query": query,
                        "evidence": evidences,
                    }
                )
                print(
                    f"  claim {c_idx}/{len(raw_claims)} -> "
                    f"{len(evidences)} ev | q={query[:55]!r}"
                )
                if delay_seconds > 0:
                    time.sleep(delay_seconds)

            latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            empty_evidence_claims = sum(
                1 for c in enriched_claims if not c.get("evidence")
            )

            record: dict[str, Any] = {
                "run_id": run_id,
                "prompt_id": row["prompt_id"],
                "category": row["category"],
                "topic": topic,
                "provider": row["provider"],
                "model": row["model"],
                "baseline_response": row["baseline_response"],
                "claims": enriched_claims,
                "top_k": top_k,
                "retrieval_queries": retrieval_queries,
                "empty_evidence_claims": empty_evidence_claims,
                "retrieval_latency_ms": latency_ms,
            }
            f_out.write(json.dumps(record, ensure_ascii=False) + "\n")
            f_out.flush()
            all_rows.append(record)
            done_ids.add(run_id)
            new_count += 1

            print(
                f"[{idx}/{len(claim_rows)}] {run_id} | queries={retrieval_queries} | "
                f"empty_ev={empty_evidence_claims} | {latency_ms}ms"
            )

    print(
        f"\nDone. Newly retrieved: {new_count} | "
        f"Total in {target}: {len(all_rows)}"
    )
    return all_rows


if __name__ == "__main__":
    retrieve_all_evidence()