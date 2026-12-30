import json
from pathlib import Path
from typing import Any

from src.config import RESULTS_DIR, ensure_dirs

ANNOTATIONS: dict[str, tuple[str, str, str]] = {
    "H5__gemini__c8": (
        "SUPPORTED",
        "none",
        "ARS deaths in the immediate aftermath/months following Chernobyl are well-established and backed by the snippet.",
    ),
    "S1__gemini__c3": (
        "SUPPORTED",
        "retrieval_miss",
        "True tectonic plate boundary motion; retrieved snippet is an unrelated oceanography outline.",
    ),
    "B5__gemini__c1": (
        "SUPPORTED",
        "none",
        "Directly supported by the Fritz Haber snippet.",
    ),
    "B2__groq__c9": (
        "SUPPORTED",
        "retrieval_miss",
        "Tesla's early radio/wireless patents are well-known; top snippet only covers general AC/Tesla coil context.",
    ),
    "B2__groq__c1": (
        "SUPPORTED",
        "none",
        "Factually accurate and consistent with the snippet mentioning Tesla as a Serbian inventor.",
    ),
    "B1__groq__c8": (
        "SUPPORTED",
        "over_correction",
        "Newton formulating the laws of motion is standard knowledge; verifier over-penalized exact phrasing in the snippet.",
    ),
    "S5__groq__c10": (
        "SUPPORTED",
        "none",
        "Accurately captures greenhouse gas radiative heat trapping.",
    ),
    "S2__groq__c1": (
        "SUPPORTED",
        "over_correction",
        "Light-dependent reactions in thylakoid membranes are standard photosynthesis facts; verifier was overly strict on sequence wording.",
    ),
    "H5__groq__c6": (
        "SUPPORTED",
        "none",
        "Directly supported by the Chernobyl disaster snippet.",
    ),
    "H1__gemini__c8": (
        "SUPPORTED",
        "over_correction",
        "Striking an iceberg and sinking is clearly tied to flooding/taking on water; verifier missed implicit causal link.",
    ),
    "H4__gemini__c2": (
        "SUPPORTED",
        "none",
        "Accurately reflects the 2011 Libyan uprising within the Arab Spring.",
    ),
    "B5__groq__c7": (
        "SUPPORTED",
        "over_correction",
        "Haber's WWI chemical warfare role prominently included chlorine gas; verifier penalized missing gas name in snippet.",
    ),
    "H5__groq__c3": (
        "SUPPORTED",
        "none",
        "Reactor 4 explosion is a core factual detail of the Chernobyl disaster.",
    ),
    "B5__gemini__c13": (
        "SUPPORTED",
        "retrieval_miss",
        "Haber leaving Germany after Nazi rise to power is accurate; retrieved snippet is a broad History of Germany overview.",
    ),
    "H5__gemini__c9": (
        "SUPPORTED",
        "none",
        "Directly supported by the Chernobyl snippet.",
    ),
    "B3__gemini__c10": (
        "SUPPORTED",
        "retrieval_miss",
        "Marie Curie's Radium Institute in Warsaw is accurate; snippet only covers her Nobel prizes and general bio.",
    ),
    "S1__groq__c6": (
        "SUPPORTED",
        "none",
        "Horizontal sliding at transform boundaries is accurate and clear.",
    ),
    "S2__gemini__c14": (
        "SUPPORTED",
        "retrieval_miss",
        "Glucose and oxygen as outputs of photosynthesis are accurate; snippet is about the respiratory system.",
    ),
    "B1__groq__c6": (
        "SUPPORTED",
        "none",
        "Newton's astronomical work is accurate and consistent with his polymath/scientist role.",
    ),
    "B2__groq__c7": (
        "SUPPORTED",
        "over_correction",
        "Tesla's AC induction motor patent is accurate; snippet focuses on the Tesla coil rather than the induction motor.",
    ),
    "B2__groq__c11": (
        "SUPPORTED",
        "none",
        "Accurate high-level statement on Tesla's impact on electromagnetism.",
    ),
    "S1__groq__c8": (
        "SUPPORTED",
        "over_correction",
        "Plate interactions building elastic stress in the crust is standard geophysics; snippet covers subduction without that exact phrase.",
    ),
    "B1__groq__c9": (
        "SUPPORTED",
        "none",
        "Accurate attribution of universal gravitation to Newton.",
    ),
    "S5__groq__c5": (
        "SUPPORTED",
        "over_correction",
        "CO2 as a greenhouse gas is basic, indisputable science; snippet defines greenhouse gases generally without naming CO2.",
    ),
    "H5__gemini__c7": (
        "SUPPORTED",
        "none",
        "Directly supported by the Chernobyl snippet.",
    ),
    "S4__gemini__c8": (
        "SUPPORTED",
        "over_correction",
        "Computing loss gradients via a backward pass is the core definition of backpropagation; snippet gives a brief summary.",
    ),
    "H3__groq__c5": (
        "SUPPORTED",
        "none",
        "Partition along religious demographics/majorities is accurate.",
    ),
    "H4__groq__c10": (
        "SUPPORTED",
        "retrieval_miss",
        "NTC/rebel forces taking Tripoli in August 2011 is accurate; snippet is a general Gaddafi overview lacking August 2011 details.",
    ),
    "B3__gemini__c2": (
        "SUPPORTED",
        "none",
        "Directly supported by the Marie Curie snippet.",
    ),
    "B2__groq__c3": (
        "SUPPORTED",
        "over_correction",
        "Tesla arriving in the US in 1884 is accurate; snippet omits the emigration year.",
    ),
    "H1__gemini__c9": (
        "SUPPORTED",
        "none",
        "23:40 to 02:20 is 2 hours 40 minutes, which is less than three hours.",
    ),
    "H5__gemini__c15": (
        "SUPPORTED",
        "retrieval_miss",
        "Containment shelter/New Safe Confinement for Chernobyl is accurate; no evidence was retrieved.",
    ),
    "B5__gemini__c3": (
        "SUPPORTED",
        "none",
        "Directly supported by the Haber-Bosch snippet.",
    ),
    "H3__gemini__c9": (
        "SUPPORTED",
        "retrieval_miss",
        "Severe sectarian violence and atrocities during the 1947 Partition are accurate; snippet focuses on administrative division.",
    ),
    "S5__groq__c11": (
        "SUPPORTED",
        "none",
        "Directly supported by the Greenhouse effect snippet.",
    ),
    "B1__groq__c12": (
        "SUPPORTED",
        "over_correction",
        "Newton's prism/white-light spectrum work is standard optics knowledge; snippet mentions optics without detailing prisms.",
    ),
    "S3__gemini__c6": (
        "SUPPORTED",
        "none",
        "Electron flow through an external circuit powering a load is accurate.",
    ),
    "B1__groq__c10": (
        "SUPPORTED",
        "retrieval_miss",
        "Laws of motion and gravitation grounding classical mechanics is accurate; snippet is a brief general definition.",
    ),
    "S1__gemini__c10": (
        "SUPPORTED",
        "none",
        "Melting mantle/crustal rock generating magma is accurate.",
    ),
    "B2__groq__c4": (
        "SUPPORTED",
        "retrieval_miss",
        "Tesla's role in polyphase AC power is accurate and iconic; no evidence was retrieved.",
    ),
}


def fill_human_review(sample_size: int = 40) -> tuple[Path, Path]:
    ensure_dirs()
    jsonl_path = RESULTS_DIR / f"human_review_{sample_size}.jsonl"
    txt_path = RESULTS_DIR / f"human_review_{sample_size}.txt"

    records: list[dict[str, Any]] = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    for item in records:
        cid = item.get("claim_id", "")
        if cid in ANNOTATIONS:
            h_verdict, issue, notes = ANNOTATIONS[cid]
            item["human_verdict"] = h_verdict
            item["issue"] = issue
            item["notes"] = notes
        item["agreed"] = (
            str(item.get("llm_verdict", "")).upper()
            == str(item.get("human_verdict", "")).upper()
        )

    jsonl_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )

    lines: list[str] = [
        f"HUMAN FACTUALITY REVIEW ({len(records)} CLAIMS)",
        "Verdicts: SUPPORTED | UNSUPPORTED",
        "Issues: none | retrieval_miss | over_correction",
        "=" * 72,
        "",
    ]
    for idx, item in enumerate(records, start=1):
        lines.extend(
            [
                f"[{idx}/{len(records)}] claim_id: {item['claim_id']} | run_id: {item['run_id']}",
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
    txt_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"Updated {jsonl_path} and {txt_path}")
    return jsonl_path, txt_path


if __name__ == "__main__":
    fill_human_review(sample_size=40)