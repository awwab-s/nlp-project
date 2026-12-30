import json
from pathlib import Path
from typing import Any

from src.config import DATA_DIR, ensure_dirs

PROMPTS: list[dict[str, str]] = [
    # Biographies (5)
    {
        "prompt_id": "B1",
        "category": "biography",
        "topic": "Isaac Newton",
        "prompt": (
            "Write a concise factual overview (4-5 sentences) of Isaac Newton, "
            "including his lifespan and key roles, his work on mechanics and "
            "gravitation, and his contributions to optics and calculus."
        ),
    },
    {
        "prompt_id": "B2",
        "category": "biography",
        "topic": "Nikola Tesla",
        "prompt": (
            "Write a concise factual overview (4-5 sentences) of Nikola Tesla, "
            "including his early background, work on alternating current, and "
            "major inventions."
        ),
    },
    {
        "prompt_id": "B3",
        "category": "biography",
        "topic": "Marie Curie",
        "prompt": (
            "Write a concise factual overview (4-5 sentences) of Marie Curie, "
            "including her research on radioactivity, her work with Pierre Curie "
            "and institutions, and her Nobel Prizes."
        ),
    },
    {
        "prompt_id": "B4",
        "category": "biography",
        "topic": "Al-Khwarizmi",
        "prompt": (
            "Write a concise factual overview (4-5 sentences) of Muhammad ibn "
            "Musa al-Khwarizmi, including his era and work at the House of "
            "Wisdom, his contributions to algebra and mathematics, and his "
            "influence on later computing and science."
        ),
    },
    {
        "prompt_id": "B5",
        "category": "biography",
        "topic": "Fritz Haber",
        "prompt": (
            "Write a concise factual overview (4-5 sentences) of Fritz Haber, "
            "including his work on ammonia synthesis (Haber-Bosch process), "
            "his role in World War I chemical weapons, and his later career "
            "and awards."
        ),
    },
    # Historical Events (5)
    {
        "prompt_id": "H1",
        "category": "historical_event",
        "topic": "Sinking of the RMS Titanic",
        "prompt": (
            "Write a concise factual summary (4-5 sentences) of the 1912 "
            "sinking of the RMS Titanic, including when and where it happened, "
            "the immediate cause, and the casualties and safety aftermath."
        ),
    },
    {
        "prompt_id": "H2",
        "category": "historical_event",
        "topic": "Fall of the Berlin Wall",
        "prompt": (
            "Write a concise factual summary (4-5 sentences) of the 1989 fall "
            "of the Berlin Wall, including its Cold War context, the events of "
            "November 1989, and its impact on German reunification."
        ),
    },
    {
        "prompt_id": "H3",
        "category": "historical_event",
        "topic": "1947 Partition of British India",
        "prompt": (
            "Write a concise factual summary (4-5 sentences) of the 1947 "
            "Partition of British India, including the creation of India and "
            "Pakistan, the displacement and violence, and its immediate "
            "political legacy."
        ),
    },
    {
        "prompt_id": "H4",
        "category": "historical_event",
        "topic": "2011 overthrow of Muammar Gaddafi",
        "prompt": (
            "Write a concise factual summary (4-5 sentences) of the 2011 "
            "overthrow of Muammar Gaddafi, including the uprising and civil "
            "war, foreign intervention, and how his rule ended."
        ),
    },
    {
        "prompt_id": "H5",
        "category": "historical_event",
        "topic": "Chernobyl nuclear disaster",
        "prompt": (
            "Write a concise factual summary (4-5 sentences) of the 1986 "
            "Chernobyl nuclear disaster, including the location and reactor "
            "accident, the immediate radiological and evacuation impact, and "
            "the long-term consequences."
        ),
    },
    # Scientific Concepts (5)
    {
        "prompt_id": "S1",
        "category": "scientific_concept",
        "topic": "Plate tectonics",
        "prompt": (
            "Explain concisely (4-5 sentences) how plate tectonics drives "
            "earthquakes and volcanic activity, including tectonic plate "
            "movement, plate boundary interactions, and how stress or magma "
            "produces quakes and volcanoes."
        ),
    },
    {
        "prompt_id": "S2",
        "category": "scientific_concept",
        "topic": "Photosynthesis",
        "prompt": (
            "Explain concisely (4-5 sentences) how photosynthesis works in "
            "plants, including the light-dependent reactions, carbon fixation "
            "or sugar production, and the main inputs and outputs."
        ),
    },
    {
        "prompt_id": "S3",
        "category": "scientific_concept",
        "topic": "Lithium-ion battery",
        "prompt": (
            "Explain concisely (4-5 sentences) how a lithium-ion battery works, "
            "including lithium-ion movement between electrodes during charging "
            "and discharging, and the role of the electrolyte and external "
            "circuit."
        ),
    },
    {
        "prompt_id": "S4",
        "category": "scientific_concept",
        "topic": "Backpropagation",
        "prompt": (
            "Explain concisely (4-5 sentences) how backpropagation trains a "
            "neural network, including the forward pass and loss computation, "
            "computing gradients via the chain rule, and updating weights."
        ),
    },
    {
        "prompt_id": "S5",
        "category": "scientific_concept",
        "topic": "Greenhouse effect",
        "prompt": (
            "Explain concisely (4-5 sentences) the greenhouse effect, including "
            "incoming solar radiation, absorption and re-emission of infrared "
            "thermal radiation by greenhouse gases, and the resulting warming "
            "of Earth's surface."
        ),
    },
]


def default_prompts_path() -> Path:
    return DATA_DIR / "prompts.jsonl"


def write_prompts(out_path: Path | None = None) -> list[dict[str, str]]:
    target = out_path or default_prompts_path()
    ensure_dirs()
    lines = [json.dumps(item, ensure_ascii=False) for item in PROMPTS]
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(PROMPTS)} prompts to {target}")
    return PROMPTS


def load_prompts(path: Path | None = None) -> list[dict[str, Any]]:
    target = path or default_prompts_path()
    if not target.exists():
        return write_prompts(target)
    rows: list[dict[str, Any]] = []
    for line in target.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


if __name__ == "__main__":
    write_prompts()