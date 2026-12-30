import time

from src.config import (
    GEMINI_API_KEY,
    GEMINI_MODEL,
    GROQ_API_KEY,
    GROQ_MODEL,
    call_gemini,
    call_groq,
)

TEST_PROMPT = "Reply with a single short sentence confirming you are online."


def main() -> None:
    print("Checking API keys in .env / environment...")
    print(f"  GEMINI_API_KEY present: {bool(GEMINI_API_KEY)}")
    print(f"  GROQ_API_KEY present  : {bool(GROQ_API_KEY)}")
    print()

    # 1. Test Gemini
    print(f"Testing Gemini ({GEMINI_MODEL})...")
    t0 = time.perf_counter()
    try:
        gem_text, gem_tokens, gem_model = call_gemini(
            prompt=TEST_PROMPT,
            model=GEMINI_MODEL,
            max_tokens=100,
            temperature=0.0,
        )
        dt = round((time.perf_counter() - t0) * 1000.0, 1)
        print(f"  SUCCESS ({gem_model}, {dt} ms, tokens={gem_tokens}):")
        print(f"  -> {gem_text!r}")
    except Exception as exc:
        print(f"  FAILED: {exc}")

    print()

    # 2. Test Groq
    print(f"Testing Groq ({GROQ_MODEL})...")
    t0 = time.perf_counter()
    try:
        groq_text, groq_tokens, groq_model = call_groq(
            prompt=TEST_PROMPT,
            model=GROQ_MODEL,
            max_tokens=120,
            temperature=0.0,
        )
        dt = round((time.perf_counter() - t0) * 1000.0, 1)
        print(f"  SUCCESS ({groq_model}, {dt} ms, tokens={groq_tokens}):")
        print(f"  -> {groq_text!r}")
    except Exception as exc:
        print(f"  FAILED: {exc}")


if __name__ == "__main__":
    main()