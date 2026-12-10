"""Call Gemini with automatic retries and model fallbacks."""

import os
import time

DEFAULT_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
]
RETRYABLE = (
    "503",
    "UNAVAILABLE",
    "429",
    "RESOURCE_EXHAUSTED",
    "500",
    "INTERNAL",
    "504",
    "DEADLINE_EXCEEDED",
)


def generate_with_retry(client, prompt, config=None, retries=2, wait=1):
    """Try configured or default models with short backoff on transient errors."""
    primary = os.getenv("GEMINI_MODEL")
    fallback = os.getenv("GEMINI_FALLBACK_MODEL")

    candidates = []
    for name in ([primary, fallback] + DEFAULT_MODELS):
        if name and name not in candidates:
            candidates.append(name)

    last_error = None
    for model in candidates:
        for attempt in range(retries):
            try:
                return client.models.generate_content(
                    model=model, contents=prompt, config=config
                )
            except Exception as error:
                if not any(code in str(error) for code in RETRYABLE):
                    last_error = error
                    break
                last_error = error
                if attempt < retries - 1:
                    time.sleep(wait * (2 ** attempt))
    raise last_error