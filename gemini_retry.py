"""Call Gemini with automatic retries (shared by app.py and chatbot.py).

Google sometimes answers 503 UNAVAILABLE ("high demand") or 429 (rate limit).
Those are temporary, so we wait and retry, then try a backup model.
"""

import os
import time

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.6-flash")
RETRYABLE = ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED",
             "500", "INTERNAL", "504", "DEADLINE_EXCEEDED")


def generate_with_retry(client, prompt, config=None, retries=3, wait=2):
    """Try MODEL, then FALLBACK_MODEL; waits 2s, 4s between attempts."""
    models = [MODEL] + ([FALLBACK_MODEL] if FALLBACK_MODEL and FALLBACK_MODEL != MODEL else [])
    last_error = None
    for model in models:
        for attempt in range(retries):
            try:
                return client.models.generate_content(
                    model=model, contents=prompt, config=config)
            except Exception as error:
                if not any(code in str(error) for code in RETRYABLE):
                    raise  # a real problem (bad key, bad request): don't retry
                last_error = error
                if attempt < retries - 1:
                    time.sleep(wait * 2 ** attempt)
    raise last_error
