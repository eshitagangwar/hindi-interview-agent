"""Keep the test suite offline even when .env selects a real provider.

Some tests run the CLI without --llm, so they read LLM_PROVIDER from .env. A
real key there would make those tests call the paid API, run for many minutes,
and give results that differ from the offline expectations. A non-empty
environment variable wins over .env (hia/config.py), so setting it here is enough.
Tests that exercise a provider build a fake one explicitly.
"""

import os

os.environ["LLM_PROVIDER"] = "offline"
os.environ.pop("ANTHROPIC_API_KEY", None)
os.environ.pop("OPENAI_API_KEY", None)
os.environ.pop("HF_TOKEN", None)
