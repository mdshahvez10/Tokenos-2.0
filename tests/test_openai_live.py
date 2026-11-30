"""Live checks against the OpenAI API. Skipped unless TOKENOS_OPENAI_API_KEY is set.

Run once before a real experiment (costs well under one US cent):
    pytest tests/test_openai_live.py
"""

import asyncio
import os

import pytest

from tokenos.agent.runner import execute_run
from tokenos.models import RunRequest
from tokenos.storage.db import Store
from tokenos.tools.embeddings import OpenAIEmbedder, cosine

pytestmark = pytest.mark.skipif(not os.getenv("TOKENOS_OPENAI_API_KEY"), reason="no OpenAI key")
MODEL = os.getenv("TOKENOS_LIVE_MODEL", "gpt-5.6-luna")


def test_live_tokenos_run_reports_usage():
    r = asyncio.run(
        execute_run(RunRequest(task_id="cancel-C101", mode="tokenos", model=MODEL, catalog_size=50), store=Store())
    )
    assert r.error is None, r.error
    assert r.usage.input_tokens > 0 and r.usage.output_tokens > 0


def test_live_embeddings_endpoint():
    e = OpenAIEmbedder()
    a, b, c = e.embed(["refund an order", "give the customer their money back", "book a meeting room"])
    assert len(a) > 100
    assert cosine(a, b) > cosine(a, c)  # a semantic model, unlike the hashing fallback
