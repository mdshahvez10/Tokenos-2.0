"""Live check of the OpenAI adapter. Skipped unless TOKENOS_OPENAI_API_KEY is set.

Run this once before any real experiment: it verifies the UNVERIFIED field names
in tokenos/llm/openai_responses.py against the live API.
"""

import asyncio
import os

import pytest

from tokenos.agent.runner import execute_run
from tokenos.models import RunRequest
from tokenos.storage.db import Store

pytestmark = pytest.mark.skipif(not os.getenv("TOKENOS_OPENAI_API_KEY"), reason="no OpenAI key")


def test_live_tokenos_run_reports_usage():
    model = os.getenv("TOKENOS_LIVE_MODEL", "gpt-5.6-luna")
    r = asyncio.run(execute_run(RunRequest(task_id="cancel-C101", mode="tokenos", model=model), store=Store()))
    assert r.error is None, r.error
    assert r.usage.input_tokens > 0 and r.usage.output_tokens > 0
