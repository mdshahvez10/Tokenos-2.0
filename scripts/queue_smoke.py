"""CI check: enqueue a run on Redis, drain it with the worker handler, verify the stored result."""

import asyncio
import json
import sys

from tokenos.config import get_settings
from tokenos.models import RunRequest
from tokenos.queue import _handle, enqueue, get_redis
from tokenos.storage.db import Store

store = Store()
req = RunRequest(task_id="cancel-C101", mode="tokenos")
run_id = store.create_run(task_id=req.task_id, mode=req.mode, model="mock", budget=req.budget.model_dump())
enqueue(run_id, req)
_, raw = get_redis().blpop([get_settings().queue_name], timeout=5)
asyncio.run(_handle(json.loads(raw), store))
row = store.get_run(run_id)
print("queue smoke:", row["status"], "success:", row["success"])
sys.exit(0 if row["status"] == "completed" and row["success"] else 1)
