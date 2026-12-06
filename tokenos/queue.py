"""Run queue on Redis, plus the worker loop that drains it.

Each job is {"run_id": ..., "request": RunRequest}. The run row already exists
(created by the API), so a crashed worker leaves a visible 'queued'/'running' row.
TODO(future work): visibility timeout and re-queue for runs stuck in 'running'.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time

import redis

from tokenos.agent.runner import execute_run
from tokenos.config import get_settings
from tokenos.models import RunRequest
from tokenos.storage.db import Store

log = logging.getLogger("tokenos.worker")


BLPOP_TIMEOUT_S = 5


def get_redis() -> redis.Redis:
    # BLPOP blocks for up to BLPOP_TIMEOUT_S, so the socket read timeout must be longer,
    # otherwise redis-py raises TimeoutError on an idle queue.
    return redis.Redis.from_url(
        get_settings().redis_url,
        decode_responses=True,
        socket_timeout=BLPOP_TIMEOUT_S + 25,
        socket_connect_timeout=5,
        health_check_interval=30,
    )


def enqueue(run_id: str, request: RunRequest) -> None:
    get_redis().rpush(get_settings().queue_name, json.dumps({"run_id": run_id, "request": request.model_dump()}))


async def _handle(job: dict, store: Store) -> None:
    req = RunRequest.model_validate(job["request"])
    result = await execute_run(req, store=store, run_id=job["run_id"])
    log.info("run %s %s success=%s tokens=%s", result.run_id, result.status, result.success, result.usage.total_tokens)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    settings, store, r = get_settings(), Store(), get_redis()
    log.info("worker listening on %s", settings.queue_name)
    while True:
        try:
            item = r.blpop([settings.queue_name], timeout=BLPOP_TIMEOUT_S)
        except (redis.TimeoutError, redis.ConnectionError) as exc:
            log.warning("redis unavailable (%s); retrying in 2s", exc)
            time.sleep(2)
            continue
        if item is None:
            continue
        try:
            asyncio.run(_handle(json.loads(item[1]), store))
        except Exception:  # noqa: BLE001 - keep the worker alive; the run row records the error
            log.exception("job failed")


if __name__ == "__main__":
    main()
