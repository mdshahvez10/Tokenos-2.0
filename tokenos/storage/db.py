"""Persistence for runs, per-call usage telemetry, decision events and raw artifacts.

Postgres in deployment, SQLite for zero-setup local work. Same schema on both.

Schema changes are additive and applied automatically at startup (`_migrate`): a
column that exists in the model but not in the database is added, so a v0.1
database keeps its data. Tool embeddings are cached as JSON; a pgvector column
is future work, for a document corpus where index-backed search matters.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from functools import lru_cache
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    func,
    insert,
    inspect,
    select,
    update,
)
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError

from tokenos.config import get_settings

metadata = MetaData()

runs = Table(
    "runs",
    metadata,
    Column("run_id", String(36), primary_key=True),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("task_id", String(64), nullable=False, index=True),
    Column("mode", String(16), nullable=False),
    Column("model", String(64), nullable=False),
    Column("status", String(24), nullable=False),
    Column("success", Boolean),
    Column("policy", String(32)),
    Column("final_text", Text),
    Column("steps", Integer, default=0),
    Column("llm_calls", Integer, default=0),
    Column("input_tokens", Integer, default=0),
    Column("cached_input_tokens", Integer, default=0),
    Column("output_tokens", Integer, default=0),
    Column("reasoning_tokens", Integer, default=0),
    Column("billed_cost_usd", Float, default=0.0),
    Column("latency_ms", Float, default=0.0),
    Column("error", Text),
    # Reproducibility record (design decision 7).
    Column("controller_version", String(32)),
    Column("benchmark_version", String(32)),
    Column("git_commit", String(40)),
    Column("prefix_hash", String(16)),
    Column("budget", JSON),
    Column("eval_label", String(64), index=True),
    # v0.2
    Column("catalog_size", Integer),
    Column("cache_strategy", String(16)),
    Column("tools_exposed", Integer),
    Column("distractor_calls", Integer),
    Column("eval_reason", Text),
    Column("config", JSON),
)

usage_events = Table(
    "usage_events",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("run_id", String(36), ForeignKey("runs.run_id"), index=True, nullable=False),
    Column("step", Integer, nullable=False),
    Column("retry", Boolean, default=False),
    Column("model", String(64)),
    Column("effort", String(8)),
    Column("planned_input_tokens", Integer),
    Column("input_tokens", Integer),
    Column("cached_input_tokens", Integer),
    Column("output_tokens", Integer),
    Column("reasoning_tokens", Integer),
    Column("billed_cost_usd", Float),
    Column("latency_ms", Float),
    Column("breakdown", JSON),  # planned tokens per component
    Column("prompt_hash", String(16)),
    Column("raw_usage", JSON),
    Column("created_at", DateTime(timezone=True)),
)

run_events = Table(
    "run_events",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("run_id", String(36), ForeignKey("runs.run_id"), index=True, nullable=False),
    Column("step", Integer),
    Column("type", String(32), nullable=False),
    Column("payload", JSON),
    Column("created_at", DateTime(timezone=True)),
)

artifacts = Table(
    "artifacts",
    metadata,
    Column("artifact_id", String(48), primary_key=True),
    Column("run_id", String(36), ForeignKey("runs.run_id"), index=True, nullable=False),
    Column("step", Integer),
    Column("tool", String(64)),
    Column("arguments", JSON),
    Column("payload", JSON),
    Column("created_at", DateTime(timezone=True)),
)


embeddings = Table(
    "embeddings",
    metadata,
    Column("embedder", String(64), primary_key=True),
    Column("text_key", String(32), primary_key=True),
    Column("vector", JSON, nullable=False),
)


def _migrate(engine: Engine) -> list[str]:
    """Add columns that the model has and the database lacks. Returns what was added."""
    added = []
    insp = inspect(engine)
    for table in metadata.sorted_tables:
        if not insp.has_table(table.name):
            continue
        existing = {c["name"] for c in insp.get_columns(table.name)}
        for col in table.columns:
            if col.name not in existing:
                ddl = col.type.compile(dialect=engine.dialect)
                with engine.begin() as c:
                    c.exec_driver_sql(f'ALTER TABLE {table.name} ADD COLUMN "{col.name}" {ddl}')
                added.append(f"{table.name}.{col.name}")
    return added


def _now() -> datetime:
    return datetime.now(UTC)


@lru_cache
def get_engine(url: str | None = None) -> Engine:
    url = url or get_settings().database_url
    if url.startswith("postgresql://"):
        url = url.replace("postgresql://", "postgresql+psycopg://", 1)
    engine = create_engine(url, pool_pre_ping=True, future=True)
    metadata.create_all(engine)
    _migrate(engine)
    return engine


class Store:
    def __init__(self, engine: Engine | None = None) -> None:
        self.engine = engine or get_engine()

    def create_run(
        self,
        *,
        task_id: str,
        mode: str,
        model: str,
        budget: dict,
        eval_label: str | None = None,
        run_id: str | None = None,
        config: dict | None = None,
    ) -> str:
        run_id = run_id or str(uuid.uuid4())
        with self.engine.begin() as c:
            c.execute(
                insert(runs).values(
                    run_id=run_id,
                    created_at=_now(),
                    task_id=task_id,
                    mode=mode,
                    model=model,
                    status="queued",
                    budget=budget,
                    eval_label=eval_label,
                    config=config,
                    catalog_size=(config or {}).get("catalog_size"),
                )
            )
        return run_id

    def mean_calls(self, policy: str, model: str, min_samples: int = 5, window: int = 200) -> float | None:
        """Mean LLM calls of recent completed runs with this policy and model (feeds the cache planner)."""
        with self.engine.connect() as c:
            recent = (
                select(runs.c.llm_calls)
                .where(runs.c.policy == policy, runs.c.model == model, runs.c.status == "completed")
                .order_by(runs.c.created_at.desc())
                .limit(window)
                .subquery()
            )
            n, mean = c.execute(select(func.count(), func.avg(recent.c.llm_calls))).one()
        return float(mean) if n >= min_samples and mean is not None else None

    def get_embeddings(self, embedder: str, keys: list[str]) -> dict[str, list[float]]:
        if not keys:
            return {}
        with self.engine.connect() as c:
            rows = c.execute(
                select(embeddings.c.text_key, embeddings.c.vector).where(
                    embeddings.c.embedder == embedder, embeddings.c.text_key.in_(keys)
                )
            )
            return {k: v for k, v in rows}

    def put_embeddings(self, embedder: str, vectors: dict[str, list[float]]) -> None:
        if not vectors:
            return
        existing = self.get_embeddings(embedder, list(vectors))
        new = [{"embedder": embedder, "text_key": k, "vector": v} for k, v in vectors.items() if k not in existing]
        if new:
            try:
                with self.engine.begin() as c:
                    c.execute(insert(embeddings), new)
            except IntegrityError:  # another worker cached the same vectors first
                pass

    def update_run(self, run_id: str, **fields: Any) -> None:
        with self.engine.begin() as c:
            c.execute(update(runs).where(runs.c.run_id == run_id).values(**fields))

    def add_usage(self, run_id: str, **fields: Any) -> None:
        with self.engine.begin() as c:
            c.execute(insert(usage_events).values(run_id=run_id, created_at=_now(), **fields))

    def add_event(self, run_id: str, step: int, type_: str, payload: dict) -> None:
        with self.engine.begin() as c:
            c.execute(
                insert(run_events).values(run_id=run_id, step=step, type=type_, payload=payload, created_at=_now())
            )

    def add_artifact(self, run_id: str, artifact_id: str, step: int, tool: str, arguments: dict, payload: dict) -> None:
        with self.engine.begin() as c:
            c.execute(
                insert(artifacts).values(
                    artifact_id=artifact_id,
                    run_id=run_id,
                    step=step,
                    tool=tool,
                    arguments=arguments,
                    payload=payload,
                    created_at=_now(),
                )
            )

    def get_run(self, run_id: str) -> dict | None:
        with self.engine.connect() as c:
            row = c.execute(select(runs).where(runs.c.run_id == run_id)).mappings().first()
        return dict(row) if row else None

    def popular_tools(self, window: int = 300, min_runs: int = 10) -> dict[str, int]:
        """How often retrieval chose each tool over recent TokenOS runs (feeds the shared cache core)."""
        with self.engine.connect() as c:
            rows = c.execute(
                select(run_events.c.payload)
                .where(run_events.c.type == "tool_selection")
                .order_by(run_events.c.id.desc())
                .limit(window)
            ).all()
        if len(rows) < min_runs:
            return {}
        counts: dict[str, int] = {}
        for (payload,) in rows:
            for name in (payload or {}).get("exposed", []):
                counts[name] = counts.get(name, 0) + 1
        return counts

    def recent_usage(self, model: str, limit: int = 400, controller_version: str | None = None) -> list[dict]:
        """The most recent LLM calls for one model, newest first (feeds tokenos.calibration).

        With `controller_version`, only calls from runs made by that controller are returned, so a
        fit never mixes token estimates made with different static factors.
        """
        q = select(usage_events).where(usage_events.c.model == model)
        if controller_version is not None:
            q = q.join(runs, runs.c.run_id == usage_events.c.run_id).where(
                runs.c.controller_version == controller_version
            )
        with self.engine.connect() as c:
            rows = c.execute(q.order_by(usage_events.c.id.desc()).limit(limit))
            return [dict(r) for r in rows.mappings()]

    def calls_for_label(self, eval_label: str) -> list[dict]:
        """Every LLM call of one evaluation, with its run's task, mode and catalogue size (dashboard)."""
        q = (
            select(
                usage_events,
                runs.c.task_id,
                runs.c.mode,
                runs.c.catalog_size,
                runs.c.cache_strategy,
            )
            .join(runs, runs.c.run_id == usage_events.c.run_id)
            .where(runs.c.eval_label == eval_label)
            .order_by(usage_events.c.id)
        )
        with self.engine.connect() as c:
            return [dict(r) for r in c.execute(q).mappings()]

    def get_usage(self, run_id: str) -> list[dict]:
        with self.engine.connect() as c:
            rows = c.execute(select(usage_events).where(usage_events.c.run_id == run_id).order_by(usage_events.c.id))
            return [dict(r) for r in rows.mappings()]

    def get_events(self, run_id: str) -> list[dict]:
        with self.engine.connect() as c:
            rows = c.execute(select(run_events).where(run_events.c.run_id == run_id).order_by(run_events.c.id))
            return [dict(r) for r in rows.mappings()]

    def list_runs(self, limit: int = 200) -> list[dict]:
        with self.engine.connect() as c:
            rows = c.execute(select(runs).order_by(runs.c.created_at.desc()).limit(limit))
            return [dict(r) for r in rows.mappings()]
