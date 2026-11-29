import os
import tempfile

# Every test session gets its own throwaway SQLite database unless a URL is provided.
if "TOKENOS_DATABASE_URL" not in os.environ:
    _tmp = tempfile.mkdtemp(prefix="tokenos-test-")
    os.environ["TOKENOS_DATABASE_URL"] = f"sqlite:///{_tmp}/test.db"
os.environ.setdefault("TOKENOS_REDIS_URL", "")
