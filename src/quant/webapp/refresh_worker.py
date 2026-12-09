"""Run one queued Web refresh in a fresh interpreter."""
from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

from quant.core.paths import PROJECT_ROOT


@contextmanager
def refresh_owner(status_path: Path):
    """A shared open file description keeps ownership across a Web restart."""
    lock_path = status_path.with_suffix(".owner.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield None
        else:
            # Do not explicitly unlock: the child inherits this description.
            yield handle


def spawn_refresh_worker(scope, resume_status, run_id, *, owner, target_trade_date=None):
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as request:
        json.dump({"scope": scope, "resume": resume_status, "run_id": run_id,
                   "target_trade_date": target_trade_date}, request)
        request.seek(0)
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join([str(PROJECT_ROOT / "src"), env.get("PYTHONPATH", "")])
        return subprocess.Popen(
            [sys.executable, "-m", "quant.webapp.refresh_worker", str(owner.fileno())],
            stdin=request, pass_fds=(owner.fileno(),), start_new_session=True,
            cwd=PROJECT_ROOT, env=env,
        )


def main():
    os.set_inheritable(int(sys.argv[1]), False)
    from quant.routine.rotating_logs import configure_rotating_logging
    from quant.webapp import services

    configure_rotating_logging(PROJECT_ROOT / ".run/web-refresh-worker.log")
    request = json.load(sys.stdin)
    queued = services._load_persisted_refresh_status()
    if not queued or queued.get("run_id") != request["run_id"] or queued.get("status") != "queued":
        raise RuntimeError("Refresh worker no longer owns the queued request")
    services._REFRESH_STATUS.update(queued)
    services._run_latest_refresh_job(
        request["scope"], request["resume"], request["run_id"], request["target_trade_date"],
    )


if __name__ == "__main__":
    main()
