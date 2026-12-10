# -*- coding: utf-8 -*-
"""轻量任务队列：SQLite 记录 + 单 worker 子进程执行。"""
import json
import os
import sqlite3
import subprocess
import threading
import uuid
from datetime import datetime
from pathlib import Path
from queue import Queue

CODE = Path(__file__).resolve().parents[2]
DB_PATH = Path(__file__).resolve().parent / "jobs.db"
LOG_DIR = CODE / "output" / "jobs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
PYTHON = os.getenv("JOB_PYTHON", r"D:\anaconda_download\envs\pytorch_dl\python.exe")
TASKS = {
    "q2": [PYTHON, "-u", "q2_source_diagnosis.py"],
    "q3": [PYTHON, "-u", "q3_transfer_diagnosis.py"],
    "smoke": [PYTHON, "-u", "-c", "print('smoke ok')"],
}
QUEUE = Queue()
_LOCK = threading.Lock()
_WORKER = None


def _now():
    return datetime.now().isoformat(timespec="seconds")


def _conn():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with _conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY,
                task TEXT NOT NULL,
                params TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                started_at TEXT,
                finished_at TEXT,
                returncode INTEGER,
                log_path TEXT NOT NULL
            )
        """)


def _row_to_dict(row):
    data = dict(row)
    try:
        data["params"] = json.loads(data.get("params") or "{}")
    except Exception:
        data["params"] = {}
    return data


def create_job(task, params=None):
    if task not in TASKS:
        raise ValueError(f"不支持的任务：{task}")
    job_id = uuid.uuid4().hex[:12]
    log_path = LOG_DIR / f"{job_id}_{task}.log"
    with _conn() as conn:
        conn.execute(
            "INSERT INTO jobs(id, task, params, status, created_at, log_path) VALUES (?,?,?,?,?,?)",
            (job_id, task, json.dumps(params or {}, ensure_ascii=False), "queued", _now(), str(log_path)),
        )
    QUEUE.put(job_id)
    return get_job(job_id)


def get_job(job_id):
    with _conn() as conn:
        row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    return _row_to_dict(row) if row else None


def list_jobs(limit=50):
    with _conn() as conn:
        rows = conn.execute("SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
    return [_row_to_dict(row) for row in rows]


def _update(job_id, **fields):
    if not fields:
        return
    keys = ", ".join(f"{key} = ?" for key in fields)
    values = list(fields.values()) + [job_id]
    with _conn() as conn:
        conn.execute(f"UPDATE jobs SET {keys} WHERE id = ?", values)


def _run_job(job_id):
    job = get_job(job_id)
    if not job:
        return
    _update(job_id, status="running", started_at=_now())
    command = TASKS[job["task"]]
    log_path = Path(job["log_path"])
    log_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with log_path.open("w", encoding="utf-8") as log:
            log.write("$ " + " ".join(command) + "\n\n")
            log.flush()
            proc = subprocess.Popen(
                command, cwd=str(CODE), stdout=log, stderr=subprocess.STDOUT,
                text=True,
            )
            code = proc.wait()
        _update(job_id, status="succeeded" if code == 0 else "failed",
                finished_at=_now(), returncode=code)
    except Exception as exc:
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"\n[worker error] {type(exc).__name__}: {exc}\n")
        _update(job_id, status="failed", finished_at=_now(), returncode=-1)


def _loop():
    while True:
        job_id = QUEUE.get()
        try:
            _run_job(job_id)
        finally:
            QUEUE.task_done()


def start_worker():
    global _WORKER
    with _LOCK:
        if _WORKER is not None and _WORKER.is_alive():
            return
        _WORKER = threading.Thread(target=_loop, name="q-job-worker", daemon=True)
        _WORKER.start()


def read_log(job_id, tail=200):
    job = get_job(job_id)
    if not job:
        return None
    path = Path(job["log_path"])
    if not path.exists():
        return ""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-tail:])
