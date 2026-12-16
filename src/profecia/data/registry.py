"""SQLite registry adapted from PROFECIA DatasetRegistry.

Scientific selection and input contents determine identity.
A build claim coordinates concurrent preparation of equivalent datasets.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import json
import os
import socket
import sqlite3
from .layout import project_directory
from uuid import uuid4


class MasterRegistry:
    def __init__(self, base):
        self.base = Path(base).resolve()
        self.file = self.base / ".profecia_tables.sqlite3"

    @contextmanager
    def connection(self):
        self.base.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.file, timeout=30)
        try:
            conn.execute("PRAGMA busy_timeout=30000")
            conn.execute("CREATE TABLE IF NOT EXISTS tables (dataset_id TEXT PRIMARY KEY, directory TEXT NOT NULL, status TEXT NOT NULL, owner TEXT, pid INTEGER, hostname TEXT, updated TEXT NOT NULL)")
            conn.commit()
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

    def find(self, dataset_id):
        with self.connection() as conn:
            row = conn.execute("SELECT directory FROM tables WHERE dataset_id=? AND status='complete'", (dataset_id,)).fetchone()
        if row and Path(row[0]).is_dir():
            return Path(row[0])
        # Rebuild the index from published tables when necessary.
        for file in self.base.rglob("metadata.json"):
            if any(part.startswith(".") for part in file.relative_to(self.base).parts):
                continue
            try:
                meta = json.loads(file.read_text())
            except (OSError, ValueError):
                continue
            if (file.parent / "master_table.parquet").is_file() and meta.get("dataset_id") == dataset_id:
                return project_directory(file.parent)
        return None

    def register(self, dataset_id, directory, owner=None):
        now = datetime.now(timezone.utc).isoformat()
        with self.connection() as conn:
            row = conn.execute("SELECT owner,status FROM tables WHERE dataset_id=?", (dataset_id,)).fetchone()
            if row and row[1] == "building" and row[0] != owner:
                raise RuntimeError("Another process holds the preparation claim")
            conn.execute("INSERT OR REPLACE INTO tables VALUES (?,?, 'complete',NULL,NULL,NULL,?)",
                          (dataset_id, str(Path(directory).resolve()), now))

    def claim(self, dataset_id, directory):
        """Return a build claim token or the path of a completed equivalent table."""
        with self.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT directory,status,owner,pid,hostname FROM tables WHERE dataset_id=?", (dataset_id,)).fetchone()
            if row and row[1] == "complete" and Path(row[0]).is_dir():
                return None, Path(row[0])
            if row and row[1] == "building":
                alive = True
                if row[4] == socket.gethostname():
                    try:
                        os.kill(row[3], 0)
                    except ProcessLookupError:
                        alive = False
                    except PermissionError:
                        pass
                if alive:
                    raise RuntimeError(f"Equivalent data are already being prepared in {row[0]} (PID {row[3]}, host {row[4]}). A second copy will not be started")
            token = uuid4().hex
            conn.execute("INSERT OR REPLACE INTO tables VALUES (?,?, 'building',?,?,?,?)",
                (dataset_id, str(directory), token, os.getpid(), socket.gethostname(), datetime.now(timezone.utc).isoformat()))
            return token, None

    def release(self, dataset_id, owner):
        with self.connection() as conn:
            conn.execute("DELETE FROM tables WHERE dataset_id=? AND status='building' AND owner=?", (dataset_id, owner))
