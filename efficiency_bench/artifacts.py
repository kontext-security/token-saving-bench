"""Crash-safe JSON and untruncated binary artifact persistence."""

import hashlib
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import time


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def inventory(root):
    root = Path(root)
    out = []
    for p in sorted(root.rglob('*')):
        if p.is_file() and p.name != 'inventory.json':
            h = hashlib.sha256()
            with p.open('rb') as f:
                for chunk in iter(lambda: f.read(1024*1024), b''):
                    h.update(chunk)
            out.append({"path": str(p.relative_to(root)), "bytes": p.stat().st_size, "sha256": h.hexdigest()})
    save(root/'inventory.json', {"created_at": time.time(), "files": out})


def sqlite_backup(source_path, destination_path):
    """Publish a standalone online backup only after its WAL is checkpointed."""
    destination_path = Path(destination_path)
    descriptor, name = tempfile.mkstemp(dir=destination_path.parent, suffix='.tmp')
    os.close(descriptor)
    temporary = Path(name)
    try:
        with closing(sqlite3.connect(source_path)) as source, \
             closing(sqlite3.connect(temporary)) as destination:
            source.backup(destination)
            # Backup copies the source's WAL mode. A transaction context alone
            # does not close connections, so later closure can change hashed bytes.
            destination.execute('PRAGMA journal_mode=DELETE').fetchone()
        os.replace(temporary, destination_path)
    finally:
        temporary.unlink(missing_ok=True)
