"""Append-only PPO records for one ship. No learner imports on the chart reader.

A checkpoint names the database and the last committed row of each series.
The trainer commits SQLite first, then replaces the checkpoint. An interrupted
save can leave an invisible suffix, which the next writer replaces. The
published pilot's metadata pins the charts to the same or an earlier prefix.
"""

from __future__ import annotations

from contextlib import closing, contextmanager
import json
from pathlib import Path
import sqlite3
import uuid
import zlib


SERIES = ("history", "evaluations", "panels", "retired_scores")


def database_path(model: Path) -> Path:
    return model.with_suffix(".history.db")


@contextmanager
def _connect(path, *, create=False, readonly=False):
    if create:
        path.parent.mkdir(parents=True, exist_ok=True)
    mode = "rwc" if create else "ro" if readonly else "rw"
    try:
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode={mode}", uri=True)) as db:
            with db:
                yield db
    except sqlite3.Error as error:
        raise RuntimeError(f"Cannot access training history {path}: {error}") from error


def _validate(db, ref, path):
    if db.execute("SELECT id FROM identity").fetchone() != (ref["id"],):
        raise RuntimeError(f"Wrong training history for {path}")
    for kind in SERIES:
        count = ref[kind]
        if count and not db.execute(
            "SELECT 1 FROM records WHERE kind=? AND seq=?", (kind, count)
        ).fetchone():
            raise RuntimeError(f"Incomplete {kind} in {path}")


class Rows:
    """Read only the requested records. Keep new rows in memory until saved."""

    def __init__(self, path, kind, count):
        self.path, self.kind, self.count = path, kind, count
        self.pending = []

    def __len__(self):
        return self.count + len(self.pending)

    def append(self, row):
        self.pending.append(row)

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        if index >= self.count:
            return self.pending[index - self.count]
        with _connect(self.path, readonly=True) as db:
            row = db.execute("SELECT data FROM records WHERE kind=? AND seq=?",
                             (self.kind, index + 1)).fetchone()
        if row is None:
            raise RuntimeError(f"Missing {self.kind} record {index + 1} in {self.path}")
        return json.loads(zlib.decompress(row[0]))


def attach(state, path, ref, *, validate=True):
    if validate:
        # The first writer after a crash may need to roll back SQLite's journal.
        with _connect(path) as db:
            _validate(db, ref, path)
    state["history_ref"] = ref
    for kind in SERIES:
        state[kind] = Rows(path, kind, ref[kind])


def _json(value):
    return json.dumps(value, separators=(",", ":"), default=lambda number: number.item())


def append(path, state, summarize):
    """Stage the new records. Keep chart data separate from per-fight details."""
    old = state.get("history_ref")
    ref = dict(old) if old else {
        "id": uuid.uuid4().hex, **dict.fromkeys(SERIES, 0), "chart_checks": 0, "chart_panels": 0,
    }
    pending = {}
    for kind in SERIES:
        rows = state.get(kind, [])
        if isinstance(rows, Rows):
            pending[kind] = rows.pending
        elif ref[kind]:
            raise RuntimeError(f"Cannot replace saved {kind} in {path}")
        else:
            pending[kind] = rows
    if old and not any(pending.values()):
        return ref

    # The chart computes and caches margins. Preserve the original records.
    points = summarize([dict(row) for row in pending["evaluations"]], pending["panels"])
    with _connect(path, create=not old) as db:
        db.execute("BEGIN IMMEDIATE")
        if old:
            _validate(db, old, path)
        else:
            db.execute("CREATE TABLE IF NOT EXISTS identity (id TEXT PRIMARY KEY)")
            db.execute("""CREATE TABLE IF NOT EXISTS records (
                kind TEXT, seq INTEGER, data BLOB, PRIMARY KEY(kind, seq)) WITHOUT ROWID""")
            db.execute("""CREATE TABLE IF NOT EXISTS chart (
                kind TEXT, seq INTEGER, iteration INTEGER, point TEXT,
                PRIMARY KEY(kind, seq)) WITHOUT ROWID""")
            # A first save may have stopped before publishing its checkpoint.
            db.execute("DELETE FROM identity")
            db.execute("INSERT INTO identity VALUES (?)", (ref["id"],))
        for kind, rows in pending.items():
            start = ref[kind]
            db.execute("DELETE FROM records WHERE kind=? AND seq>?", (kind, start))
            for seq, row in enumerate(rows, start + 1):
                data = zlib.compress(_json(row).encode(), level=1)
                db.execute("INSERT INTO records VALUES (?,?,?)", (kind, seq, data))
                if not old and db.execute(
                    "SELECT data FROM records WHERE kind=? AND seq=?", (kind, seq)
                ).fetchone() != (data,):
                    raise RuntimeError(f"Could not verify migrated {kind} in {path}")
            ref[kind] += len(rows)
        for kind, entries in points.items():
            start = ref["chart_" + kind]
            db.execute("DELETE FROM chart WHERE kind=? AND seq>?", (kind, start))
            for seq, point in enumerate(entries, start + 1):
                db.execute("INSERT INTO chart VALUES (?,?,?,?)",
                           (kind, seq, point["iteration"], _json(point)))
            ref["chart_" + kind] += len(entries)
    return ref


def chart(path, ref, cutoff, selected):
    """Read compact points only. A rechecked incumbent overrides its old point."""
    with _connect(path, readonly=True) as db:
        _validate(db, ref, path)
        result = {}
        for kind in ("checks", "panels"):
            rows = db.execute("""SELECT point FROM chart
                WHERE kind=? AND seq<=? AND iteration>? ORDER BY seq""",
                (kind, ref["chart_" + kind], cutoff))
            result[kind] = [json.loads(row[0]) for row in rows]
    if selected:
        checks = {point["iteration"]: point for point in result["checks"]}
        checks.update((point["iteration"], point) for point in selected if point["iteration"] > cutoff)
        result["checks"] = [checks[at] for at in sorted(checks)]
    return result
