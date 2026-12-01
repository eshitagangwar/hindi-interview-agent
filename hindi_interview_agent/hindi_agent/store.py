"""SQLite publication boundary, evidence access, and isolated session state."""

from contextlib import contextmanager
from pathlib import Path
import json
import sqlite3
import time

from .models import AgentError, digest, fact_from


class Store:
    def __init__(self, path, readonly=False):
        path = Path(path).resolve()
        self.path = path
        self.readonly = readonly
        if readonly:
            self.db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=10)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.db = sqlite3.connect(path, timeout=10)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.execute("PRAGMA busy_timeout=10000")
        if not readonly:
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.executescript("""
                CREATE TABLE IF NOT EXISTS sources (
                    id TEXT PRIMARY KEY, checksum TEXT NOT NULL, data TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS proposals (
                    id TEXT PRIMARY KEY, data TEXT NOT NULL, status TEXT NOT NULL,
                    reason TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS facts (
                    id TEXT PRIMARY KEY, checksum TEXT NOT NULL, data TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS plans (
                    id TEXT PRIMARY KEY, data TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY, revision INTEGER NOT NULL, data TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS branches (
                    plan_id TEXT NOT NULL, topic TEXT NOT NULL, node_id TEXT NOT NULL,
                    data TEXT NOT NULL, PRIMARY KEY(plan_id, topic, node_id)
                );
                CREATE TABLE IF NOT EXISTS audit (
                    id INTEGER PRIMARY KEY, at REAL NOT NULL, role TEXT NOT NULL,
                    task_id TEXT NOT NULL, status TEXT NOT NULL, detail TEXT NOT NULL
                );
            """)

    def close(self):
        self.db.close()

    @contextmanager
    def transaction(self):
        if self.readonly:
            raise AgentError("This evidence connection is read-only.")
        try:
            self.db.execute("BEGIN IMMEDIATE")
            yield
            self.db.commit()
        except Exception:
            self.db.rollback()
            raise

    def _immutable_insert(self, table, key, record):
        serialized = json.dumps(record, ensure_ascii=False, sort_keys=True)
        checksum = digest(record)
        old = self.db.execute(f"SELECT checksum FROM {table} WHERE id=?", (key,)).fetchone()
        if old:
            if old["checksum"] != checksum:
                raise AgentError(f"{table} ID {key} already identifies different content. Use a new version ID.")
            return
        self.db.execute(f"INSERT INTO {table} VALUES (?,?,?)", (key, checksum, serialized))

    def stage(self, fact, reason):
        with self.transaction():
            old = self.db.execute("SELECT data FROM proposals WHERE id=?", (fact.id,)).fetchone()
            payload = json.dumps(fact.record(), ensure_ascii=False, sort_keys=True)
            if old and old["data"] != payload:
                raise AgentError("Proposal ID conflict.")
            self.db.execute("INSERT OR IGNORE INTO proposals VALUES (?,?,?,?)",
                            (fact.id, payload, "pending_review", reason))

    def publish_bundle(self, sources, facts):
        # Verification happens before this transaction. No partially published bundle.
        with self.transaction():
            for source in sources:
                self._immutable_insert("sources", source["id"], source)
            for fact in facts:
                self._immutable_insert("facts", fact.id, fact.record())
                self.db.execute("UPDATE proposals SET status='approved', reason='' WHERE id=?", (fact.id,))

    def source(self, source_id):
        row = self.db.execute("SELECT data FROM sources WHERE id=?", (source_id,)).fetchone()
        if row is None:
            raise AgentError("Source record is unavailable.")
        return json.loads(row["data"])

    def facts(self, scheme=None, jurisdiction=None):
        records = [fact_from(json.loads(r["data"])) for r in self.db.execute("SELECT data FROM facts ORDER BY id")]
        return [fact for fact in records if (scheme is None or fact.scheme == scheme)
                and (jurisdiction is None or fact.jurisdiction == jurisdiction)]

    def proposals(self):
        return [dict(r) for r in self.db.execute("SELECT * FROM proposals ORDER BY id")]

    def save_plan(self, plan, branches):
        with self.transaction():
            self.db.execute("INSERT INTO plans VALUES (?,?)", (plan["id"], json.dumps(plan, ensure_ascii=False)))
            for branch in branches:
                self.db.execute("INSERT INTO branches VALUES (?,?,?,?)",
                                (plan["id"], branch["topic"], branch["id"], json.dumps(branch, ensure_ascii=False)))

    def plan(self, plan_id):
        row = self.db.execute("SELECT data FROM plans WHERE id=?", (plan_id,)).fetchone()
        if row is None:
            raise AgentError("Question plan not found.")
        return json.loads(row["data"])

    def branches(self, plan_id):
        return [json.loads(r["data"]) for r in self.db.execute(
            "SELECT data FROM branches WHERE plan_id=? ORDER BY topic,node_id", (plan_id,))]

    def create_session(self, session):
        with self.transaction():
            self.db.execute("INSERT INTO sessions VALUES (?,?,?)",
                            (session["id"], 0, json.dumps(session, ensure_ascii=False)))

    def session(self, session_id):
        row = self.db.execute("SELECT data,revision FROM sessions WHERE id=?", (session_id,)).fetchone()
        if row is None:
            raise AgentError("Interview session not found.")
        record = json.loads(row["data"])
        record["revision"] = row["revision"]
        return record

    def save_session(self, session, expected_revision):
        with self.transaction():
            updated = dict(session, revision=expected_revision + 1)
            cursor = self.db.execute("UPDATE sessions SET revision=?,data=? WHERE id=? AND revision=?",
                                     (expected_revision + 1, json.dumps(updated, ensure_ascii=False),
                                      session["id"], expected_revision))
            if cursor.rowcount != 1:
                raise AgentError("Session changed during processing. Reload it before retrying.")

    def audit(self, role, task_id, status, detail):
        with self.transaction():
            self.db.execute("INSERT INTO audit(at,role,task_id,status,detail) VALUES (?,?,?,?,?)",
                            (time.time(), role, task_id, status, detail))
