import ast
import json
import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

VALID_KINDS = frozenset(
    {
        "theorem",
        "lemma",
        "proposition",
        "subgoal",
        "strategy",
        "definition",
        "axiom",
        "known_theorem",
    }
)
VALID_STATUSES = frozenset({"open", "proven", "assumed", "pruned", "blocked"})
SATISFIED_STATUSES = frozenset({"proven", "assumed"})
VALID_EDGE_ROLES = frozenset({"requires", "alternative", "supports", "barrier_for"})
VALID_VERIFICATION_LEVELS = frozenset(
    {"unverified", "axiom", "llm_reviewed", "symbolic_checked", "formal_verified"}
)
VALID_VERDICTS = frozenset({"approve", "needs_work", "reject", "barrier_violation"})


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_api_key(env_path: Path, var_name: str = "GEMINI_API_KEY") -> str:
    """Loads API key from OS env first, then falls back to an env file."""
    if os.environ.get(var_name):
        return os.environ[var_name].strip()

    if env_path.exists():
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == var_name:
                return v.strip().strip('"').strip("'")

    raise ValueError(f"{var_name} not found in environment or {env_path}")


def extract_python_block(text: str) -> str | None:
    """Extracts the first fenced Python block (or generic fenced block fallback)."""
    match = re.search(r"```python\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    match = re.search(r"```\s*\n(.*?)```", text, flags=re.DOTALL)
    return match.group(1).strip() if match else None


class ProofPyramidStore:
    """Stores the proof pyramid DAG (nodes, edges, and verification reviews) in SQLite."""

    def __init__(self, db_path: Path, schema_path: Path | None = None):
        self.db_path = db_path
        self.schema = (
            json.loads(schema_path.read_text(encoding="utf-8"))
            if schema_path and schema_path.exists()
            else {}
        )
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self._init_db()

    def _init_db(self) -> None:
        with self.conn:
            self.conn.executescript(
                """
                PRAGMA journal_mode = WAL;
                PRAGMA foreign_keys = ON;

                CREATE TABLE IF NOT EXISTS nodes (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    level INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'open',
                    verification_level TEXT NOT NULL DEFAULT 'unverified',
                    statement TEXT NOT NULL,
                    summary TEXT NOT NULL DEFAULT '',
                    proof_or_notes TEXT NOT NULL DEFAULT '',
                    prune_reason TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS edges (
                    from_id TEXT NOT NULL,
                    to_id TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'requires',
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (from_id, to_id, role),
                    FOREIGN KEY (from_id) REFERENCES nodes(id) ON DELETE CASCADE,
                    FOREIGN KEY (to_id) REFERENCES nodes(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS reviews (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    node_id TEXT NOT NULL,
                    reviewer TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    comments TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (node_id) REFERENCES nodes(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS pyramid_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_nodes_status ON nodes(status);
                CREATE INDEX IF NOT EXISTS idx_nodes_level ON nodes(level);
                CREATE INDEX IF NOT EXISTS idx_nodes_updated ON nodes(updated_at);
                CREATE INDEX IF NOT EXISTS idx_edges_from ON edges(from_id);
                CREATE INDEX IF NOT EXISTS idx_edges_to ON edges(to_id);
                CREATE INDEX IF NOT EXISTS idx_reviews_node ON reviews(node_id);
                """
            )
            cols = {
                r["name"]
                for r in self.conn.execute("PRAGMA table_info(nodes)").fetchall()
            }
            if "verification_level" not in cols:
                self.conn.execute(
                    "ALTER TABLE nodes ADD COLUMN verification_level TEXT NOT NULL DEFAULT 'unverified'"
                )

    def next_node_id(self, prefix: str = "n_") -> str:
        """Returns the next unused sequential node ID for the given prefix."""
        rows = self.conn.execute(
            "SELECT id FROM nodes WHERE id LIKE ?", (f"{prefix}%",)
        ).fetchall()
        max_num = 0
        pattern = re.compile(rf"^{re.escape(prefix)}(\d+)$")
        for row in rows:
            m = pattern.match(row["id"])
            if m:
                max_num = max(max_num, int(m.group(1)))
        return f"{prefix}{max_num + 1:04d}"

    def would_create_cycle(self, from_id: str, to_id: str) -> bool:
        """Checks whether adding directed edge from_id -> to_id creates a cycle."""
        if from_id == to_id:
            return True
        visited: set[str] = set()
        stack = [to_id]
        while stack:
            curr = stack.pop()
            if curr == from_id:
                return True
            if curr in visited:
                continue
            visited.add(curr)
            rows = self.conn.execute(
                "SELECT to_id FROM edges WHERE from_id = ?", (curr,)
            ).fetchall()
            stack.extend(r["to_id"] for r in rows if r["to_id"] not in visited)
        return False

    def _validate_node_fields(
        self, kind: str, status: str, verification_level: str
    ) -> str | None:
        if kind not in VALID_KINDS:
            return f"Invalid kind '{kind}'. Allowed: {sorted(VALID_KINDS)}"
        if status not in VALID_STATUSES:
            return f"Invalid status '{status}'. Allowed: {sorted(VALID_STATUSES)}"
        if verification_level not in VALID_VERIFICATION_LEVELS:
            return (
                f"Invalid verification_level '{verification_level}'. "
                f"Allowed: {sorted(VALID_VERIFICATION_LEVELS)}"
            )
        return None

    def _check_proven_soundness(
        self,
        node_id: str,
        kind: str,
        proof_or_notes: str,
        extra_dep_ids: list[str] | None = None,
    ) -> str | None:
        """Verifies structural preconditions before allowing a node to be marked 'proven'."""
        dep_rows = self.conn.execute(
            """
            SELECT e.role, n.id, n.status
            FROM edges e
            JOIN nodes n ON n.id = e.to_id
            WHERE e.from_id = ? AND e.role IN ('requires', 'alternative')
            """,
            (node_id,),
        ).fetchall()

        requires = [dict(r) for r in dep_rows if r["role"] == "requires"]
        alternatives = [dict(r) for r in dep_rows if r["role"] == "alternative"]

        if extra_dep_ids:
            placeholders = ",".join("?" for _ in extra_dep_ids)
            extra_rows = self.conn.execute(
                f"SELECT id, status FROM nodes WHERE id IN ({placeholders})",
                extra_dep_ids,
            ).fetchall()
            requires.extend({"id": r["id"], "status": r["status"]} for r in extra_rows)

        unmet_requires = [
            r["id"] for r in requires if r["status"] not in SATISFIED_STATUSES
        ]
        if unmet_requires:
            return (
                "Cannot mark node 'proven' while required dependencies are not "
                f"proven/assumed: {unmet_requires}"
            )

        if alternatives and not any(
            a["status"] in SATISFIED_STATUSES for a in alternatives
        ):
            alt_ids = [a["id"] for a in alternatives]
            return (
                "Cannot mark node 'proven' while no alternative strategy is "
                f"proven/assumed: {alt_ids}"
            )

        has_deps = bool(requires or alternatives)
        is_base = kind in {"axiom", "definition", "known_theorem"}
        if not has_deps and not is_base and len(proof_or_notes.strip()) < 20:
            return (
                "Leaf proof node with no dependencies requires substantive "
                "proof_or_notes (>= 20 chars) before being marked 'proven'."
            )
        return None

    def insert_node(
        self,
        node_id: str,
        kind: str,
        statement: str,
        level: int = 0,
        status: str = "open",
        summary: str = "",
        proof_or_notes: str = "",
        depends_on_ids: list[str] | None = None,
        verification_level: str = "unverified",
        edge_role: str = "requires",
    ) -> dict[str, Any]:
        if not node_id or not statement.strip():
            return {"ok": False, "error": "node_id and statement must be non-empty."}

        err = self._validate_node_fields(kind, status, verification_level)
        if err:
            return {"ok": False, "error": err}

        if edge_role not in VALID_EDGE_ROLES:
            return {
                "ok": False,
                "error": f"Invalid edge_role '{edge_role}'. Allowed: {sorted(VALID_EDGE_ROLES)}",
            }

        if self.get_node(node_id) is not None:
            return {"ok": False, "error": f"Node '{node_id}' already exists."}

        deps = list(dict.fromkeys(depends_on_ids or []))
        missing_deps = [d for d in deps if self.get_node(d) is None]
        if missing_deps:
            return {"ok": False, "error": f"Missing dependency node(s): {missing_deps}"}

        for dep_id in deps:
            if self.would_create_cycle(node_id, dep_id):
                return {"ok": False, "error": f"Cycle detected: {node_id} -> {dep_id}"}

        if status == "proven":
            soundness_err = self._check_proven_soundness(
                node_id, kind, proof_or_notes, extra_dep_ids=deps if edge_role == "requires" else None
            )
            if soundness_err:
                return {"ok": False, "error": soundness_err}

        now = utc_now()
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO nodes (
                    id, kind, level, status, verification_level,
                    statement, summary, proof_or_notes, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    node_id,
                    kind,
                    int(level),
                    status,
                    verification_level,
                    statement.strip(),
                    summary.strip(),
                    proof_or_notes.strip(),
                    now,
                    now,
                ),
            )
            for dep_id in deps:
                self.conn.execute(
                    """
                    INSERT OR IGNORE INTO edges (from_id, to_id, role, created_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (node_id, dep_id, edge_role, now),
                )

        return {"ok": True, "id": node_id, "edges_added": len(deps)}

    def add_edge(
        self, from_id: str, to_id: str, role: str = "requires"
    ) -> dict[str, Any]:
        """Connects an existing node `from_id` to a dependency/target `to_id`."""
        if role not in VALID_EDGE_ROLES:
            return {
                "ok": False,
                "error": f"Invalid edge role '{role}'. Allowed: {sorted(VALID_EDGE_ROLES)}",
            }
        from_node = self.get_node(from_id)
        to_node = self.get_node(to_id)
        if not from_node:
            return {"ok": False, "error": f"Source node '{from_id}' not found."}
        if not to_node:
            return {"ok": False, "error": f"Target node '{to_id}' not found."}
        if self.would_create_cycle(from_id, to_id):
            return {"ok": False, "error": f"Cycle detected: {from_id} -> {to_id}"}

        if (
            role == "requires"
            and from_node["status"] == "proven"
            and to_node["status"] not in SATISFIED_STATUSES
        ):
            return {
                "ok": False,
                "error": (
                    f"Cannot add unmet 'requires' dependency '{to_id}' ({to_node['status']}) "
                    f"to already-proven node '{from_id}'."
                ),
            }

        now = utc_now()
        with self.conn:
            cur = self.conn.execute(
                """
                INSERT OR IGNORE INTO edges (from_id, to_id, role, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (from_id, to_id, role, now),
            )
        return {
            "ok": True,
            "from_id": from_id,
            "to_id": to_id,
            "role": role,
            "created": cur.rowcount > 0,
        }

    def remove_edge(
        self, from_id: str, to_id: str, role: str = "requires"
    ) -> dict[str, Any]:
        with self.conn:
            cur = self.conn.execute(
                "DELETE FROM edges WHERE from_id = ? AND to_id = ? AND role = ?",
                (from_id, to_id, role),
            )
        return {"ok": cur.rowcount > 0, "removed": cur.rowcount}

    def update_node_status(
        self,
        node_id: str,
        status: str,
        prune_reason: str | None = None,
        proof_or_notes: str | None = None,
        verification_level: str | None = None,
    ) -> dict[str, Any]:
        node = self.get_node(node_id)
        if not node:
            return {"ok": False, "error": f"Node '{node_id}' not found."}
        if status not in VALID_STATUSES:
            return {
                "ok": False,
                "error": f"Invalid status '{status}'. Allowed: {sorted(VALID_STATUSES)}",
            }
        if (
            verification_level is not None
            and verification_level not in VALID_VERIFICATION_LEVELS
        ):
            return {
                "ok": False,
                "error": (
                    f"Invalid verification_level '{verification_level}'. "
                    f"Allowed: {sorted(VALID_VERIFICATION_LEVELS)}"
                ),
            }

        new_notes = (
            proof_or_notes if proof_or_notes is not None else node["proof_or_notes"]
        )
        if status == "proven":
            soundness_err = self._check_proven_soundness(
                node_id, node["kind"], new_notes
            )
            if soundness_err:
                return {"ok": False, "error": soundness_err}

        if status == "pruned" and not (prune_reason or node["prune_reason"]):
            return {
                "ok": False,
                "error": "Pruning a node requires a non-empty prune_reason.",
            }

        now = utc_now()
        with self.conn:
            self.conn.execute(
                """
                UPDATE nodes
                SET status = ?,
                    prune_reason = COALESCE(?, prune_reason),
                    proof_or_notes = COALESCE(?, proof_or_notes),
                    verification_level = COALESCE(?, verification_level),
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    status,
                    prune_reason,
                    proof_or_notes,
                    verification_level,
                    now,
                    node_id,
                ),
            )
        return {"ok": True, "id": node_id, "status": status}

    def record_review(
        self, node_id: str, reviewer: str, verdict: str, comments: str
    ) -> dict[str, Any]:
        """Records a critic/verifier review on a node."""
        if not self.get_node(node_id):
            return {"ok": False, "error": f"Node '{node_id}' not found."}
        if verdict not in VALID_VERDICTS:
            return {
                "ok": False,
                "error": f"Invalid verdict '{verdict}'. Allowed: {sorted(VALID_VERDICTS)}",
            }
        now = utc_now()
        with self.conn:
            cur = self.conn.execute(
                """
                INSERT INTO reviews (node_id, reviewer, verdict, comments, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (node_id, reviewer, verdict, comments.strip(), now),
            )
        return {"ok": True, "review_id": cur.lastrowid, "node_id": node_id, "verdict": verdict}

    def get_reviews(self, node_id: str) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM reviews WHERE node_id = ? ORDER BY id DESC", (node_id,)
        ).fetchall()
        return [dict(r) for r in rows]

    def get_node(self, node_id: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM nodes WHERE id = ?", (node_id,)
        ).fetchone()
        return dict(row) if row else None

    def search_nodes(
        self,
        status: str | None = None,
        level: int | None = None,
        query: str | None = None,
        kind: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        clauses = []
        params: list[Any] = []
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        if level is not None:
            clauses.append("level = ?")
            params.append(level)
        if kind is not None:
            clauses.append("kind = ?")
            params.append(kind)
        if query:
            clauses.append("(statement LIKE ? OR summary LIKE ? OR proof_or_notes LIKE ?)")
            like = f"%{query}%"
            params.extend([like, like, like])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT id, kind, level, status, verification_level, summary, statement
            FROM nodes
            {where_sql}
            ORDER BY level ASC, created_at ASC
            LIMIT ?
        """
        params.append(min(max(int(limit), 1), 200))
        rows = self.conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def get_neighbors(self, node_id: str, direction: str = "deps") -> list[dict[str, Any]]:
        if direction == "deps":
            rows = self.conn.execute(
                """
                SELECT n.id, n.kind, n.level, n.status, n.verification_level, n.summary, e.role
                FROM edges e
                JOIN nodes n ON n.id = e.to_id
                WHERE e.from_id = ?
                """,
                (node_id,),
            ).fetchall()
        elif direction == "dependents":
            rows = self.conn.execute(
                """
                SELECT n.id, n.kind, n.level, n.status, n.verification_level, n.summary, e.role
                FROM edges e
                JOIN nodes n ON n.id = e.from_id
                WHERE e.to_id = ?
                """,
                (node_id,),
            ).fetchall()
        else:
            raise ValueError("direction must be 'deps' or 'dependents'")
        return [dict(r) for r in rows]

    def get_actionable_frontier(self, limit: int = 20) -> list[dict[str, Any]]:
        """Returns open nodes whose existing 'requires' dependencies are all satisfied."""
        open_nodes = self.conn.execute(
            """
            SELECT id, kind, level, summary, statement
            FROM nodes
            WHERE status = 'open'
            ORDER BY level ASC, created_at ASC
            """
        ).fetchall()
        actionable: list[dict[str, Any]] = []
        for node in open_nodes:
            unmet = self.conn.execute(
                """
                SELECT COUNT(*) AS cnt
                FROM edges e
                JOIN nodes n ON n.id = e.to_id
                WHERE e.from_id = ? AND e.role = 'requires' AND n.status NOT IN ('proven', 'assumed')
                """,
                (node["id"],),
            ).fetchone()["cnt"]
            if unmet == 0:
                actionable.append(dict(node))
                if len(actionable) >= limit:
                    break
        return actionable

    def get_meta(self, key: str, default: str = "") -> str:
        row = self.conn.execute(
            "SELECT value FROM pyramid_meta WHERE key = ?", (key,)
        ).fetchone()
        return row["value"] if row else default

    def set_meta(self, key: str, value: str) -> None:
        now = utc_now()
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO pyramid_meta (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                """,
                (key, value, now),
            )

    def get_rolling_summary(self) -> dict[str, str]:
        row = self.conn.execute(
            "SELECT value, updated_at FROM pyramid_meta WHERE key = 'rolling_summary'"
        ).fetchone()
        return {
            "summary": row["value"] if row else "",
            "updated_at": row["updated_at"] if row else "",
            "last_summary_at": self.get_meta("last_summary_at", ""),
        }

    def save_rolling_summary(
        self, summary_text: str, last_summary_at: str | None = None
    ) -> dict[str, Any]:
        watermark = last_summary_at or utc_now()
        self.set_meta("rolling_summary", summary_text.strip())
        self.set_meta("last_summary_at", watermark)
        return {"ok": True, "last_summary_at": watermark}

    def get_changes_since(self, since_iso: str = "", limit: int = 40) -> dict[str, Any]:
        """Returns only nodes, edges, and reviews added/updated after `since_iso`."""
        nodes = self.conn.execute(
            """
            SELECT id, kind, level, status, verification_level, summary, prune_reason, updated_at
            FROM nodes
            WHERE updated_at > ?
            ORDER BY updated_at ASC
            LIMIT ?
            """,
            (since_iso, limit),
        ).fetchall()
        edges = self.conn.execute(
            """
            SELECT from_id, to_id, role, created_at
            FROM edges
            WHERE created_at > ?
            ORDER BY created_at ASC
            LIMIT ?
            """,
            (since_iso, limit),
        ).fetchall()
        reviews = self.conn.execute(
            """
            SELECT node_id, reviewer, verdict, comments, created_at
            FROM reviews
            WHERE created_at > ?
            ORDER BY id ASC
            LIMIT ?
            """,
            (since_iso, limit),
        ).fetchall()
        return {
            "since": since_iso,
            "nodes": [dict(r) for r in nodes],
            "edges": [dict(r) for r in edges],
            "reviews": [dict(r) for r in reviews],
        }

    def get_dag_snapshot(self, frontier_limit: int = 25) -> dict[str, Any]:
        status_rows = self.conn.execute(
            "SELECT status, COUNT(*) AS cnt FROM nodes GROUP BY status"
        ).fetchall()
        counts = {r["status"]: r["cnt"] for r in status_rows}

        kind_rows = self.conn.execute(
            "SELECT kind, COUNT(*) AS cnt FROM nodes GROUP BY kind"
        ).fetchall()
        kind_counts = {r["kind"]: r["cnt"] for r in kind_rows}

        level_rows = self.conn.execute(
            """
            SELECT level, status, COUNT(*) AS cnt
            FROM nodes
            GROUP BY level, status
            ORDER BY level DESC, status ASC
            """
        ).fetchall()
        level_histogram: dict[int, dict[str, int]] = {}
        for r in level_rows:
            lvl = int(r["level"])
            level_histogram.setdefault(lvl, {})[r["status"]] = r["cnt"]

        top_skeleton_rows = self.conn.execute(
            """
            SELECT id, kind, level, status, summary
            FROM nodes
            WHERE level >= 6 AND status != 'pruned'
            ORDER BY level DESC, created_at ASC
            LIMIT 15
            """
        ).fetchall()

        frontier_rows = self.conn.execute(
            """
            SELECT id, kind, level, summary, statement
            FROM nodes
            WHERE status = 'open'
            ORDER BY level ASC, created_at ASC
            LIMIT ?
            """,
            (frontier_limit,),
        ).fetchall()

        proven_rows = self.conn.execute(
            """
            SELECT id, kind, level, verification_level, summary
            FROM nodes
            WHERE status IN ('proven', 'assumed')
            ORDER BY level DESC, updated_at DESC
            LIMIT 15
            """
        ).fetchall()

        pruned_rows = self.conn.execute(
            """
            SELECT id, kind, level, summary, prune_reason
            FROM nodes
            WHERE status = 'pruned'
            ORDER BY updated_at DESC
            LIMIT 8
            """
        ).fetchall()

        edge_count = self.conn.execute("SELECT COUNT(*) AS cnt FROM edges").fetchone()["cnt"]

        return {
            "next_node_id": self.next_node_id(),
            "node_counts": counts,
            "kind_counts": kind_counts,
            "level_histogram": level_histogram,
            "edge_count": edge_count,
            "root_node": self.get_node("n_0001"),
            "top_skeleton": [dict(r) for r in top_skeleton_rows],
            "actionable_frontier": self.get_actionable_frontier(limit=12),
            "open_frontier": [dict(r) for r in frontier_rows],
            "recent_verified_or_assumed": [dict(r) for r in proven_rows],
            "recent_pruned": [dict(r) for r in pruned_rows],
        }

    def get_overview(self) -> dict[str, Any]:
        """Returns a structured overview of DAG state, rolling summary, and recent reviews."""
        snapshot = self.get_dag_snapshot()
        recent_reviews = self.conn.execute(
            """
            SELECT node_id, reviewer, verdict, comments, created_at
            FROM reviews
            ORDER BY id DESC
            LIMIT 8
            """
        ).fetchall()
        snapshot["rolling_summary"] = self.get_rolling_summary()["summary"]
        snapshot["recent_reviews"] = [dict(r) for r in recent_reviews]
        return snapshot

    def validate_dag(self, root_id: str = "n_0001") -> dict[str, Any]:
        """Audits the DAG for structural integrity, cycles, orphans, and soundness violations."""
        issues: list[str] = []

        # 1. Soundness check on all proven nodes
        proven_nodes = self.conn.execute(
            "SELECT id, kind, proof_or_notes FROM nodes WHERE status = 'proven'"
        ).fetchall()
        for row in proven_nodes:
            err = self._check_proven_soundness(
                row["id"], row["kind"], row["proof_or_notes"]
            )
            if err:
                issues.append(f"{row['id']}: {err}")

        # 2. Reachability from root_id
        all_ids = {
            r["id"] for r in self.conn.execute("SELECT id FROM nodes").fetchall()
        }
        reachable: set[str] = set()
        if root_id in all_ids:
            stack = [root_id]
            while stack:
                curr = stack.pop()
                if curr in reachable:
                    continue
                reachable.add(curr)
                children = self.conn.execute(
                    "SELECT to_id FROM edges WHERE from_id = ?", (curr,)
                ).fetchall()
                stack.extend(c["to_id"] for c in children if c["to_id"] not in reachable)

        unconnected = sorted(
            nid
            for nid in (all_ids - reachable)
            if (self.get_node(nid) or {}).get("status") != "pruned"
        )

        # 3. Cycle check across entire graph (Kahn / DFS)
        adj: dict[str, list[str]] = {nid: [] for nid in all_ids}
        for e in self.conn.execute("SELECT from_id, to_id FROM edges").fetchall():
            if e["from_id"] in adj:
                adj[e["from_id"]].append(e["to_id"])

        color: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done
        has_cycle = False

        def dfs(u: str) -> None:
            nonlocal has_cycle
            color[u] = 1
            for v in adj.get(u, []):
                state = color.get(v, 0)
                if state == 1:
                    has_cycle = True
                elif state == 0:
                    dfs(v)
            color[u] = 2

        for nid in all_ids:
            if color.get(nid, 0) == 0:
                dfs(nid)
        if has_cycle:
            issues.append("Cycle detected in edges table.")

        root = self.get_node(root_id)
        root_proven = bool(root and root["status"] == "proven")

        return {
            "ok": len(issues) == 0,
            "root_id": root_id,
            "root_proven": root_proven,
            "total_nodes": len(all_ids),
            "reachable_from_root": len(reachable),
            "unconnected_active_nodes": unconnected,
            "issues": issues,
        }

    def run_model_code(self, model_text: str) -> dict[str, Any]:
        code = extract_python_block(model_text)
        if not code:
            return {"ok": False, "error": "No ```python``` block found in model response."}

        try:
            tree = ast.parse(code, mode="exec")
        except SyntaxError as exc:
            return {"ok": False, "error": f"SyntaxError: {exc}"}

        forbidden_nodes = (
            ast.Import,
            ast.ImportFrom,
            ast.Global,
            ast.Nonlocal,
            ast.AsyncFunctionDef,
        )
        blocked_attrs = {"conn", "db_path", "schema", "run_model_code", "close"}
        for node in ast.walk(tree):
            if isinstance(node, forbidden_nodes):
                return {"ok": False, "error": f"Disallowed syntax: {type(node).__name__}"}
            if isinstance(node, ast.Name) and node.id in {
                "__import__",
                "eval",
                "exec",
                "open",
                "compile",
                "input",
                "getattr",
                "setattr",
                "delattr",
                "globals",
                "locals",
            }:
                return {"ok": False, "error": f"Disallowed identifier: {node.id}"}
            if isinstance(node, ast.Attribute) and (
                node.attr.startswith("_") or node.attr in blocked_attrs
            ):
                return {"ok": False, "error": f"Disallowed attribute access: {node.attr}"}

        stdout_lines: list[str] = []

        def safe_print(*args: Any, **kwargs: Any) -> None:
            stdout_lines.append(" ".join(str(a) for a in args))

        safe_builtins = {
            "len": len,
            "min": min,
            "max": max,
            "sum": sum,
            "abs": abs,
            "round": round,
            "range": range,
            "enumerate": enumerate,
            "zip": zip,
            "sorted": sorted,
            "any": any,
            "all": all,
            "isinstance": isinstance,
            "print": safe_print,
            "repr": repr,
            "str": str,
            "int": int,
            "float": float,
            "bool": bool,
            "list": list,
            "dict": dict,
            "set": set,
            "tuple": tuple,
        }
        env: dict[str, Any] = {"__builtins__": safe_builtins, "store": self}

        try:
            exec(compile(tree, filename="<model_step>", mode="exec"), env, env)
            return {"ok": True, "stdout": stdout_lines}
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "stdout": stdout_lines}

    def close(self) -> None:
        self.conn.close()
