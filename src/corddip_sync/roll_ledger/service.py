"""M6 基于 SQLite WAL 的规则版本、检查点、幂等回执与撤回账本。"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

from .contracts import (
    AuditJournalRow,
    DipRuleRevision,
    LedgerConflictError,
    QuarantinedRollEntry,
    ReplayReceipt,
    RollCheckpoint,
)


class RollLedgerStore:
    """管理浸胶热定型规则版本、检查点快照、幂等令牌及迟到撤回。"""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._configure_wal()
        self._init_schema()

    def _configure_wal(self) -> None:
        if self.db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS dip_rule_revisions (
                rule_version INTEGER PRIMARY KEY, policy_id TEXT NOT NULL, watermark_ts INTEGER NOT NULL,
                lookback_window_sec INTEGER NOT NULL, feature_anchors_json TEXT NOT NULL,
                gradient_clip_l2 REAL NOT NULL, learning_rate REAL NOT NULL,
                min_safe_peel_n REAL NOT NULL, delam_z_threshold REAL NOT NULL, high_tenacity_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS roll_checkpoints (
                checkpoint_id TEXT PRIMARY KEY, rule_version INTEGER NOT NULL, lock_rev INTEGER NOT NULL,
                step_count INTEGER NOT NULL, weights_json TEXT NOT NULL, bias REAL NOT NULL,
                sample_total INTEGER NOT NULL, batch_digest TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 1
            );
            CREATE TABLE IF NOT EXISTS replay_tokens (
                batch_id TEXT PRIMARY KEY, rule_version INTEGER NOT NULL, payload_hash TEXT NOT NULL,
                checkpoint_id TEXT NOT NULL, status TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS quarantined_rolls (
                roll_id TEXT NOT NULL, oven_id TEXT NOT NULL, rule_version INTEGER NOT NULL,
                reason TEXT NOT NULL, penalty_weight REAL NOT NULL, retracted INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (roll_id, rule_version)
            );
            CREATE TABLE IF NOT EXISTS audit_journal (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT, event_kind TEXT NOT NULL,
                rule_version INTEGER NOT NULL, ref_key TEXT NOT NULL, detail_json TEXT NOT NULL
            );
            """
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def upsert_rule_revision(self, rule: DipRuleRevision) -> DipRuleRevision:
        with self._conn:
            self._conn.execute(
                """INSERT INTO dip_rule_revisions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(rule_version) DO UPDATE SET
                    policy_id=excluded.policy_id, watermark_ts=excluded.watermark_ts,
                    lookback_window_sec=excluded.lookback_window_sec,
                    feature_anchors_json=excluded.feature_anchors_json,
                    gradient_clip_l2=excluded.gradient_clip_l2, learning_rate=excluded.learning_rate,
                    min_safe_peel_n=excluded.min_safe_peel_n, delam_z_threshold=excluded.delam_z_threshold,
                    high_tenacity_json=excluded.high_tenacity_json""",
                (
                    rule.rule_version, rule.policy_id, rule.watermark_ts, rule.lookback_window_sec,
                    json.dumps(rule.feature_anchors, sort_keys=True), rule.gradient_clip_l2,
                    rule.learning_rate, rule.min_safe_peel_n, rule.delam_z_threshold,
                    json.dumps(list(rule.high_tenacity_codes)),
                ),
            )
            self._append_journal("RULE_UPSERT", rule.rule_version, rule.policy_id, {"watermark_ts": rule.watermark_ts})
        return rule

    def fetch_rule_revision(self, rule_version: int | None = None) -> DipRuleRevision:
        sql = (
            "SELECT * FROM dip_rule_revisions ORDER BY rule_version DESC LIMIT 1"
            if rule_version is None
            else "SELECT * FROM dip_rule_revisions WHERE rule_version = ?"
        )
        row = self._conn.execute(sql, () if rule_version is None else (rule_version,)).fetchone()
        if row is None:
            raise KeyError(f"dip rule revision not found: {rule_version}")
        return DipRuleRevision(
            rule_version=int(row["rule_version"]), policy_id=str(row["policy_id"]),
            watermark_ts=int(row["watermark_ts"]), lookback_window_sec=int(row["lookback_window_sec"]),
            feature_anchors=json.loads(row["feature_anchors_json"]),
            gradient_clip_l2=float(row["gradient_clip_l2"]), learning_rate=float(row["learning_rate"]),
            min_safe_peel_n=float(row["min_safe_peel_n"]), delam_z_threshold=float(row["delam_z_threshold"]),
            high_tenacity_codes=tuple(json.loads(row["high_tenacity_json"])),
        )

    def load_policy_file(self, policy_path: str | Path) -> DipRuleRevision:
        raw = json.loads(Path(policy_path).read_text(encoding="utf-8"))
        return self.upsert_rule_revision(
            DipRuleRevision(
                rule_version=int(raw["rule_version"]), policy_id=str(raw["policy_id"]),
                watermark_ts=int(raw["watermark_ts"]), lookback_window_sec=int(raw["lookback_window_sec"]),
                feature_anchors=dict(raw["feature_anchors"]), gradient_clip_l2=float(raw["gradient_clip_l2"]),
                learning_rate=float(raw["learning_rate"]), min_safe_peel_n=float(raw["min_safe_peel_n"]),
                delam_z_threshold=float(raw["delam_z_threshold"]),
                high_tenacity_codes=tuple(raw["high_tenacity_codes"]),
            )
        )

    def latest_checkpoint(self, rule_version: int) -> RollCheckpoint | None:
        row = self._conn.execute(
            "SELECT * FROM roll_checkpoints WHERE rule_version = ? AND active = 1 "
            "ORDER BY lock_rev DESC, step_count DESC LIMIT 1",
            (rule_version,),
        ).fetchone()
        return None if row is None else self._row_to_checkpoint(row)

    def commit_checkpoint(
        self,
        checkpoint: RollCheckpoint,
        expected_lock_rev: int,
        batch_id: str | None = None,
        payload_hash: str | None = None,
    ) -> RollCheckpoint:
        with self._conn:
            current = self.latest_checkpoint(checkpoint.rule_version)
            actual_rev = 0 if current is None else current.lock_rev
            if actual_rev != expected_lock_rev:
                raise LedgerConflictError(f"rule_version={checkpoint.rule_version}", expected_lock_rev, actual_rev)
            stored = RollCheckpoint(
                checkpoint_id=checkpoint.checkpoint_id, rule_version=checkpoint.rule_version,
                lock_rev=actual_rev + 1, step_count=checkpoint.step_count, weights=checkpoint.weights,
                bias=checkpoint.bias, sample_total=checkpoint.sample_total,
                batch_digest=checkpoint.batch_digest, active=True,
            )
            self._conn.execute(
                "INSERT INTO roll_checkpoints VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1)",
                (
                    stored.checkpoint_id, stored.rule_version, stored.lock_rev, stored.step_count,
                    json.dumps(list(stored.weights)), stored.bias, stored.sample_total, stored.batch_digest,
                ),
            )
            if batch_id and payload_hash:
                self._conn.execute(
                    "INSERT OR REPLACE INTO replay_tokens VALUES (?, ?, ?, ?, 'COMMITTED')",
                    (batch_id, stored.rule_version, payload_hash, stored.checkpoint_id),
                )
            self._append_journal(
                "CHECKPOINT_COMMIT", stored.rule_version, stored.checkpoint_id,
                {"lock_rev": stored.lock_rev, "step_count": stored.step_count},
            )
        return stored

    def lookup_replay(self, batch_id: str) -> ReplayReceipt | None:
        row = self._conn.execute("SELECT * FROM replay_tokens WHERE batch_id = ?", (batch_id,)).fetchone()
        if row is None:
            return None
        return ReplayReceipt(
            batch_id=str(row["batch_id"]), rule_version=int(row["rule_version"]),
            payload_hash=str(row["payload_hash"]), checkpoint_id=str(row["checkpoint_id"]),
            status=str(row["status"]),
        )

    def fetch_checkpoint_by_id(self, checkpoint_id: str) -> RollCheckpoint | None:
        row = self._conn.execute(
            "SELECT * FROM roll_checkpoints WHERE checkpoint_id = ?", (checkpoint_id,)
        ).fetchone()
        return None if row is None else self._row_to_checkpoint(row)

    def record_quarantine(self, entry: QuarantinedRollEntry) -> QuarantinedRollEntry:
        with self._conn:
            self._conn.execute(
                """INSERT INTO quarantined_rolls VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(roll_id, rule_version) DO UPDATE SET
                    oven_id=excluded.oven_id, reason=excluded.reason,
                    penalty_weight=excluded.penalty_weight, retracted=excluded.retracted""",
                (entry.roll_id, entry.oven_id, entry.rule_version, entry.reason,
                 entry.penalty_weight, 1 if entry.retracted else 0),
            )
            self._append_journal(
                "ROLL_QUARANTINE", entry.rule_version, entry.roll_id,
                {"reason": entry.reason, "penalty_weight": entry.penalty_weight},
            )
        return entry

    def retract_roll_shard(self, roll_id: str, rule_version: int, reason: str) -> bool:
        with self._conn:
            self._conn.execute(
                """INSERT INTO quarantined_rolls VALUES (?, 'RETRACTED', ?, ?, 0.0, 1)
                ON CONFLICT(roll_id, rule_version) DO UPDATE SET
                    reason=excluded.reason, penalty_weight=0.0, retracted=1""",
                (roll_id, rule_version, reason),
            )
            self._conn.execute(
                "UPDATE roll_checkpoints SET active = 0 WHERE rule_version = ? AND active = 1",
                (rule_version,),
            )
            self._append_journal("ROLL_RETRACT", rule_version, roll_id, {"reason": reason})
        return True

    def is_roll_retracted(self, roll_id: str, rule_version: int) -> bool:
        row = self._conn.execute(
            "SELECT retracted FROM quarantined_rolls WHERE roll_id = ? AND rule_version = ?",
            (roll_id, rule_version),
        ).fetchone()
        return bool(row and int(row["retracted"]) == 1)

    def list_quarantined(self, rule_version: int) -> list[QuarantinedRollEntry]:
        rows = self._conn.execute(
            "SELECT * FROM quarantined_rolls WHERE rule_version = ? ORDER BY roll_id ASC",
            (rule_version,),
        ).fetchall()
        return [
            QuarantinedRollEntry(
                roll_id=str(r["roll_id"]), oven_id=str(r["oven_id"]),
                rule_version=int(r["rule_version"]), reason=str(r["reason"]),
                penalty_weight=float(r["penalty_weight"]), retracted=bool(r["retracted"]),
            )
            for r in rows
        ]

    def list_journal(self, limit: int = 30) -> list[AuditJournalRow]:
        rows = self._conn.execute(
            "SELECT * FROM audit_journal ORDER BY event_id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [
            AuditJournalRow(
                event_id=int(r["event_id"]), event_kind=str(r["event_kind"]),
                rule_version=int(r["rule_version"]), ref_key=str(r["ref_key"]),
                detail=json.loads(r["detail_json"]),
            )
            for r in rows
        ]

    @staticmethod
    def compute_payload_hash(records: list[dict[str, object]], rule_version: int) -> str:
        canonical = json.dumps(
            {"rule_version": rule_version, "records": records},
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]

    def _append_journal(
        self,
        event_kind: str,
        rule_version: int,
        ref_key: str,
        detail: dict[str, object],
    ) -> None:
        self._conn.execute(
            """
            INSERT INTO audit_journal (event_kind, rule_version, ref_key, detail_json)
            VALUES (?, ?, ?, ?)
            """,
            (event_kind, rule_version, ref_key, json.dumps(detail, sort_keys=True)),
        )

    @staticmethod
    def _row_to_checkpoint(row: sqlite3.Row) -> RollCheckpoint:
        return RollCheckpoint(
            checkpoint_id=str(row["checkpoint_id"]),
            rule_version=int(row["rule_version"]),
            lock_rev=int(row["lock_rev"]),
            step_count=int(row["step_count"]),
            weights=tuple(float(v) for v in json.loads(row["weights_json"])),
            bias=float(row["bias"]),
            sample_total=int(row["sample_total"]),
            batch_digest=str(row["batch_digest"]),
            active=bool(row["active"]),
        )
