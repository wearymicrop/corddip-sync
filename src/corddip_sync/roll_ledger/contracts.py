"""M6 账本模块数据结构与异常契约。"""

from __future__ import annotations

from dataclasses import dataclass, field


class LedgerConflictError(RuntimeError):
    """乐观锁版本号或规则代次冲突异常。"""

    def __init__(self, key: str, expected_rev: int, actual_rev: int) -> None:
        self.key = key
        self.expected_rev = expected_rev
        self.actual_rev = actual_rev
        super().__init__(
            f"ledger conflict on {key}: expected rev={expected_rev}, actual rev={actual_rev}"
        )


class BatchPayloadMismatch(LedgerConflictError):
    """同一 batch_id 以不同物料载荷重报时拒收，原回执保持不变。

    继承 ``LedgerConflictError`` 以便既有乐观锁冲突处理路径统一按 409 拒收，
    但语义上是幂等键冲突而非版本号冲突，因此额外携带载荷指纹便于审计。
    """

    def __init__(
        self,
        batch_id: str,
        stored_payload_hash: str,
        incoming_payload_hash: str,
    ) -> None:
        self.batch_id = batch_id
        self.stored_payload_hash = stored_payload_hash
        self.incoming_payload_hash = incoming_payload_hash
        self.key = f"batch_id={batch_id}"
        self.expected_rev = -1
        self.actual_rev = -1
        RuntimeError.__init__(
            self,
            f"batch {batch_id!r} already committed with payload hash "
            f"{stored_payload_hash}, rejecting different payload {incoming_payload_hash}",
        )


@dataclass(frozen=True, slots=True)
class DipRuleRevision:
    """浸胶工艺规则版本记录。"""

    rule_version: int
    policy_id: str
    watermark_ts: int
    lookback_window_sec: int
    feature_anchors: dict[str, dict[str, float]]
    gradient_clip_l2: float
    learning_rate: float
    min_safe_peel_n: float
    delam_z_threshold: float
    high_tenacity_codes: tuple[str, ...]

    def anchor_pair(self, field_name: str) -> tuple[float, float]:
        spec = self.feature_anchors.get(field_name, {})
        return (float(spec.get("center", 0.0)), float(spec.get("scale", 1.0)))


@dataclass(frozen=True, slots=True)
class RollCheckpoint:
    """已提交微批参数检查点快照。"""

    checkpoint_id: str
    rule_version: int
    lock_rev: int
    step_count: int
    weights: tuple[float, ...]
    bias: float
    sample_total: int
    batch_digest: str
    active: bool = True


@dataclass(frozen=True, slots=True)
class ReplayReceipt:
    """批次幂等提交回执。"""

    batch_id: str
    rule_version: int
    payload_hash: str
    checkpoint_id: str
    status: str


@dataclass(frozen=True, slots=True)
class QuarantinedRollEntry:
    """脱层离群隔离卷记录。"""

    roll_id: str
    oven_id: str
    rule_version: int
    reason: str
    penalty_weight: float
    retracted: bool = False


@dataclass(frozen=True, slots=True)
class AuditJournalRow:
    """账本操作审计日志条目。"""

    event_id: int
    event_kind: str
    rule_version: int
    ref_key: str
    detail: dict[str, object] = field(default_factory=dict)
