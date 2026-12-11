"""M7 数值对账、五态等价对拍与基准评测契约定义。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ModeOutcome:
    """单个批处理运行形态下的数值快照。"""

    mode_name: str
    slice_count: int
    valid_samples: int
    mean_loss: float
    clipped_grad_l2: float
    weights_after: tuple[float, float, float, float]
    bias_after: float


@dataclass(frozen=True, slots=True)
class FiveModeParityReport:
    """单条/微批/全批/乱序/填充五态等价对拍结果。"""

    rule_version: int
    tolerance: float
    all_equivalent: bool
    max_weight_drift: float
    max_bias_drift: float
    max_loss_drift: float
    outcomes: tuple[ModeOutcome, ...]
    snapshot_lock_rev: int = 0
    snapshot_step_count: int = 0
    snapshot_policy: str = "confirmed_snapshot"
    snapshot_rationale: str = ""
    commits_after_snapshot: int = 0


@dataclass(frozen=True, slots=True)
class BatchReconciliationReport:
    """批前样本统计与批后检查点数值对账结果。"""

    batch_id: str
    rule_version: int
    checkpoint_id: str
    valid_samples: int
    dropped_samples: int
    reconciled: bool
    pre_batch_mean_peel_n: float
    post_step_mean_loss: float
    weight_delta_l2: float
    discrepancy_notes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class LinearBenchReport:
    """线性吞吐、P95 延迟与内存峰值评测报告。"""

    items_per_batch: int
    batch_count: int
    total_items: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p95_batch_ms: float
    peak_memory_kb: float
    scaling_ratio_2x: float
