"""M3 多烘箱分片归约契约定义。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RollSummaryStats:
    """单卷帘布剥离力聚合摘要，用于后续脱层离群检测。"""

    roll_id: str
    oven_id: str
    cord_grade: str
    sample_count: int
    mean_peel_n: float
    min_peel_n: float
    mean_residual: float


@dataclass(frozen=True, slots=True)
class OvenGradientShard:
    """单个烘箱分片的精确梯度与损失汇总。"""

    oven_id: str
    rule_version: int
    sample_count: int
    weight_sum: float
    grad_weights_sum: tuple[float, float, float, float]
    grad_bias_sum: float
    loss_sum: float
    roll_ids: tuple[str, ...]
    shard_digest: str


@dataclass(frozen=True, slots=True)
class MergedOvenReduction:
    """多烘箱分片经规范键排序合并后的全局归约结果。"""

    rule_version: int
    total_samples: int
    total_weight: float
    mean_grad_weights: tuple[float, float, float, float]
    mean_grad_bias: float
    mean_loss: float
    oven_shards: tuple[OvenGradientShard, ...]
    roll_summaries: tuple[RollSummaryStats, ...]
    canonical_digest: str
