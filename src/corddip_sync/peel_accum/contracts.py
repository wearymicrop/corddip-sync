"""M4 粘合剥离力微批梯度累积契约定义。"""

from __future__ import annotations

from dataclasses import dataclass


class VersionMismatchError(ValueError):
    """累积器绑定规则版本与输入分片版本不一致时抛出。"""


@dataclass(frozen=True, slots=True)
class PeelModelState:
    """剥离力预测线性回归模型参数状态。"""

    rule_version: int
    step_count: int
    weights: tuple[float, float, float, float]
    bias: float
    sample_total: int
    lock_rev: int = 0


@dataclass(frozen=True, slots=True)
class GradientBufferSnapshot:
    """当前累积缓冲区快照（尚未提交步进）。"""

    rule_version: int
    pending_samples: int
    pending_weight: float
    grad_weights_sum: tuple[float, float, float, float]
    grad_bias_sum: float
    loss_sum: float


@dataclass(frozen=True, slots=True)
class AccumulatedStepResult:
    """一次确定性梯度裁剪与参数更新后的步进结果。"""

    rule_version: int
    step_count: int
    checkpoint_id: str
    lock_rev: int
    samples_applied: int
    mean_loss: float
    raw_grad_l2: float
    clipped_grad_l2: float
    was_clipped: bool
    clipped_grad_weights: tuple[float, float, float, float]
    clipped_grad_bias: float
    weights_before: tuple[float, float, float, float]
    weights_after: tuple[float, float, float, float]
    bias_before: float
    bias_after: float
    replayed_from_receipt: bool = False
