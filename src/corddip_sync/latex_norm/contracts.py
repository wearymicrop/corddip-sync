"""M2 特征版本化归一化契约定义。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ScaleCalibrationProfile:
    """绑定规则版本的特征中心与缩放参数快照。"""

    rule_version: int
    centers: tuple[float, float, float, float]
    scales: tuple[float, float, float, float]
    min_safe_peel_n: float
    zero_var_guarded_fields: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class NormalizedDipFeature:
    """单条归一化后的帘布浸胶特征向量与剥离力标签。"""

    sample_id: str
    roll_id: str
    oven_id: str
    cord_grade: str
    rule_version: int
    scaled_features: tuple[float, float, float, float]
    raw_peel_n: float
    centered_peel_target: float
    sample_weight: float = 1.0

    def canonical_key(self) -> tuple[str, str, str]:
        return (self.oven_id, self.roll_id, self.sample_id)


@dataclass(frozen=True, slots=True)
class NormalizedSliceBundle:
    """单个微批切片对应的归一化输出包。"""

    slice_index: int
    rule_version: int
    profile: ScaleCalibrationProfile
    items: tuple[NormalizedDipFeature, ...]


@dataclass(frozen=True, slots=True)
class CohortMomentReport:
    """单指标无偏移漂移统计量（均值、方差、标准差与保护标记）。"""

    field_name: str
    count: int
    mean: float
    variance: float
    std_dev: float
    zero_variance_guarded: bool
    extreme_scale_rescaled: bool
