"""M5 脱层离群降权与安全阈裁决契约定义。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RollGuardAssessment:
    """单卷帘布的脱层离群度与降权评估结果。"""

    roll_id: str
    oven_id: str
    cord_grade: str
    mean_peel_n: float
    min_peel_n: float
    robust_z_drop: float
    assigned_weight: float
    disposition: str  # KEEP | DOWNWEIGHT | QUARANTINE
    high_tenacity_protected: bool
    reason: str


@dataclass(frozen=True, slots=True)
class DelamGuardVerdict:
    """全批次脱层风控与高强帘布放行裁决摘要。"""

    rule_version: int
    total_rolls: int
    quarantined_rolls: tuple[str, ...]
    downweighted_rolls: tuple[str, ...]
    protected_high_tenacity_rolls: tuple[str, ...]
    roll_weight_map: dict[str, float]
    assessments: tuple[RollGuardAssessment, ...]
    batch_safe_to_release: bool
