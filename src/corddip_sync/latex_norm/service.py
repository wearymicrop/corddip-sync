"""M2 RFL胶液固含量/张力/温区版本化缩放、大偏移稳定化与零方差保护服务。"""

from __future__ import annotations

import math
from typing import Sequence

from corddip_sync.fabric_intake.contracts import (
    FEATURE_KEYS,
    DipSampleRecord,
    IntakeBatchEnvelope,
    MicroBatchSlice,
)
from corddip_sync.roll_ledger.contracts import DipRuleRevision
from corddip_sync.roll_ledger.service import RollLedgerStore

from .contracts import (
    CohortMomentReport,
    NormalizedDipFeature,
    NormalizedSliceBundle,
    ScaleCalibrationProfile,
)

SCALE_FLOOR = 1e-12
PEEL_SPAN_DIVISOR = 25.0
EXTREME_HIGH_THRESHOLD = 1e60
EXTREME_LOW_THRESHOLD = 1e-60
MAX_NORMALIZED_MAGNITUDE = 50.0


class LatexNormService:
    """基于账本规则版本执行确定性特征平移缩放与数值稳定统计。"""

    def __init__(self, ledger: RollLedgerStore) -> None:
        self._ledger = ledger

    def build_profile(self, rule_version: int | None = None) -> ScaleCalibrationProfile:
        rule = self._ledger.fetch_rule_revision(rule_version)
        return self._profile_from_rule(rule)

    def normalize_envelope(
        self,
        envelope: IntakeBatchEnvelope,
    ) -> tuple[NormalizedSliceBundle, ...]:
        rule = self._ledger.fetch_rule_revision(envelope.rule_version)
        profile = self._profile_from_rule(rule)
        bundles: list[NormalizedSliceBundle] = []
        for slc in envelope.slices:
            bundles.append(self.normalize_slice(slc, profile))
        return tuple(bundles)

    def normalize_slice(
        self,
        slc: MicroBatchSlice,
        profile: ScaleCalibrationProfile,
    ) -> NormalizedSliceBundle:
        if slc.rule_version != profile.rule_version:
            raise ValueError(
                f"rule version mismatch between slice ({slc.rule_version}) "
                f"and profile ({profile.rule_version})"
            )
        normalized_items = tuple(
            self._transform_record(rec, profile) for rec in slc.records
        )
        return NormalizedSliceBundle(
            slice_index=slc.slice_index,
            rule_version=profile.rule_version,
            profile=profile,
            items=normalized_items,
        )

    def compute_cohort_moments(
        self,
        field_name: str,
        values: Sequence[float],
    ) -> CohortMomentReport:
        """大偏移与极端尺度稳定的二阶矩计算，避免大数相减精度坍塌与溢出。"""
        clean = [float(v) for v in values if math.isfinite(v)]
        n = len(clean)
        if n == 0:
            return CohortMomentReport(
                field_name=field_name,
                count=0,
                mean=0.0,
                variance=0.0,
                std_dev=1.0,
                zero_variance_guarded=True,
                extreme_scale_rescaled=False,
            )

        # 使用最小绝对值基准或首元素锚点平移，先消去超大直流偏置
        sorted_vals = sorted(clean)
        anchor = sorted_vals[n // 2]
        deltas = [v - anchor for v in sorted_vals]

        max_abs_delta = max((abs(d) for d in deltas), default=0.0)
        rescaled = False
        if max_abs_delta == 0.0:
            return CohortMomentReport(
                field_name=field_name,
                count=n,
                mean=anchor,
                variance=0.0,
                std_dev=1.0,
                zero_variance_guarded=True,
                extreme_scale_rescaled=False,
            )

        if max_abs_delta > EXTREME_HIGH_THRESHOLD or max_abs_delta < EXTREME_LOW_THRESHOLD:
            rescaled = True
            unit = max_abs_delta
            scaled_deltas = [d / unit for d in deltas]
        else:
            unit = 1.0
            scaled_deltas = deltas

        mean_scaled_delta = math.fsum(scaled_deltas) / n
        centered = [d - mean_scaled_delta for d in scaled_deltas]
        sum_sq = math.fsum(c * c for c in centered)
        var_scaled = max(0.0, sum_sq / n)
        std_scaled = math.sqrt(var_scaled)

        mean_val = anchor + mean_scaled_delta * unit
        std_val = std_scaled * unit
        if rescaled:
            # 防止 unit*unit 在 1e120 尺度上溢出为 inf
            var_val = float("inf") if unit > 1e150 else (std_val * std_val)
        else:
            var_val = var_scaled

        guarded = False
        if not math.isfinite(std_val) or std_val <= SCALE_FLOOR:
            guarded = True
            std_val = 1.0
        return CohortMomentReport(
            field_name=field_name,
            count=n,
            mean=mean_val,
            variance=var_val if math.isfinite(var_val) else 0.0,
            std_dev=std_val,
            zero_variance_guarded=guarded,
            extreme_scale_rescaled=rescaled,
        )

    def safe_standardize_vector(
        self,
        values: Sequence[float],
        center: float,
        scale: float,
    ) -> tuple[float, ...]:
        """对任意尺度与零方差标度执行安全平移缩放。"""
        effective_scale = scale if (math.isfinite(scale) and abs(scale) > SCALE_FLOOR) else 1.0
        result: list[float] = []
        for raw in values:
            delta = float(raw) - center
            z = self._bounded_ratio(delta, effective_scale)
            result.append(z)
        return tuple(result)

    def _transform_record(
        self,
        rec: DipSampleRecord,
        profile: ScaleCalibrationProfile,
    ) -> NormalizedDipFeature:
        raw_vec = rec.raw_vector()
        scaled_list: list[float] = []
        for idx, raw_val in enumerate(raw_vec):
            delta = raw_val - profile.centers[idx]
            z = self._bounded_ratio(delta, profile.scales[idx])
            scaled_list.append(z)

        centered_peel = self._bounded_ratio(
            rec.peel_force_n - profile.min_safe_peel_n,
            PEEL_SPAN_DIVISOR,
        )
        return NormalizedDipFeature(
            sample_id=rec.sample_id,
            roll_id=rec.roll_id,
            oven_id=rec.oven_id,
            cord_grade=rec.cord_grade,
            rule_version=profile.rule_version,
            scaled_features=(
                scaled_list[0],
                scaled_list[1],
                scaled_list[2],
                scaled_list[3],
            ),
            raw_peel_n=rec.peel_force_n,
            centered_peel_target=centered_peel,
            sample_weight=1.0,
        )

    @staticmethod
    def _profile_from_rule(rule: DipRuleRevision) -> ScaleCalibrationProfile:
        centers: list[float] = []
        scales: list[float] = []
        guarded: list[str] = []
        for fname in FEATURE_KEYS:
            c, s = rule.anchor_pair(fname)
            if not math.isfinite(s) or abs(s) <= SCALE_FLOOR:
                guarded.append(fname)
                s = 1.0
            centers.append(c)
            scales.append(abs(s))
        return ScaleCalibrationProfile(
            rule_version=rule.rule_version,
            centers=(centers[0], centers[1], centers[2], centers[3]),
            scales=(scales[0], scales[1], scales[2], scales[3]),
            min_safe_peel_n=rule.min_safe_peel_n,
            zero_var_guarded_fields=tuple(guarded),
        )

    @staticmethod
    def _bounded_ratio(delta: float, scale: float) -> float:
        if not math.isfinite(delta) or not math.isfinite(scale) or abs(scale) <= SCALE_FLOOR:
            return 0.0
        # 针对极大或极小量级通过指数对齐除法避免中间溢出
        if abs(delta) > EXTREME_HIGH_THRESHOLD or abs(scale) < EXTREME_LOW_THRESHOLD:
            m_d, e_d = math.frexp(delta)
            m_s, e_s = math.frexp(scale)
            exp_diff = e_d - e_s
            if exp_diff > 100:
                return MAX_NORMALIZED_MAGNITUDE if (m_d * m_s) >= 0 else -MAX_NORMALIZED_MAGNITUDE
            if exp_diff < -100:
                return 0.0
            ratio = math.ldexp(m_d / m_s, exp_diff)
        else:
            ratio = delta / scale
        if ratio > MAX_NORMALIZED_MAGNITUDE:
            return MAX_NORMALIZED_MAGNITUDE
        if ratio < -MAX_NORMALIZED_MAGNITUDE:
            return -MAX_NORMALIZED_MAGNITUDE
        return ratio
