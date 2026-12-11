"""M5 脱层离群卷批降权隔离与高强帘布安全阈裁决服务。"""

from __future__ import annotations

import math
from typing import Sequence

from corddip_sync.oven_reduce.contracts import RollSummaryStats
from corddip_sync.peel_accum.contracts import AccumulatedStepResult
from corddip_sync.roll_ledger.contracts import DipRuleRevision, QuarantinedRollEntry
from corddip_sync.roll_ledger.service import RollLedgerStore

from .contracts import DelamGuardVerdict, RollGuardAssessment

MAD_SCALE_FACTOR = 1.4826
MIN_ROBUST_SPREAD = 2.0


class DelamGuardService:
    """检测剥离力脱层异常卷批并执行分级降权、隔离登记与高强帘布保护。"""

    def __init__(self, ledger: RollLedgerStore) -> None:
        self._ledger = ledger

    def evaluate_rolls(
        self,
        roll_summaries: Sequence[RollSummaryStats],
        rule_version: int,
        persist_quarantine: bool = True,
    ) -> DelamGuardVerdict:
        rule = self._ledger.fetch_rule_revision(rule_version)
        ordered = sorted(roll_summaries, key=lambda r: (r.oven_id, r.roll_id))
        if not ordered:
            return DelamGuardVerdict(
                rule_version=rule.rule_version,
                total_rolls=0,
                quarantined_rolls=(),
                downweighted_rolls=(),
                protected_high_tenacity_rolls=(),
                roll_weight_map={},
                assessments=(),
                batch_safe_to_release=True,
            )

        median_peel, spread = self._robust_location_scale([r.mean_peel_n for r in ordered])
        high_tenacity_set = set(rule.high_tenacity_codes)

        assessments: list[RollGuardAssessment] = []
        quarantined: list[str] = []
        downweighted: list[str] = []
        protected: list[str] = []
        weight_map: dict[str, float] = {}

        for summary in ordered:
            item = self._assess_single_roll(
                summary=summary,
                rule=rule,
                median_peel=median_peel,
                spread=spread,
                is_high_tenacity=summary.cord_grade in high_tenacity_set,
            )
            assessments.append(item)
            weight_map[item.roll_id] = item.assigned_weight

            if item.high_tenacity_protected:
                protected.append(item.roll_id)
            if item.disposition == "QUARANTINE":
                quarantined.append(item.roll_id)
                if persist_quarantine:
                    self._ledger.record_quarantine(
                        QuarantinedRollEntry(
                            roll_id=item.roll_id,
                            oven_id=item.oven_id,
                            rule_version=rule.rule_version,
                            reason=item.reason,
                            penalty_weight=0.0,
                            retracted=False,
                        )
                    )
            elif item.disposition == "DOWNWEIGHT":
                downweighted.append(item.roll_id)
                if persist_quarantine:
                    self._ledger.record_quarantine(
                        QuarantinedRollEntry(
                            roll_id=item.roll_id,
                            oven_id=item.oven_id,
                            rule_version=rule.rule_version,
                            reason=item.reason,
                            penalty_weight=item.assigned_weight,
                            retracted=False,
                        )
                    )

        batch_safe = len(quarantined) == 0
        return DelamGuardVerdict(
            rule_version=rule.rule_version,
            total_rolls=len(ordered),
            quarantined_rolls=tuple(quarantined),
            downweighted_rolls=tuple(downweighted),
            protected_high_tenacity_rolls=tuple(protected),
            roll_weight_map=weight_map,
            assessments=tuple(assessments),
            batch_safe_to_release=batch_safe,
        )

    def verify_post_step_safety(
        self,
        step_result: AccumulatedStepResult,
        verdict: DelamGuardVerdict,
    ) -> dict[str, object]:
        """结合模型更新步进与卷批风控结果输出最终放行结论。"""
        finite_weights = all(math.isfinite(w) for w in step_result.weights_after) and math.isfinite(
            step_result.bias_after
        )
        grad_bounded = math.isfinite(step_result.clipped_grad_l2)
        approved = finite_weights and grad_bounded and verdict.batch_safe_to_release
        return {
            "rule_version": step_result.rule_version,
            "checkpoint_id": step_result.checkpoint_id,
            "approved_for_production": approved,
            "finite_parameters": finite_weights,
            "quarantined_count": len(verdict.quarantined_rolls),
            "downweighted_count": len(verdict.downweighted_rolls),
            "protected_high_tenacity_count": len(verdict.protected_high_tenacity_rolls),
        }

    def retract_delaminated_roll(
        self,
        roll_id: str,
        rule_version: int,
        reason: str = "late_delamination_alert",
    ) -> bool:
        """迟到脱层质检报警到达后，通过账本撤回对应卷批并失效旧检查点。"""
        return self._ledger.retract_roll_shard(roll_id=roll_id, rule_version=rule_version, reason=reason)

    @staticmethod
    def _assess_single_roll(
        summary: RollSummaryStats,
        rule: DipRuleRevision,
        median_peel: float,
        spread: float,
        is_high_tenacity: bool,
    ) -> RollGuardAssessment:
        # 仅在剥离力显著低于中位值或低于安全阈时判定脱层风险；高于中位值属于高粘合优质卷
        drop_from_median = max(0.0, median_peel - summary.mean_peel_n)
        z_drop = drop_from_median / spread
        above_safe = summary.min_peel_n >= rule.min_safe_peel_n

        # 高强帘布(如 NY66-1890D2)剥离力明显高于常规品种，需防止双向离群误杀
        if is_high_tenacity and summary.mean_peel_n >= median_peel and above_safe:
            return RollGuardAssessment(
                roll_id=summary.roll_id,
                oven_id=summary.oven_id,
                cord_grade=summary.cord_grade,
                mean_peel_n=summary.mean_peel_n,
                min_peel_n=summary.min_peel_n,
                robust_z_drop=0.0,
                assigned_weight=1.0,
                disposition="KEEP",
                high_tenacity_protected=True,
                reason="high_tenacity_superior_adhesion_preserved",
            )

        severe_peel_breach = summary.min_peel_n < rule.min_safe_peel_n * 0.85
        if severe_peel_breach or (not above_safe and z_drop >= rule.delam_z_threshold):
            return RollGuardAssessment(
                roll_id=summary.roll_id,
                oven_id=summary.oven_id,
                cord_grade=summary.cord_grade,
                mean_peel_n=summary.mean_peel_n,
                min_peel_n=summary.min_peel_n,
                robust_z_drop=z_drop,
                assigned_weight=0.0,
                disposition="QUARANTINE",
                high_tenacity_protected=False,
                reason=f"delamination_below_safe_threshold(min={summary.min_peel_n:.2f}N,z={z_drop:.2f})",
            )

        if (not above_safe) or z_drop >= rule.delam_z_threshold * 0.75:
            penalty = max(0.15, 1.0 / (1.0 + z_drop))
            return RollGuardAssessment(
                roll_id=summary.roll_id,
                oven_id=summary.oven_id,
                cord_grade=summary.cord_grade,
                mean_peel_n=summary.mean_peel_n,
                min_peel_n=summary.min_peel_n,
                robust_z_drop=z_drop,
                assigned_weight=round(penalty, 6),
                disposition="DOWNWEIGHT",
                high_tenacity_protected=False,
                reason=f"borderline_adhesion_downweighted(z={z_drop:.2f})",
            )

        return RollGuardAssessment(
            roll_id=summary.roll_id,
            oven_id=summary.oven_id,
            cord_grade=summary.cord_grade,
            mean_peel_n=summary.mean_peel_n,
            min_peel_n=summary.min_peel_n,
            robust_z_drop=z_drop,
            assigned_weight=1.0,
            disposition="KEEP",
            high_tenacity_protected=is_high_tenacity,
            reason="within_adhesion_spec",
        )

    @staticmethod
    def _robust_location_scale(values: Sequence[float]) -> tuple[float, float]:
        ordered = sorted(float(v) for v in values)
        n = len(ordered)
        mid = n // 2
        median = ordered[mid] if n % 2 == 1 else 0.5 * (ordered[mid - 1] + ordered[mid])
        abs_devs = sorted(abs(v - median) for v in ordered)
        mad = abs_devs[mid] if n % 2 == 1 else 0.5 * (abs_devs[mid - 1] + abs_devs[mid])
        spread = max(MIN_ROBUST_SPREAD, mad * MAD_SCALE_FACTOR)
        return (median, spread)
