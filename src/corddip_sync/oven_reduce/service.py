"""M3 多烘箱分片定指数尾数对齐整数累加与规范键归约服务。"""

from __future__ import annotations

import hashlib
import math
from typing import Iterable, Mapping, Sequence

from corddip_sync.latex_norm.contracts import NormalizedDipFeature, NormalizedSliceBundle

from .contracts import MergedOvenReduction, OvenGradientShard, RollSummaryStats

MANTISSA_BITS = 53
MAX_EXPONENT_SPAN = 1024
HUBER_DELTA = 1.5


class FixedExponentAccumulator:
    """基于 IEEE-754 尾数拆解与共享指数对齐的精确整数累加器。

    任意顺序输入相同的有限浮点数集合，归约后的整数量级之和完全一致，
    从根源消除多烘箱并行重排与不同微批划分引起的浮点舍入漂移。
    """

    def __init__(self) -> None:
        self._terms: list[tuple[int, int]] = []  # (int_mantissa, bit_exp)

    def add(self, value: float) -> None:
        val = float(value)
        if not math.isfinite(val) or val == 0.0:
            return
        mant, exp = math.frexp(val)
        int_m = int(math.ldexp(mant, MANTISSA_BITS))
        bit_exp = exp - MANTISSA_BITS
        self._terms.append((int_m, bit_exp))

    def extend(self, values: Iterable[float]) -> None:
        for v in values:
            self.add(v)

    def finalize(self) -> float:
        if not self._terms:
            return 0.0
        max_exp = max(bit_exp for _, bit_exp in self._terms)
        min_exp = min(bit_exp for _, bit_exp in self._terms)
        base_exp = max(min_exp, max_exp - MAX_EXPONENT_SPAN)

        aligned_total = 0
        for int_m, bit_exp in self._terms:
            shift = bit_exp - base_exp
            if shift >= 0:
                aligned_total += int_m << shift
            else:
                # 低于对齐窗口底线的极小量按符号截断归零，防止大跨度内存膨胀
                continue

        if aligned_total == 0:
            return 0.0
        sign = -1.0 if aligned_total < 0 else 1.0
        mag = abs(aligned_total)
        bits = mag.bit_length()
        if bits > 1000:
            drop = bits - 1000
            mag >>= drop
            base_exp += drop
        return sign * math.ldexp(float(mag), base_exp)

    @classmethod
    def sum_exact(cls, values: Iterable[float]) -> float:
        acc = cls()
        acc.extend(values)
        return acc.finalize()


class OvenReduceService:
    """按烘箱与卷号规范键排序，对微批样本梯度执行顺序无关的精确归约。"""

    def reduce_bundles(
        self,
        bundles: Sequence[NormalizedSliceBundle],
        model_weights: tuple[float, float, float, float],
        model_bias: float,
        roll_weight_overrides: Mapping[str, float] | None = None,
    ) -> MergedOvenReduction:
        all_items: list[NormalizedDipFeature] = []
        rule_version = 1
        for bundle in bundles:
            rule_version = bundle.rule_version
            all_items.extend(bundle.items)

        all_items.sort(key=lambda item: item.canonical_key())
        overrides = roll_weight_overrides or {}

        oven_buckets: dict[str, list[NormalizedDipFeature]] = {}
        roll_buckets: dict[tuple[str, str, str], list[tuple[NormalizedDipFeature, float]]] = {}

        for item in all_items:
            oven_buckets.setdefault(item.oven_id, []).append(item)

        shards: list[OvenGradientShard] = []
        for oven_id in sorted(oven_buckets):
            shard, roll_rows = self._reduce_single_oven(
                oven_id=oven_id,
                rule_version=rule_version,
                items=oven_buckets[oven_id],
                model_weights=model_weights,
                model_bias=model_bias,
                overrides=overrides,
            )
            shards.append(shard)
            for key, pair in roll_rows:
                roll_buckets.setdefault(key, []).append(pair)

        return self.merge_shards(
            rule_version=rule_version,
            shards=shards,
            roll_buckets=roll_buckets,
        )

    def merge_shards(
        self,
        rule_version: int,
        shards: Sequence[OvenGradientShard],
        roll_buckets: Mapping[
            tuple[str, str, str],
            list[tuple[NormalizedDipFeature, float]],
        ] | None = None,
    ) -> MergedOvenReduction:
        ordered_shards = sorted(shards, key=lambda s: s.oven_id)
        total_samples = sum(s.sample_count for s in ordered_shards)
        total_weight = FixedExponentAccumulator.sum_exact(s.weight_sum for s in ordered_shards)

        grad_sums = [
            FixedExponentAccumulator.sum_exact(s.grad_weights_sum[idx] for s in ordered_shards)
            for idx in range(4)
        ]
        bias_sum = FixedExponentAccumulator.sum_exact(s.grad_bias_sum for s in ordered_shards)
        loss_sum = FixedExponentAccumulator.sum_exact(s.loss_sum for s in ordered_shards)

        denom = total_weight if total_weight > 0.0 else 1.0
        mean_grad_w = (
            grad_sums[0] / denom,
            grad_sums[1] / denom,
            grad_sums[2] / denom,
            grad_sums[3] / denom,
        )
        mean_grad_b = bias_sum / denom
        mean_loss = loss_sum / denom

        roll_summaries = self._build_roll_summaries(roll_buckets or {})
        digest_src = "|".join(f"{s.oven_id}:{s.shard_digest}" for s in ordered_shards)
        canonical_digest = hashlib.sha256(
            f"v{rule_version}|{total_samples}|{digest_src}".encode("utf-8")
        ).hexdigest()[:20]

        return MergedOvenReduction(
            rule_version=rule_version,
            total_samples=total_samples,
            total_weight=total_weight,
            mean_grad_weights=mean_grad_w,
            mean_grad_bias=mean_grad_b,
            mean_loss=mean_loss,
            oven_shards=tuple(ordered_shards),
            roll_summaries=tuple(roll_summaries),
            canonical_digest=canonical_digest,
        )

    def _reduce_single_oven(
        self,
        oven_id: str,
        rule_version: int,
        items: Sequence[NormalizedDipFeature],
        model_weights: tuple[float, float, float, float],
        model_bias: float,
        overrides: Mapping[str, float],
    ) -> tuple[
        OvenGradientShard,
        list[tuple[tuple[str, str, str], tuple[NormalizedDipFeature, float]]],
    ]:
        ordered = sorted(items, key=lambda it: it.canonical_key())
        w_accs = [FixedExponentAccumulator() for _ in range(4)]
        b_acc = FixedExponentAccumulator()
        loss_acc = FixedExponentAccumulator()
        weight_acc = FixedExponentAccumulator()

        roll_rows: list[tuple[tuple[str, str, str], tuple[NormalizedDipFeature, float]]] = []
        roll_ids: set[str] = set()
        digest_parts: list[str] = []

        for item in ordered:
            eff_weight = float(overrides.get(item.roll_id, item.sample_weight))
            if eff_weight <= 0.0:
                continue
            pred = FixedExponentAccumulator.sum_exact(
                [model_weights[i] * item.scaled_features[i] for i in range(4)] + [model_bias]
            )
            residual = pred - item.centered_peel_target
            loss_val, d_res = self._huber_loss_and_grad(residual)
            weighted_d = eff_weight * d_res
            for idx in range(4):
                w_accs[idx].add(weighted_d * item.scaled_features[idx])
            b_acc.add(weighted_d)
            loss_acc.add(eff_weight * loss_val)
            weight_acc.add(eff_weight)

            roll_ids.add(item.roll_id)
            roll_rows.append(((item.oven_id, item.roll_id, item.cord_grade), (item, residual)))
            digest_parts.append(item.sample_id)

        shard_digest = hashlib.sha256(
            f"{oven_id}:{rule_version}:{','.join(digest_parts)}".encode("utf-8")
        ).hexdigest()[:16]

        shard = OvenGradientShard(
            oven_id=oven_id,
            rule_version=rule_version,
            sample_count=len(roll_rows),
            weight_sum=weight_acc.finalize(),
            grad_weights_sum=(
                w_accs[0].finalize(),
                w_accs[1].finalize(),
                w_accs[2].finalize(),
                w_accs[3].finalize(),
            ),
            grad_bias_sum=b_acc.finalize(),
            loss_sum=loss_acc.finalize(),
            roll_ids=tuple(sorted(roll_ids)),
            shard_digest=shard_digest,
        )
        return shard, roll_rows

    @staticmethod
    def _huber_loss_and_grad(residual: float) -> tuple[float, float]:
        abs_r = abs(residual)
        if abs_r <= HUBER_DELTA:
            return (0.5 * residual * residual, residual)
        loss = HUBER_DELTA * (abs_r - 0.5 * HUBER_DELTA)
        grad = HUBER_DELTA if residual > 0 else -HUBER_DELTA
        return (loss, grad)

    @staticmethod
    def _build_roll_summaries(
        roll_buckets: Mapping[
            tuple[str, str, str],
            list[tuple[NormalizedDipFeature, float]],
        ],
    ) -> list[RollSummaryStats]:
        summaries: list[RollSummaryStats] = []
        for oven_id, roll_id, cord_grade in sorted(roll_buckets):
            rows = roll_buckets[(oven_id, roll_id, cord_grade)]
            if not rows:
                continue
            count = len(rows)
            peel_sum = FixedExponentAccumulator.sum_exact(feat.raw_peel_n for feat, _ in rows)
            min_peel = min(feat.raw_peel_n for feat, _ in rows)
            res_sum = FixedExponentAccumulator.sum_exact(res for _, res in rows)
            summaries.append(
                RollSummaryStats(
                    roll_id=roll_id,
                    oven_id=oven_id,
                    cord_grade=cord_grade,
                    sample_count=count,
                    mean_peel_n=peel_sum / count,
                    min_peel_n=min_peel,
                    mean_residual=res_sum / count,
                )
            )
        return summaries
