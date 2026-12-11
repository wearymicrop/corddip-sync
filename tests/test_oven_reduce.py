"""M3 oven_reduce 模块单元测试：定指数尾数对齐整数累加、乱序不变性与分片合并。"""

from __future__ import annotations

import random
import unittest

from corddip_sync.latex_norm.contracts import (
    NormalizedDipFeature,
    NormalizedSliceBundle,
    ScaleCalibrationProfile,
)
from corddip_sync.oven_reduce.service import FixedExponentAccumulator, OvenReduceService


def _profile() -> ScaleCalibrationProfile:
    return ScaleCalibrationProfile(
        rule_version=1,
        centers=(19.5, 142.0, 218.0, 48.0),
        scales=(1.25, 18.0, 6.5, 5.0),
        min_safe_peel_n=112.0,
    )


def _feat(sid: str, roll: str, oven: str, vec: tuple[float, float, float, float], peel: float) -> NormalizedDipFeature:
    return NormalizedDipFeature(
        sample_id=sid,
        roll_id=roll,
        oven_id=oven,
        cord_grade="NY66-1400D2",
        rule_version=1,
        scaled_features=vec,
        raw_peel_n=peel,
        centered_peel_target=(peel - 112.0) / 25.0,
    )


class TestOvenReduceService(unittest.TestCase):
    def test_fixed_exponent_accumulator_exact_cancellation_under_permutations(self) -> None:
        base = [1e16, 1.0, -1e16, 0.25, 0.75, -0.5]
        expected = 1.5
        rng = random.Random(42)
        for _ in range(12):
            trial = list(base)
            rng.shuffle(trial)
            self.assertEqual(FixedExponentAccumulator.sum_exact(trial), expected)

    def test_fixed_exponent_accumulator_handles_extreme_magnitudes(self) -> None:
        huge = FixedExponentAccumulator.sum_exact([1e120, 2e120, -3e120, 5e119])
        self.assertAlmostEqual(huge / 1e119, 5.0, places=9)
        tiny = FixedExponentAccumulator.sum_exact([1e-120, 2e-120, 3e-120])
        self.assertAlmostEqual(tiny / 1e-120, 6.0, places=9)

    def test_multi_oven_reduction_is_order_invariant_across_shuffles(self) -> None:
        reducer = OvenReduceService()
        items = [
            _feat("S1", "R1", "OVEN-1", (0.2, -0.3, 0.5, 0.1), 132.0),
            _feat("S2", "R2", "OVEN-2", (-0.4, 0.6, -0.1, 0.3), 128.0),
            _feat("S3", "R3", "OVEN-3", (0.7, 0.2, 0.4, -0.5), 139.0),
            _feat("S4", "R1", "OVEN-1", (-0.1, 0.4, 0.2, 0.8), 134.5),
        ]
        w = (0.35, 0.25, 0.20, 0.15)
        b_forward = NormalizedSliceBundle(0, 1, _profile(), tuple(items))
        b_reverse = NormalizedSliceBundle(0, 1, _profile(), tuple(reversed(items)))

        r1 = reducer.reduce_bundles([b_forward], w, 0.1)
        r2 = reducer.reduce_bundles([b_reverse], w, 0.1)
        self.assertEqual(r1.mean_grad_weights, r2.mean_grad_weights)
        self.assertEqual(r1.mean_grad_bias, r2.mean_grad_bias)
        self.assertEqual(r1.mean_loss, r2.mean_loss)
        self.assertEqual(r1.canonical_digest, r2.canonical_digest)

    def test_merge_shards_matches_single_pass_reduction(self) -> None:
        reducer = OvenReduceService()
        items = [
            _feat("S1", "R1", "OVEN-1", (0.5, 0.1, -0.2, 0.3), 131.0),
            _feat("S2", "R2", "OVEN-2", (-0.3, 0.7, 0.4, -0.1), 136.0),
            _feat("S3", "R3", "OVEN-3", (0.2, -0.5, 0.6, 0.2), 125.0),
        ]
        w = (0.3, 0.2, 0.1, 0.1)
        full = reducer.reduce_bundles([NormalizedSliceBundle(0, 1, _profile(), tuple(items))], w, 0.05)
        reversed_shards = list(reversed(full.oven_shards))
        remerged = reducer.merge_shards(1, reversed_shards)
        self.assertEqual(full.mean_grad_weights, remerged.mean_grad_weights)
        self.assertEqual(full.mean_grad_bias, remerged.mean_grad_bias)
        self.assertEqual(full.mean_loss, remerged.mean_loss)

    def test_zero_weight_override_completely_removes_quarantined_roll(self) -> None:
        reducer = OvenReduceService()
        ok_item = _feat("S1", "R-OK", "OVEN-1", (0.3, 0.2, 0.1, 0.4), 135.0)
        bad_item = _feat("S2", "R-BAD", "OVEN-1", (9.0, -9.0, 8.0, -8.0), 70.0)
        w = (0.35, 0.25, 0.20, 0.15)
        without_bad = reducer.reduce_bundles([NormalizedSliceBundle(0, 1, _profile(), (ok_item,))], w, 0.1)
        masked_bad = reducer.reduce_bundles(
            [NormalizedSliceBundle(0, 1, _profile(), (ok_item, bad_item))],
            w,
            0.1,
            roll_weight_overrides={"R-BAD": 0.0},
        )
        self.assertEqual(without_bad.mean_grad_weights, masked_bad.mean_grad_weights)
        self.assertEqual(masked_bad.total_samples, 1)

    def test_huber_loss_bounds_extreme_residual_gradient(self) -> None:
        reducer = OvenReduceService()
        extreme = _feat("S-EXT", "R1", "OVEN-1", (1.0, 0.0, 0.0, 0.0), 300.0)
        res = reducer.reduce_bundles([NormalizedSliceBundle(0, 1, _profile(), (extreme,))], (0.0, 0.0, 0.0, 0.0), 0.0)
        self.assertAlmostEqual(abs(res.mean_grad_bias), 1.5, places=9)

    def test_roll_summaries_group_by_oven_and_roll_canonically(self) -> None:
        reducer = OvenReduceService()
        items = [
            _feat("S2", "R2", "OVEN-2", (0.1, 0.1, 0.1, 0.1), 120.0),
            _feat("S1", "R1", "OVEN-1", (0.1, 0.1, 0.1, 0.1), 140.0),
            _feat("S3", "R1", "OVEN-1", (0.1, 0.1, 0.1, 0.1), 130.0),
        ]
        out = reducer.reduce_bundles([NormalizedSliceBundle(0, 1, _profile(), tuple(items))], (0.1, 0.1, 0.1, 0.1), 0.0)
        self.assertEqual([s.roll_id for s in out.roll_summaries], ["R1", "R2"])
        self.assertAlmostEqual(out.roll_summaries[0].mean_peel_n, 135.0, places=9)
        self.assertAlmostEqual(out.roll_summaries[0].min_peel_n, 130.0, places=9)


if __name__ == "__main__":
    unittest.main()
