"""M4 粘合剥离力预测模型微批梯度累积、确定性裁剪与版本代次隔离服务。"""

from __future__ import annotations

import hashlib
import math
import threading
from contextlib import contextmanager
from typing import Iterator, Sequence

from corddip_sync.oven_reduce.contracts import MergedOvenReduction
from corddip_sync.oven_reduce.service import FixedExponentAccumulator
from corddip_sync.roll_ledger.contracts import DipRuleRevision, RollCheckpoint
from corddip_sync.roll_ledger.service import RollLedgerStore

from .contracts import (
    AccumulatedStepResult,
    GradientBufferSnapshot,
    PeelModelState,
    VersionMismatchError,
)

DEFAULT_INITIAL_WEIGHTS = (0.35, 0.25, 0.20, 0.15)
DEFAULT_INITIAL_BIAS = 0.10


class _GradientBuffer:
    """单个累积作用域的精确梯度缓冲，绑定规则版本与账本代次。"""

    __slots__ = (
        "version",
        "epoch",
        "pending_samples",
        "weight_acc",
        "grad_w_accs",
        "grad_b_acc",
        "loss_acc",
    )

    def __init__(self, version: int | None = None) -> None:
        self.version = version
        self.epoch = 0
        self.pending_samples = 0
        self.weight_acc = FixedExponentAccumulator()
        self.grad_w_accs = [FixedExponentAccumulator() for _ in range(4)]
        self.grad_b_acc = FixedExponentAccumulator()
        self.loss_acc = FixedExponentAccumulator()

    def clear(self, version: int | None, epoch: int) -> None:
        self.version = version
        self.epoch = epoch
        self.pending_samples = 0
        self.weight_acc = FixedExponentAccumulator()
        self.grad_w_accs = [FixedExponentAccumulator() for _ in range(4)]
        self.grad_b_acc = FixedExponentAccumulator()
        self.loss_acc = FixedExponentAccumulator()


class PeelAccumService:
    """维护版本绑定的微批梯度累积缓冲，支持确定性裁剪、幂等提交与冲突回滚。

    每个线程持有独立缓冲作用域：并发对账、五态试算与训练互不覆盖对方的
    半成品梯度。账本代次（规则切换、迟到撤回、冲突回滚）通过全局 epoch
    使所有线程的下一次访问自动作废旧缓冲，避免跨代次脏累积。
    """

    def __init__(
        self,
        ledger: RollLedgerStore,
        initial_weights: tuple[float, float, float, float] = DEFAULT_INITIAL_WEIGHTS,
        initial_bias: float = DEFAULT_INITIAL_BIAS,
    ) -> None:
        self._ledger = ledger
        self._initial_weights = initial_weights
        self._initial_bias = initial_bias
        self._local = threading.local()
        self._state_lock = threading.Lock()
        self._global_version: int | None = None
        self._global_epoch = 0

    def _buffer(self) -> _GradientBuffer:
        buf = getattr(self._local, "buffer", None)
        if buf is None:
            buf = _GradientBuffer(self._global_version)
            buf.epoch = self._global_epoch
            self._local.buffer = buf
        elif buf.epoch != self._global_epoch:
            buf.clear(self._global_version, self._global_epoch)
        return buf

    @contextmanager
    def _scratch_scope(self, rule_version: int) -> Iterator[None]:
        """在当前线程临时挂载一次性缓冲，退出后恢复原缓冲。

        试算路径（五态对拍等）据此完全隔离，既不销毁同线程正在累积的训练
        半成品，也不向共享作用域写入任何中间态。
        """
        saved = getattr(self._local, "buffer", None)
        scratch = _GradientBuffer(rule_version)
        scratch.epoch = self._global_epoch
        self._local.buffer = scratch
        try:
            yield
        finally:
            if saved is None:
                try:
                    del self._local.buffer
                except AttributeError:
                    pass
            else:
                self._local.buffer = saved

    def _bump_epoch(self, version: int | None) -> None:
        with self._state_lock:
            self._global_version = version
            self._global_epoch += 1
            epoch = self._global_epoch
        buf = getattr(self._local, "buffer", None)
        if buf is None:
            self._local.buffer = _GradientBuffer(version)
            self._local.buffer.epoch = epoch
        else:
            buf.clear(version, epoch)

    def load_model_state(self, rule_version: int) -> PeelModelState:
        ckpt = self._ledger.latest_checkpoint(rule_version)
        if ckpt is None:
            return PeelModelState(
                rule_version=rule_version,
                step_count=0,
                weights=self._initial_weights,
                bias=self._initial_bias,
                sample_total=0,
                lock_rev=0,
            )
        w = ckpt.weights
        return PeelModelState(
            rule_version=ckpt.rule_version,
            step_count=ckpt.step_count,
            weights=(w[0], w[1], w[2], w[3]),
            bias=ckpt.bias,
            sample_total=ckpt.sample_total,
            lock_rev=ckpt.lock_rev,
        )

    def reset_buffer(self, rule_version: int | None = None) -> None:
        """仅清空当前线程的待提交缓冲，不影响其他并发作用域。"""
        buf = self._buffer()
        buf.clear(rule_version if rule_version is not None else buf.version, buf.epoch)

    def invalidate_all_buffers(self, rule_version: int | None = None) -> None:
        """规则切换、迟到撤回或冲突后作废所有线程的旧代次缓冲。"""
        self._bump_epoch(rule_version)

    def ensure_version_epoch(self, rule_version: int) -> bool:
        """规则版本变更时强制清空旧代次梯度缓冲，防止跨版本脏累积。"""
        with self._state_lock:
            current = self._global_version
            if current is None:
                existing = getattr(self._local, "buffer", None)
                current = None if existing is None else existing.version
            changed = current is not None and current != rule_version
            self._global_version = rule_version
            if changed:
                self._global_epoch += 1
            epoch = self._global_epoch
        buf = getattr(self._local, "buffer", None)
        if buf is None:
            self._local.buffer = _GradientBuffer(rule_version)
            self._local.buffer.epoch = epoch
        elif buf.epoch != epoch:
            buf.clear(rule_version, epoch)
        else:
            buf.version = rule_version
        return changed

    def accumulate_reduction(
        self,
        reduction: MergedOvenReduction,
        strict_version: bool = True,
    ) -> GradientBufferSnapshot:
        buf = self._buffer()
        if buf.version is not None and buf.version != reduction.rule_version:
            if strict_version:
                raise VersionMismatchError(
                    f"accumulator locked to rule_version={buf.version}, "
                    f"got {reduction.rule_version}"
                )
            buf.clear(reduction.rule_version, buf.epoch)
        buf.version = reduction.rule_version

        for shard in sorted(reduction.oven_shards, key=lambda s: s.oven_id):
            if shard.sample_count <= 0 or shard.weight_sum <= 0.0:
                continue
            buf.pending_samples += shard.sample_count
            buf.weight_acc.add(shard.weight_sum)
            for idx in range(4):
                buf.grad_w_accs[idx].add(shard.grad_weights_sum[idx])
            buf.grad_b_acc.add(shard.grad_bias_sum)
            buf.loss_acc.add(shard.loss_sum)
        return self.buffer_snapshot()

    def buffer_snapshot(self) -> GradientBufferSnapshot:
        buf = self._buffer()
        return GradientBufferSnapshot(
            rule_version=buf.version or 0,
            pending_samples=buf.pending_samples,
            pending_weight=buf.weight_acc.finalize(),
            grad_weights_sum=(
                buf.grad_w_accs[0].finalize(),
                buf.grad_w_accs[1].finalize(),
                buf.grad_w_accs[2].finalize(),
                buf.grad_w_accs[3].finalize(),
            ),
            grad_bias_sum=buf.grad_b_acc.finalize(),
            loss_sum=buf.loss_acc.finalize(),
        )

    def apply_accumulated_step(
        self,
        batch_id: str,
        payload_hash: str,
        rule_version: int,
        commit_to_ledger: bool = True,
        expected_lock_rev: int | None = None,
        model_state: PeelModelState | None = None,
    ) -> AccumulatedStepResult:
        if commit_to_ledger:
            receipt = self._ledger.lookup_replay(batch_id)
            if receipt is not None and receipt.payload_hash == payload_hash:
                ckpt = self._ledger.fetch_checkpoint_by_id(receipt.checkpoint_id)
                if ckpt is not None:
                    self.reset_buffer(rule_version)
                    return self._receipt_result(ckpt)

        rule = self._ledger.fetch_rule_revision(rule_version)
        state = self.load_model_state(rule_version) if model_state is None else model_state
        snap = self.buffer_snapshot()
        if snap.rule_version not in (0, rule_version):
            raise VersionMismatchError(
                f"cannot apply buffer version={snap.rule_version} under rule_version={rule_version}"
            )

        result = self._compute_step_result(
            state=state,
            rule=rule,
            snap=snap,
            batch_id=batch_id,
            payload_hash=payload_hash,
        )

        if commit_to_ledger:
            lock_expect = state.lock_rev if expected_lock_rev is None else expected_lock_rev
            ckpt = RollCheckpoint(
                checkpoint_id=result.checkpoint_id,
                rule_version=rule_version,
                lock_rev=lock_expect,
                step_count=result.step_count,
                weights=result.weights_after,
                bias=result.bias_after,
                sample_total=state.sample_total + result.samples_applied,
                batch_digest=payload_hash,
                active=True,
            )
            try:
                stored = self._ledger.commit_checkpoint(
                    checkpoint=ckpt,
                    expected_lock_rev=lock_expect,
                    batch_id=batch_id,
                    payload_hash=payload_hash,
                )
            except Exception:
                # 写入冲突或异常时清空待提交脏缓冲，保证后续重放无残留污染
                self.reset_buffer(rule_version)
                raise
            result = AccumulatedStepResult(
                rule_version=result.rule_version, step_count=stored.step_count,
                checkpoint_id=stored.checkpoint_id, lock_rev=stored.lock_rev,
                samples_applied=result.samples_applied, mean_loss=result.mean_loss,
                raw_grad_l2=result.raw_grad_l2, clipped_grad_l2=result.clipped_grad_l2,
                was_clipped=result.was_clipped, clipped_grad_weights=result.clipped_grad_weights,
                clipped_grad_bias=result.clipped_grad_bias, weights_before=result.weights_before,
                weights_after=result.weights_after, bias_before=result.bias_before,
                bias_after=result.bias_after, replayed_from_receipt=False,
            )

        self.reset_buffer(rule_version)
        return result

    def accumulate_and_preview(
        self,
        reductions: Sequence[MergedOvenReduction],
        rule_version: int,
        batch_id: str,
        payload_hash: str,
        model_state: PeelModelState | None = None,
    ) -> AccumulatedStepResult:
        """无副作用试算多微批累积结果，用于五态等价对拍。

        ``model_state`` 固定时，试算完全基于该快照，不读取并发训练正在推进的
        最新检查点，从而保证对账结果可复现且不阻塞交班。整段试算运行在
        线程私有的临时缓冲中，绝不触碰同线程的训练半成品或跨线程累积状态。
        """
        with self._scratch_scope(rule_version):
            for red in reductions:
                self.accumulate_reduction(red, strict_version=True)
            return self.apply_accumulated_step(
                batch_id=batch_id,
                payload_hash=payload_hash,
                rule_version=rule_version,
                commit_to_ledger=False,
                model_state=model_state,
            )

    @staticmethod
    def _compute_step_result(
        state: PeelModelState,
        rule: DipRuleRevision,
        snap: GradientBufferSnapshot,
        batch_id: str,
        payload_hash: str,
    ) -> AccumulatedStepResult:
        if snap.pending_weight <= 0.0 or snap.pending_samples <= 0:
            ckpt_id = hashlib.sha256(
                f"noop:{rule.rule_version}:{state.step_count}:{batch_id}:{payload_hash}".encode("utf-8")
            ).hexdigest()[:16]
            return AccumulatedStepResult(
                rule_version=rule.rule_version,
                step_count=state.step_count,
                checkpoint_id=f"ckpt-{ckpt_id}",
                lock_rev=state.lock_rev,
                samples_applied=0,
                mean_loss=0.0,
                raw_grad_l2=0.0,
                clipped_grad_l2=0.0,
                was_clipped=False,
                clipped_grad_weights=(0.0, 0.0, 0.0, 0.0),
                clipped_grad_bias=0.0,
                weights_before=state.weights,
                weights_after=state.weights,
                bias_before=state.bias,
                bias_after=state.bias,
                replayed_from_receipt=False,
            )

        inv_w = 1.0 / snap.pending_weight
        mean_gw = tuple(g * inv_w for g in snap.grad_weights_sum)
        mean_gb = snap.grad_bias_sum * inv_w
        mean_loss = snap.loss_sum * inv_w

        raw_l2 = math.hypot(*mean_gw, mean_gb)
        clip_bound = max(1e-9, rule.gradient_clip_l2)
        if raw_l2 > clip_bound:
            scale = clip_bound / raw_l2
            clipped_gw = (
                mean_gw[0] * scale,
                mean_gw[1] * scale,
                mean_gw[2] * scale,
                mean_gw[3] * scale,
            )
            clipped_gb = mean_gb * scale
            clipped_l2 = math.hypot(*clipped_gw, clipped_gb)
            was_clipped = True
        else:
            clipped_gw = (mean_gw[0], mean_gw[1], mean_gw[2], mean_gw[3])
            clipped_gb = mean_gb
            clipped_l2 = raw_l2
            was_clipped = False

        lr = rule.learning_rate
        next_weights = (
            state.weights[0] - lr * clipped_gw[0],
            state.weights[1] - lr * clipped_gw[1],
            state.weights[2] - lr * clipped_gw[2],
            state.weights[3] - lr * clipped_gw[3],
        )
        next_bias = state.bias - lr * clipped_gb
        next_step = state.step_count + 1
        ckpt_digest = hashlib.sha256(
            f"v{rule.rule_version}:s{next_step}:{batch_id}:{payload_hash}".encode("utf-8")
        ).hexdigest()[:16]

        return AccumulatedStepResult(
            rule_version=rule.rule_version,
            step_count=next_step,
            checkpoint_id=f"ckpt-{ckpt_digest}",
            lock_rev=state.lock_rev,
            samples_applied=snap.pending_samples,
            mean_loss=mean_loss,
            raw_grad_l2=raw_l2,
            clipped_grad_l2=clipped_l2,
            was_clipped=was_clipped,
            clipped_grad_weights=clipped_gw,
            clipped_grad_bias=clipped_gb,
            weights_before=state.weights,
            weights_after=next_weights,
            bias_before=state.bias,
            bias_after=next_bias,
            replayed_from_receipt=False,
        )

    @staticmethod
    def _receipt_result(ckpt: RollCheckpoint) -> AccumulatedStepResult:
        w = (ckpt.weights[0], ckpt.weights[1], ckpt.weights[2], ckpt.weights[3])
        return AccumulatedStepResult(
            rule_version=ckpt.rule_version,
            step_count=ckpt.step_count,
            checkpoint_id=ckpt.checkpoint_id,
            lock_rev=ckpt.lock_rev,
            samples_applied=0,
            mean_loss=0.0,
            raw_grad_l2=0.0,
            clipped_grad_l2=0.0,
            was_clipped=False,
            clipped_grad_weights=(0.0, 0.0, 0.0, 0.0),
            clipped_grad_bias=0.0,
            weights_before=w,
            weights_after=w,
            bias_before=ckpt.bias,
            bias_after=ckpt.bias,
            replayed_from_receipt=True,
        )
