"""顶层编排管线：串联 M6 账本与 M1-M5/M7 执行完整浸胶微批训练与对账。"""

from __future__ import annotations

import json
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Mapping, Sequence

from corddip_sync.adhesion_audit.service import AdhesionAuditService
from corddip_sync.delam_guard.service import DelamGuardService
from corddip_sync.fabric_intake.service import FabricIntakeService
from corddip_sync.latex_norm.service import LatexNormService
from corddip_sync.oven_reduce.service import OvenReduceService
from corddip_sync.peel_accum.service import PeelAccumService
from corddip_sync.roll_ledger.contracts import BatchPayloadMismatch, DipRuleRevision
from corddip_sync.roll_ledger.service import RollLedgerStore


def default_data_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "data"


class CordDipPipeline:
    """编排尼龙帘子布浸胶采样接入、版本化缩放、精确归约、脱层隔离与检查点提交。"""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        policy_path: str | Path | None = None,
    ) -> None:
        self.ledger = RollLedgerStore(db_path=db_path)
        self.intake = FabricIntakeService(self.ledger)
        self.norm = LatexNormService(self.ledger)
        self.reducer = OvenReduceService()
        self.accum = PeelAccumService(self.ledger)
        self.guard = DelamGuardService(self.ledger)
        self.audit = AdhesionAuditService(
            ledger=self.ledger,
            intake=self.intake,
            norm=self.norm,
            reducer=self.reducer,
            accum=self.accum,
        )
        if policy_path is not None:
            self.ledger.load_policy_file(policy_path)
        else:
            candidate = default_data_dir() / "corddip_policy.json"
            if candidate.is_file():
                self.ledger.load_policy_file(candidate)
        # 同一规则版本的提交串行化：并发微批共享单一 WAL 账本时，写入段内的
        # 读-改-写必须原子，否则会互相覆盖 lock_rev 并抛出冲突。
        self._commit_locks: dict[int, threading.Lock] = {}
        self._commit_locks_guard = threading.Lock()

    def _commit_lock(self, rule_version: int) -> threading.Lock:
        with self._commit_locks_guard:
            lock = self._commit_locks.get(rule_version)
            if lock is None:
                lock = threading.Lock()
                self._commit_locks[rule_version] = lock
            return lock

    def close(self) -> None:
        self.ledger.close()

    def register_rule(self, rule: DipRuleRevision) -> DipRuleRevision:
        stored = self.ledger.upsert_rule_revision(rule)
        self.accum.ensure_version_epoch(stored.rule_version)
        return stored

    def run_batch(
        self,
        batch_id: str,
        raw_records: Sequence[Mapping[str, object]],
        rule_version: int | None = None,
        micro_batch_size: int = 3,
        apply_guard_weights: bool = True,
        expected_lock_rev: int | None = None,
    ) -> dict[str, object]:
        rule = self.ledger.fetch_rule_revision(rule_version)
        self.accum.ensure_version_epoch(rule.rule_version)
        record_list = [dict(r) for r in raw_records]
        payload_hash = self.ledger.compute_payload_hash(record_list, rule.rule_version)

        # 幂等判定：同一 batch_id 的载荷指纹已确定，先于任何计算与落盘做出裁决。
        existing = self.ledger.lookup_replay(batch_id)
        if existing is not None:
            if existing.payload_hash != payload_hash:
                # 同批换料：拒收，不触碰账本、不推进参数，旧回执与旧检查点原样保留。
                self.accum.reset_buffer(rule.rule_version)
                raise BatchPayloadMismatch(
                    batch_id=batch_id,
                    stored_payload_hash=existing.payload_hash,
                    incoming_payload_hash=payload_hash,
                )
            # 重试仅补接缝空位或打乱顺序：直接回放原回执，不重复累加梯度。
            ckpt = self.ledger.fetch_checkpoint_by_id(existing.checkpoint_id)
            if ckpt is not None:
                self.accum.reset_buffer(rule.rule_version)
                return {
                    "batch_id": batch_id,
                    "rule_version": rule.rule_version,
                    "replayed_from_receipt": True,
                    "checkpoint_id": ckpt.checkpoint_id,
                    "lock_rev": ckpt.lock_rev,
                    "step_count": ckpt.step_count,
                    "weights_after": list(ckpt.weights),
                    "bias_after": ckpt.bias,
                }

        envelope = self.intake.ingest_batch(
            batch_id=batch_id,
            raw_records=record_list,
            rule_version=rule.rule_version,
            micro_batch_size=micro_batch_size,
        )
        bundles = self.norm.normalize_envelope(envelope)

        # 同一规则版本内串行化「读最新参数 -> 归约 -> 提交」，避免并发微批
        # 各自基于同一旧 lock_rev 提交而互相冲突或丢失更新。
        with self._commit_lock(rule.rule_version):
            state = self.accum.load_model_state(rule.rule_version)
            # 持锁后再次确认：并发的同批换料可能在上方幂等判定之后才落盘。
            existing = self.ledger.lookup_replay(batch_id)
            if existing is not None:
                if existing.payload_hash != payload_hash:
                    self.accum.reset_buffer(rule.rule_version)
                    raise BatchPayloadMismatch(
                        batch_id=batch_id,
                        stored_payload_hash=existing.payload_hash,
                        incoming_payload_hash=payload_hash,
                    )
                ckpt = self.ledger.fetch_checkpoint_by_id(existing.checkpoint_id)
                if ckpt is not None:
                    self.accum.reset_buffer(rule.rule_version)
                    return {
                        "batch_id": batch_id,
                        "rule_version": rule.rule_version,
                        "replayed_from_receipt": True,
                        "checkpoint_id": ckpt.checkpoint_id,
                        "lock_rev": ckpt.lock_rev,
                        "step_count": ckpt.step_count,
                        "weights_after": list(ckpt.weights),
                        "bias_after": ckpt.bias,
                    }

            # 第一遍归约生成卷批摘要，由 M5 脱层风控输出降权/隔离映射
            initial_reduction = self.reducer.reduce_bundles(bundles, state.weights, state.bias)
            verdict = self.guard.evaluate_rolls(
                roll_summaries=initial_reduction.roll_summaries,
                rule_version=rule.rule_version,
                persist_quarantine=True,
            )
            weight_overrides = verdict.roll_weight_map if apply_guard_weights else None

            # 第二遍按切片逐批归约并在 M4 中累积，保证微批与全批严格等价
            self.accum.reset_buffer(rule.rule_version)
            for bundle in bundles:
                slice_red = self.reducer.reduce_bundles(
                    bundles=[bundle],
                    model_weights=state.weights,
                    model_bias=state.bias,
                    roll_weight_overrides=weight_overrides,
                )
                self.accum.accumulate_reduction(slice_red, strict_version=True)

            lock_expect = state.lock_rev if expected_lock_rev is None else expected_lock_rev
            step = self.accum.apply_accumulated_step(
                batch_id=batch_id,
                payload_hash=payload_hash,
                rule_version=rule.rule_version,
                commit_to_ledger=True,
                expected_lock_rev=lock_expect,
                model_state=state,
            )

        safety = self.guard.verify_post_step_safety(step, verdict)
        recon = self.audit.reconcile_batch(envelope, step, verdict)

        return {
            "batch_id": batch_id,
            "rule_version": rule.rule_version,
            "replayed_from_receipt": step.replayed_from_receipt,
            "checkpoint_id": step.checkpoint_id,
            "lock_rev": step.lock_rev,
            "step_count": step.step_count,
            "intake_stats": asdict(envelope.stats),
            "step": asdict(step),
            "guard": {
                "quarantined_rolls": list(verdict.quarantined_rolls),
                "downweighted_rolls": list(verdict.downweighted_rolls),
                "protected_high_tenacity_rolls": list(verdict.protected_high_tenacity_rolls),
                "batch_safe_to_release": verdict.batch_safe_to_release,
            },
            "safety": safety,
            "reconciliation": asdict(recon),
        }

    def run_parity_audit(
        self,
        raw_records: Sequence[Mapping[str, object]],
        rule_version: int | None = None,
    ) -> dict[str, object]:
        rule = self.ledger.fetch_rule_revision(rule_version)
        report = self.audit.run_five_mode_parity(raw_records, rule.rule_version)
        return asdict(report)

    def retract_roll(
        self,
        roll_id: str,
        rule_version: int | None = None,
        reason: str = "late_delamination_retraction",
    ) -> dict[str, object]:
        rule = self.ledger.fetch_rule_revision(rule_version)
        # 撤回会批量失效该版本检查点；与提交串行化，避免「失效旧检查点」与
        # 「并发新提交」交错导致回执指向已被撤回的基线。
        with self._commit_lock(rule.rule_version):
            ok = self.guard.retract_delaminated_roll(roll_id, rule.rule_version, reason=reason)
            self.accum.invalidate_all_buffers(rule.rule_version)
        return {
            "roll_id": roll_id,
            "rule_version": rule.rule_version,
            "retracted": ok,
            "reason": reason,
        }

    def ledger_status(self, rule_version: int | None = None) -> dict[str, object]:
        rule = self.ledger.fetch_rule_revision(rule_version)
        ckpt = self.ledger.latest_checkpoint(rule.rule_version)
        quarantined = self.ledger.list_quarantined(rule.rule_version)
        journal = self.ledger.list_journal(limit=10)
        return {
            "rule_version": rule.rule_version,
            "policy_id": rule.policy_id,
            "watermark_ts": rule.watermark_ts,
            "latest_checkpoint": None if ckpt is None else asdict(ckpt),
            "quarantined_rolls": [asdict(q) for q in quarantined],
            "recent_journal_count": len(journal),
        }

    def load_sample_batch(self, batch_path: str | Path | None = None) -> dict[str, object]:
        target = Path(batch_path) if batch_path else default_data_dir() / "corddip_batches.json"
        return json.loads(target.read_text(encoding="utf-8"))
