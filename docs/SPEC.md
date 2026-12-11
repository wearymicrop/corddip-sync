# 数据契约与状态流转规范（corddip_sync）

## 1. 核心数据契约

### 1.1 浸胶采样记录（`DipSampleRecord`）

| 字段 | 类型 | 约束与说明 |
|---|---|---|
| `sample_id` | `str` | 单条采样唯一标识，与 `oven_id`、`roll_id` 构成规范排序键 |
| `roll_id` | `str` | 帘布卷号，`ROLL-SPLICE` 前缀视为换卷填充占位 |
| `oven_id` | `str` | 热定型烘箱编号（如 `OVEN-1`、`OVEN-2`） |
| `cord_grade` | `str` | 帘布规格型号（如 `NY66-1400D2`、`NY66-1890D2`、`NY6-1260D2`） |
| `event_ts` | `int` | Unix 秒级时间戳；须落在 `[watermark_ts - lookback_window_sec, watermark_ts]` |
| `rfl_solids_pct` | `float` | RFL 胶液固含量（%），须有限值 |
| `stretch_tension_n` | `float` | 热定型牵伸张力（N），须有限值 |
| `oven_zone_temp_c` | `float` | 烘箱温区温度（°C），须有限值 |
| `dwell_time_sec` | `float` | 烘箱停留时长（s），须有限值 |
| `peel_force_n` | `float` | 实测粘合剥离力（N），须有限值 |
| `slot_mask` | `int` | `1` 表示有效采样，`0` 表示填充空槽位（零贡献剔除） |

### 1.2 规则版本配置（`DipRuleRevision`）

存储在 `dip_rule_revisions` 表中，字段包括 `rule_version`、`policy_id`、`watermark_ts`、`lookback_window_sec`、`feature_anchors`、`gradient_clip_l2`、`learning_rate`、`min_safe_peel_n`、`delam_z_threshold` 与 `high_tenacity_codes`。

### 1.3 参数检查点快照（`RollCheckpoint`）

存储在 `roll_checkpoints` 表中，包含 `checkpoint_id`、`rule_version`、`lock_rev`（乐观锁单调递增版本号）、`step_count`、`weights`（4 维回归权重）、`bias`、`sample_total`、`batch_digest` 与 `active` 标志位。

## 2. 状态机与事务流转

### 2.1 批次提交与幂等重放

1. 计算 `(rule_version, canonical_records)` 的 `payload_hash`。规范化规则如下：
   - 剔除 `slot_mask == 0` 的填充槽位，以及 `roll_id` 以 `ROLL-SPLICE` 开头或
     `sample_id` 以 `SPLICE-PAD` 开头的换卷接缝哨兵行；
   - 剩余记录按 `(oven_id, roll_id, sample_id)` 规范排序，并按键名排序序列化。
   因此「只补接缝空位」或「仅打乱上报顺序」的重试产生与首次提交**完全相同**的
   指纹，可稳定命中幂等回执。
2. 查询 `replay_tokens` 表：
   - 若 `batch_id` 已提交且 `payload_hash` 一致，直接返回原检查点，设置
     `replayed_from_receipt=True`，不重复累加梯度，回执与检查点均不被改写；
   - 若 `batch_id` 已提交但 `payload_hash` 不一致（同批换料），抛出
     `BatchPayloadMismatch`（`LedgerConflictError` 子类）拒收该批次：**不写账本、
     不推进参数、不覆盖旧回执**，HTTP 返回 `409 BATCH_PAYLOAD_MISMATCH` 并标注
     `receipt_preserved=true`。
3. 新批次经 `fabric_intake -> latex_norm -> oven_reduce -> delam_guard -> peel_accum`
   处理，使用 `expected_lock_rev` 发起原子写入。同一 `rule_version` 内的
   「读取最新参数 -> 归约 -> 提交」在进程内串行化，多烘箱/多卷次并发报批不会
   基于同一旧 `lock_rev` 互相冲突或丢失更新。
4. 若账本当前 `lock_rev` 与期望值不符，抛出 `LedgerConflictError` 并立即清空内存中的
   待提交梯度缓冲区，保证无脏状态残留。

### 2.1.1 并发对账与训练隔离

- 梯度累积缓冲按线程隔离；对账/试算在一次性临时缓冲中运行，既不读取训练正在
  推进的中间态，也不会清空或覆盖训练的半成品梯度。
- 对账固定于最近一次**已确认**检查点快照（`snapshot_lock_rev` / `snapshot_step_count`），
  五种运行形态全部基于同一参数基线试算，因此不等待后续补报回执即可返回，
  交班不会被阻塞；对账期间发生的后续提交以 `commits_after_snapshot` 单独计数，
  供交班判断是否需要再对一次，既不会漏报进展，也不会让结果在运行中漂移。
- 规则版本切换、迟到撤回与冲突回滚通过全局代次（epoch）作废所有线程的旧缓冲，
  防止跨代次脏累积。

### 2.2 脱层风控分级裁决

- `KEEP`（权重 `1.0`）：常规合格卷或高于中位剥离力且满足安全阈的高强帘布卷。
- `DOWNWEIGHT`（权重 `[0.15, 1.0)`）：接近安全阈下沿或轻度偏低的边界卷，降权参与梯度更新并记录至 `quarantined_rolls`。
- `QUARANTINE`（权重 `0.0`）：剥离力显著跌破安全阈或严重脱层离群卷，完全剥离梯度贡献并阻断批次自动放行。

### 2.3 迟到脱层卷批撤回

调用 `retract_roll` 后，系统在 `quarantined_rolls` 标记 `retracted=1, penalty_weight=0.0`，将该 `rule_version` 下受影响的旧检查点置为 `active=0`，并写入 `ROLL_RETRACT` 审计事件；后续重算或新批次接入时自动剔除该卷所有记录。
