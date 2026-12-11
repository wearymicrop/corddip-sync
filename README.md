> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 尼龙帘子布浸胶热定型粘合剥离力微批梯度累积与数值对齐（corddip_sync）

面向多烘箱、多卷次尼龙帘子布 RFL 浸胶与热定型产线的粘合剥离力回归微批处理引擎。使用纯 Python 3.11 标准库实现，保障单条、微批、全批、乱序与换卷填充空位五种运行形态下的梯度与模型参数严格一致，并依托 SQLite WAL 账本维护规则版本、检查点、幂等回执与迟到脱层撤回状态。

## 快速开始（本机 Python 3.11 直跑）

无需安装第三方包，直接在项目根目录运行测试与诊断命令：

```bash
# 运行标准库单元测试（预期 1 秒内全部通过）
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 若环境已装 pytest，也可直接运行
PYTHONPATH=src pytest -q

# 运行样例批次演练与五态对拍
PYTHONPATH=src python3 -m corddip_sync.cli demo

# 运行 O(N) 吞吐、P95 延迟与内存峰值评测
PYTHONPATH=src python3 -m corddip_sync.cli bench --items 120 --batches 8

# 运行五态等价、大偏置稳定化与乐观锁冲突回滚重放
PYTHONPATH=src python3 -m corddip_sync.cli fault-replay
```

## 系统模块与数据流

项目按单向无环依赖划分为七个物理独立子包（`M6 -> M1 -> M2 -> M3 -> M4 -> M5 -> M7`）：

| 子包 | 职责 |
|---|---|
| `roll_ledger` | SQLite WAL 持久化规则版本表、参数检查点快照、批次幂等回执、隔离卷记录与审计日志 |
| `fabric_intake` | 多烘箱采样微批接入、换卷接缝填充掩码剔除、未来时间窗截断与撤回卷过滤 |
| `latex_norm` | RFL 固含量、定型张力、烘箱温区与停留时间版本化平移缩放、大偏置稳定统计与零方差保护 |
| `oven_reduce` | 多烘箱分片按规范键排序，基于定指数尾数对齐整数累加完成顺序无关梯度归约 |
| `peel_accum` | 粘合剥离力模型微批梯度累积、确定性 L2 裁剪、规则代次绑定与失败脏缓冲清理 |
| `delam_guard` | 脱层离群卷批稳健降权隔离、高强帘布品种保护与安全剥离力阈值放行裁决 |
| `adhesion_audit` | 批前批后数值对账、五态等价对拍以及 O(N) 线性扩展性能基准 |

## 诊断 HTTP 接口

可通过 `PYTHONPATH=src python3 -m corddip_sync.cli serve --host 127.0.0.1 --port 18519` 启动本机诊断服务：

- `GET /healthz`：健康检查与当前激活规则版本。
- `GET /routes`：列举已注册 HTTP 接口及说明。
- `POST /v1/dip/ingest`：提交浸胶采样微批并落盘检查点（支持 `expected_lock_rev` 乐观锁与幂等重放）。同一 `batch_id` 换料重报返回 `409 BATCH_PAYLOAD_MISMATCH` 并保留原回执；仅补接缝空位或打乱顺序的重试回放原检查点。
- `POST /v1/dip/reconcile`：执行五态批不变等价校验并返回最大参数漂移量；结果固定在最近一次已确认检查点快照上，附 `snapshot_rationale` 与 `commits_after_snapshot` 说明并发期间是否有新提交。
- `POST /v1/dip/retract`：登记迟到脱层卷批撤回并使受影响旧检查点失效。
- `GET /v1/dip/ledger/status`：查看当前规则版本、最新检查点与隔离卷明细。

## 文档索引

- 架构设计与二期演进边界：[docs/DESIGN.md](docs/DESIGN.md)
- 数据契约与状态流转规范：[docs/SPEC.md](docs/SPEC.md)

## 可选容器部署

如需以单容器方式运行标准库 HTTP 服务（映射宿主端口 `18519` 至容器 `8000`）：

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:18519/healthz
docker compose down --remove-orphans
```
