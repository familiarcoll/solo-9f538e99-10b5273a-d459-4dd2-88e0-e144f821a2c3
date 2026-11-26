# 单卡夜班训练与定时评测演练（FastAPI + NumPy）

夜班训练与定时模型评测共用一张 GPU。本服务在本地用**确定性的逐批训练样例**
模拟这一资源争用问题：提交批次耗时、评测窗口与预算，服务先做约束求解，
**有解才受理并启动模拟，无解不启动**；随后通过推进模拟时钟，实跑训练、
检查点写入与评测推理，并可核对最终权重与“不间断训练”完全一致。

> **多计划交替试跑时，内存中的续训状态最多驻留 2 份。** 推进未驻留会话会
> 换出一份空闲（非推进中）的 LRU 会话再从磁盘恢复；两份都在推进/换出时，
> 第三个推进请求**立即返回 409 busy，不执行任何时段**。进度、已跑时段与
> 结果全部落盘，未驻留会话查询不占名额。详见下文
> [“双驻留续训状态”](#双驻留续训状态两份上限)。

## 规则建模

| 规则 | 实现 |
| --- | --- |
| 训练批次不可拆、不可抢占 | 每个训练时段长度固定为该批耗时，不可跨评测窗口 |
| 写本地检查点独占卡 2 秒 | `checkpoint` 时段固定 2 秒，真实写入 `.npz` 文件 |
| 评测准点独占卡 | `evaluation` 时段严格占用请求的 `[start, end)` |
| 评测用最近写完的检查点实际推理 | 评测时从磁盘加载最近检查点权重，在固定评测集上算预测与 MSE |
| 评测后从同一检查点续训 | 权重与训练进度回滚到该检查点，之后的批次标记为重跑 |
| 空档放得下下一批时须用来训练或存档 | 求解器在仍可行动时禁止空闲；仅训练/有效存档都放不下时允许空闲 |
| 检查点写入次数 / 累计重跑批数上限 | 求解器将预算作为硬约束，超限即判无解 |
| 有排法才受理，无解不启动 | `POST /plans` 无解返回 422 且不创建任何会话或目录 |

确定性保证：每批数据由固定种子按批次索引独立生成，权重更新是纯 NumPy
闭式梯度计算，无随机性。因此同一点重跑同一批与首跑逐元素相同，最终权重
必然等于不间断训练的参考权重（接口返回 `max_abs_diff = 0.0`）。

## 目录结构

```
app/
  ml.py          确定性 NumPy 训练、推理、检查点读写
  scheduler.py   单卡排程约束求解器（记忆化 DFS + 支配剪枝）
  simulator.py   模拟时钟、训练/存档/评测副作用、回滚、状态导入导出
  persistence.py plan.json / continuation.npz / events.jsonl 磁盘格式
  residency.py   2 份驻留上限、LRU 换出、忙判定、锁与磁盘查询
  schemas.py     Pydantic 入参校验（24 批 / 4 场评测等上限）
  main.py        FastAPI 路由与 busy/失败错误映射
tests/           pytest 测试（38 个，含 14 个驻留/并发/故障注入测试）
demo/
  run_demo.py            单计划跨两场评测的端到端演示（标准库）
  residency_demo.py      三计划交替、反复换出恢复的端到端演示（标准库）
Dockerfile, docker-compose.yml
```

### 磁盘布局（`$APP_DATA_DIR/<session_id>/`）

| 文件 | 内容 | 何时读 |
| --- | --- | --- |
| `plan.json` | 排程时段、预算、批次数 | **恢复驻留时读的“一份计划”**；查询也读 |
| `continuation.npz` | 时钟、plan cursor、当前权重、峰值/训练游标、重跑/检查点计数、finished、事件总数、检查点清单 | **恢复驻留时读的“一份续训状态”**；查询也读 |
| `events.jsonl` | 已执行时段事件，每行一条，带全会话连续 `seq`，**只追加** | 仅查询时读；**恢复驻留不读历史事件** |
| `checkpoint_001.npz` … | 真实训练检查点（评测时按原路径加载） | 评测时段执行时；续跑沿用原文件，不重写 |

`continuation.npz` 用 “临时文件 + `os.replace`” 原子替换；事件日志始终以
`O_APPEND` 打开，只追加 `durable_upto:` 之后尚未写入的事件，绝不重写。

## 双驻留续训状态（两份上限）

`app/residency.py` 的 `ResidencyManager(max_resident=2)` 用一个
`OrderedDict` 维护驻留 `Session`，用一个 `busy` 集合标记正在
推进/载入/换出的会话：

* **推进驻留会话**：非阻塞登记 busy → 执行时段 → 追加事件 + 写一次
  `continuation.npz` → 释放 busy。响应 `state_writes = 1`。
* **推进未驻留会话且有名额**：只读一次 `plan.json` + 一次
  `continuation.npz`（不读 `events.jsonl`、不重放时段），还原时钟、
  权重、游标与检查点清单后续跑。响应 `state_writes = 1`，
  `loaded_from_disk = true`。
* **两份已满**：从 LRU 端找一份**不在 busy 中**的空闲会话，先
  `_flush`（补追加它的新事件 + 写一次状态）再移出，然后载入目标。
  本次响应 `state_writes = 2`（1 次换出写 + 1 次推进后写），
  并带 `evicted_session_id`。
* **两份都忙**：找不到空闲受害者时**立即**抛 `SessionBusyError`
  → HTTP **409**（可用环境变量 `APP_BUSY_STATUS=503` 改状态码），
  不载入、不执行任何时段；响应体含 `busy: true`、`busy_sessions`、
  `resident_sessions`，并带 `Retry-After: 1`。
* **磁盘卡顿隔离**：管理器全局锁只保护 resident/busy 记账，所有磁盘 I/O
  与 `session.advance()` 都在锁外；FastAPI 的同步路由跑在 anyio
  线程池中，因此一个会话换出/载入卡在磁盘上时，其他驻留会话仍可并行
  推进，查询也照常读盘。
* **查询不占名额**：`GET /sessions`、`GET /sessions/{id}`、
  `GET .../results` 一律直接读磁盘三件套，完全不触碰驻留名额；
  响应里额外给出 `resident` / `busy` 布尔。
* **失败与重试**：
  * 换出写盘失败 → 500 `error=swap_out_failed`，受害会话**保留驻留**
    并解除 busy，旧的完整快照仍可查，故障消除后可重试推进；
  * 载入失败 → 500 `error=load_failed`，目标仍未驻留，磁盘上的进度可查，
    可重试（已成功换出的受害者进度已落盘）；
  * 推进后落盘失败 → 500 `error=state_persist_failed`，会话保留驻留，
    相同 `seconds` 重试只补落盘、**不会把时钟再加一遍**
    （响应 `replayed_pending=true`）。
* **重启恢复**：服务启动时扫描含 `plan.json` 的目录登记句柄（不载入驻留），
  docker 命名卷挂载 `/data`，重启后可继续查询与推进。

### advance 响应新增字段

```jsonc
{
  "clock": 15,
  "advanced_events": [ /* 与旧版相同，事件多了连续 seq */ ],
  "finished": false,
  "session_id": "9e63a81f9b12",
  "resident_sessions": 2,          // 驻留会话数（另有 resident_count 等别名）
  "max_resident_sessions": 2,
  "resident_ids": ["...", "..."],
  "state_writes": 2,               // 本次续训状态写入次数（换出写+本次写）
  "continuation_state_writes": 2,  // 同义别名
  "evicted_session_id": "6553...", // 本次换出的空闲会话，可空
  "loaded_from_disk": true,
  "replayed_pending": false
}
```

`seconds` 既支持旧的 `?seconds=N`，也支持 JSON body
`{"seconds": N}`。

## 启动方式

### Docker Compose（推荐）

```bash
docker compose up --build
# 浏览器打开 http://localhost:8000/docs
```

检查点文件写入容器内 `/data`（命名卷 `gpu_drill_data`）。

### 本地 Python

```bash
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
# 检查点默认写入 ./sessions_data，可用环境变量 APP_DATA_DIR 覆盖
```

## API 一览（详见 /docs）

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/plans` | 提交排程；有解 201 创建会话，无解 422 不启动；会话先落盘，首次推进才占驻留名额 |
| GET | `/sessions` | 列出全部会话及当前时钟（磁盘读取），附 `resident_sessions` |
| GET | `/sessions/{id}` | 查询已执行的训练/存档/评测时段、重跑批数、`resident/busy`；不占名额 |
| POST | `/sessions/{id}/advance?seconds=N` | 推进模拟时钟；最多 2 份驻留，未驻留则换出+载入；响应带 `resident_sessions` 与 `state_writes`；两 slot 都忙时 409 |
| GET | `/sessions/{id}/results` | 最终权重、参考权重、最大绝对差、一致性结论、各场评测 MSE |
| GET | `/health` | 健康检查 |

### 请求示例

```json
{
  "durations": [3, 3, 3, 3, 3, 3, 3, 3],
  "evaluations": [
    {"eval_id": 1, "start": 12, "end": 14, "min_checkpoint_batches": 2},
    {"eval_id": 2, "start": 30, "end": 32, "min_checkpoint_batches": 3}
  ],
  "max_checkpoints": 1,
  "max_rerun_batches": 20
}
```

约束：`durations` 1–24 个正整数；`evaluations` 0–4 场，两两不重叠，
`end > start`，`eval_id` 唯一，最低存档批次数不超过总批数。

## 演示与测试

```bash
python demo/run_demo.py            # 单计划跨两场评测（需先启动服务）
python demo/residency_demo.py      # 三计划交替、反复换出恢复（需先启动服务）
python -m pytest tests/ -q         # 38 个测试（原 24 + 驻留专项 14）
```

`tests/test_residency.py` 用临时数据目录覆盖：驻留上限与写次数、非驻留
查询、双忙立即 409 且不执行时段、换出磁盘卡顿不阻塞其他驻留会话、换出/
载入失败的报错与重试、恢复时“一份 plan + 一份 state、零 event 读取”、
每步都换出且横跨两场评测后的权重一致性、事件日志前缀式只追加、HTTP
409 映射与 JSON body 传参、落盘失败同秒重试不重复推进。

## 实测记录（本次改动）

* `python -m pytest tests/ -q` → **38 passed**（含原有求解器暴力交叉校验、
  模拟器与 API 测试，全部保持通过）。
* 真实 uvicorn 进程 + 纯 HTTP 跑 `demo/residency_demo.py`：3 份计划首推
  驻留 `1 → 2 → 2`、`state_writes 1/1/2`，第三份换出 LRU；主演练每秒
  交替、累计 **46 次换出后恢复**并横跨两场评测，18 个事件 `seq` 连续，
  重跑 5 批，`max_abs_diff = 0.0`。
* 真实 HTTP + 注入磁盘屏障的并发实测（8 项断言全过）：受害者换出写盘
  卡住时，另一驻留会话推进 **~6 ms** 返回 200、双方查询 **~7 ms** 返回；
  两份都卡在推进写盘时，第三份 **~3 ms** 收到 409 `busy` 且磁盘进度为 0
  事件；释放屏障后被卡请求与第三份均正常完成。
* 重启恢复实测：推进到一半的会话在重启进程（同一 `APP_DATA_DIR`）后被
  `/sessions` 扫描登记，GET 得到 `clock=4 / trained=1 / 1 segment`，
  首次 advance `loaded_from_disk=true`，继续到完成仍
  `consistent=true, max_abs_diff=0.0`。
* `docker compose config` 等价的 YAML 解析通过；本环境没有 docker 守护进程，
  因此**未实际 `docker compose build/up`**，但 Dockerfile 的
  `CMD uvicorn app.main:app ...` 已用相同命令在本机以 uvicorn 实测启动，
  compose 仅多了 `APP_DATA_DIR=/data` 与命名卷 `gpu_drill_data:/data`。

## 已知缺项 / 边界

* 没有做真正的“进程 kill -9 瞬间”跨文件事务：`events.jsonl`（先）与
  `continuation.npz`（后，原子替换）是两个文件。若进程恰好在“事件已追加、
  状态未写成”之间崩溃，重启后可能从旧 cursor 重放并产生同 `seq` 的重复
  事件行；查询会按 `seq` 去重，训练确定性保证权重仍一致，但严格 exactly-once
  需要把事件与状态合并为单一事务文件（当前只保证正常换出/重试路径不重跑、
  不重复，以及运行期失败的同秒重试幂等）。
* 忙状态目前映射为 **409**；若你的运维规范要求 503/429，可设
  `APP_BUSY_STATUS` 或调整 `main.py` 的处理器。
* “磁盘卡住”的并发验证通过 monkeypatch 写盘函数 + 线程屏障注入；真实
  NFS/磁盘挂死无法在本环境制造，但所有 I/O 均在全局锁外，机制相同。
* 未实现跨多进程/多副本的分布式驻留锁：前提是“本地单卡、单服务进程”，
  多 worker（`uvicorn --workers N`）会各有两份名额；当前 compose/Dockerfile
  固定单 worker。
* 镜像构建未在本机实跑（无 docker），仅完成配置与等价启动命令验证。

## 求解器说明

评测窗口把时间线切成有限空档。DFS 在每个空档枚举“训练 / 存档 / 空闲”
决策，评测点检查最近检查点的最低批次要求并计算回滚重跑量；同一空档内
相同训练进度只保留最早到达的路径（支配剪枝）。24 批 × 4 场评测规模下
求解为亚毫秒级。
