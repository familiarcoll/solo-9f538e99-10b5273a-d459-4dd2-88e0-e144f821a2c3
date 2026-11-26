"""会话磁盘格式与读写原语。

每个受理会话在 ``<data_dir>/<session_id>/`` 下有四类文件：

* ``plan.json``            —— 排程结果（恢复驻留时读的“一份计划”）
* ``continuation.npz``     —— 续训状态：时钟、游标、权重、计数、检查点清单
                              （恢复驻留时读的“一份续训状态”）
* ``events.jsonl``         —— 已执行时段事件，每行一条，仅追加；
                              恢复驻留时**不读**，查询时才读
* ``checkpoint_XXX.npz``   —— 训练检查点（由 :mod:`app.ml` 读写，续跑沿用）

状态写入采用 “临时文件 + ``os.replace``” 原子替换，换出/载入卡在磁盘上时
不会留下半个 ``continuation.npz``。事件日志只以 append 方式打开。
"""

from __future__ import annotations

import json
import os
from typing import Any, Optional

import numpy as np

PLAN_FILE = "plan.json"
STATE_FILE = "continuation.npz"
EVENTS_FILE = "events.jsonl"


# ---------------------------------------------------------------------------
# 路径
# ---------------------------------------------------------------------------
def session_dir(data_dir: str, session_id: str) -> str:
    return os.path.join(data_dir, session_id)


def plan_path(sdir: str) -> str:
    return os.path.join(sdir, PLAN_FILE)


def state_path(sdir: str) -> str:
    return os.path.join(sdir, STATE_FILE)


def events_path(sdir: str) -> str:
    return os.path.join(sdir, EVENTS_FILE)


# ---------------------------------------------------------------------------
# 计划（一份 JSON）
# ---------------------------------------------------------------------------
def save_plan(sdir: str, payload: dict[str, Any]) -> None:
    os.makedirs(sdir, exist_ok=True)
    tmp = os.path.join(sdir, f"{PLAN_FILE}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, plan_path(sdir))


def load_plan(sdir: str) -> dict[str, Any]:
    """恢复驻留时读取的唯一一份计划。"""
    with open(plan_path(sdir), "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# 续训状态（一份 .npz）
# ---------------------------------------------------------------------------
def save_continuation_state(sdir: str, state: dict[str, Any]) -> None:
    """原子写入续训状态快照（计为一次“续训状态写入”）。"""
    os.makedirs(sdir, exist_ok=True)
    # 必须以 .npz 结尾，否则 np.savez 会自行追加 .npz 后缀。
    tmp = os.path.join(sdir, "continuation.tmp.npz")
    manifest = json.dumps(
        state.get("checkpoint_manifest", {}), ensure_ascii=False
    )
    with open(tmp, "wb") as f:
        np.savez(
            f,
            weights=np.asarray(state["weights"], dtype=np.float64),
            clock=np.int64(state["clock"]),
            cursor=np.int64(state["cursor"]),
            event_offset=np.int64(state.get("event_offset", 0)),
            durable_upto=np.int64(state.get("durable_upto", 0)),
            peak_batches=np.int64(state["peak_batches"]),
            trained_cursor=np.int64(state["trained_cursor"]),
            reruns_executed=np.int64(state["reruns_executed"]),
            checkpoints_written=np.int64(state["checkpoints_written"]),
            finished=np.bool_(state["finished"]),
            checkpoint_manifest=np.asarray(manifest),
        )
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, state_path(sdir))


def load_continuation_state(sdir: str) -> dict[str, Any]:
    """恢复驻留时读取的唯一一份续训状态；一次 np.load 读完所有数组。"""
    with np.load(state_path(sdir), allow_pickle=False) as data:
        manifest_raw = data["checkpoint_manifest"]
        if getattr(manifest_raw, "shape", ()) == ():
            manifest_text = str(manifest_raw.item())
        else:
            manifest_text = str(manifest_raw)
        return {
            "weights": data["weights"].copy(),
            "clock": int(data["clock"]),
            "cursor": int(data["cursor"]),
            "event_offset": int(data["event_offset"]),
            "durable_upto": int(data["durable_upto"]),
            "peak_batches": int(data["peak_batches"]),
            "trained_cursor": int(data["trained_cursor"]),
            "reruns_executed": int(data["reruns_executed"]),
            "checkpoints_written": int(data["checkpoints_written"]),
            "finished": bool(data["finished"]),
            "checkpoint_manifest": json.loads(manifest_text or "{}"),
        }


def state_exists(sdir: str) -> bool:
    return os.path.exists(state_path(sdir))


# ---------------------------------------------------------------------------
# 事件日志：仅追加
# ---------------------------------------------------------------------------
def append_events(sdir: str, events: list[dict[str, Any]]) -> int:
    """把尚未写入的事件一次性追加到 JSONL，返回追加条数。

    调用方负责只传入“尚未写入”的事件；这里始终以 O_APPEND 方式打开，
    绝不重写已有行。
    """
    if not events:
        return 0
    os.makedirs(sdir, exist_ok=True)
    blob = "".join(
        json.dumps(ev, ensure_ascii=False) + "\n" for ev in events
    )
    fd = os.open(events_path(sdir), os.O_WRONLY | os.O_CREAT | os.O_APPEND,
                 0o644)
    try:
        os.write(fd, blob.encode("utf-8"))
        os.fsync(fd)
    finally:
        os.close(fd)
    return len(events)


def read_events(sdir: str) -> list[dict[str, Any]]:
    """查询时读取全部历史事件；恢复驻留路径不调用本函数。

    若极端情况下重试造成同一 seq 重复落盘，按 seq 去重并保留最后一条，
    保证查询结果不出现重复时段。
    """
    path = events_path(sdir)
    if not os.path.exists(path):
        return []
    by_seq: dict[Any, dict[str, Any]] = {}
    order: list[Any] = []
    keyless: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ev = json.loads(line)
            seq = ev.get("seq")
            if seq is None:
                keyless.append(ev)
                continue
            if seq not in by_seq:
                order.append(seq)
            by_seq[seq] = ev
    out = [by_seq[s] for s in sorted(order)]
    out.extend(keyless)
    return out


def ensure_event_log(sdir: str) -> None:
    os.makedirs(sdir, exist_ok=True)
    path = events_path(sdir)
    if not os.path.exists(path):
        with open(path, "a", encoding="utf-8"):
            pass
