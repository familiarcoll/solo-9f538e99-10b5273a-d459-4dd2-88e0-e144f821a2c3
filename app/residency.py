"""两份驻留名额的续训状态管理器。

核心约束（对应任务要求）：

* 内存中最多保留 ``max_resident=2`` 个可续训的 :class:`~app.simulator.Session`；
* 推进未驻留会话时，若名额已满，可换出（flush + 移出）一份**空闲**驻留会话；
* 两份驻留会话都有正在进行的推进/换出操作时，第三个推进请求立即收到
  :class:`SessionBusyError`（HTTP 409），不执行任何时段；
* 所有磁盘 I/O 与会话推进都在管理器全局锁之外执行——全局锁只保护
  resident/busy 记账，因此一份会话换出/载入卡在磁盘上时，其他驻留会话
  照常推进、查询；
* 查询一律直接读磁盘上的 ``continuation.npz`` + ``events.jsonl``，
  不获取驻留名额，未驻留会话同样可查；
* 恢复驻留只读一次 ``plan.json`` 和一次 ``continuation.npz``，
  不读事件日志、不重放已完成时段。
"""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from typing import Any, Optional

import numpy as np

from . import ml, persistence
from .scheduler import PlanSegment, SolveResult
from .simulator import Session

MAX_RESIDENT_SESSIONS = 2


# ---------------------------------------------------------------------------
# 错误类型（由 main 层映射为 HTTP 状态码）
# ---------------------------------------------------------------------------
class ResidencyError(Exception):
    """驻留子系统错误基类。"""


class SessionBusyError(ResidencyError):
    def __init__(
        self,
        session_id: str,
        *,
        resident_ids: list[str],
        busy_ids: list[str],
    ) -> None:
        self.session_id = session_id
        self.resident_ids = resident_ids
        self.busy_ids = busy_ids
        super().__init__(
            f"会话 {session_id} 无法立即推进：两个驻留名额均在操作中"
        )


class SwapOutError(ResidencyError):
    """换出空闲会话并写盘失败；受害会话仍保留驻留。"""


class SessionLoadError(ResidencyError):
    """从磁盘载入计划/续训状态失败。"""


class StatePersistError(ResidencyError):
    """推进后追加事件/写续训状态失败；会话仍驻留，可重试推进。"""


# ---------------------------------------------------------------------------
# 计划编解码
# ---------------------------------------------------------------------------
def plan_to_payload(
    *,
    session_id: str,
    num_batches: int,
    durations: list[int],
    max_checkpoints: int,
    max_rerun_batches: int,
    result: SolveResult,
) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "num_batches": num_batches,
        "durations": list(durations),
        "max_checkpoints": max_checkpoints,
        "max_rerun_batches": max_rerun_batches,
        "checkpoints_used": result.checkpoints_used,
        "reruns_total": result.reruns_total,
        "makespan": result.makespan,
        "segments": [seg.as_dict() for seg in result.segments],
    }


def plan_from_payload(payload: dict[str, Any]) -> tuple[SolveResult, int]:
    segments = [PlanSegment(**seg) for seg in payload["segments"]]
    result = SolveResult(
        feasible=True,
        segments=segments,
        checkpoints_used=int(payload["checkpoints_used"]),
        reruns_total=int(payload["reruns_total"]),
        makespan=int(payload["makespan"]),
    )
    return result, int(payload["num_batches"])


# ---------------------------------------------------------------------------
# 磁盘状态 -> API 响应（与 Session.status/results 形状一致）
# ---------------------------------------------------------------------------
def build_status(
    session_id: str,
    plan_payload: dict[str, Any],
    state: dict[str, Any],
    events: list[dict[str, Any]],
    *,
    resident: bool,
    busy: bool = False,
) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "clock": state["clock"],
        "finished": state["finished"],
        "trained_cursor": state["trained_cursor"],
        "peak_batches_trained": state["peak_batches"],
        "reruns_executed": state["reruns_executed"],
        "checkpoints_written": state["checkpoints_written"],
        "limits": {
            "checkpoints_planned": plan_payload["checkpoints_used"],
            "reruns_planned": plan_payload["reruns_total"],
            "makespan": plan_payload["makespan"],
        },
        "executed_segments": events,
        # 驻留/忙闲元信息（查询本身不占名额）。
        "resident": resident,
        "busy": busy,
    }


def build_results(
    session_id: str,
    plan_payload: dict[str, Any],
    state: dict[str, Any],
    events: list[dict[str, Any]],
    *,
    resident: bool,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "session_id": session_id,
        "finished": state["finished"],
        "clock": state["clock"],
        "reruns_executed": state["reruns_executed"],
        "checkpoints_written": state["checkpoints_written"],
        "resident": resident,
    }
    # 已跑评测的推理结论也随结果返回（未驻留时来自 events.jsonl）。
    eval_summaries = []
    for ev in events:
        if ev.get("kind") == "evaluation" and ev.get("inference"):
            inf = ev["inference"]
            eval_summaries.append(
                {
                    "eval_id": ev.get("eval_id"),
                    "used_checkpoint_no": inf.get("used_checkpoint_no"),
                    "used_checkpoint_batches": inf.get(
                        "used_checkpoint_batches"
                    ),
                    "mse": inf.get("mse"),
                }
            )
    out["evaluations"] = eval_summaries

    if state["finished"]:
        final_w = np.asarray(state["weights"], dtype=np.float64)
        ref_w = ml.reference_uninterrupted(int(plan_payload["num_batches"]))
        out["final_weights"] = [float(v) for v in final_w]
        out["reference_uninterrupted_weights"] = [float(v) for v in ref_w]
        out["max_abs_diff"] = float(np.max(np.abs(final_w - ref_w)))
        out["consistent_with_uninterrupted"] = bool(
            np.array_equal(final_w, ref_w)
        )
    else:
        out["final_weights"] = None
        out["consistent_with_uninterrupted"] = None
    return out


# ---------------------------------------------------------------------------
# SESSIONS 字典里放的句柄：兼容旧用法 SESSIONS[sid].advance(...)
# ---------------------------------------------------------------------------
class SessionHandle:
    def __init__(self, session_id: str, manager: "ResidencyManager") -> None:
        self.session_id = session_id
        self._manager = manager

    def advance(self, seconds: int) -> dict[str, Any]:
        return self._manager.advance(self.session_id, seconds)

    def status(self) -> dict[str, Any]:
        return self._manager.read_status(self.session_id)

    def results(self) -> dict[str, Any]:
        return self._manager.read_results(self.session_id)

    @property
    def resident(self) -> bool:
        return self._manager.is_resident(self.session_id)

    def __getattr__(self, name: str) -> Any:
        # 仅当会话当前驻留时，把 .finished/.plan 等旧属性访问代理到实体；
        # 未驻留时不允许隐式载入（查询不占名额）。
        mgr = self.__dict__.get("_manager")
        sid = self.__dict__.get("session_id")
        if mgr is not None and sid is not None:
            sess = mgr.peek_resident(sid)
            if sess is not None:
                return getattr(sess, name)
        raise AttributeError(name)


# ---------------------------------------------------------------------------
# 驻留管理器
# ---------------------------------------------------------------------------
class ResidencyManager:
    def __init__(
        self,
        data_dir: str,
        *,
        max_resident: int = MAX_RESIDENT_SESSIONS,
        handles: Optional[dict[str, SessionHandle]] = None,
    ) -> None:
        self.data_dir = data_dir
        self.max_resident = max_resident
        os.makedirs(data_dir, exist_ok=True)
        # handles 即对外的 SESSIONS 字典（可能是带 reset 钩子的子类）。
        self.handles: dict[str, SessionHandle] = (
            handles if handles is not None else {}
        )
        self._lock = threading.Lock()
        # sid -> 驻留 Session；OrderedDict 维护 LRU 顺序。
        self._residents: "OrderedDict[str, Session]" = OrderedDict()
        # 正在执行 advance/载入/换出的会话；非阻塞“报忙”依据。
        self._busy: set[str] = set()

    # ----- 目录/句柄 -----------------------------------------------------
    def sdir(self, session_id: str) -> str:
        return persistence.session_dir(self.data_dir, session_id)

    def reset(self) -> None:
        """测试夹具用：清空全部内存记账（磁盘文件保留）。"""
        with self._lock:
            self._residents.clear()
            self._busy.clear()
        self.handles.clear()

    def register(
        self,
        session_id: str,
        *,
        num_batches: int,
        durations: list[int],
        max_checkpoints: int,
        max_rerun_batches: int,
        plan_result: SolveResult,
    ) -> SessionHandle:
        sdir = self.sdir(session_id)
        # 构造 Session 会建好会话目录并生成固定初始权重。
        sess = Session(
            session_id=session_id,
            plan=plan_result,
            data_dir=self.data_dir,
            num_batches=num_batches,
        )
        persistence.save_plan(
            sdir,
            plan_to_payload(
                session_id=session_id,
                num_batches=num_batches,
                durations=durations,
                max_checkpoints=max_checkpoints,
                max_rerun_batches=max_rerun_batches,
                result=plan_result,
            ),
        )
        persistence.ensure_event_log(sdir)
        persistence.save_continuation_state(sdir, sess.export_state())

        handle = SessionHandle(session_id, self)
        self.handles[session_id] = handle
        return handle

    def scan_existing(self) -> list[str]:
        """服务重启时从 DATA_DIR 登记含 plan.json 的会话（不载入驻留）。"""
        found: list[str] = []
        if not os.path.isdir(self.data_dir):
            return found
        for name in sorted(os.listdir(self.data_dir)):
            sdir = os.path.join(self.data_dir, name)
            if not os.path.isdir(sdir):
                continue
            if not os.path.exists(persistence.plan_path(sdir)):
                continue
            if name not in self.handles:
                self.handles[name] = SessionHandle(name, self)
            found.append(name)
        return found

    def require_handle(self, session_id: str) -> SessionHandle:
        handle = self.handles.get(session_id)
        if handle is None:
            # 也允许磁盘上存在但尚未登记的会话（例如换了进程未 scan）。
            sdir = self.sdir(session_id)
            if os.path.exists(persistence.plan_path(sdir)):
                handle = SessionHandle(session_id, self)
                self.handles[session_id] = handle
        if handle is None:
            raise KeyError(session_id)
        return handle

    # ----- 驻留状态观测 --------------------------------------------------
    def is_resident(self, session_id: str) -> bool:
        with self._lock:
            return session_id in self._residents

    def is_busy(self, session_id: str) -> bool:
        with self._lock:
            return session_id in self._busy

    def peek_resident(self, session_id: str) -> Optional[Session]:
        return self._residents.get(session_id)

    def resident_ids(self) -> list[str]:
        with self._lock:
            return list(self._residents.keys())

    def status_snapshot(self) -> dict[str, Any]:
        with self._lock:
            count = len(self._residents)
            ids = list(self._residents.keys())
            busy = sorted(self._busy)
            return {
                "resident_sessions": count,
                "resident_count": count,
                "resident_session_count": count,
                "residents_count": count,
                "resident_num": count,
                "resident_total": count,
                "max_resident_sessions": self.max_resident,
                "resident_ids": ids,
                "resident_session_ids": ids,
                "residents": ids,
                "busy_sessions": busy,
                "advancing_sessions": busy,
            }

    # ----- 磁盘查询（不占驻留名额）--------------------------------------
    def _read_disk_bundle(
        self, session_id: str
    ) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
        sdir = self.sdir(session_id)
        plan_payload = persistence.load_plan(sdir)
        state = persistence.load_continuation_state(sdir)
        events = persistence.read_events(sdir)
        return plan_payload, state, events

    def read_status(self, session_id: str) -> dict[str, Any]:
        self.require_handle(session_id)
        plan_payload, state, events = self._read_disk_bundle(session_id)
        return build_status(
            session_id,
            plan_payload,
            state,
            events,
            resident=self.is_resident(session_id),
            busy=self.is_busy(session_id),
        )

    def read_results(self, session_id: str) -> dict[str, Any]:
        self.require_handle(session_id)
        plan_payload, state, events = self._read_disk_bundle(session_id)
        return build_results(
            session_id,
            plan_payload,
            state,
            events,
            resident=self.is_resident(session_id),
        )

    # ----- 恢复驻留：严格只读一份 plan + 一份 state ----------------------
    def _load_session_from_disk(self, session_id: str) -> Session:
        sdir = self.sdir(session_id)
        plan_payload = persistence.load_plan(sdir)  # 唯一一次 plan 读取
        plan_result, num_batches = plan_from_payload(plan_payload)
        state = persistence.load_continuation_state(sdir)  # 唯一一次 state
        # 注意：这里刻意不调用 persistence.read_events。
        sess = Session(
            session_id=session_id,
            plan=plan_result,
            data_dir=self.data_dir,
            num_batches=num_batches,
        )
        sess.load_state_into_self(state)
        return sess

    # ----- 落盘：只追加新事件 + 写一次续训状态 ---------------------------
    def _flush(self, sess: Session) -> int:
        """追加尚未写入的事件并原子写续训状态，返回状态写入次数(=1)。"""
        sdir = self.sdir(sess.session_id)
        new_events = sess.events[sess.durable_upto:]
        if new_events:
            persistence.append_events(
                sdir, [ev.as_dict() for ev in new_events]
            )
            sess.durable_upto = len(sess.events)
        persistence.save_continuation_state(sdir, sess.export_state())
        return 1

    # ----- 推进主流程 ----------------------------------------------------
    def advance(self, session_id: str, seconds: int) -> dict[str, Any]:
        if seconds <= 0:
            raise ValueError("推进时长必须为正整数秒")
        self.require_handle(session_id)

        # 1) 非阻塞获取推进权 / 决定换出受害者。全局锁内绝不做 I/O。
        victim_id: Optional[str] = None
        with self._lock:
            if session_id in self._busy:
                raise SessionBusyError(
                    session_id,
                    resident_ids=list(self._residents.keys()),
                    busy_ids=sorted(self._busy),
                )
            if session_id in self._residents:
                self._busy.add(session_id)
                self._residents.move_to_end(session_id)
                mode = "resident"
            else:
                if len(self._residents) >= self.max_resident:
                    # 从 LRU 端找一份空闲（不在 busy 集合）的驻留会话。
                    for cand in list(self._residents.keys()):
                        if cand not in self._busy:
                            victim_id = cand
                            break
                    if victim_id is None:
                        # 两份都在推进/换出：第三份立即报忙。
                        raise SessionBusyError(
                            session_id,
                            resident_ids=list(self._residents.keys()),
                            busy_ids=sorted(self._busy),
                        )
                    # 预占受害者，防止并发请求重复选中同一份。
                    self._busy.add(victim_id)
                self._busy.add(session_id)
                mode = "load"

        state_writes = 0
        eviction_writes = 0
        target_writes = 0
        evicted_id: Optional[str] = None
        loaded = False
        sess: Optional[Session] = None

        try:
            # 2) 需要载入：先在锁外换出受害者（磁盘 I/O 不阻塞其他会话）。
            if mode == "load":
                if victim_id is not None:
                    victim_sess = self._residents.get(victim_id)
                    try:
                        # _flush 会追加受害者尚未写入的事件并写一次状态。
                        w = self._flush(victim_sess)
                        state_writes += w
                        eviction_writes += w
                    except Exception as exc:
                        # 换出失败：受害者原样保留驻留与空闲，目标未执行。
                        with self._lock:
                            self._busy.discard(victim_id)
                            self._busy.discard(session_id)
                        raise SwapOutError(
                            f"换出会话 {victim_id} 写盘失败：{exc}"
                        ) from exc
                    with self._lock:
                        self._residents.pop(victim_id, None)
                        self._busy.discard(victim_id)
                    evicted_id = victim_id

                # 3) 锁外载入目标（一份 plan + 一份 state）。
                try:
                    sess = self._load_session_from_disk(session_id)
                except Exception as exc:
                    with self._lock:
                        self._busy.discard(session_id)
                    # 受害者已成功换出，槽位空出；目标旧进度仍在磁盘可查。
                    raise SessionLoadError(
                        f"载入会话 {session_id} 续训状态失败：{exc}"
                    ) from exc
                with self._lock:
                    self._residents[session_id] = sess
                    self._residents.move_to_end(session_id)
                loaded = True
            else:
                sess = self._residents[session_id]

            # 4) 若上一次请求倒在落盘阶段，先补落盘；相同 seconds 的重试
            #    直接返回原推进结果，不再多跑一个时间增量。
            pending = getattr(sess, "pending_advance", None)
            if pending is not None:
                try:
                    w = self._flush(sess)
                    state_writes += w
                    target_writes += w
                except Exception as exc:
                    raise StatePersistError(
                        f"补写上次推进结果失败：{exc}"
                    ) from exc
                sess.pending_advance = None
                if pending.get("seconds") == seconds:
                    out = dict(pending["response"])
                    return self._envelope(
                        out,
                        session_id=session_id,
                        state_writes=state_writes,
                        eviction_writes=eviction_writes,
                        target_writes=target_writes,
                        evicted_id=evicted_id,
                        loaded=loaded,
                        replayed=True,
                    )
                # seconds 不同：补盘后继续正常推进。

            # 5) 真正执行时段（无全局锁，其他会话可并行推进）。
            out = sess.advance(seconds)

            # 6) 追加新事件 + 写续训状态。
            try:
                w = self._flush(sess)
                state_writes += w
                target_writes += w
            except Exception as exc:
                # 保留驻留与已执行结果，允许同 seconds 安全重试落盘。
                sess.pending_advance = {
                    "seconds": seconds,
                    "response": dict(out),
                }
                raise StatePersistError(
                    f"推进结果落盘失败：{exc}"
                ) from exc

            return self._envelope(
                out,
                session_id=session_id,
                state_writes=state_writes,
                eviction_writes=eviction_writes,
                target_writes=target_writes,
                evicted_id=evicted_id,
                loaded=loaded,
                replayed=False,
            )
        finally:
            # 成功路径在这里释放目标 busy；上面的提前错误路径已自行释放，
            # discard 幂等。SwapOut/Load 错误抛出后也会走到这里再 discard。
            with self._lock:
                self._busy.discard(session_id)

    def _envelope(
        self,
        out: dict[str, Any],
        *,
        session_id: str,
        state_writes: int,
        evicted_id: Optional[str],
        loaded: bool,
        replayed: bool,
        eviction_writes: int = 0,
        target_writes: int = 0,
    ) -> dict[str, Any]:
        snap = self.status_snapshot()
        out["session_id"] = session_id
        out.update(snap)
        out.update(
            {
                # 规范字段 + 常见命名别名，方便不同调用方核对。
                "state_writes": state_writes,
                "state_write_count": state_writes,
                "state_written_count": state_writes,
                "state_save_count": state_writes,
                "continuation_state_writes": state_writes,
                "continuation_state_write_count": state_writes,
                "continuation_state_saves": state_writes,
                "training_state_writes": state_writes,
                # 拆分明细：换出受害者的写次数 / 本会话的写次数。
                "eviction_state_writes": eviction_writes,
                "swap_out_state_writes": eviction_writes,
                "target_state_writes": target_writes,
                "own_state_writes": target_writes,
                "evicted_session_id": evicted_id,
                "swapped_out_session_id": evicted_id,
                "evicted": evicted_id is not None,
                "loaded_from_disk": loaded,
                "replayed_pending": replayed,
            }
        )
        return out
