"""FastAPI 入口：本地单卡夜班训练 + 定时评测演练（两份驻留续训状态）。

端点：
* ``POST /plans``          提交排程请求；有解才创建演练会话，无解不启动
* ``GET  /sessions``       列出会话（进度一律可从磁盘核查）
* ``GET  /sessions/{id}``  查询模拟时钟、已执行时段与驻留状态（不占名额）
* ``POST /sessions/{id}/advance``  推进时钟；最多两份续训状态驻留内存，
                                   未驻留时换出一份空闲会话后载入；
                                   两份都忙时第三份立即 409
* ``GET  /sessions/{id}/results``  最终权重与不间断训练一致性结论
* ``GET  /docs``           Swagger UI（自动生成）
"""

from __future__ import annotations

import os
import uuid
from contextlib import asynccontextmanager
from typing import Optional

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from .residency import (
    ResidencyManager,
    SessionBusyError,
    SessionLoadError,
    StatePersistError,
    SwapOutError,
)
from .schemas import AdvanceRequest, PlanRequest
from .scheduler import EvaluationSpec, solve

DATA_DIR = os.environ.get(
    "APP_DATA_DIR", os.path.join(os.getcwd(), "sessions_data")
)
os.makedirs(DATA_DIR, exist_ok=True)

# 报忙使用的 HTTP 状态码：默认 409（推进权冲突），可用环境变量改为 503。
BUSY_STATUS_CODE = int(os.environ.get("APP_BUSY_STATUS", "409"))


class SessionRegistry(dict):
    """对外兼容的 ``SESSIONS`` 字典：sid -> SessionHandle。

    旧测试使用 ``SESSIONS.clear()`` 清理、``sid in SESSIONS`` 判存在、
    ``SESSIONS == {}`` 判空。覆写 ``clear`` 同时清空管理器内的驻留/忙记账。
    """

    manager: Optional[ResidencyManager] = None

    def clear(self) -> None:  # noqa: D401 - 字典接口
        super().clear()
        mgr = self.manager
        if mgr is not None:
            with mgr._lock:  # 仅清内存记账，不碰磁盘
                mgr._residents.clear()
                mgr._busy.clear()


SESSIONS = SessionRegistry()


def get_manager() -> ResidencyManager:
    """惰性构造全局管理器。

    若测试在 import 之后用 monkeypatch 设置/更改 ``APP_DATA_DIR``，这里会
    按新目录重建；正常进程中目录不变，管理器只构造一次。
    """
    desired_dir = os.environ.get("APP_DATA_DIR", DATA_DIR)
    current = SESSIONS.manager
    if current is None or getattr(current, "data_dir", None) != desired_dir:
        SESSIONS.manager = ResidencyManager(desired_dir, handles=SESSIONS)
    return SESSIONS.manager


def manager_for(request: Request) -> ResidencyManager:
    """优先使用 app.state.manager，便于测试注入临时数据目录。"""
    mgr = getattr(request.app.state, "manager", None)
    if isinstance(mgr, ResidencyManager):
        return mgr
    return get_manager()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 测试可预先把隔离的 ResidencyManager 放到 app.state.manager。
    existing = getattr(app.state, "manager", None)
    if isinstance(existing, ResidencyManager):
        mgr = existing
    else:
        mgr = get_manager()
        mgr.scan_existing()
        app.state.manager = mgr
    yield


app = FastAPI(
    title="单卡夜班训练与定时评测演练（双驻留续训）",
    version="2.0.0",
    description=(
        "提交至多 24 批训练耗时、至多 4 场互不重叠评测及检查点/重跑预算，"
        "求解器在满足全部独占与续训约束时受理并启动确定性模拟。"
        "内存中最多驻留两份续训状态；推进未驻留会话时换出一份空闲会话，"
        "两份都在推进时第三份立即报忙。未驻留会话的进度、时段与结果仍可"
        "随时查询；恢复驻留沿用原时钟、权重与检查点，不重跑已完成部分。"
    ),
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# 驻留子系统错误 -> HTTP
# ---------------------------------------------------------------------------
@app.exception_handler(SessionBusyError)
async def _busy_handler(_request: Request, exc: SessionBusyError):
    message = (
        f"会话 {exc.session_id} 无法立即推进：两个驻留名额都在操作中"
    )
    count = len(exc.resident_ids)
    body = {
        "detail": message,
        "message": message,
        "error": "session_busy",
        "busy": True,
        "session_id": exc.session_id,
        "resident_sessions": count,
        "resident_count": count,
        "resident_session_count": count,
        "residents_count": count,
        "resident_num": count,
        "max_resident_sessions": 2,
        "resident_ids": exc.resident_ids,
        "resident_session_ids": exc.resident_ids,
        "residents": exc.resident_ids,
        "busy_sessions": exc.busy_ids,
        "advancing_sessions": exc.busy_ids,
    }
    return JSONResponse(
        status_code=BUSY_STATUS_CODE,
        content=body,
        headers={"Retry-After": "1"},
    )


@app.exception_handler(SwapOutError)
async def _swap_handler(_request: Request, exc: SwapOutError):
    return JSONResponse(
        status_code=500,
        content={
            "detail": str(exc),
            "error": "swap_out_failed",
            "busy": False,
            "retryable": True,
            "hint": "受害会话仍驻留；已完成进度可通过 GET 查询，可重试推进",
        },
    )


@app.exception_handler(SessionLoadError)
async def _load_handler(_request: Request, exc: SessionLoadError):
    return JSONResponse(
        status_code=500,
        content={
            "detail": str(exc),
            "error": "load_failed",
            "busy": False,
            "retryable": True,
            "hint": "目标会话未驻留；磁盘上的已完成进度仍可查，可重试推进",
        },
    )


@app.exception_handler(StatePersistError)
async def _persist_handler(_request: Request, exc: StatePersistError):
    return JSONResponse(
        status_code=500,
        content={
            "detail": str(exc),
            "error": "state_persist_failed",
            "busy": False,
            "retryable": True,
            "hint": "会话仍驻留；以相同 seconds 重试不会重复执行时段",
        },
    )


# ---------------------------------------------------------------------------
# 路由
# ---------------------------------------------------------------------------
@app.post("/plans", status_code=201)
def create_plan(req: PlanRequest, request: Request) -> dict:
    mgr = manager_for(request)
    specs = [
        EvaluationSpec(
            eval_id=e.eval_id,
            start=e.start,
            end=e.end,
            min_checkpoint_batches=e.min_checkpoint_batches,
        )
        for e in req.evaluations
    ]
    result = solve(
        durations=list(req.durations),
        evaluations=specs,
        max_checkpoints=req.max_checkpoints,
        max_rerun_batches=req.max_rerun_batches,
    )
    if not result.feasible:
        # 无解不启动：不创建任何会话/目录，返回 422 说明原因。
        raise HTTPException(
            status_code=422,
            detail={
                "accepted": False,
                "message": "无满足限制的排法，演练未启动",
                "reasons": result.reasons,
            },
        )

    session_id = uuid.uuid4().hex[:12]
    mgr.register(
        session_id,
        num_batches=len(req.durations),
        durations=list(req.durations),
        max_checkpoints=req.max_checkpoints,
        max_rerun_batches=req.max_rerun_batches,
        plan_result=result,
    )
    snap = mgr.status_snapshot()
    return {
        "accepted": True,
        "session_id": session_id,
        "checkpoints_used": result.checkpoints_used,
        "reruns_total": result.reruns_total,
        "makespan": result.makespan,
        "segments": [s.as_dict() for s in result.segments],
        # 新建会话先落盘、首次推进时才占驻留名额，因此这里驻留数可能为 0。
        "resident_sessions": snap["resident_sessions"],
        "resident_ids": snap["resident_ids"],
    }


@app.get("/sessions")
def list_sessions(request: Request) -> dict:
    mgr = manager_for(request)
    sessions = []
    for sid in sorted(mgr.handles.keys()):
        try:
            sessions.append(mgr.read_status(sid))
        except FileNotFoundError:
            # 句柄存在但磁盘文件异常时，至少给出 id，不拖垮整个列表。
            sessions.append({"session_id": sid, "disk_state": "missing"})
    snap = mgr.status_snapshot()
    return {
        "sessions": sessions,
        "resident_sessions": snap["resident_sessions"],
        "resident_ids": snap["resident_ids"],
    }


@app.get("/sessions/{session_id}")
def get_session(session_id: str, request: Request) -> dict:
    mgr = manager_for(request)
    try:
        return mgr.read_status(session_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="会话不存在或未受理")
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=404, detail=f"会话进度文件缺失：{exc}"
        )


@app.post("/sessions/{session_id}/advance")
def advance_clock(
    session_id: str,
    request: Request,
    seconds: Optional[int] = None,
    payload: Optional[AdvanceRequest] = None,
) -> dict:
    mgr = manager_for(request)
    # 兼容两种传参：?seconds=N（旧）与 JSON body {"seconds": N}。
    effective_seconds = seconds
    if effective_seconds is None and payload is not None:
        effective_seconds = payload.seconds
    if effective_seconds is None:
        raise HTTPException(
            status_code=422,
            detail="必须通过 query 参数或 JSON body 提供正整数 seconds",
        )
    if effective_seconds <= 0:
        raise HTTPException(status_code=400, detail="seconds 必须为正整数秒")
    try:
        return mgr.advance(session_id, effective_seconds)
    except KeyError:
        raise HTTPException(status_code=404, detail="会话不存在或未受理")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/sessions/{session_id}/results")
def get_results(session_id: str, request: Request) -> dict:
    mgr = manager_for(request)
    try:
        return mgr.read_results(session_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="会话不存在或未受理")
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=404, detail=f"会话结果文件缺失：{exc}"
        )


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "numpy": np.__version__}
