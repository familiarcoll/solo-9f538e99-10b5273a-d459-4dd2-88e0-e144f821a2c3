"""双驻留名额、换出/载入、磁盘隔离、失败重试与跨评测续训测试。"""

from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from app import persistence
from app.main import app
from app.residency import (
    ResidencyManager,
    SessionBusyError,
    SessionLoadError,
    StatePersistError,
    SwapOutError,
)

PLAN = {
    "durations": [3] * 8,
    "evaluations": [
        {"eval_id": 1, "start": 12, "end": 14,
         "min_checkpoint_batches": 2},
        {"eval_id": 2, "start": 30, "end": 32,
         "min_checkpoint_batches": 3},
    ],
    "max_checkpoints": 1,
    "max_rerun_batches": 20,
}


# ---------------------------------------------------------------------------
# 辅助
# ---------------------------------------------------------------------------
def make_manager(tmp_path) -> ResidencyManager:
    return ResidencyManager(str(tmp_path), max_resident=2)


def create_session(mgr: ResidencyManager, plan: dict | None = None) -> str:
    from app.scheduler import EvaluationSpec, solve

    plan = plan or PLAN
    specs = [EvaluationSpec(**e) for e in plan.get("evaluations", [])]
    result = solve(
        durations=list(plan["durations"]),
        evaluations=specs,
        max_checkpoints=plan["max_checkpoints"],
        max_rerun_batches=plan["max_rerun_batches"],
    )
    assert result.feasible
    import uuid

    sid = uuid.uuid4().hex[:12]
    mgr.register(
        sid,
        num_batches=len(plan["durations"]),
        durations=list(plan["durations"]),
        max_checkpoints=plan["max_checkpoints"],
        max_rerun_batches=plan["max_rerun_batches"],
        plan_result=result,
    )
    return sid


def wait_for(event: threading.Event, timeout: float = 5.0) -> None:
    assert event.wait(timeout), "等待磁盘阻塞点超时"


# ---------------------------------------------------------------------------
# 1. 基本驻留名额与响应字段
# ---------------------------------------------------------------------------
def test_resident_count_caps_at_two_and_write_count(tmp_path):
    mgr = make_manager(tmp_path)
    s1 = create_session(mgr, {"durations": [2, 2], "evaluations": [],
                             "max_checkpoints": 0, "max_rerun_batches": 0})
    s2 = create_session(mgr, {"durations": [2, 2], "evaluations": [],
                             "max_checkpoints": 0, "max_rerun_batches": 0})
    s3 = create_session(mgr, {"durations": [2, 2], "evaluations": [],
                             "max_checkpoints": 0, "max_rerun_batches": 0})

    r1 = mgr.advance(s1, 1)
    assert r1["resident_sessions"] == 1
    assert r1["state_writes"] == 1
    assert r1["evicted_session_id"] is None

    r2 = mgr.advance(s2, 1)
    assert r2["resident_sessions"] == 2
    assert r2["state_writes"] == 1

    r3 = mgr.advance(s3, 1)
    # 换出一份空闲会话（1 次换出写）+ 本次推进后状态写（1 次）。
    assert r3["resident_sessions"] == 2
    assert r3["state_writes"] == 2
    assert r3["eviction_state_writes"] == 1
    assert r3["target_state_writes"] == 1
    assert r3["evicted_session_id"] in (s1, s2)
    evicted = r3["evicted_session_id"]
    surviving_old = ({s1, s2} - {evicted}).pop()
    assert set(mgr.resident_ids()) == {s3, surviving_old}
    assert mgr.is_resident(s3)
    assert not mgr.is_resident(evicted)


def test_queries_of_nonresident_read_disk_without_slot(tmp_path):
    mgr = make_manager(tmp_path)
    s1 = create_session(mgr)
    s2 = create_session(mgr)
    s3 = create_session(mgr)
    mgr.advance(s1, 14)  # 恰好跑完 [12,14) 第一场评测（时段不可拆）
    mgr.advance(s2, 1)
    mgr.advance(s3, 1)   # 换出 s1
    assert not mgr.is_resident(s1)

    status = mgr.read_status(s1)
    assert status["resident"] is False
    assert status["clock"] == 14
    kinds = [e["kind"] for e in status["executed_segments"]]
    assert "evaluation" in kinds and "checkpoint" in kinds
    # 查询不改变驻留集合。
    assert len(mgr.resident_ids()) == 2

    results = mgr.read_results(s1)
    assert any(e["eval_id"] == 1 for e in results["evaluations"])


# ---------------------------------------------------------------------------
# 2. 两份都忙 -> 第三份立即报忙，且不执行任何时段
# ---------------------------------------------------------------------------
def test_third_session_immediately_busy_when_both_slots_advancing(tmp_path):
    mgr = make_manager(tmp_path)
    a = create_session(mgr, {"durations": [3] * 4, "evaluations": [],
                              "max_checkpoints": 0, "max_rerun_batches": 0})
    b = create_session(mgr, {"durations": [3] * 4, "evaluations": [],
                              "max_checkpoints": 0, "max_rerun_batches": 0})
    c = create_session(mgr, {"durations": [3] * 4, "evaluations": [],
                              "max_checkpoints": 0, "max_rerun_batches": 0})

    entered = {a: threading.Event(), b: threading.Event()}
    release = {a: threading.Event(), b: threading.Event()}
    orig_save = persistence.save_continuation_state

    def blocking_save(sdir, state):
        sid = os.path.basename(sdir.rstrip("/"))
        if sid in entered:
            entered[sid].set()
            wait_for(release[sid], 10)
        return orig_save(sdir, state)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(persistence, "save_continuation_state", blocking_save)
        with ThreadPoolExecutor(max_workers=3) as pool:
            fa = pool.submit(mgr.advance, a, 3)
            wait_for(entered[a])
            fb = pool.submit(mgr.advance, b, 3)
            wait_for(entered[b])

            t0 = time.monotonic()
            with pytest.raises(SessionBusyError) as ei:
                mgr.advance(c, 1)
            elapsed = time.monotonic() - t0
            assert elapsed < 1.0, "报忙必须立即返回，不能排队等待"
            assert ei.value.resident_ids and len(ei.value.resident_ids) == 2

            # 被拒会话没有载入、没有任何进度/事件。
            assert not mgr.is_resident(c)
            st = mgr.read_status(c)
            assert st["clock"] == 0 and st["executed_segments"] == []

            release[a].set()
            release[b].set()
            ra, rb = fa.result(10), fb.result(10)
            assert ra["state_writes"] == rb["state_writes"] == 1

    # 忙状态释放后，第三份可以推进（此时会换出 LRU）。
    rc = mgr.advance(c, 1)
    assert rc["clock"] >= 1
    assert rc["resident_sessions"] == 2


# ---------------------------------------------------------------------------
# 3. 换出卡在磁盘上时，其他驻留会话照常推进/查询
# ---------------------------------------------------------------------------
def test_eviction_disk_stall_does_not_block_other_resident(tmp_path):
    mgr = make_manager(tmp_path)
    victim = create_session(mgr, {"durations": [2] * 4, "evaluations": [],
                                  "max_checkpoints": 0,
                                  "max_rerun_batches": 0})
    other = create_session(mgr, {"durations": [2] * 4, "evaluations": [],
                                 "max_checkpoints": 0,
                                 "max_rerun_batches": 0})
    newcomer = create_session(mgr, {"durations": [2] * 4, "evaluations": [],
                                    "max_checkpoints": 0,
                                    "max_rerun_batches": 0})
    mgr.advance(victim, 2)
    mgr.advance(other, 2)

    entered_v = threading.Event()
    release_v = threading.Event()
    orig_save = persistence.save_continuation_state

    def blocking_save(sdir, state):
        if os.path.basename(sdir.rstrip("/")) == victim:
            entered_v.set()
            wait_for(release_v, 10)
        return orig_save(sdir, state)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(persistence, "save_continuation_state", blocking_save)
        with ThreadPoolExecutor(max_workers=3) as pool:
            f_new = pool.submit(mgr.advance, newcomer, 1)
            wait_for(entered_v)

            # victim 正卡在换出写盘；另一个驻留会话必须能正常推进。
            f_other = pool.submit(mgr.advance, other, 2)
            out_other = f_other.result(5)
            assert len(out_other["advanced_events"]) == 1
            assert out_other["clock"] == 4

            # 查询也不被阻塞（victim 磁盘上仍是上一次完整快照）。
            st_other = mgr.read_status(other)
            assert st_other["clock"] == 4
            st_victim = mgr.read_status(victim)
            assert st_victim["clock"] == 2

            release_v.set()
            out_new = f_new.result(5)

    assert out_new["evicted_session_id"] == victim
    assert out_new["state_writes"] == 2
    assert not mgr.is_resident(victim)
    assert mgr.is_resident(newcomer) and mgr.is_resident(other)


# ---------------------------------------------------------------------------
# 4. 换出失败：报错、受害者保留、进度可查、可重试
# ---------------------------------------------------------------------------
def test_swapout_failure_keeps_victim_and_is_retryable(tmp_path):
    mgr = make_manager(tmp_path)
    v = create_session(mgr, {"durations": [2, 2], "evaluations": [],
                             "max_checkpoints": 0, "max_rerun_batches": 0})
    o = create_session(mgr, {"durations": [2, 2], "evaluations": [],
                             "max_checkpoints": 0, "max_rerun_batches": 0})
    n = create_session(mgr, {"durations": [2, 2], "evaluations": [],
                             "max_checkpoints": 0, "max_rerun_batches": 0})
    mgr.advance(v, 2)
    mgr.advance(o, 1)

    _orig_save = persistence.save_continuation_state

    with pytest.MonkeyPatch.context() as mp:
        def fail_only_v(sdir, state):
            if os.path.basename(sdir.rstrip("/")) == v:
                raise OSError("模拟换出写失败")
            return _orig_save(sdir, state)

        mp.setattr(persistence, "save_continuation_state", fail_only_v)
        with pytest.raises(SwapOutError):
            mgr.advance(n, 1)

    # 受害者仍是驻留且已解除 busy；新会话未载入。
    assert mgr.is_resident(v)
    assert not mgr.is_busy(v)
    assert not mgr.is_resident(n)
    # 已完成进度仍可查（上一次成功快照）。
    assert mgr.read_status(v)["clock"] == 2

    # 故障消除后可重试推进：这次成功换出 v。
    out = mgr.advance(n, 1)
    assert out["evicted_session_id"] == v
    assert out["state_writes"] == 2
    assert mgr.is_resident(n)


# ---------------------------------------------------------------------------
# 5. 载入失败：报错、磁盘进度可查、可重试
# ---------------------------------------------------------------------------
def test_load_failure_progress_queryable_and_retryable(tmp_path):
    mgr = make_manager(tmp_path)
    a = create_session(mgr, {"durations": [2] * 3, "evaluations": [],
                             "max_checkpoints": 0, "max_rerun_batches": 0})
    b = create_session(mgr, {"durations": [2] * 3, "evaluations": [],
                             "max_checkpoints": 0, "max_rerun_batches": 0})
    c = create_session(mgr, {"durations": [2] * 3, "evaluations": [],
                             "max_checkpoints": 0, "max_rerun_batches": 0})
    mgr.advance(a, 2)
    mgr.advance(b, 1)
    mgr.advance(c, 1)  # 换出 a
    assert not mgr.is_resident(a)
    assert mgr.read_status(a)["clock"] == 2

    orig_load = persistence.load_continuation_state
    calls = {"n": 0}

    def flaky_load(sdir):
        if os.path.basename(sdir.rstrip("/")) == a and calls["n"] == 0:
            calls["n"] += 1
            raise OSError("模拟载入失败")
        return orig_load(sdir)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(persistence, "load_continuation_state", flaky_load)
        with pytest.raises(SessionLoadError):
            mgr.advance(a, 1)

    # 磁盘进度依旧可查。
    assert mgr.read_status(a)["clock"] == 2
    # 重试成功（flaky 只失败一次）。
    out = mgr.advance(a, 1)
    assert out["loaded_from_disk"] is True
    assert out["clock"] == 3


# ---------------------------------------------------------------------------
# 6. 恢复驻留的读放大：一份 plan + 一份 state，不读事件
# ---------------------------------------------------------------------------
def test_restore_reads_one_plan_one_state_no_events(tmp_path):
    mgr = make_manager(tmp_path)
    a = create_session(mgr)
    b = create_session(mgr)
    c = create_session(mgr)
    mgr.advance(a, 6)
    mgr.advance(b, 1)
    mgr.advance(c, 1)  # 换出 a
    assert not mgr.is_resident(a)

    counts = {"plan": 0, "state": 0, "events": 0}
    op = persistence.load_plan
    os_ = persistence.load_continuation_state
    oe = persistence.read_events
    with pytest.MonkeyPatch.context() as mp:
        def cp(sd):
            counts["plan"] += 1
            return op(sd)

        def cs(sd):
            counts["state"] += 1
            return os_(sd)

        def ce(sd):
            counts["events"] += 1
            return oe(sd)

        mp.setattr(persistence, "load_plan", cp)
        mp.setattr(persistence, "load_continuation_state", cs)
        mp.setattr(persistence, "read_events", ce)
        out = mgr.advance(a, 1)

    assert counts["plan"] == 1
    assert counts["state"] == 1
    assert counts["events"] == 0
    assert out["loaded_from_disk"] is True


# ---------------------------------------------------------------------------
# 7. 跨评测、每次推进都换出：事件连续不重复，最终权重一致
# ---------------------------------------------------------------------------
def test_cross_evaluation_eviction_every_step(tmp_path):
    mgr = make_manager(tmp_path)
    hero = create_session(mgr)
    f1 = create_session(mgr)
    f2 = create_session(mgr)

    finished_body = None
    for _ in range(120):
        # 先推进两个填充会话，使 hero 下一次推进必然走“载入+换出”。
        mgr.advance(f1, 1)
        mgr.advance(f2, 1)
        body = mgr.advance(hero, 1)
        if body["finished"]:
            finished_body = body
            break

    assert finished_body is not None
    st = mgr.read_status(hero)
    seqs = [e["seq"] for e in st["executed_segments"]]
    assert seqs == list(range(len(seqs)))
    kinds = [e["kind"] for e in st["executed_segments"]]
    assert kinds.count("evaluation") == 2
    assert "checkpoint" in kinds
    assert st["reruns_executed"] == 5

    res = mgr.read_results(hero)
    assert res["consistent_with_uninterrupted"] is True
    assert res["max_abs_diff"] == 0.0

    # 磁盘事件行数与事件数一致，检查点仍只有原编号文件。
    import json

    with open(
        os.path.join(mgr.sdir(hero), "events.jsonl"), encoding="utf-8"
    ) as f:
        lines = [json.loads(line) for line in f if line.strip()]
    assert [e["seq"] for e in lines] == seqs
    ckpts = sorted(
        f for f in os.listdir(mgr.sdir(hero))
        if f.startswith("checkpoint_") and f.endswith(".npz")
    )
    assert ckpts == ["checkpoint_001.npz"]


# ---------------------------------------------------------------------------
# 8. 事件日志只追加：旧内容是新内容的前缀
# ---------------------------------------------------------------------------
def test_event_log_is_append_only(tmp_path):
    mgr = make_manager(tmp_path)
    a = create_session(mgr, {"durations": [2] * 4, "evaluations": [],
                             "max_checkpoints": 0, "max_rerun_batches": 0})
    b = create_session(mgr, {"durations": [2] * 4, "evaluations": [],
                             "max_checkpoints": 0, "max_rerun_batches": 0})
    c = create_session(mgr, {"durations": [2] * 4, "evaluations": [],
                             "max_checkpoints": 0, "max_rerun_batches": 0})
    mgr.advance(a, 2)
    log = os.path.join(mgr.sdir(a), "events.jsonl")
    before = open(log, "rb").read()
    inode_before = os.stat(log).st_ino

    mgr.advance(b, 1)
    mgr.advance(c, 1)  # 换出 a
    mgr.advance(a, 2)  # 恢复并再完成一批

    after = open(log, "rb").read()
    assert after.startswith(before), "已有事件日志被改写"
    assert len(after) > len(before)
    # 同 inode 追加（没有“重写整个文件”）。
    assert os.stat(log).st_ino == inode_before


# ---------------------------------------------------------------------------
# 9. HTTP 层：409 报忙 + 响应字段别名
# ---------------------------------------------------------------------------
@pytest.fixture
def client(tmp_path):
    mgr = ResidencyManager(str(tmp_path))
    app.state.manager = mgr
    with TestClient(app) as c:
        yield c, mgr
    app.state.manager = None


def _post_plan_http(c: TestClient, plan: dict) -> str:
    r = c.post("/plans", json=plan)
    assert r.status_code == 201, r.text
    return r.json()["session_id"]


def test_http_busy_mapping_and_metrics(client):
    c, mgr = client
    simple = {"durations": [3] * 4, "evaluations": [],
              "max_checkpoints": 0, "max_rerun_batches": 0}
    a = _post_plan_http(c, simple)
    b = _post_plan_http(c, simple)
    third = _post_plan_http(c, simple)

    assert c.post(f"/sessions/{a}/advance?seconds=3").status_code == 200
    assert c.post(f"/sessions/{b}/advance?seconds=3").status_code == 200

    # 手工把两个驻留会话标记为忙，模拟两份都在推进。
    with mgr._lock:
        mgr._busy.update([a, b])
    r = c.post(f"/sessions/{third}/advance?seconds=1")
    assert r.status_code == 409
    body = r.json()
    assert body["busy"] is True
    assert body["resident_sessions"] == 2
    assert body["resident_count"] == 2
    assert set(body["busy_sessions"]) == {a, b}
    # 被拒后没有产生任何时段。
    assert c.get(f"/sessions/{third}").json()["executed_segments"] == []
    with mgr._lock:
        mgr._busy.clear()

    # 同一会话并发推进也立即报忙。
    with mgr._lock:
        mgr._busy.add(a)
    r2 = c.post(f"/sessions/{a}/advance?seconds=1")
    assert r2.status_code == 409
    with mgr._lock:
        mgr._busy.discard(a)


def test_http_nonresident_query_and_results(client):
    c, mgr = client
    a = _post_plan_http(c, PLAN)
    others = [_post_plan_http(c, PLAN) for _ in range(2)]
    for _ in range(6):
        c.post(f"/sessions/{a}/advance?seconds=2")
        for o in others:
            c.post(f"/sessions/{o}/advance?seconds=1")
    # 多轮后 a 可能驻留也可能不驻留，但查询始终完整。
    st = c.get(f"/sessions/{a}")
    assert st.status_code == 200
    body = st.json()
    assert body["session_id"] == a
    assert "executed_segments" in body and "limits" in body
    res = c.get(f"/sessions/{a}/results")
    assert res.status_code == 200


def test_http_docs_available(client):
    c, _ = client
    assert c.get("/docs").status_code == 200
    assert c.get("/health").status_code == 200


def test_http_accepts_json_body_seconds(client):
    c, _ = client
    sid = _post_plan_http(c, {"durations": [2, 2], "evaluations": [],
                              "max_checkpoints": 0, "max_rerun_batches": 0})
    r = c.post(f"/sessions/{sid}/advance", json={"seconds": 2})
    assert r.status_code == 200
    assert r.json()["clock"] == 2
    # query 参数与 body 等价可用。
    r2 = c.post(f"/sessions/{sid}/advance?seconds=2")
    assert r2.status_code == 200 and r2.json()["finished"] is True
    # 非正秒数仍为 400；完全不给 seconds 为 422。
    assert c.post(f"/sessions/{sid}/advance",
                 json={"seconds": 0}).status_code == 400
    assert c.post(f"/sessions/{sid}/advance").status_code == 422


def test_persist_failure_same_seconds_retry_does_not_double_advance(tmp_path):
    mgr = make_manager(tmp_path)
    sid = create_session(mgr, {"durations": [3, 3], "evaluations": [],
                               "max_checkpoints": 0, "max_rerun_batches": 0})
    orig_save = persistence.save_continuation_state
    armed = {"fail": True}

    def maybe_fail(sdir, state):
        if armed["fail"] and os.path.basename(sdir.rstrip("/")) == sid:
            raise OSError("模拟推进后状态写失败")
        return orig_save(sdir, state)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(persistence, "save_continuation_state", maybe_fail)
        with pytest.raises(StatePersistError):
            mgr.advance(sid, 3)
        assert mgr.is_resident(sid) and not mgr.is_busy(sid)

        # 故障恢复后以相同 seconds 重试：只补落盘，不把时钟再加 3 秒。
        armed["fail"] = False
        out = mgr.advance(sid, 3)

    assert out.get("replayed_pending") is True
    assert out["clock"] == 3
    assert len(out["advanced_events"]) == 1
    st = mgr.read_status(sid)
    assert st["clock"] == 3 and len(st["executed_segments"]) == 1
    # 事件日志没有因为失败重试而出现重复 seq。
    assert [e["seq"] for e in st["executed_segments"]] == [0]
