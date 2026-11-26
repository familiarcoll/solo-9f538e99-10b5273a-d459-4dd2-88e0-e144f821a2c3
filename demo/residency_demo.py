#!/usr/bin/env python3
"""双驻留名额 + 跨评测换出续训的端到端演示（仅标准库）。

需先启动服务，例如：
    APP_DATA_DIR=/tmp/gsb_demo_data \
      PYTHONPATH=/tmp/pylibs uvicorn app.main:app --port 8000
或：
    docker compose up --build

然后另开终端：
    python demo/residency_demo.py
    BASE_URL=http://host:port python demo/residency_demo.py

脚本会：
1. 连提 3 份夜班计划，核对驻留数 1 -> 2 -> 2、状态写次数 1/1/2；
2. 每秒交替推进“主演练”和两份填充会话，逼主演练反复换出/恢复，
   且换出点横跨两场评测；
3. 换出期间查询非驻留会话的进度/时段/结果；
4. 断言事件 seq 连续不重复、重跑数与排程一致、最终权重与不间断训练一致。
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request

BASE_URL = os.environ.get("BASE_URL", "http://127.0.0.1:8000")

PLAN = {
    # 8 批，每批 3 秒；两场评测；只给 1 个检查点 => 跨场复用、重跑 5 批。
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


def call(method: str, path: str, payload: dict | None = None
         ) -> tuple[int, dict]:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        BASE_URL + path,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def advance(sid: str, seconds: int) -> dict:
    status, body = call("POST", f"/sessions/{sid}/advance?seconds={seconds}")
    assert status == 200, (status, body)
    return body


def main() -> int:
    print(f"==> 目标服务 {BASE_URL}")
    status, health = call("GET", "/health")
    assert status == 200, "服务未启动，请先 docker compose up 或运行 uvicorn"
    print("    health:", health)

    # ---- 1. 驻留名额与写次数 -------------------------------------------
    sids = []
    reruns_planned = None
    for i in range(3):
        status, body = call("POST", "/plans", PLAN)
        assert status == 201, body
        sids.append(body["session_id"])
        reruns_planned = body["reruns_total"]
    a, f1, f2 = sids
    print(f"==> 已受理 3 份计划：{[s[:8] for s in sids]}，"
          f"计划重跑 {reruns_planned} 批")

    r1 = advance(a, 1)
    r2 = advance(f1, 1)
    r3 = advance(f2, 1)
    print("    第 1 份首推：驻留", r1["resident_sessions"],
          "状态写", r1["state_writes"])
    print("    第 2 份首推：驻留", r2["resident_sessions"],
          "状态写", r2["state_writes"])
    print("    第 3 份首推：驻留", r3["resident_sessions"],
          "状态写", r3["state_writes"],
          "换出", str(r3["evicted_session_id"])[:8])
    assert r1["resident_sessions"] == 1 and r1["state_writes"] == 1
    assert r2["resident_sessions"] == 2 and r2["state_writes"] == 1
    assert r3["resident_sessions"] == 2 and r3["state_writes"] == 2
    assert r3["evicted_session_id"] in (a, f1)

    # ---- 2. 跨评测反复换出/恢复 ----------------------------------------
    print("==> 开始每秒交替推进，逼迫主演练反复换出/恢复（横跨两场评测）")
    swap_loads = 0
    last_report = -1
    for step in range(120):
        # 推进两个填充会话，使主演练下一次推进时名额已满且存在空闲受害者。
        advance(f1, 1)
        advance(f2, 1)
        body = advance(a, 1)
        if body.get("loaded_from_disk"):
            swap_loads += 1
        clock = body["clock"]
        if clock // 5 != last_report // 5:
            res_ids = [x[:8] for x in body["resident_session_ids"]]
            print(f"    step={step:>3} clock={clock:>2} "
                  f"events(+{len(body['advanced_events'])}) "
                  f"residents={body['resident_sessions']}{res_ids} "
                  f"writes={body['state_writes']} "
                  f"evict={str(body['evicted_session_id'])[:8]}")
            last_report = clock
        if body["finished"]:
            print(f"    主演练完成于 step={step}，累计恢复驻留 {swap_loads} 次")
            break
    else:
        raise AssertionError("120 步内未完成")

    assert swap_loads >= 3, "应当发生多次换出后恢复"

    # ---- 3. 非驻留查询 --------------------------------------------------
    status, mid = call("GET", f"/sessions/{a}")
    assert status == 200
    seqs = [e["seq"] for e in mid["executed_segments"]]
    assert seqs == list(range(len(seqs))), "事件 seq 不连续/重复"
    kinds = [e["kind"] for e in mid["executed_segments"]]
    print("==> 查询主演练：resident =", mid["resident"],
          "clock =", mid["clock"], "时段数 =", len(seqs))
    print("    时段序列:", "".join(
        {"train": "T", "checkpoint": "C", "evaluation": "E",
         "idle": "i"}.get(k, "?") for k in kinds))
    assert kinds.count("evaluation") == 2
    assert mid["reruns_executed"] == reruns_planned == 5

    # 专门把 a 换出，再验证未驻留查询不占名额。
    advance(f1, 5)
    advance(f2, 5)
    status, mid2 = call("GET", f"/sessions/{a}")
    assert status == 200 and len(mid2["executed_segments"]) == len(seqs)
    print("    换出后查询正常：", mid2["session_id"][:8],
          "resident =", mid2["resident"])

    # ---- 4. 结果一致性 --------------------------------------------------
    status, results = call("GET", f"/sessions/{a}/results")
    assert status == 200, results
    print("==> 结果：finished =", results["finished"],
          "reruns =", results["reruns_executed"],
          "max_abs_diff =", results["max_abs_diff"])
    for ev in results["evaluations"]:
        print(f"    评测 {ev['eval_id']}: 用检查点 "
              f"{ev['used_checkpoint_no']}（{ev['used_checkpoint_batches']} 批）"
              f" MSE={ev['mse']:.6f}")
    assert results["consistent_with_uninterrupted"] is True
    assert results["max_abs_diff"] == 0.0

    # 列表接口也带驻留概览。
    status, listing = call("GET", "/sessions")
    assert status == 200
    print("==> /sessions 共", len(listing["sessions"]),
          "份；当前驻留", listing["resident_sessions"],
          [x[:8] for x in listing["resident_ids"]])

    print("\n✅ 双驻留换出 + 跨评测续训全部核对通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
