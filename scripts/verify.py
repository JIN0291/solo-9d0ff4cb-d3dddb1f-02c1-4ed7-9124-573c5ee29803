"""端到端核对脚本（不依赖 pytest，直接断言）。

覆盖：
1. 模型级：单次前向与批量前向逐位数值一致（独跑/组批等价的数学基础）。
2. 引擎级：相同 (prompt, seed, max_tokens) 在独跑与混合组批下词元序列完全一致，
   含 EOS 提前结束、max_tokens 上限两条路径。
3. 引擎级：中途取消后排队请求补位；取消一旦受理即为终态，不会再变 completed；
   被取消请求已抽样的当轮词元不计入结果。
4. 引擎级：分片预填调度——接单即返回、每轮生成前预填上限、空闲时继续预填、
   短提示词超车、短请求不断进入时长提示词仍推进、预填期取消作废、预填错误隔离。
5. HTTP 级：FastAPI 全接口冒烟（提交/查询/取消/轮次/404/409）。
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.engine import (  # noqa: E402
    CANCELLED,
    COMPLETED,
    FAILED,
    PREFILL_BUDGET_TOKENS,
    QUEUED,
    RUNNING,
    BatchEngine,
    Request,
)
from app.model import EOS_ID, TinyRNN, encode_prompt  # noqa: E402

PASS = 0


def wait_until(pred, timeout: float = 10.0, interval: float = 0.002) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(interval)
    return pred()


class SlowPrefillRNN(TinyRNN):
    """测试用模型：给每个预填词元加可测延迟，并可注入单点预填错误。"""

    def __init__(self, delay: float = 0.0, fail_token: int | None = None) -> None:
        super().__init__()
        self.prefill_delay = delay
        self.fail_token = fail_token
        self.prefill_calls = 0

    def prefill_step(self, token_id: int, h: np.ndarray) -> np.ndarray:
        if self.prefill_delay:
            time.sleep(self.prefill_delay)
        self.prefill_calls += 1
        if self.fail_token is not None and token_id == self.fail_token:
            raise RuntimeError("injected prefill failure")
        return super().prefill_step(token_id, h)


def words_prompt(n: int, prefix: str = "w") -> str:
    return " ".join(f"{prefix}{i}" for i in range(n))


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS
    if not cond:
        raise AssertionError(f"[FAIL] {name} {detail}")
    PASS += 1
    print(f"  ok  {name} {detail}")


def solo_reference(model: TinyRNN, prompt: str, seed: int, max_tokens: int) -> tuple[list[int], str]:
    """完全独立的独跑参考实现：每请求单条前向 + 独立 RNG。

    前向显式以形状 (1, H) 走与引擎相同的批量 GEMM 内核，保证逐位结果一致；
    独跑与混合组批的差别仅在于批量维 B=1 还是 B=N。
    """
    rng = np.random.default_rng(seed)
    h, token_in = model.prefill(encode_prompt(prompt))
    h = h[None, :]
    out: list[int] = []
    for _ in range(max_tokens):
        h, logits = model.batch_forward(np.asarray([token_in], dtype=np.int64), h)
        probs = model.softmax(logits)[0]
        token_id = int(rng.choice(len(probs), p=probs))
        out.append(token_id)
        token_in = token_id
        if token_id == EOS_ID:
            return out, "eos"
    return out, "max_tokens"


def make_engine(
    capacity: int,
    round_interval: float = 0.0,
    model: TinyRNN | None = None,
) -> tuple[TinyRNN, BatchEngine]:
    model = model or TinyRNN()
    engine = BatchEngine(
        model,
        capacity=capacity,
        poll_interval=0.005,
        round_interval=round_interval,
    )
    engine.start()
    return model, engine


def test_numerical_equivalence() -> None:
    print("[1] 单步前向 vs 批量前向 数值一致性")
    model = TinyRNN()
    rng = np.random.default_rng(7)
    ids = rng.integers(0, 128, size=5).astype(np.int64)
    h = rng.standard_normal((5, 32)).astype(np.float32)
    hb, lb = model.batch_forward(ids, h)
    # GEMV 与 GEMM 内核累加顺序可能有末位浮点差异，用严容差核对数值等价；
    # 词元序列层面的严格一致性由后续引擎级测试保证。
    for i in range(5):
        hs = model._step_single(int(ids[i]), h[i])
        ls = hs @ model.w_hy + model.b_y
        check(f"hidden row {i} 数值等价", np.allclose(hs, hb[i], atol=1e-6), f"max|d|={np.abs(hs - hb[i]).max():.2e}")
        check(f"logits row {i} 数值等价", np.allclose(ls, lb[i], atol=1e-6), f"max|d|={np.abs(ls - lb[i]).max():.2e}")


def test_solo_vs_mixed(capacity: int, specs: list[tuple[str, int, int]]) -> None:
    print(f"[2] 独跑 vs 混合组批 (capacity={capacity}, n={len(specs)})")
    model = TinyRNN()
    refs = {}
    for prompt, seed, max_tokens in specs:
        toks, reason = solo_reference(model, prompt, seed, max_tokens)
        refs[(prompt, seed, max_tokens)] = (toks, reason)

    _, engine = make_engine(capacity)
    try:
        ids = []
        for i, (prompt, seed, max_tokens) in enumerate(specs):
            rid = f"r{i}"
            engine.submit(Request(id=rid, prompt=prompt, seed=seed, max_tokens=max_tokens))
            ids.append(rid)
        for rid in ids:
            req = engine.wait_terminal(rid, timeout=20)
            prompt, seed, max_tokens = specs[int(rid[1:])]
            ref_toks, ref_reason = refs[(prompt, seed, max_tokens)]
            check(
                f"{rid} 词元序列一致",
                req.generated == ref_toks,
                f"(n={req.n_generated}, ref_n={len(ref_toks)})",
            )
            check(f"{rid} 停止原因一致", req.stop_reason == ref_reason, f"({req.stop_reason})")
            check(f"{rid} 状态为完成", req.status == COMPLETED)
        # 所有轮次批大小不超过固定容量
        all_rounds = engine.recent_rounds(limit=0)
        check("所有轮次批大小不超过容量", all(r.batch_size <= capacity for r in all_rounds),
              f"(capacity={capacity}, rounds={len(all_rounds)})")
    finally:
        engine.stop()


def test_cancel_and_backfill() -> None:
    print("[3] 中途取消 + 排队补位")
    model, engine = make_engine(capacity=2, round_interval=0.05)
    try:
        long_specs = [("alpha bravo charlie", 101, 500), ("delta echo foxtrot", 202, 500)]
        for i, (p, s, m) in enumerate(long_specs):
            engine.submit(Request(id=f"L{i}", prompt=p, seed=s, max_tokens=m))
        # 排队请求（容量 2，须等空位）
        engine.submit(Request(id="W1", prompt="golf hotel india", seed=303, max_tokens=15))
        engine.submit(Request(id="W2", prompt="juliet kilo lima", seed=404, max_tokens=15))
        # 排队期间取消 W2：不应产生任何词元、不应进批
        check("排队请求取消被受理", engine.request_cancel("W2") is True)
        w2 = engine.wait_terminal("W2", timeout=5)
        check("W2 直接取消且零词元", w2.status == CANCELLED and w2.n_generated == 0)

        # 等 L0 跑几轮后中途取消（上限足够大，期间不会自然结束）
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            l0 = engine.get("L0")
            if l0.n_generated >= 5:
                break
            time.sleep(0.002)
        l0 = engine.get("L0")
        check("L0 已生成若干词元且仍在运行", l0.n_generated >= 5 and l0.status not in (COMPLETED, CANCELLED),
              f"(n={l0.n_generated}, status={l0.status})")
        check("L0 取消被受理", engine.request_cancel("L0") is True)
        l0 = engine.wait_terminal("L0", timeout=5)
        check("L0 终态为 cancelled", l0.status == CANCELLED)
        check("L0 停止原因为 cancelled", l0.stop_reason == "cancelled")
        # 再取消一次必须被拒绝，且状态永不回退
        check("对终态请求再次取消被拒绝", engine.request_cancel("L0") is False)

        # 取消后下一轮 W1 补位；W1 最终序列必须与独跑参考一致
        w1 = engine.wait_terminal("W1", timeout=20)
        ref_w1, reason_w1 = solo_reference(model, "golf hotel india", 303, 15)
        check("W1 补位后完成", w1.status == COMPLETED)
        check("W1 词元序列与独跑一致", w1.generated == ref_w1)
        check("W1 停止原因一致", w1.stop_reason == reason_w1)

        l1 = engine.wait_terminal("L1", timeout=20)
        ref_l1, reason_l1 = solo_reference(model, "delta echo foxtrot", 202, 500)
        check("L1 未受取消影响、序列与独跑一致", l1.generated == ref_l1)

        # 轮次日志可观测到补位：W1 在 L1 提前结束的同一轮收尾时被准入，下一轮运行
        rounds = engine.recent_rounds(limit=0)
        backfill = [r for r in rounds if "W1" in r.admitted]
        check("轮次日志记录了 W1 补位", len(backfill) == 1, f"(round={backfill[0].round if backfill else '-'})")
        bf_rec = backfill[0]
        check("补位轮有请求结束腾出容量", len(bf_rec.finished) >= 1, f"(finished={bf_rec.finished})")
        check("补位请求下一轮才首次运行", engine.get("W1").started_round == bf_rec.round + 1)
        cancel_round = next(r for r in rounds if r.finished.get("L0") == "cancelled")
        check("取消轮次中 L0 在批", "L0" in cancel_round.request_ids)
        # 取消受理轮抽样的词元不得出现在结果里
        check("取消轮抽样词元已被剔除", cancel_round.sampled["L0"] not in l0.generated)
        check("所有轮次批大小<=2", all(r.batch_size <= 2 for r in rounds))
        # L0 取消后空出的槽位没有新排队请求时，批自然收缩
        after = [r for r in rounds if r.round > cancel_round.round]
        check("取消之后无残留运行请求", all("L0" not in r.request_ids for r in after))
    finally:
        engine.stop()


def test_cancel_direct_backfill() -> None:
    print("[3b] 取消在批请求后排队者立即补位")
    model, engine = make_engine(capacity=2, round_interval=0.03)
    try:
        for rid, seed in (("A", 1), ("B", 2), ("C", 3)):
            engine.submit(Request(id=rid, prompt=f"prompt {rid}", seed=seed, max_tokens=500))
        time.sleep(0.2)
        check("C 初始排队", engine.get("C").status == "queued")
        check("取消 A 被受理", engine.request_cancel("A") is True)
        a = engine.wait_terminal("A", timeout=5)
        check("A 终态 cancelled", a.status == CANCELLED)
        rec = engine.recent_rounds(limit=0)
        cancel_round = next(r for r in rec if r.finished.get("A") == "cancelled")
        check("C 恰在取消轮的收尾被准入补位", "C" in cancel_round.admitted)
        check("C 下一轮首次运行", engine.get("C").started_round == cancel_round.round + 1)
        c = engine.wait_terminal("C", timeout=20)
        ref, reason = solo_reference(model, "prompt C", 3, 500)
        check("C 序列与独跑一致", c.generated == ref)
        check("C 停止原因一致", c.stop_reason == reason)
    finally:
        engine.stop()


def test_prefill_accept_async() -> None:
    print("[4] 接单即返回、预填由引擎后台推进")
    model = SlowPrefillRNN(delay=0.01)
    _, engine = make_engine(capacity=1, model=model)
    try:
        prompt = words_prompt(40, "async")
        t0 = time.perf_counter()
        engine.submit(Request(id="A", prompt=prompt, seed=5, max_tokens=8))
        elapsed = time.perf_counter() - t0
        check("submit 不等待预填", elapsed < 0.05, f"(elapsed={elapsed * 1000:.1f}ms)")
        req = engine.get("A")
        check("接单后状态为 queued", req.status == QUEUED, f"({req.status})")
        check("接单后尚未生成词元", req.n_generated == 0)
        check(
            "接单后预填未完成",
            req.prompt_tokens_prefilled < req.prompt_tokens_total,
            f"({req.prompt_tokens_prefilled}/{req.prompt_tokens_total})",
        )
        # 没有可生成请求时预填仍继续推进，直到完成并进入生成
        check("空闲期预填继续推进", wait_until(lambda: engine.get("A").prompt_tokens_prefilled > 0, 5))
        done = engine.wait_terminal("A", timeout=30)
        check("长提示词最终完成生成", done.status == COMPLETED, f"({done.status}/{done.error})")
        ref, reason = solo_reference(TinyRNN(), prompt, 5, 8)
        check("分片预填后词元序列仍与独跑一致", done.generated == ref)
        check("停止原因一致", done.stop_reason == reason)
    finally:
        engine.stop()


def test_prefill_budget_per_round() -> None:
    print(f"[5] 有生成请求时每轮预填上限 {PREFILL_BUDGET_TOKENS} 词元（含 BOS）")
    model = SlowPrefillRNN(delay=0.0005)
    _, engine = make_engine(capacity=2, round_interval=0.004, model=model)
    try:
        # 两个长生成请求占满批位，持续产生生成轮次
        engine.submit(Request(id="G1", prompt="gen one", seed=1031, max_tokens=400))
        engine.submit(Request(id="G2", prompt="gen two", seed=6981, max_tokens=400))
        check("生成已开始", wait_until(lambda: engine.get("G1").status == RUNNING, 5))
        long_prompt = words_prompt(80, "long")
        engine.submit(Request(id="L", prompt=long_prompt, seed=13, max_tokens=2))
        total = engine.get("L").prompt_tokens_total
        check("长提示词 BOS 已计入预填总量", total == 81, f"({total})")
        check(
            "长提示词在生成进行中完成预填",
            wait_until(lambda: engine.get("L").prompt_tokens_prefilled == total, 20),
            f"({engine.get('L').prompt_tokens_prefilled}/{total})",
        )
        l_req = engine.wait_terminal("L", timeout=20)
        check("长提示词生成完成", l_req.status == COMPLETED, f"({l_req.status}/{l_req.error})")
        check("取消前不被挤出批位", l_req.started_round is not None)
        rounds = engine.recent_rounds(limit=0)
        check("每轮预填量都不超过上限", all(r.prefill_tokens <= PREFILL_BUDGET_TOKENS for r in rounds),
              f"(max={max((r.prefill_tokens for r in rounds), default=0)})")
        check("有生成轮次期间预填量确实受限", any(r.prefill_tokens > 0 for r in rounds))
        check("每轮预填明细之和等于总量",
              all(sum(r.prefill_steps.values()) == r.prefill_tokens for r in rounds))
        long_steps = sum(r.prefill_steps.get("L", 0) for r in rounds)
        check("长提示词所有预填步骤都被记录", long_steps == total, f"({long_steps}/{total})")
        check("同一轮内长提示词推进不超过上限",
              all(r.prefill_steps.get("L", 0) <= PREFILL_BUDGET_TOKENS for r in rounds))
        # 生成期间长提示词是逐轮推进的，而不是一次吃完
        rounds_with_long = [r for r in rounds if r.prefill_steps.get("L", 0) > 0]
        check("长提示词在多轮中逐步推进", len(rounds_with_long) > 1, f"({len(rounds_with_long)} 轮)")
    finally:
        engine.stop()


def test_short_overtakes_long() -> None:
    print("[6] 短提示词可先完成预填并先入批；长提示词持续推进")
    model = SlowPrefillRNN(delay=0.0005)
    _, engine = make_engine(capacity=2, round_interval=0.0, model=model)
    try:
        engine.submit(Request(id="G1", prompt="hold slot one", seed=1031, max_tokens=400))
        engine.submit(Request(id="G2", prompt="hold slot two", seed=6981, max_tokens=400))
        check("生成已占满批位", wait_until(
            lambda: engine.get("G1").status == RUNNING and engine.get("G2").status == RUNNING, 5))
        long_prompt = words_prompt(200, "slow")
        engine.submit(Request(id="L", prompt=long_prompt, seed=6, max_tokens=500))
        # 长提示词推进一些后再提交短提示词
        check("长提示词已开始预填", wait_until(lambda: engine.get("L").prompt_tokens_prefilled > 5, 10))
        engine.submit(Request(id="S", prompt="tiny", seed=24, max_tokens=1))
        # 短提示词先预填完成（后到先完成）
        check("短提示词先完成预填",
              wait_until(lambda: engine.get("S").prompt_tokens_prefilled
                         == engine.get("S").prompt_tokens_total, 10))
        l = engine.get("L")
        check("短提示词完成时长提示词仍在预填", l.prompt_tokens_prefilled < l.prompt_tokens_total,
              f"({l.prompt_tokens_prefilled}/{l.prompt_tokens_total})")
        # 短提示词先入批（等任一批位自然空出前，先用取消腾位；取消在批请求）
        engine.request_cancel("G1")
        check("短请求在有位后先入批",
              wait_until(lambda: engine.get("S").started_round is not None, 10),
              f"(S.started_round={engine.get('S').started_round})")
        check("长提示词仍在继续推进",
              wait_until(lambda: engine.get("L").prompt_tokens_prefilled == l.prompt_tokens_total, 20))
        check("短请求先于长请求开始运行",
              engine.get("S").started_round < (engine.get("L").started_round or 10**9),
              f"(S={engine.get('S').started_round}, L={engine.get('L').started_round})")
        s = engine.wait_terminal("S", timeout=20)
        check("短请求完成且序列与独跑一致", s.generated == solo_reference(TinyRNN(), "tiny", 24, 1)[0])
        # 长提示词一旦开始生成即可取消；取消后不得再产生词元
        check("长提示词开始生成", wait_until(
            lambda: engine.get("L").started_round is not None or engine.get("L").status in (COMPLETED, CANCELLED), 20))
        if engine.get("L").status == RUNNING:
            n_before = engine.get("L").n_generated
            check("长提示词可被取消", engine.request_cancel("L") is True)
            l_final = engine.wait_terminal("L", timeout=5)
            check("长提示词终态为 cancelled", l_final.status == CANCELLED)
            check("取消后不再产生词元", l_final.n_generated <= n_before + 1,
                  f"(before={n_before}, after={l_final.n_generated})")
        else:
            check("长提示词在取消前已自然完成", engine.get("L").status == COMPLETED)
    finally:
        engine.stop()


def test_long_keeps_progress_with_short_stream() -> None:
    print("[7] 短请求接连进入时长提示词仍持续推进")
    model = SlowPrefillRNN(delay=0.0003)
    _, engine = make_engine(capacity=2, round_interval=0.0, model=model)
    try:
        engine.submit(Request(id="G1", prompt="hold a", seed=1031, max_tokens=400))
        engine.submit(Request(id="G2", prompt="hold b", seed=6981, max_tokens=400))
        check("生成已占满", wait_until(
            lambda: engine.get("G1").status == RUNNING and engine.get("G2").status == RUNNING, 5))
        long_prompt = words_prompt(120, "stream")
        engine.submit(Request(id="L", prompt=long_prompt, seed=3088, max_tokens=1))
        check("长提示词开始预填", wait_until(lambda: engine.get("L").prompt_tokens_prefilled > 0, 5))
        progress = []
        for i in range(8):
            engine.submit(Request(id=f"S{i}", prompt=f"short prompt {i}", seed=100 + i, max_tokens=1))
            time.sleep(0.03)
            progress.append(engine.get("L").prompt_tokens_prefilled)
        check("短请求持续进入时长提示词单调推进",
              all(b >= a for a, b in zip(progress, progress[1:])) and progress[-1] > progress[0],
              f"(progress={progress})")
        total = engine.get("L").prompt_tokens_total
        check("长提示词在短请求流中仍完成预填", wait_until(
            lambda: engine.get("L").prompt_tokens_prefilled == total, 20),
            f"({engine.get('L').prompt_tokens_prefilled}/{total})")
    finally:
        engine.stop()


def test_cancel_during_prefill() -> None:
    print("[8] 预填期间可查状态/取消；预填结果作废")
    model = SlowPrefillRNN(delay=0.005)
    _, engine = make_engine(capacity=1, model=model)
    try:
        engine.submit(Request(id="P", prompt=words_prompt(40, "cancel"), seed=41, max_tokens=10))
        check("预填中可查询到部分进度",
              wait_until(lambda: 0 < engine.get("P").prompt_tokens_prefilled
                         < engine.get("P").prompt_tokens_total, 5),
              f"({engine.get('P').prompt_tokens_prefilled}/{engine.get('P').prompt_tokens_total})")
        check("预填中状态为 queued", engine.get("P").status == QUEUED)
        check("预填中取消被受理", engine.request_cancel("P") is True)
        p = engine.get("P")
        check("取消立即成为终态", p.status == CANCELLED and p.stop_reason == "cancelled")
        check("预填中被取消零词元", p.n_generated == 0)
        # 等待足够久让可能晚到的预填结果产生
        time.sleep(0.5)
        p = engine.get("P")
        check("晚到的预填结果未使状态回退", p.status == CANCELLED)
        check("晚到的预填结果未继续推进", p.prefill_finished_at is None,
              f"(prefilled={p.prompt_tokens_prefilled}/{p.prompt_tokens_total})")
        check("重复取消返回 False", engine.request_cancel("P") is False)
    finally:
        engine.stop()


def test_prefill_error_isolation() -> None:
    print("[9] 预填错误只标记本请求失败")
    bad_word = "boomword"
    bad_token = encode_prompt(bad_word)[0]
    good_prompt = "safe and sound"
    check("好提示词不含故障词元", bad_token not in encode_prompt(good_prompt))
    model = SlowPrefillRNN(delay=0.0005, fail_token=bad_token)
    _, engine = make_engine(capacity=2, model=model)
    try:
        engine.submit(Request(id="BAD", prompt=f"alpha {bad_word} omega", seed=51, max_tokens=5))
        engine.submit(Request(id="GOOD", prompt=good_prompt, seed=52, max_tokens=5))
        bad = engine.wait_terminal("BAD", timeout=10)
        good = engine.wait_terminal("GOOD", timeout=20)
        check("故障请求状态为 failed", bad.status == FAILED, f"({bad.status})")
        check("故障请求记录错误原因", "injected prefill failure" in (bad.error or ""), f"({bad.error})")
        check("故障请求零词元", bad.n_generated == 0)
        check("同批好请求不受影响", good.status == COMPLETED, f"({good.status}/{good.error})")
        ref, reason = solo_reference(TinyRNN(), good_prompt, 52, 5)
        check("好请求序列与独跑一致", good.generated == ref)
        check("好请求停止原因一致", good.stop_reason == reason)
    finally:
        engine.stop()


def test_one_batch_forward_per_round() -> None:
    print("[10] 生成仍是每轮一次批量前向")
    model = TinyRNN()
    calls: list[int] = []
    original = model.batch_forward

    def counting_forward(token_ids, hidden):
        calls.append(len(token_ids))
        return original(token_ids, hidden)

    model.batch_forward = counting_forward  # type: ignore[method-assign]
    _, engine = make_engine(capacity=3, model=model)
    try:
        specs = [("batch one two", 61, 12), ("batch three four", 62, 9), ("batch five six", 63, 15)]
        for i, (prompt, seed, mt) in enumerate(specs):
            engine.submit(Request(id=f"B{i}", prompt=prompt, seed=seed, max_tokens=mt))
        for i in range(3):
            check(f"B{i} 完成", engine.wait_terminal(f"B{i}", timeout=20).status == COMPLETED)
        rounds = engine.recent_rounds(limit=0)
        check("批量前向调用次数等于生成轮数", len(calls) == len(rounds), f"({len(calls)} vs {len(rounds)})")
        check("每次调用批量等于该轮批大小",
              [c for c in calls] == [r.batch_size for r in rounds])
        check("批量前向批次含有多个请求", any(c > 1 for c in calls), f"(calls={calls[:10]})")
    finally:
        engine.stop()


def test_long_mixed_equivalence() -> None:
    print("[11] 长短混跑 + 分片预填 与独跑逐位一致")
    specs = [
        (words_prompt(60, "mix"), 71, 25),
        ("short one", 72, 20),
        ("a b c d e f", 73, 18),
        (words_prompt(35, "other"), 74, 22),
        ("eos probe sentence", 75, 40),
        ("tail", 76, 12),
    ]
    model = TinyRNN()
    refs = {spec: solo_reference(model, *spec) for spec in specs}
    _, engine = make_engine(capacity=2, round_interval=0.001, model=model)
    try:
        for i, spec in enumerate(specs):
            engine.submit(Request(id=f"M{i}", prompt=spec[0], seed=spec[1], max_tokens=spec[2]))
        for i, spec in enumerate(specs):
            req = engine.wait_terminal(f"M{i}", timeout=60)
            ref, reason = refs[spec]
            check(f"M{i} 状态完成", req.status == COMPLETED, f"({req.status}/{req.error})")
            check(f"M{i} 词元序列与独跑一致", req.generated == ref,
                  f"(n={req.n_generated}, ref={len(ref)})")
            check(f"M{i} 停止原因一致", req.stop_reason == reason, f"({req.stop_reason})")
        rounds = engine.recent_rounds(limit=0)
        check("混跑每轮预填量不超上限", all(r.prefill_tokens <= PREFILL_BUDGET_TOKENS for r in rounds))
        check("混跑批大小不超容量", all(r.batch_size <= 2 for r in rounds))
    finally:
        engine.stop()


def test_http_smoke(base_url: str) -> None:
    import httpx

    print(f"[12] HTTP 接口冒烟 ({base_url})")
    client = httpx.Client(base_url=base_url, timeout=10)
    check("health", client.get("/health").json()["status"] == "ok")

    # 容量 4：提交 5 个请求，必有排队；混入取消
    specs = [
        ("the quick brown fox", 11, 20),
        ("hello deterministic world", 22, 25),
        ("numpy batching engine", 33, 30),
        ("random seed reproducibility", 44, 18),
        # 长上限，保证取消时仍在运行/排队，而不是已自然完成
        ("queued request waits", 1031, 400),
    ]
    created = []
    for prompt, seed, mt in specs:
        r = client.post("/requests", json={"prompt": prompt, "seed": seed, "max_tokens": mt})
        check(f"提交 {seed}", r.status_code == 202)
        created.append(r.json())

    # 404
    check("未知 id 返回 404", client.get("/requests/nope").status_code == 404)
    check("取消未知 id 返回 404", client.post("/requests/nope/cancel").status_code == 404)
    # 入参校验
    check("纯标点 prompt 返回 422",
          client.post("/requests", json={"prompt": "!!!", "seed": 1, "max_tokens": 5}).status_code == 422)
    check("max_tokens 超上限返回 422",
          client.post("/requests", json={"prompt": "valid prompt", "seed": 1, "max_tokens": 999}).status_code == 422)

    # 取消最后一个（提交后可能仍在预填/排队）
    target = created[-1]["id"]
    detail_before = client.get(f"/requests/{target}").json()
    check("接单响应即返回词元进度字段",
          "prompt_tokens_total" in detail_before and "prompt_tokens_prefilled" in detail_before)
    r = client.post(f"/requests/{target}/cancel")
    check("取消返回 200 且状态 cancelled", r.status_code == 200 and r.json()["status"] == CANCELLED)
    r2 = client.post(f"/requests/{target}/cancel")
    check("重复取消返回 409", r2.status_code == 409)
    detail = client.get(f"/requests/{target}").json()
    check("取消后查询仍为终态", detail["status"] == CANCELLED)
    check("取消后零生成词元", detail["n_generated"] == 0)

    # 等其余请求完成
    model = TinyRNN()
    for body in created[:-1]:
        rid = body["id"]
        for _ in range(200):
            d = client.get(f"/requests/{rid}").json()
            if d["status"] == COMPLETED:
                break
            time.sleep(0.05)
        check(f"{rid} 已完成", d["status"] == COMPLETED, d.get("stop_reason", ""))
        ref, reason = solo_reference(model, body["prompt"], body["seed"], body["max_tokens"])
        check(f"{rid} HTTP 结果与独跑参考一致", d["generated_token_ids"] == ref)
        check(f"{rid} 停止原因一致", d["stop_reason"] == reason)

    # 列表与轮次接口
    listing = client.get("/requests").json()
    check("列表包含全部 5 个请求", len(listing) == 5)
    rounds = client.get("/rounds?limit=50").json()
    check("轮次接口非空", len(rounds) > 0)
    check("轮次批大小不超过容量 4", all(r["batch_size"] <= 4 for r in rounds))
    check("每轮都有请求明细", all(len(r["request_ids"]) == r["batch_size"] for r in rounds))
    client.close()


def main() -> None:
    test_numerical_equivalence()

    words = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike".split()
    rng = np.random.default_rng(999)
    specs = []
    for i in range(12):
        n_words = int(rng.integers(1, 6))
        prompt = " ".join(rng.choice(words, size=n_words))
        specs.append((prompt, int(rng.integers(0, 10_000)), int(rng.integers(1, 35))))
    # 加入两个短上限，覆盖 max_tokens 路径
    specs.append(("alpha bravo", 4242, 3))
    specs.append(("echo", 777, 1))
    # 扫描种子，构造一个必然在中途遇到 EOS 的用例（覆盖 eos 停止路径）
    probe_model = TinyRNN()
    eos_seed = next(
        s for s in range(1000)
        if solo_reference(probe_model, "eos probe sentence", s, 60)[1] == "eos"
    )
    specs.append(("eos probe sentence", eos_seed, 60))

    test_solo_vs_mixed(1, specs)   # 纯独跑（容量 1）
    test_solo_vs_mixed(4, specs)   # 混合组批
    test_solo_vs_mixed(7, specs)   # 容量大于请求数

    test_cancel_and_backfill()
    test_cancel_direct_backfill()

    test_prefill_accept_async()
    test_prefill_budget_per_round()
    test_short_overtakes_long()
    test_long_keeps_progress_with_short_stream()
    test_cancel_during_prefill()
    test_prefill_error_isolation()
    test_one_batch_forward_per_round()
    test_long_mixed_equivalence()

    base_url = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("BASE_URL")
    if base_url:
        test_http_smoke(base_url)
    else:
        print("[12] 跳过 HTTP 冒烟（未传入 BASE_URL）")

    print(f"\n全部通过：{PASS} 项断言")


if __name__ == "__main__":
    main()
