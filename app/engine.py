"""固定批容量的连续组批（continuous batching）调度引擎。

规则：
- ``POST /requests`` 只登记请求并立即返回；提示词预填由引擎后台线程分片完成。
  预填完成的请求才进入待生成队列，占用生成批位。
- 有请求可生成时，每个生成轮次之前的预填预算为 ``PREFILL_BUDGET_TOKENS``
  个词元（含 BOS），因此长提示词不会长期占住生成线程。没有可生成请求时，
  预填继续推进，不会停摆。
- 预填在各请求之间按轮转方式公平推进：后到的短提示词可以先完成预填；
  短请求接连进入时，长提示词仍会在每一轮序列里拿到自己的份额。
- 预填期间可查询状态、可受理取消。预填完成前受理的取消立即成为终态，
  此后即使有预填计算结果也直接丢弃，请求不会回到排队/生成。
- 单个请求预填出错只把该请求标记为 failed，不影响其他请求。
- 批容量固定为 ``capacity``。请求在遇到 EOS、达到词元上限或被取消后，
  于下一轮从批中移除，排队请求立即补位。
- 每个请求持有独立的 ``np.random.Generator(seed)``；每轮对整批做一次
  ``TinyRNN.batch_forward``，再逐请求用各自的 RNG 抽样。RNG 只按该请求
  自己的生成轮次推进，与同批其他请求无关，因此独跑与混合组批等价。
- 取消由后台线程外的调用方提交；运行中请求在轮次边界受理，排队/预填中
  请求立即受理。一旦受理，状态终态为 cancelled，不可能再变成 completed。
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .model import BOS_ID, EOS_ID, TinyRNN, encode_prompt

# 请求状态机
QUEUED = "queued"        # 已接单，提示词预填中或预填完成、等待生成批位
RUNNING = "running"      # 已占用生成批位
COMPLETED = "completed"  # 终态：遇到 EOS 或达到 max_tokens
CANCELLED = "cancelled"  # 终态：取消已受理
FAILED = "failed"        # 终态

TERMINAL = (COMPLETED, CANCELLED, FAILED)

# 有请求可生成时，每个生成轮次之前允许推进的预填词元总量（含 BOS）
PREFILL_BUDGET_TOKENS = 16
# 没有可生成请求时，每轮预填预算；保证预填继续推进，但不让后台线程空转
IDLE_PREFILL_BUDGET_TOKENS = 256


@dataclass
class Request:
    id: str
    prompt: str
    seed: int
    max_tokens: int
    status: str = QUEUED
    # 运行期
    rng: np.random.Generator | None = None
    hidden: np.ndarray | None = None
    next_input: int | None = None
    generated: list[int] = field(default_factory=list)
    stop_reason: str | None = None  # eos / max_tokens / cancelled
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    started_round: int | None = None  # 首个实际运行的引擎轮次
    # 预填进度（引擎线程推进，受引擎锁保护）
    prefill_tokens: list[int] = field(default_factory=list)  # [BOS, *prompt_ids]
    prefill_pos: int = 0
    prefill_started_at: float | None = None
    prefill_finished_at: float | None = None

    @property
    def n_generated(self) -> int:
        return len(self.generated)

    @property
    def prompt_tokens_total(self) -> int:
        return len(self.prefill_tokens)

    @property
    def prompt_tokens_prefilled(self) -> int:
        return min(self.prefill_pos, len(self.prefill_tokens))


@dataclass
class RoundRecord:
    round: int
    request_ids: list[str]
    sampled: dict[str, int]
    finished: dict[str, str]  # request_id -> stop_reason
    admitted: list[str]
    batch_size: int
    # 本轮生成之前消耗的预填词元数（含 BOS，按尝试数计）
    prefill_tokens: int = 0
    # 本轮生成之前各请求推进的预填词元数
    prefill_steps: dict[str, int] = field(default_factory=dict)
    # 在本轮生成之前完成预填的请求
    prefill_done: list[str] = field(default_factory=list)


class BatchEngine:
    def __init__(
        self,
        model: TinyRNN,
        capacity: int = 4,
        poll_interval: float = 0.02,
        round_interval: float = 0.0,
    ) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.model = model
        self.capacity = capacity
        self.poll_interval = poll_interval
        # 每轮结束后的可选节拍，便于观察/测试中途取消；默认 0 不拖慢服务
        self.round_interval = round_interval

        self._lock = threading.RLock()
        self._cv = threading.Condition(self._lock)
        self._requests: dict[str, Request] = {}
        # 待预填（按轮转公平推进）
        self._pending_prefill: deque[str] = deque()
        # 预填完成、等待生成批位
        self._ready: deque[str] = deque()
        # 已占用生成批位
        self._active: list[str] = []
        # 已受理、待轮次边界生效的在批取消
        self._cancel: set[str] = set()
        self._round = 0
        self._round_log: deque[RoundRecord] = deque(maxlen=1000)
        self._thread: threading.Thread | None = None
        self._stopping = False
        # 当前生成轮次之前的预填统计（每轮生成前重置）
        self._prefill_attempts = 0
        self._prefill_steps: dict[str, int] = {}
        self._prefill_done: list[str] = []

    # ---------- 生命周期 ----------

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run_loop, name="batch-engine", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        with self._cv:
            self._stopping = True
            self._cv.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None

    # ---------- 对外操作（FastAPI 线程调用） ----------

    def submit(self, req: Request) -> None:
        """接单：只做词表登记/编码，预填交给引擎线程分片完成。"""
        with self._cv:
            if req.id in self._requests:
                raise ValueError(f"duplicate request id: {req.id}")
            self.model.register_prompt(req.prompt)
            prompt_ids = encode_prompt(req.prompt)
            req.prefill_tokens = [BOS_ID, *prompt_ids]
            req.prefill_pos = 0
            req.prefill_started_at = time.time()
            req.hidden = self.model.initial_state()
            req.next_input = BOS_ID  # 与 model.prefill 的初值一致
            req.status = QUEUED
            self._requests[req.id] = req
            self._pending_prefill.append(req.id)
            self._cv.notify_all()

    def request_cancel(self, request_id: str) -> bool:
        """提交取消请求。返回 True 表示本次调用受理了取消。

        - 已处于终态（completed/cancelled/failed）的请求无法再取消。
        - 排队/预填中的请求立即受理为 cancelled，预填结果随后作废。
        - 在批请求在下一个轮次边界受理；该轮已抽样的词元会被剔除。
        """
        with self._cv:
            req = self._requests.get(request_id)
            if req is None or req.status in TERMINAL:
                return False
            if req.status == RUNNING:
                # 在批：轮次边界受理
                self._cancel.add(request_id)
            else:
                # 预填尚未结束（或已预填完但未入批）：立即终态
                self._cancel_request_locked(req)
            self._cv.notify_all()
            return True

    def _cancel_request_locked(self, req: Request) -> None:
        req.status = CANCELLED
        req.stop_reason = "cancelled"
        self._cancel.discard(req.id)
        # 从等待队列移除；即使仍被预填任务短暂持有引用，提交结果时也会因终态丢弃
        if req.id in self._pending_prefill:
            self._pending_prefill.remove(req.id)
        if req.id in self._ready:
            self._ready.remove(req.id)

    def get(self, request_id: str) -> Request | None:
        with self._lock:
            return self._requests.get(request_id)

    def snapshot(self, request_id: str) -> dict | None:
        """在引擎锁内复制请求的可见字段，供 HTTP 层读取（避免并发读到半更新状态）。"""
        with self._lock:
            req = self._requests.get(request_id)
            if req is None:
                return None
            return {
                "id": req.id,
                "prompt": req.prompt,
                "seed": req.seed,
                "max_tokens": req.max_tokens,
                "status": req.status,
                "stop_reason": req.stop_reason,
                "n_generated": req.n_generated,
                "generated": list(req.generated),
                "started_round": req.started_round,
                "error": req.error,
                "prompt_tokens_total": req.prompt_tokens_total,
                "prompt_tokens_prefilled": req.prompt_tokens_prefilled,
            }

    def snapshot_ids(self) -> list[str]:
        with self._lock:
            return list(self._requests.keys())

    def recent_rounds(self, limit: int = 20) -> list[RoundRecord]:
        with self._lock:
            if limit <= 0:
                return list(self._round_log)
            return list(self._round_log)[-limit:]

    def reset_round_log(self) -> None:
        with self._lock:
            self._round_log.clear()

    def wait_terminal(self, request_id: str, timeout: float | None = None) -> Request | None:
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cv:
            while True:
                req = self._requests.get(request_id)
                if req is not None and req.status in TERMINAL:
                    return req
                remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
                if remaining == 0.0:
                    return req
                self._cv.wait(timeout=remaining)

    # ---------- 引擎主循环（单后台线程） ----------

    def _run_loop(self) -> None:
        while True:
            with self._cv:
                while (
                    not self._pending_prefill
                    and not self._ready
                    and not self._active
                    and not self._stopping
                ):
                    self._cv.wait(timeout=self.poll_interval)
                if self._stopping and not self._active:
                    # 停机：在批请求已自然收尾，未完成的预填不再推进
                    return
                has_generation_work = bool(self._ready or self._active)
                has_pending_prefill = bool(self._pending_prefill)

            if has_generation_work:
                with self._cv:
                    # 先让“已预填完成”的请求立即占用空位（有空位即可入批）
                    self._admit_locked()
                    # 每轮生成前推进有限预填：长提示词不会拖住生成
                    self._prefill_attempts = 0
                    self._prefill_steps = {}
                    self._prefill_done = []
                self._prefill_budget(PREFILL_BUDGET_TOKENS)
                with self._cv:
                    # 本轮预填完成的请求也可立刻占用剩余空位
                    self._admit_locked()
                    active_ids = list(self._active)
                if not active_ids:
                    continue
                try:
                    self._run_round(active_ids)
                except Exception as exc:  # 防御：单轮异常不应杀死引擎线程
                    with self._cv:
                        for rid in active_ids:
                            req = self._requests[rid]
                            if req.status not in TERMINAL:
                                req.status = FAILED
                                req.error = repr(exc)
                        self._active = []
                        self._cv.notify_all()
            elif has_pending_prefill:
                # 没有可生成请求：预填继续推进；一旦有请求预填完成，
                # 立刻转入生成节奏，避免在“已有可生成请求”后还超额预填。
                self._prefill_budget(IDLE_PREFILL_BUDGET_TOKENS, stop_when_ready=True)

    # ---------- 预填 ----------

    def _take_prefill_task_locked(
        self,
    ) -> tuple[Request | None, int | None, np.ndarray | None]:
        """从轮转队列取一个待预填词元；队尾重新入列，保证公平推进。"""
        while self._pending_prefill:
            rid = self._pending_prefill.popleft()
            req = self._requests.get(rid)
            if req is None or req.status in TERMINAL:
                continue
            if req.prefill_pos >= len(req.prefill_tokens):
                # 防御：已完成预填却残留在待预填队列
                if req.id not in self._ready:
                    self._ready.append(req.id)
                continue
            return req, req.prefill_tokens[req.prefill_pos], req.hidden
        return None, None, None

    def _prefill_budget(self, budget: int, stop_when_ready: bool = False) -> int:
        """推进至多 ``budget`` 个预填词元（含 BOS）。

        每个词元单独计算，锁只在取任务/提交结果时短暂持有，因此预填期间
        状态查询与取消都能被及时处理。

        ``stop_when_ready`` 用于“当前没有可生成请求”的空闲推进：一旦有请求
        预填完成、随时可以开始生成，就立刻停止追加预填，让主循环先去生成。
        """
        spent = 0
        while spent < budget:
            with self._cv:
                if self._stopping:
                    break
                if stop_when_ready and self._ready:
                    break
                req, token_id, hidden = self._take_prefill_task_locked()
                if req is None:
                    break

            # 单步预填在锁外计算；与 model.prefill 使用同一算子，逐位一致
            error: Exception | None = None
            hidden_out: np.ndarray | None = None
            try:
                hidden_out = self.model.prefill_step(int(token_id), hidden)
            except Exception as exc:  # 只影响本请求
                error = exc

            with self._cv:
                spent += 1
                if req.status in TERMINAL:
                    # 预填期间取消已受理：晚到的结果直接作废
                    continue
                if error is not None:
                    req.status = FAILED
                    req.error = repr(error)
                    self._cv.notify_all()
                    continue
                req.hidden = hidden_out
                req.prefill_pos += 1
                self._prefill_steps[req.id] = self._prefill_steps.get(req.id, 0) + 1
                if req.prefill_pos >= len(req.prefill_tokens):
                    req.prefill_finished_at = time.time()
                    req.next_input = int(token_id)
                    if req.rng is None:
                        req.rng = np.random.default_rng(req.seed)
                    if req.status not in TERMINAL and req.id not in self._ready:
                        self._ready.append(req.id)
                    self._prefill_done.append(req.id)
                else:
                    self._pending_prefill.append(req.id)
                self._cv.notify_all()
        with self._cv:
            self._prefill_attempts += spent
        return spent

    # ---------- 组批 ----------

    def _admit_locked(self) -> list[str]:
        """用预填完成的请求把批补到固定容量，返回本轮新准入的请求 id。"""
        admitted: list[str] = []
        while len(self._active) < self.capacity and self._ready:
            rid = self._ready.popleft()
            req = self._requests[rid]
            if req.status in TERMINAL:
                continue
            if rid in self._cancel:
                # 防御：已受理取消的请求不应入批
                self._cancel_request_locked(req)
                continue
            # 不变式：只有预填完成的请求才允许占用生成批位
            if req.prefill_pos < len(req.prefill_tokens):
                req.status = FAILED
                req.error = "internal: admitted before prefill complete"
                continue
            req.status = RUNNING
            req.started_round = self._round + 1  # 下一轮才首次执行
            self._active.append(rid)
            admitted.append(rid)
        return admitted

    def _run_round(self, active_ids: list[str]) -> None:
        with self._lock:
            reqs = [self._requests[rid] for rid in active_ids]
            token_in = np.asarray([r.next_input for r in reqs], dtype=np.int64)
            hidden_in = np.vstack([r.hidden for r in reqs])

        # 每轮全批仅一次 CPU 批量前向
        hidden_out, logits = self.model.batch_forward(token_in, hidden_in)
        probs = self.model.softmax(logits)

        sampled: dict[str, int] = {}
        for i, req in enumerate(reqs):
            # 各请求独立 RNG，仅按自身生成轮次消费随机数
            token_id = int(req.rng.choice(len(probs[i]), p=probs[i]))
            sampled[req.id] = token_id
            req.hidden = hidden_out[i]
            req.generated.append(token_id)
            req.next_input = token_id

        finished: dict[str, str] = {}
        with self._cv:
            self._round += 1
            round_no = self._round

            for req in reqs:
                token_id = sampled[req.id]
                if req.id in self._cancel:
                    # 取消优先受理：该轮已抽样的词元不计入结果
                    req.generated.pop()
                    req.status = CANCELLED
                    req.stop_reason = "cancelled"
                    finished[req.id] = "cancelled"
                elif token_id == EOS_ID:
                    req.status = COMPLETED
                    req.stop_reason = "eos"
                    finished[req.id] = "eos"
                elif req.n_generated >= req.max_tokens:
                    req.status = COMPLETED
                    req.stop_reason = "max_tokens"
                    finished[req.id] = "max_tokens"

            self._cancel.difference_update(finished.keys())
            survivors = [rid for rid in active_ids if rid not in finished]
            self._active = survivors
            # 下一轮立即补位（记录补位发生在哪一轮）
            admitted = self._admit_locked()

            self._round_log.append(
                RoundRecord(
                    round=round_no,
                    request_ids=list(active_ids),
                    sampled=sampled,
                    finished=finished,
                    admitted=admitted,
                    batch_size=len(active_ids),
                    prefill_tokens=self._prefill_attempts,
                    prefill_steps=dict(self._prefill_steps),
                    prefill_done=list(self._prefill_done),
                )
            )
            self._cv.notify_all()
        if self.round_interval:
            time.sleep(self.round_interval)
