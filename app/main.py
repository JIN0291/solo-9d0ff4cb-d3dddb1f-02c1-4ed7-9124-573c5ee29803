"""FastAPI 入口：提交生成请求、查询结果、取消，并查看近期轮次。"""

from __future__ import annotations

import os
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .engine import BatchEngine, Request
from .model import TinyRNN, tokenize_text


class CreateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, description="提示词文本")
    seed: int = Field(..., description="随机种子，决定抽样序列")
    max_tokens: int = Field(..., gt=0, le=512, description="最多生成词元数")


class RequestSummary(BaseModel):
    id: str
    prompt: str
    seed: int
    max_tokens: int
    status: str
    stop_reason: str | None
    n_generated: int


class RequestDetail(RequestSummary):
    generated_token_ids: list[int]
    generated_tokens: list[str]
    started_round: int | None
    error: str | None
    prompt_tokens_total: int = Field(..., description="待预填词元数（含 BOS）")
    prompt_tokens_prefilled: int = Field(..., description="已完成的预填词元数")


class CancelResponse(BaseModel):
    id: str
    cancelled: bool
    status: str


class RoundView(BaseModel):
    round: int
    batch_size: int
    request_ids: list[str]
    sampled: dict[str, int]
    finished: dict[str, str]
    admitted: list[str] = Field(..., description="本轮收尾时准入、下一轮开始运行的请求 id")
    prefill_tokens: int = Field(0, description="本轮生成前消耗的预填词元数（含 BOS）")
    prefill_steps: dict[str, int] = Field(default_factory=dict, description="本轮生成前各请求推进的预填词元数")
    prefill_done: list[str] = Field(default_factory=list, description="本轮生成前完成预填的请求 id")


def _detail_view(engine: BatchEngine, model: TinyRNN, request_id: str) -> RequestDetail | None:
    snap = engine.snapshot(request_id)
    if snap is None:
        return None
    return RequestDetail(
        id=snap["id"],
        prompt=snap["prompt"],
        seed=snap["seed"],
        max_tokens=snap["max_tokens"],
        status=snap["status"],
        stop_reason=snap["stop_reason"],
        n_generated=snap["n_generated"],
        generated_token_ids=snap["generated"],
        generated_tokens=[model.decode(t) for t in snap["generated"]],
        started_round=snap["started_round"],
        error=snap["error"],
        prompt_tokens_total=snap["prompt_tokens_total"],
        prompt_tokens_prefilled=snap["prompt_tokens_prefilled"],
    )


def _summary(snap: dict) -> RequestSummary:
    return RequestSummary(
        id=snap["id"],
        prompt=snap["prompt"],
        seed=snap["seed"],
        max_tokens=snap["max_tokens"],
        status=snap["status"],
        stop_reason=snap["stop_reason"],
        n_generated=snap["n_generated"],
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    capacity = int(os.environ.get("BATCH_CAPACITY", "4"))
    round_interval = float(os.environ.get("ROUND_INTERVAL", "0"))
    app.state.model = TinyRNN()
    app.state.engine = BatchEngine(
        app.state.model,
        capacity=capacity,
        round_interval=round_interval,
    )
    app.state.engine.start()
    try:
        yield
    finally:
        app.state.engine.stop()


app = FastAPI(
    title="连续组批 NumPy 小模型服务",
    version="1.0.0",
    description=(
        "固定批容量的连续组批推理服务。POST /requests 接单即返回；提示词预填"
        "由引擎后台分片推进，预填完成后才占用生成批位；有请求可生成时，每轮"
        "生成前的预填量上限为 16 个词元（含 BOS）。相同输入在独跑与混合组批下"
        "产生完全相同的词元序列；支持查询结果、预填期取消与查看每轮组批情况。"
    ),
    lifespan=lifespan,
)


@app.post("/requests", response_model=RequestDetail, status_code=202, tags=["requests"])
def create_request(body: CreateRequest) -> RequestDetail:
    if not tokenize_text(body.prompt):
        raise HTTPException(
            status_code=422,
            detail="prompt must contain at least one alphanumeric word",
        )
    engine: BatchEngine = app.state.engine
    model: TinyRNN = app.state.model
    req = Request(
        id=uuid.uuid4().hex,
        prompt=body.prompt,
        seed=int(body.seed),
        max_tokens=body.max_tokens,
    )
    engine.submit(req)
    return _detail_view(engine, model, req.id)


@app.get("/requests", response_model=list[RequestSummary], tags=["requests"])
def list_requests() -> list[RequestSummary]:
    engine: BatchEngine = app.state.engine
    out = []
    for rid in engine.snapshot_ids():
        snap = engine.snapshot(rid)
        if snap is not None:
            out.append(_summary(snap))
    return out


@app.get("/requests/{request_id}", response_model=RequestDetail, tags=["requests"])
def get_request(request_id: str) -> RequestDetail:
    engine: BatchEngine = app.state.engine
    model: TinyRNN = app.state.model
    detail = _detail_view(engine, model, request_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="request not found")
    return detail


@app.post("/requests/{request_id}/cancel", response_model=CancelResponse, tags=["requests"])
def cancel_request(request_id: str) -> CancelResponse:
    engine: BatchEngine = app.state.engine
    before = engine.snapshot(request_id)
    if before is None:
        raise HTTPException(status_code=404, detail="request not found")
    accepted = engine.request_cancel(request_id)
    if not accepted:
        raise HTTPException(
            status_code=409,
            detail=f"request already in terminal state: {before['status']}/{before['stop_reason']}",
        )
    engine.wait_terminal(request_id, timeout=5.0)
    after = engine.snapshot(request_id)
    return CancelResponse(id=request_id, cancelled=True, status=after["status"])


@app.get("/rounds", response_model=list[RoundView], tags=["rounds"])
def recent_rounds(limit: int = 20) -> list[RoundView]:
    engine: BatchEngine = app.state.engine
    return [
        RoundView(
            round=rec.round,
            batch_size=rec.batch_size,
            request_ids=rec.request_ids,
            sampled=rec.sampled,
            finished=rec.finished,
            admitted=rec.admitted,
            prefill_tokens=rec.prefill_tokens,
            prefill_steps=rec.prefill_steps,
            prefill_done=rec.prefill_done,
        )
        for rec in engine.recent_rounds(limit=limit)
    ]


@app.get("/health", tags=["meta"])
def health() -> dict[str, str]:
    return {"status": "ok"}
