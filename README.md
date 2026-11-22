# 连续组批 NumPy 小模型推理服务

一个用 FastAPI + 纯 NumPy 实现的固定批容量连续组批（continuous batching）推理服务。
推理工程师可以提交 `(prompt, seed, max_tokens)`，复现异常续写、查询结果或取消请求，
并通过 `/rounds` 查看近期每一轮批里有哪些请求、每轮之前推进了多少预填。

本版本把 **提示词预填（prefill）** 从接单路径和生成路径里拆了出来：
`POST /requests` 接单即返回，预填由引擎后台线程分片推进；只有预填完成的请求
才能占用生成批位。长提示词不会再拖住已经在生成的请求，长短混跑保持同一组批队列。

## 目录结构

```
app/
  model.py    # 纯 NumPy 单隐藏层 tanh RNN（固定权重、128 词表、EOS 词元）
  engine.py   # 后台调度线程：分片预填、固定容量组批、一轮一次批量前向、补位与取消
  main.py     # FastAPI 路由
scripts/
  verify.py   # 数值等价/独跑对比/预填调度/取消补位/HTTP 冒烟 核对脚本（270+ 项断言）
```

## 启动

```bash
docker compose up --build
# 浏览器打开交互文档
open http://localhost:8000/docs
```

无 Docker 时：

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --port 8000
```

环境变量：`BATCH_CAPACITY`（默认 4）、`ROUND_INTERVAL`（每轮间隔秒，默认 0）。

## API

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/requests` | 提交 `{prompt, seed, max_tokens}`，立即返回请求 id 与初始状态（202，`status=queued`） |
| GET | `/requests` | 全部请求摘要 |
| GET | `/requests/{id}` | 单个请求详情（状态、词元 id 与可读词元、停止原因、预填进度） |
| POST | `/requests/{id}/cancel` | 取消；预填/排队中立即受理，在批请求下一轮边界受理；终态返回 409，未知 id 返回 404 |
| GET | `/rounds?limit=20` | 近期每轮：在批请求、抽样词元、结束/取消、补位、本轮生成前的预填量 |
| GET | `/health` | 健康检查 |

请求详情里 `prompt_tokens_total` 是待预填词元数（含 BOS），
`prompt_tokens_prefilled` 是已完成数；预填期间可随时查询。

## 关键语义

- **接单即返回，预填后台推进**：`POST /requests` 只做词表登记/编码并入待预填队列，
  不等待模型计算。请求状态先是 `queued`，预填完成后才进入待生成队列。
- **每轮生成前预填最多 16 个词元（含 BOS）**：只要有请求可生成，调度线程在每一轮
  生成之前最多推进 `PREFILL_BUDGET_TOKENS = 16` 个预填词元，然后照常做一次批量前向。
  因此无论提示词多长，生成轮次都按固定节奏推进。没有可生成请求时，预填继续推进
  （空闲预算更大，且一旦有请求预填完成就立即转入生成节奏）。
- **公平轮转 + 后到短请求可超车**：预填任务按请求轮转取词元，每推进一个词元就把该
  请求放回队尾。短提示词只需少量词元即可完成预填，故可以先于长提示词入批；
  短请求接连进入时，长提示词仍会在每轮预填预算中拿到自己的份额、持续前进。
- **预填完成才占批位**：生成批位只从“预填完成”队列里补。在批请求结束时（EOS、
  达到 `max_tokens`、取消），该轮收尾立即补位，下一轮生效；批大小永不超过
  `BATCH_CAPACITY`。
- **预填期可查询/取消**：预填期间状态与进度可查；取消立即把请求置为 `cancelled`。
  若取消受理时某步预填正在计算，该步结果返回后会被直接丢弃，请求不会回到
  `queued`/`running`，也不会产生任何词元。
- **预填错误隔离**：单个请求预填抛错只把该请求标为 `failed` 并记录 `error`，
  其他请求与本轮生成不受影响。
- **一轮一次批量前向**：调度线程每轮把当前在批请求组装成 `(B, H)` 张量，
  对整批只调用一次 `TinyRNN.batch_forward`（两次 NumPy GEMM + softmax），
  再逐请求用各自独立的 `np.random.default_rng(seed)` 抽样。
- **独跑 == 混合组批**：模型权重由固定种子初始化，与请求种子隔离；每个请求
  的 RNG 只按自身生成轮次推进，GEMM 逐行计算不依赖同批其他行。分片预填与一次性
  预填使用同一单步算子，隐状态逐位一致，因此相同 `(prompt, seed, max_tokens)`
  在容量 1 独跑、容量 N 混合组批、分片预填、取消补位后产生完全相同的词元序列
  与停止原因（由 `scripts/verify.py` 实测）。
- **取消即终态**：排队/预填中被取消的请求不进批、零词元；在批请求取消轮已抽样的
  词元会被剔除，状态直接置为 `cancelled`，此后任何取消都返回 409，状态不可能
  再回到 `completed`。

## 核对

```bash
# 引擎级（无需起服务）
python scripts/verify.py
# 含 HTTP 冒烟（先启动服务）
python scripts/verify.py http://127.0.0.1:8000
```
