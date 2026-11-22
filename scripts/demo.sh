#!/usr/bin/env bash
# 端到端手工演示：接单即返回 -> 预填/生成进度 -> 取消 -> 查看轮次
set -euo pipefail
BASE="${BASE:-http://127.0.0.1:8000}"

submit() {
  curl -s -X POST "$BASE/requests" -H 'Content-Type: application/json' \
    -d "{\"prompt\":\"$1\",\"seed\":$2,\"max_tokens\":$3}"
}

id_of() {
  python3 -c 'import sys,json;print(json.load(sys.stdin)["id"])'
}

echo "== 提交两个长请求（占满容量 4 中的 2 槽）、一个长提示词和一个短请求 =="
A=$(submit "alpha bravo charlie delta" 1031 300 | id_of)
B=$(submit "echo foxtrot golf hotel" 6981 300 | id_of)
LONG_PROMPT=$(python3 -c 'print(" ".join(f"word{i}" for i in range(120)))')
L=$(submit "$LONG_PROMPT" 42 20 | id_of)
C=$(submit "india juliet kilo lima" 303 20 | id_of)
echo "A=$A B=$B L=$L C=$C"

echo "== 接单后立即查询：应看到 queued 与预填进度 =="
curl -s "$BASE/requests/$L" | python3 -c 'import sys,json;d=json.load(sys.stdin);print("L:",d["status"],"prefill",d["prompt_tokens_prefilled"],"/",d["prompt_tokens_total"])'

echo "== 预填期间取消 L：晚到的预填结果作废 =="
curl -s -X POST "$BASE/requests/$L/cancel"; echo
sleep 0.3
curl -s "$BASE/requests/$L" | python3 -c 'import sys,json;d=json.load(sys.stdin);print("L 终态:",d["status"],d["stop_reason"],"n_generated=",d["n_generated"])'

echo "== 立即取消 A =="
curl -s -X POST "$BASE/requests/$A/cancel"; echo

echo "== 等待 B/C 结束 =="
for id in "$B" "$C"; do
  for _ in $(seq 1 100); do
    st=$(curl -s "$BASE/requests/$id" | python3 -c 'import sys,json;print(json.load(sys.stdin)["status"])')
    [ "$st" = "completed" ] || [ "$st" = "cancelled" ] && break
    sleep 0.2
  done
  echo "$id -> $st"
done

echo "== A 的终态（应为 cancelled，重复取消返回 409） =="
curl -s "$BASE/requests/$A" | python3 -m json.tool | grep -E 'status|stop_reason|n_generated'
curl -s -o /dev/null -w '重复取消 HTTP %{http_code}\n' -X POST "$BASE/requests/$A/cancel"

echo "== 最近 5 轮组批情况（含每轮生成前的预填量） =="
curl -s "$BASE/rounds?limit=5" | python3 -m json.tool
