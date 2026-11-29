#!/usr/bin/env bash
# End-to-end HTTP smoke test for a live Hy4-flash gr8 S2 + g6front-rs server (the hy4 front-end dialect).
set -euo pipefail
URL="${1:-http://127.0.0.1:8080}"
echo "# hy4 smoketest against $URL"

# 1. /v1/models check
MODELS=$(curl -fsS "$URL/v1/models")
echo "$MODELS" | jq -e '.data | length >= 1' >/dev/null
MODEL_ID=$(echo "$MODELS" | jq -r '.data[0].id')
echo "1. /v1/models OK: id=$MODEL_ID"

# 2. Greedy math sanity check (reasoning split, no raw :opensource tags in content)
RESP=$(curl -fsS "$URL/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"$MODEL_ID\",\"temperature\":0,\"max_tokens\":256,\"messages\":[{\"role\":\"user\",\"content\":\"What is 17 * 23? Answer with just the number.\"}]}")
TXT=$(echo "$RESP" | jq -r '.choices[0].message.content // ""')
REAS=$(echo "$RESP" | jq -r '.choices[0].message.reasoning_content // .choices[0].message.reasoning // ""')
echo "2. Greedy math reply: content=$TXT (reasoning ${#REAS} chars)"
echo "$TXT" | grep -q "391" || { echo "FAIL: expected 391 in content, got: $TXT"; exit 1; }
echo "$TXT" | grep -q ":opensource>" && { echo "FAIL: raw :opensource tag leaked into content: $TXT"; exit 1; }

# 3. Deterministic repeat check with thinking off (temperature=0, enable_thinking=false)
RESP2=$(curl -fsS "$URL/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"$MODEL_ID\",\"temperature\":0,\"max_tokens\":64,\"chat_template_kwargs\":{\"enable_thinking\":false},\"messages\":[{\"role\":\"user\",\"content\":\"List the first five prime numbers separated by commas.\"}]}")
RESP3=$(curl -fsS "$URL/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"$MODEL_ID\",\"temperature\":0,\"max_tokens\":64,\"chat_template_kwargs\":{\"enable_thinking\":false},\"messages\":[{\"role\":\"user\",\"content\":\"List the first five prime numbers separated by commas.\"}]}")
T2=$(echo "$RESP2" | jq -r '.choices[0].message.content // ""')
T3=$(echo "$RESP3" | jq -r '.choices[0].message.content // ""')
[ -n "$T2" ] || { echo "FAIL: empty content on thinking-off repeat check"; exit 1; }
[ "$T2" = "$T3" ] || { echo "FAIL: non-deterministic greedy reply"; exit 1; }
echo "$T2" | grep -q ":opensource>" && { echo "FAIL: raw :opensource tag leaked with thinking off: $T2"; exit 1; }
echo "3. Deterministic thinking-off greedy OK: $T2"

# 4. Tool-calling check (structured tool_calls, no raw :opensource tags)
TOOL_REQ=$(jq -n --arg m "$MODEL_ID" '{
  model: $m, temperature: 0, max_tokens: 512,
  tools: [{
    type: "function",
    function: {
      name: "get_weather",
      description: "Get the current weather for a city",
      parameters: {type: "object", properties: {city: {type: "string"}}, required: ["city"]}
    }
  }],
  messages: [{role: "user", content: "What is the weather in Paris? Use the get_weather tool."}]
}')
TOOL_RESP=$(curl -fsS "$URL/v1/chat/completions" -H 'Content-Type: application/json' -d "$TOOL_REQ")
echo "$TOOL_RESP" | jq -e '.choices[0].finish_reason == "tool_calls"' >/dev/null || { echo "FAIL: expected finish_reason=tool_calls: $TOOL_RESP"; exit 1; }
echo "$TOOL_RESP" | jq -e '.choices[0].message.tool_calls[0].function.name == "get_weather"' >/dev/null || { echo "FAIL: expected get_weather tool call: $TOOL_RESP"; exit 1; }
echo "$TOOL_RESP" | jq -e '.choices[0].message.tool_calls[0].function.arguments | fromjson | .city | test("Paris")' >/dev/null || { echo "FAIL: expected city=Paris in tool args: $TOOL_RESP"; exit 1; }
TOOL_CONTENT=$(echo "$TOOL_RESP" | jq -r '.choices[0].message.content // ""')
echo "$TOOL_CONTENT" | grep -q ":opensource>" && { echo "FAIL: raw :opensource tag leaked into tool reply content: $TOOL_CONTENT"; exit 1; }
echo "4. Tool-calling OK: $(echo "$TOOL_RESP" | jq -c '.choices[0].message.tool_calls[0].function')"

# 5. Concurrent 4-session batch sanity check
for i in 1 2 3 4; do
  curl -fsS "$URL/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"$MODEL_ID\",\"temperature\":0,\"max_tokens\":32,\"chat_template_kwargs\":{\"enable_thinking\":false},\"messages\":[{\"role\":\"user\",\"content\":\"Write a short greeting #$i.\"}]}" \
    > "/tmp/hy4-smoke-$i.json" &
done
wait
for i in 1 2 3 4; do
  jq -e '(.choices[0].message.content // "") | length > 0' "/tmp/hy4-smoke-$i.json" >/dev/null
done
rm -f /tmp/hy4-smoke-*.json
echo "5. Concurrent 4-session batch OK"
echo "HY4_SMOKETEST: ALL PASS"
