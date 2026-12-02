#!/usr/bin/env bash
# End-to-end test: start llm-server, exercise every model in models/ through the
# llm CLI with a short TTL, confirm eviction, then stop the server.
# Usage: scripts/e2e.sh [model ...]   (defaults to all directories in models/)
set -uo pipefail
cd "$(dirname "$0")/.."

# Keep temp files inside the project: torch needs a writable temp dir when
# server.py is imported, and the server inherits the fd for $LOG below, which
# AppArmor revalidates against the profile at exec.
export TMPDIR="$PWD/tmp"
mkdir -p "$TMPDIR" || exit 1
# The profile grants no write access to __pycache__ or $HOME; see run.sh.
export PYTHONDONTWRITEBYTECODE=1
export CUDA_CACHE_PATH="$TMPDIR/cuda-cache"

PORT=8098
export LLM_HOST=127.0.0.1  # the server under test, not the caller's
TTL=2  # eviction monitor polls every 5s, so waits below are TTL + 6
LOG="$(mktemp)"
MODELS=("$@")
if [ ${#MODELS[@]} -eq 0 ]; then
	MODELS=($(ls -d models/*/ | xargs -n1 basename))
fi

TOOLS="$(mktemp)"
cat > "$TOOLS" <<'EOF'
[{"type": "function", "function": {"name": "get_weather", "description": "Get the weather for a city",
  "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
EOF

# Run the server under the AppArmor profile when it is loaded, so the tests
# exercise the same confinement as run.sh. Checked by entering the profile,
# not by looking in /etc/apparmor.d: an installed but unloaded profile would
# make aa-exec fail and the server never start.
CONFINE=""
if aa-exec -p llm-server -- true 2> /dev/null; then
	CONFINE="aa-exec -p llm-server --"
else
	echo "note: the llm-server AppArmor profile is not loaded; running unconfined" >&2
fi

PORT=$PORT $CONFINE venv/bin/python -c "import server, uvicorn; uvicorn.run(server.app, host='127.0.0.1', port=$PORT)" > "$LOG" 2>&1 &
PID=$!
trap 'kill $PID 2>/dev/null; wait $PID 2>/dev/null; echo; echo "--- server log:"; cat "$LOG"; rm -f "$LOG" "$TOOLS"' EXIT

for i in $(seq 1 30); do
	curl -sf "http://127.0.0.1:$PORT/list" > /dev/null 2>&1 && break
	sleep 0.5
done

fail=0
# Run a command, print its output, and fail unless the output contains $1.
expect() {
	local pattern="$1"; shift
	local out; out="$("$@" 2>&1)"
	echo "$out"
	grep -q -- "$pattern" <<< "$out" || { echo "EXPECTED: $pattern"; fail=1; }
}

for m in "${MODELS[@]}"; do
	echo "=== $m"
	echo "--- load:"
	./llm --port $PORT load "$m" --ttl $TTL || fail=1
	echo "--- run:"
	./llm --port $PORT run "$m" --ttl $TTL --prompt "The capital of France is" --max-tokens 24 --temperature 0.7 || fail=1
	echo "--- run with stop (expect stop_reason: stop):"
	expect "stop_reason: stop" ./llm --port $PORT run "$m" --ttl $TTL --prompt "1, 2, 3, 4," --max-tokens 40 --stop "," --temperature 0.3

	# Scoring: transformers models must cover the text with tokens, find a counting sequence
	# predictable, and use the context; other backends must refuse with a clear 400.
	echo "--- score:"
	backend="$(venv/bin/python -c 'import json, sys; print(json.load(open(sys.argv[1]))["backend"])' "models/$m/model.json")"
	if [ "$backend" = "transformers" ]; then
		sdir="$(mktemp -d)"
		printf '1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12' > "$sdir/count"
		printf 'The wizard Zorblax lives in a tower.\n' > "$sdir/context"
		printf 'Everyone fears Zorblax' > "$sdir/name"
		./llm --port $PORT score "$m" "$sdir/count" --ttl $TTL > "$sdir/count.json" || fail=1
		./llm --port $PORT score "$m" "$sdir/name" --ttl $TTL --top-k 0 > "$sdir/cold.json" || fail=1
		./llm --port $PORT score "$m" "$sdir/name" --ttl $TTL --top-k 0 --context "$sdir/context" > "$sdir/warm.json" || fail=1
		venv/bin/python - "$sdir" <<-'EOF' || fail=1
			import json, sys
			d = sys.argv[1]
			text = open(f"{d}/count").read()
			toks = json.load(open(f"{d}/count.json"))["tokens"]
			assert "".join(text[t["start"]:t["end"]] for t in toks) == text, "tokens do not cover the text in order"
			assert all(len(t["top"]) == 5 for t in toks), "expected the default 5 alternatives per token"
			late = sum(-t["logprob"] for t in toks[-6:]) / 6
			assert late < 1.0, f"counting should be predictable by its end; mean surprisal {late:.2f} nats"
			def name_cost(f):
			    toks = json.load(open(f"{d}/{f}"))["tokens"]
			    assert all(t["top"] == [] for t in toks), "top_k 0 should list no alternatives"
			    return -sum(t["logprob"] for t in toks)
			cold, warm = name_cost("cold.json"), name_cost("warm.json")
			assert warm < cold - 5, f"context should make the name predictable: {cold:.1f} nats cold, {warm:.1f} warm"
			print(f"ok: counting ends at {late:.2f} nats/token; name costs {cold:.1f} nats cold, {warm:.1f} with context")
		EOF
		rm -rf "$sdir"
	else
		expect "does not support scoring" ./llm --port $PORT score "$m" README.md --ttl $TTL
	fi

	# Chat mode: models without a chat template (gpt2) must be refused with a clear 400; the rest
	# must answer, render their template and call a tool when asked to.
	echo "--- template:"
	tout="$(mktemp)"
	if ./llm --port $PORT template "$m" --ttl $TTL --system "Be brief." --user "Hi" --no-thinking > "$tout" 2>&1; then
		cat "$tout"; echo
		echo "--- chat:"
		./llm --port $PORT chat "$m" --ttl $TTL --system "Answer in one word." --user "What is the capital of France?" --no-thinking --max-tokens 24 --temperature 0.7 || fail=1
		echo "--- chat with thinking (expect a reasoning event):"
		expect '"reasoning"' ./llm --port $PORT chat "$m" --ttl $TTL --user "What is 2+2? Just the number." --max-tokens 400 --json
		echo "--- tool call (expect tool_calls and stop_reason tool):"
		expect '"stop_reason": "tool"' ./llm --port $PORT chat "$m" --ttl $TTL --user "What is the weather in Paris? Use the tool." --tools "$TOOLS" --no-thinking --max-tokens 200 --json
	elif grep -q "has no chat template" "$tout"; then
		echo "(no chat template; chat mode correctly refused)"
	else
		cat "$tout"; fail=1
	fi
	rm -f "$tout"
	echo "--- nvidia-smi:"
	nvidia-smi --query-gpu=memory.used --format=csv,noheader 2>/dev/null || true
	echo "--- loaded:"
	./llm --port $PORT list --loaded true
	# Wait for eviction before the next model so VRAM is not shared between models.
	echo "--- waiting $((TTL + 6))s for TTL eviction"
	sleep $((TTL + 6))
	./llm --port $PORT list --loaded true | grep -q '"name"' && { echo "STILL LOADED after TTL"; fail=1; }
	echo "--- nvidia-smi after eviction:"
	nvidia-smi --query-gpu=memory.used --format=csv,noheader 2>/dev/null || true

	# Unload mid-generation: the running request must be cancelled and the model released.
	echo "--- unload during generation:"
	./llm --port $PORT load "$m" --ttl 60 > /dev/null || fail=1
	rout="$(mktemp)"
	./llm --port $PORT run "$m" --prompt "Write a long story about a robot." --max-tokens 4000 > "$rout" 2>&1 &
	rpid=$!
	sleep 3
	if kill -0 $rpid 2>/dev/null; then
		./llm --port $PORT unload "$m" || fail=1
		if wait $rpid; then
			echo "(generation finished just before the unload)"  # hit EOS in the gap; not a failure
		elif ! grep -q "was unloaded; request cancelled" "$rout"; then
			echo "RUN FAILED for another reason:"; tail -n 3 "$rout"; fail=1
		fi
	else
		# Nothing left to cancel: the model hit EOS first. Still check the unload itself.
		echo "(generation finished before the unload)"
		./llm --port $PORT unload "$m" || fail=1
	fi
	./llm --port $PORT list --loaded true | grep -q '"name"' && { echo "STILL LOADED after unload"; fail=1; }
	./llm --port $PORT unload "$m" || fail=1  # idempotent
	rm -f "$rout"
	echo "--- nvidia-smi after unload:"
	nvidia-smi --query-gpu=memory.used --format=csv,noheader 2>/dev/null || true
done

echo "--- leftover llama-server processes:"
pgrep -af llama-server | grep -v pgrep || echo "(none)"

echo
[ $fail -eq 0 ] && echo "RESULT: PASS" || echo "RESULT: FAIL"
exit $fail
