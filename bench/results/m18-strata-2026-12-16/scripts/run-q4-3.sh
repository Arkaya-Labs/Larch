#!/bin/bash
# W2 chats through each server's /v1/chat/completions: larch serve on m18 against Strata on its Qwen4 Compact pack.
S=<scratch>
O=$S/chat-out/q4; mkdir -p $O; cd $O
W2=$S/larch-bench/bench/prompts/w2-chats.jsonl; W16=$S/larch-bench/bench/results/m18-splash-2026-12-13/w2-chats-16.jsonl
PY=/opt/homebrew/bin/python3.12
wait_up() { for i in $(seq 1 600); do curl -sf http://127.0.0.1:$1/v1/models >/dev/null && return 0; kill -0 $2 2>/dev/null || return 1; sleep 1; done; return 1; }
warm() { # a short request, then a ~1,000-token prompt no workload shares, so first-use kernel work is done before the clock
  curl -s -m 600 http://127.0.0.1:$1/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"m","messages":[{"role":"user","content":"Say hello in five words."}],"max_tokens":16,"temperature":0,"reasoning_effort":"none","chat_template_kwargs":{"enable_thinking":false}}' > /dev/null
  long=$(/opt/homebrew/bin/python3.12 -c 'import json; print(json.dumps({"model":"m","messages":[{"role":"system","content":"Warm-up only. "*40},{"role":"user","content":"Count the words in this note and summarise it: "+"The orchard keeps its ladders by the north wall while the river runs high. "*60}],"max_tokens":64,"temperature":0,"reasoning_effort":"none","chat_template_kwargs":{"enable_thinking":False}}))')
  curl -s -m 600 http://127.0.0.1:$1/v1/chat/completions -H 'Content-Type: application/json' -d "$long" > /dev/null
}
runs() { # tag port model loads...
  tag=$1 port=$2 model=$3; shift 3
  for n in "$@"; do f=$tag-c$n; wl=$W2; [ $n = 16 ] && wl=$W16
    echo "== $f $(date +%T)"; $PY -I $S/chat_bench.py http://127.0.0.1:$port $model $wl $n $f.json 2> $f.err | tail -1; sleep 10; done
}
larch() { # round
  $S/t-bench/release/larch serve -m <models>/m18.gguf --port 8093 > larch-r$1.out 2> larch-r$1.err & P=$!
  wait_up 8093 $P || { echo "larch did not start"; return; }; warm 8093
  runs larch-r$1 8093 m18 1 4 8 16
  kill $P; wait $P 2>/dev/null; sleep 20
}
strata() { # round parallel loads...
  r=$1 par=$2; shift 2
  extra=""; [ $par != default ] && extra="--parallel $par"
  (cd $S/strata-src/terminal && exec .venv/bin/python serve/server.py --engine strata --config strata-qwen4-35b-a3b-compact-bench.json --port 8080 $extra) > strata-r$r-p$par.out 2> strata-r$r-p$par.err & P=$!
  wait_up 8080 $P || { echo "strata did not start"; tail -5 strata-r$r-p$par.err; return; }; warm 8080
  runs strata-r$r-p$par 8080 qwen4-35b-a3b "$@"
  kill $P; wait $P 2>/dev/null; pkill -f 'q4_lite/engine/.*/strata' ; sleep 20
}
# The final run: Strata one request at a time, round 2, 16 chats. Strata's engine and settings now live in the scratchpad.
export XDG_DATA_HOME=$S/strata-home/data XDG_CONFIG_HOME=$S/strata-home/config STRATA_COMPONENTS_DIR=$S/strata-home/data/strata/components
strata 2 default 16
echo DONE $(date +%T)
