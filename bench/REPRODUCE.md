# Reproduce the published numbers

This page has the commands that repeat the main speed numbers in the [README](../README.md#how-fast-it-is),
[Performance](../docs/performance.md) and [Hardware](../docs/hardware.md#measured-speeds) on Larch v0.1.5.

**None of these has been run on v0.1.5 yet.** The published numbers come from the earlier commits named in each section. The Larch
commands were checked for their options against the v0.1.5 release binary; the numbers to expect are the old ones, so a run on
v0.1.5 can land above or below them.

## Before you start

Use an installed Larch v0.1.5 (`larch --version` prints `larch 0.1.5 (0db9df3)`) with the build for your GPU, a clone of this repository for the
prompts and scripts, and Python 3.11 or newer. Run every command from the clone's top folder, in `bash` (WSL2 on Windows).

```sh
git clone https://github.com/Arkaya-Labs/Larch && cd Larch
M=<folder for the models>; R=<folder for the results>    # paths without spaces
mkdir -p "$M" "$R"
P=bench/prompts; W16=bench/results/m18-splash-2026-12-13/w2-chats-16.jsonl
```

`models` downloads each file from Hugging Face as `<alias>.gguf` and checks its sha256 against [models.toml](models.toml):

```sh
python3 scripts/baseline.py --machine win5070 --models "$M" --alias m1 --alias m5 models
```

`--machine` is a label from a fixed list. Use `win5070` on any NVIDIA PC with Windows or native Linux, `wsl5070` under WSL2 (its build
step needs `/usr/bin/g++-14`) and `mac` on a Mac. Use the same one for both engines.

**Rules for a fair run**

- Run one engine at a time, with nothing else using the GPU, on mains power. Close the desktop app: it holds a model.
- Alternate the engines in the order each section gives, at least two runs a side, and keep every run.
- `0 failed` must show for every run. A run with a failure doesn't count.
- Write down `larch --version`, `larch info`, the other engine's version, the driver or macOS version, and the GPU's temperature.

**Read two numbers from each run.** The whole-run rate (`tok/s` in Larch's summary line) includes the end of the run, when fewer
requests are left than clients. The busy rate stops when the first client has no more work, and is the fairer guide to many chats that
keep going. `compare` prints both for a pair it accepts. For any other `larch bench` or `llama-serve-bench run` result:

```sh
rates() { python3 -c 'import json, sys; sys.path.insert(0, "scripts"); import baseline
for f in sys.argv[1:]: d = json.load(open(f)); print(f, "whole", round(d["summary"]["agg_tok_s"], 1), "busy", round(baseline.busy_tok_s(d), 1))' "$@"; }
rates "$R"/m1-*-w4-16-r*.json      # once there are results
```

## Llama 3.1 8B and Qwen 2.5 7B on an RTX 5070 Ti

Published from 25 November 2026: Larch `488cd91`, llama.cpp b12723, Ollama 0.40.18, vLLM 0.34.0, RTX 5070 Ti 16 GB under WSL2.
Report: [fresh-sweep-2026-11-25.md](results/fresh-sweep-2026-11-25.md). `m1` is Llama 3.1 8B and `m5` is Qwen 2.5 7B.

### Against llama.cpp

Build llama.cpp b12723 and the benchmark driver, then search llama.cpp's flags on your machine (about 2.5 minutes for each model on the published machine):

```sh
git clone --depth 1 --branch b12723 https://github.com/ggml-org/llama.cpp ../llama.cpp-b12723
BL="python3 scripts/baseline.py --machine wsl5070 --models $M --out $R"
$BL --llama-src ../llama.cpp-b12723 build
$BL --alias m1 --alias m5 flags      # the published runs got -t 4 (m1) or -t 8 (m5), -b 2048 -ub 1024
```

For each model `m` in `m1 m5` and each load `c` in `1 4 8 16`, run Larch, llama.cpp, llama.cpp, Larch:

```sh
larch_run() { larch bench -m "$M/$1.gguf" --workload batch --prompts $P/chat.jsonl --concurrency $2 --set max_context=2560 --machine wsl5070 --json "$R/$1-larch-w4-$2-r$3.json"; }
llama_run() { $BL --alias $1 --row w4-$2 run && mv "$R/wsl5070-$1-w4-$2.json" "$R/$1-llama-w4-$2-r$3.json"; }
for m in m1 m5; do for c in 1 4 8 16; do
  larch_run $m $c 1; llama_run $m $c 1; llama_run $m $c 2; larch_run $m $c 2
  $BL compare "$R/$m-larch-w4-$c-r1.json" "$R/$m-llama-w4-$c-r1.json"
done; done
```

| At once | m1 whole run, Larch vs llama.cpp | m1 busy | m5 whole run | m5 busy |
|---|---|---|---|---|
| 1 | 134 vs 136 | the same | 143 vs 144 | the same |
| 4 | 431 vs 404 | 433 vs 406 | 462 vs 442 | 465 vs 445 |
| 8 | 663 vs 566 | 668 vs 628 | 735 vs 627 | 741 vs 710 |
| 16 | 943 vs 718 | 954 vs 860 | 1,058 vs 780 | 1,071 vs 967 |

**Also run llama.cpp with one shared cache.** The driver gives each slot its own cache, as `llama-server -np N` does. llama.cpp then splits
its steps near the end of a run. `-kvu` shares one cache, which may close part of the gap; it has not been measured on a GPU. Do this
before you quote a lead at 8 or 16. `compare` refuses this file, so read it with `rates`.

```sh
B=target/llama-serve-bench-wsl5070/bin
$B/llama-serve-bench run --workload $P/chat.jsonl --concurrency 16 --conversations 0 --machine wsl5070 --json "$R/m1-llama-kvu-w4-16-r1.json" \
  -m "$M/m1.gguf" -ngl 99 -fa on -ctk f16 -ctv f16 -t 4 -b 2048 -ub 1024 -c 40960 -kvu    # at 8: --concurrency 8 -c 20480
```

**The fixed pp512/tg128 shape** (published: even at 1 and 4 sequences, Larch 10 to 16 % slower at 8 and 16). Alternate the two, 9 times:

```sh
for i in 1 2 3 4 5 6 7 8 9; do
  larch bench -m "$M/m1.gguf" --mode batched --pp 512 --tg 128 --npl 1,4,8,16 --machine wsl5070 --json "$R/m1-larch-w6-r$i.json"
  $B/llama-serve-bench fixed -m "$M/m1.gguf" -ngl 99 -fa on -ctk f16 -ctv f16 -t 4 -b 2048 -ub 1024 -npp 512 -ntg 128 -npl 1,4,8,16 -c 16384 \
    --machine wsl5070 --json "$R/m1-llama-w6-r$i.json"
done
```

### Against Ollama

The published rows drove Larch through `serve_bench`, a small benchmark server that is not in the release, so build it from the v0.1.5
tag. Both engines let an answer end by itself here.

```sh
git worktree add ../larch-v0.1.5 v0.1.5
(cd ../larch-v0.1.5 && LARCH_BACKEND=CUDA LARCH_CMAKE_GENERATOR=Ninja CUDAHOSTCXX=/usr/bin/g++-14 \
  cargo build --release --locked -p larch --bin larch --example serve_bench)      # tools: docs/build.md. Leave out CUDAHOSTCXX off WSL
```

Stop any Ollama that is already running (quit its app, or `sudo systemctl stop ollama`), so that one server creates the model and runs it:

```sh
python3 scripts/baseline.py --machine wsl5070 --parallel 8 ollama-serve &         # wait until it answers
python3 scripts/baseline.py --machine wsl5070 --models "$M" --alias m1 ollama     # creates the larch-m1-8192 model
```

For `N` = 8 and 16, in the order Larch, Ollama, Ollama, Larch, Larch, Ollama, with a fresh server for every run:

```sh
# Larch: the server ends by itself after 201 requests (200 and a warm-up)
../larch-v0.1.5/target/release/examples/serve_bench --model "$M/m1.gguf" --context 2560 --sequences $N --requests 201 --port 11436 &
# wait for its "ready" line
larch bench -m "$M/m1.gguf" --engine larch-http --url http://127.0.0.1:11436 --natural-eos --workload batch --prompts $P/chat.jsonl \
  --set max_context=2560 --concurrency $N --machine wsl5070 --json "$R/m1-larch-http-w4-$N-r1.json"

# Ollama: stop the server after each run
python3 scripts/baseline.py --machine wsl5070 --parallel $N ollama-serve &
larch bench -m "$M/m1.gguf" --engine ollama --url http://127.0.0.1:11434 --workload batch --prompts $P/chat.jsonl \
  --set max_context=2560 --concurrency $N --machine wsl5070 --json "$R/m1-ollama-w4-$N-r1.json"
```

The 1-chat cell is the same with `--workload chat --prompts $P/w1-chat.jsonl --concurrency 1`, no `--set`, and
`serve_bench --context 8192 --sequences 1 --requests 13`.

Published, the medians of 3 runs: 649 vs 445 whole and 657 vs 477 busy at 8; 924 vs 537 whole and 934 vs 616 busy at 16; 125 vs 118 on the one chat.
`compare` refuses these files by design, because the answers' lengths differ.

What a user gets is `larch serve`, which has not been measured this way. To measure it, start `larch serve -m "$M/m1.gguf" --seats $N --set
max_context=2560` and use `--engine openai --url http://127.0.0.1:8080 --natural-eos` without `--set`.

### Against vLLM

vLLM ran the same model in AWQ INT4 (the hugging-quants organization's file, revision `db1f81ad4b8c7e39777509fac66c652eb0a52f91`), in the order vLLM, Larch, vLLM,
Larch. Start a fresh vLLM server for each line of `chat` and `chats`:

```sh
vllm serve <awq> --port 8000 --max-model-len 8192 --seed 0 --enable-prompt-tokens-details --gpu-memory-utilization 0.90
larch bench -m "$M/m1.gguf" --engine openai --url http://127.0.0.1:8000 --machine wsl5070 --workload chat --prompts $P/w1-chat.jsonl --concurrency 1 --json "$R/vllm-w1-r1.json"
larch bench -m "$M/m1.gguf" --engine openai --url http://127.0.0.1:8000 --machine wsl5070 --workload chats --prompts $P/w2-chats.jsonl --concurrency 4 --json "$R/vllm-w2-4-r1.json"    # then 8

# separate prompts: restart vLLM with --disable-prefix-caching
larch bench -m "$M/m1.gguf" --engine openai --url http://127.0.0.1:8000 --machine wsl5070 --workload batch --prompts $P/chat.jsonl --concurrency 1,4,8,16 --json "$R/vllm-w4-r1.json"
```

Larch, inside the benchmark, with vLLM stopped:

```sh
larch bench -m "$M/m1.gguf" --machine wsl5070 --workload chat --prompts $P/w1-chat.jsonl --concurrency 1 --json "$R/larch-w1-r1.json"
larch bench -m "$M/m1.gguf" --machine wsl5070 --workload chats --prompts $P/w2-chats.jsonl --concurrency 4,8 --json "$R/larch-w2-r1.json"
larch bench -m "$M/m1.gguf" --machine wsl5070 --workload batch --prompts $P/chat.jsonl --concurrency 1,4,8,16 --set max_context=2560 --json "$R/larch-w4-r1.json"
```

Published: chats 125 vs 129, 365 vs 389 and 563 vs 629 at 1, 4 and 8; separate prompts 430 vs 464, 665 vs 765 and 946 vs 1,034 at 4, 8 and 16.

## Qwen 3.5 35B-A3B on an RTX 5070 Ti

`m17` (IQ4_XS) was published from Larch `7cc441a` on 8 and 9 December ([report](results/iquants-m17-2026-12-05.md)), and `m13` (Q3_K_M) from
`40017c0` on 28 November ([report](results/35b-moe-kernel-2026-11-28.md)), both against llama.cpp b12723. Neither has raw result files in this
repository, so keep yours. Most published cells are one run a side; do two.

```sh
$BL --alias m13 --alias m17 models
B=target/llama-serve-bench-wsl5070/bin
for m in m17 m13; do for c in 1 4 8; do
  LARCH_FIT_DIAGNOSTICS=1 larch bench -m "$M/$m.gguf" --workload batch --prompts $P/chat.jsonl --concurrency $c --set max_context=2560 --machine wsl5070 --json "$R/$m-larch-w4-$c-r1.json"
done; done
$B/llama-serve-bench run -lv 4 --workload $P/chat.jsonl --concurrency <c> --conversations 0 --machine wsl5070 --json "$R/<m>-llama-w4-<c>-r1.json" \
  -m "$M/<m>.gguf" -ngl 99 -fa on -ctk f16 -ctv f16 -t 8 -b 2048 -ub 1024 -c <c x 2560> --n-cpu-moe <n>
```

| Model | At once | `-c` | `--n-cpu-moe` | Published, Larch vs llama.cpp |
|---|---|---|---|---|
| `m17` | 1 | 2560 | 7 | 148 vs 93 |
| `m17` | 4 | 10240 | 8 | 263 vs 164 |
| `m17` | 8 | 20480 | 9 | 276 vs 178 |
| `m13` | 1 | 2560 | 3 | 173 vs 130 |
| `m13` | 4 | 10240 | 3 | 332 vs 262 |
| `m13` | 8 | 20480 | 3 | 331 vs 308 |

`--n-cpu-moe` must be the fewest layers whose `CUDA0` buffers, in the `-lv 4` log, fit the free memory the log reports. Search it again on your card.
The `m13` rows break this rule, in llama.cpp's favour: 3 went past the free memory at every load, by 271 MiB, 609 MiB and about 1 GB at 1, 4 and
8. The fewest that fit were 4, 5 and 7 (125, 225 and 239 tok/s); run those as well.

## Qwen 4 35B-A3B on a 24 GB M5 Mac, against Splash

Published from 13 and 14 December 2026: Larch `0a402c2` at 1, 4 and 8 chats and `e657c46` at 16, Splash 1.8.0, M5 MacBook Pro (10-core GPU, 24 GB),
macOS 27.0. Report: [m18-splash-2026-12-13.md](results/m18-splash-2026-12-13.md).

```sh
python3 scripts/baseline.py --machine mac --models "$M" --alias m18 models      # 29.7 GB
```

Start a fresh server for every run, in the order Larch, Splash, Splash, Larch, at every load. The published runs at 1, 4 and 8 chats were hours apart;
running them side by side settles the 8-chat cell.

```sh
larch serve -m "$M/m18.gguf" --port 8093
splash serve --model <m18's Hugging Face repo>:Q3_K_M --model-dir <folder with the m18 file> --draft-model <DFlash2 folder> \
  --offline --language-only --no-webui --max-context 4096 --idle-release off
```

With one of them running, `U` its address and `E` its name (`larch` or `splash`):

```sh
larch bench -m "$M/m18.gguf" --engine openai --url $U --cache-prompt true --machine mac --workload chats --prompts $P/w2-chats.jsonl --concurrency 1 --json "$R/m18-$E-c1-r1.json"    # then 4 and 8
larch bench -m "$M/m18.gguf" --engine openai --url $U --cache-prompt true --machine mac --workload chats --prompts $W16 --concurrency 16 --json "$R/m18-$E-c16-r1.json"
```

Published: 44 vs 53, 78 vs 90, 105 vs 95 and 130 vs 110 tok/s at 1, 4, 8 and 16. Splash's 16-chat runs ranged from 52 to 110 tok/s, so do at least four of
them. Splash ran with a 4,096-token context and Larch sized its own (52,224 tokens). For equal contexts, add a pair with `larch serve --set
max_context=4096`.

## Inkling 2 Mini and Qwen 4 on a 24 GB M5 Pro Mac, against Strata

Published from 16 December 2026: Larch `411b2d1`, Strata 0.1.83 at `4f07a6b`: its Inkling engine built from source
(`cmake -S engine/src/inkling2`), its Qwen 4 engine the one its setup downloads. Reports, with the scripts as they were run:
[m16-strata-2026-12-16.md](results/m16-strata-2026-12-16.md) and [m18-strata-2026-12-16.md](results/m18-strata-2026-12-16.md).

**Inkling 2 Mini, the same file**, in the order Strata, Larch, Larch, Strata with 20 seconds between runs. `mac` stands for the machine label the published
runs called `m5pro`:

```sh
python3 scripts/baseline.py --machine mac --models "$M" --alias m16 --alias m18 models
larch bench -m "$M/m16.gguf" --mode batched --pp 512 --tg 128 --npl 1,4 --machine mac --json "$R/m16-larch-r1.json"
strata-inkling --bench --native "$M/m16.gguf" --parallel 1 --draft off --prompt-len 512 --gen 128 --max-context 704
strata-inkling --bench --native "$M/m16.gguf" --parallel 4 --draft off --prompt-len 512 --gen 128 --max-context 704 --kv fp8
```

Published: 40 vs 34 at 1 and 80 vs 72 at 4, in decode tokens per second (`speed_tg` in Larch's file).

**Qwen 4, two different files.** Prepare Strata with its own `setup.sh --family qwen4-35b-a3b --model Compact --vision no`, then set a context of 8,192 and
`--vram-reserve-mib 1724` in the config it writes. Start one server at a time (Strata's `serve/server.py`, once as it is and once with `--parallel 8`), and
alternate the engines, which the published runs did not. Before the first timed run on each server, send a short request and then a prompt
of about 1,000 tokens that no workload shares, as `scripts/run-q4.sh` beside the report does:

```sh
larch serve -m "$M/m18.gguf" --port 8093
S=bench/results/m18-strata-2026-12-16/scripts
python3 $S/chat_bench.py http://127.0.0.1:8093 m18 $P/w2-chats.jsonl 4 "$R/m18-chat-larch-c4-r1.json"                 # 1, 4 and 8 chats
python3 $S/chat_bench.py http://127.0.0.1:8093 m18 $W16 16 "$R/m18-chat-larch-c16-r1.json"
python3 $S/chat_bench.py http://127.0.0.1:8080 qwen4-35b-a3b $P/w2-chats.jsonl 4 "$R/m18-chat-strata-c4-r1.json"     # then 1, 8 and 16 the same way
```

Published: 72 vs 54, 128 vs 48, 140 vs 46 and 168 vs 57 tok/s at 1, 4, 8 and 16. Compare the time to finish the same turns too: the answers' lengths differ.

## The other rows in Hardware

**Apple M5, Llama 3.1 8B** (Larch `e3a5c73`, 9 and 10 October 2026, [report](results/mac-m1-metal-perf.md)). The report's Python snippet writes `fixed16.jsonl`.
Published: 26.5 tok/s for one chat after its prompt; over 16, 191 tok/s while all of them answer and 92 tok/s over the whole run.

```sh
larch chat -m "$M/m1.gguf" --max-tokens 128 --temperature 0 --no-keep-kv --data-dir "$(mktemp -d)" < prompt.txt      # one line of about 50 tokens
larch bench -m "$M/m1.gguf" --mode serve --prompts fixed16.jsonl --concurrency 16 --machine mac --json "$R/m1-fixed16-c16-r1.json"     # and --concurrency 1
```

`rates` prints the 92, and 23 at 1. The 191 is the rate of the first 16 answers after their prompts, worked out as the report describes.

**RTX 3050 Laptop, Llama 3.2 1B** (13 November 2026, [report](results/tuned-profiles-m0-sm86.md)). Published: 81 and 147 tok/s, the medians of the 56 and 55 valid runs at the
standard settings.

```sh
python3 scripts/baseline.py --machine sm86 --models "$M" --alias m3 models
larch bench -m "$M/m3.gguf" --workload chat --prompts bench/results/tuned-profiles-m0-sm86/short.jsonl --concurrency 1 --machine sm86 --json "$R/m3-short-r1.json"
larch bench -m "$M/m3.gguf" --workload chats --prompts $P/w2-chats.jsonl --concurrency 4 --machine sm86 --json "$R/m3-conc-r1.json"
```

## After a run

Commit the result files with a report that names the versions and every command, then change the README, `docs/performance.md` and `docs/hardware.md` together. Quote the busy
rate beside any lead at 8 or more chats.
