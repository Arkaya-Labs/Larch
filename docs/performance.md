# Performance

This page explains what Larch is built to be fast at, the published results with their method, where
it's slower, and how to measure it on your own machine.

## What Larch optimizes for

Larch is built for one GPU serving several conversations at once: a chat app, an agent running
helpers in parallel, or a few people sharing one machine. One engine thread puts every active
conversation into each step on the GPU, keeps a finished turn's state so the next turn only computes
the new words, and reads long prompts in chunks so one document doesn't stall the other chats.

That design trades some single-chat latency for total throughput under load. The results below show
both sides.

## Published results

The newest full comparison is from 25 November 2026: one RTX 5070 Ti (16 GB, WSL2), Larch `488cd91`, llama.cpp b12723,
Ollama 0.40.18 and vLLM 0.34.0. Method, commands and raw data:
[bench/results/fresh-sweep-2026-11-25.md](../bench/results/fresh-sweep-2026-11-25.md). The
[README](../README.md#how-fast-it-is) has the results on larger models and on Macs, with a link to each report. All of
them are from before v0.1.5 and have not been repeated on it; [bench/REPRODUCE.md](../bench/REPRODUCE.md) has the commands.

**Against llama.cpp, 200 separate prompts with fixed answer lengths** (total tokens per second, the mean of 2 runs, same
GGUF file, both engines inside their benchmark program):

| At once | Llama 3.1 8B, whole run | while every chat is busy | Qwen 2.5 7B, whole run | while every chat is busy |
|---|---|---|---|---|
| 1 | 134 vs 136 (even) | the same | 143 vs 144 (even) | the same |
| 4 | 431 vs 404 (+7 %) | 433 vs 406 (+7 %) | 462 vs 442 (+5 %) | 465 vs 445 (+5 %) |
| 8 | 663 vs 566 (+17 %) | 668 vs 628 (+6 %) | 735 vs 627 (+17 %) | 741 vs 710 (+4 %) |
| 16 | 943 vs 718 (+31 %) | 954 vs 860 (+11 %) | 1,058 vs 780 (+36 %) | 1,071 vs 967 (+11 %) |

"Whole run" counts to the last answer. "While every chat is busy" stops when the first client has no more prompts. The two
differ because, near the end of a run, fewer requests are left than llama.cpp has slots, and its steps then take about
three times as long: with a separate cache for each slot (`llama-server -np N`), it splits a step whose
active slots are not next to each other. We have not measured it with one shared cache (`-kvu`). Use the busy figure for
many chats that keep going, and the whole-run figure for a batch that has to finish. `scripts/baseline.py compare` prints both.

The time per token of the slowest answers has the same split: at 8 and 16 at once, Larch's p99 is 57 to 64 % lower over
the whole run and 5 to 10 % lower among the answers that finished while every chat was busy.

**Against Ollama**, over HTTP on both sides, Llama 3.1 8B: +46 % at 8 and +72 % at 16 over the whole run, +38 % and +52 %
while every chat is busy. One multi-turn chat is even.

**Against vLLM** with AWQ weights of the same 8B model: even on one multi-turn chat, 6 % behind on 4 and 11 % behind on 8. On
separate prompts Larch was 7, 13 and 8 % behind at 4, 8 and 16 (vLLM with an 8,192-token context, Larch with 2,560). vLLM answered over HTTP and Larch ran in process, which favours Larch a
little.

### Older results

The [October sweep](../bench/results/final-sweep-2026-10-17.md) (Larch `4a540ae`, llama.cpp b11458, Ollama 0.40.1)
reported 11 to 15 % more total throughput than llama.cpp at 8 and 16, and 42 to 50 % lower p99 time per token. Those are whole-run
figures. While every chat was busy, the two engines were within 5 % either way, and Larch's p99 time per token was 5 to 12 %
higher. The [October vLLM comparison](../bench/results/vllm-5070ti-2026-10-23.md) found Larch even at one request and behind at 4, 8 and 16.

## Where Larch is slower

| Case | Compared with | Source |
|---|---|---|
| Slowest first tokens (p99): 33 to 35 % later at 1 chat, 17 to 19 % later at 8 | llama.cpp | November sweep. Mainly prefill |
| Typical (median) first token at 1 chat: 25 % later. At 4 to 16 it is 21 to 45 % sooner | llama.cpp | November sweep |
| Fixed pp512/tg128 benchmark at 8 and 16 sequences: 10 to 16 % slower | llama.cpp | November sweep. Mainly prefill |
| 4 to 16 requests at once: 6 to 13 % behind | vLLM, on AWQ weights | November sweep |
| Slowest first tokens (p99) on Qwen 2.5 7B at 16: 38 % later | Ollama | November sweep |
| 1 and 4 chats on Qwen 4 35B-A3B, 24 GB M5 Mac: 16 and 13 % behind | Splash 1.8.0 | [Splash comparison](../bench/results/m18-splash-2026-12-13.md) |
| Small models (1B, 3B) on an RTX 3050 Laptop | llama.cpp | Measured in October. Later kernel work narrowed the gap; not remeasured since |

If first-token latency matters more to you than throughput, `schedule_policy` and
`prefill_chunk_tokens` are the knobs to try. See [Configuration](configuration.md#knobs).

## Measure it yourself

`larch bench` runs the same workloads against Larch, llama.cpp's server, Ollama or any
OpenAI-compatible server. The workloads read their prompts from this repository's `bench/prompts` folder, which the
installer doesn't include, so clone the repository and pass the file with `--prompts`:

```sh
git clone https://github.com/Arkaya-Labs/Larch && cd Larch
larch bench -m <dir>/m1.gguf --workload batch --prompts bench/prompts/chat.jsonl --concurrency 1,8,16 --set max_context=2560 --machine win5070 --json w4.json
larch bench -m <dir>/m1.gguf --engine ollama --url http://127.0.0.1:11434 --workload batch --prompts bench/prompts/chat.jsonl --concurrency 8 --json w4-ollama-8.json
larch bench -m <dir>/m1.gguf --engine openai --url http://127.0.0.1:8080 --workload batch --prompts bench/prompts/chat.jsonl --concurrency 16 --json w4-serve-16.json
```

- The first line runs Larch inside the benchmark. Several `--concurrency` values write one file each: `w4-c1.json`,
  `w4-c8.json` and `w4-c16.json`. Add `--cpu` on a computer without a supported GPU.
- The Ollama line takes one `--concurrency` for each run, against a server started with `OLLAMA_NUM_PARALLEL` set to the same
  number. It asks Ollama for a model named `larch-m1-8192`, which `python3 scripts/baseline.py --machine win5070 --models <dir> --alias m1 ollama`
  creates from `m1.gguf`.
- The last line measures a `larch serve` running on its default port, or any OpenAI-compatible server
  at that address. A server that keeps prompt prefixes, as `larch serve` does, could answer a repeated
  prompt from its cache, so start it fresh for each `--concurrency`. For a server other than
  `larch serve` or vLLM, say whether it keeps them with `--cache-prompt true` or `--cache-prompt false`.

Run each engine more than once and alternate them; one run on a warm GPU after a cold one will
mislead you. [bench/README.md](../bench/README.md) has the workloads, the rules, the result format and how to run
llama.cpp on the same prompts.

`python3 scripts/baseline.py --machine win5070 compare a.json b.json` compares a Larch run with a llama.cpp run of the same row
of a model that has a file in `bench/manifest` (today m1, m4, m5 and m13). `--machine` is one of `win5070`, `wsl5070`, `win4060`, `sm86`, `mac` and `cpu`, and the runs must
have been made with the same one. It refuses pairs that didn't do the same work, which includes every Ollama
`batch` run, as Ollama always reuses cached prompts.

## Correctness comes first

Every kernel is tested against a CPU reference implementation, and every supported model is checked
against llama.cpp's output on the same GGUF file before a speed change merges. A change that makes
Larch faster and less accurate is not accepted. See [CONTRIBUTING.md](../CONTRIBUTING.md#validation).
