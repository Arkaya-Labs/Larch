# Hardware

This page lists the GPUs Larch supports and how much model fits in their memory.

## GPUs

| GPU | Backend | OS | Status |
|---|---|---|---|
| NVIDIA RTX 50 series (`sm_120`) | CUDA | Windows, Linux | Supported. The main development and benchmark machine is an RTX 5070 Ti |
| NVIDIA RTX 40 series (`sm_89`) | CUDA | Windows, Linux | Supported. Tested on an RTX 4060 Laptop |
| NVIDIA RTX 30 series (`sm_86`) | CUDA | Windows, Linux | Supported. Tested on an RTX 3050 Laptop. Small models run slower than on llama.cpp |
| Apple M-series | Metal | macOS 26 or later | Supported. Tested on an M5 |
| AMD Radeon | HIP | Windows, Linux | Preview, for some models only; see [below](#amd-radeon). Our recorded test runs are on an RX 6700S (`gfx1032`) and a Radeon 680M (`gfx1035`), built from source |
| Any 64-bit x86 or Arm CPU | CPU | All | Works, slowly. This is the reference the GPU kernels are tested against |

Older NVIDIA cards (GTX 10 and 16 series, RTX 20 series) and Intel GPUs are not supported.

WSL2 on Windows works with the Linux build. The native Windows build is the one the installer sets
up.

### AMD Radeon

On Linux the installer picks the AMD build by itself for the RX 6800 and 6900 (`gfx1030`), most of the RX 7000 series (`gfx1100`,
`gfx1101`, `gfx1102`) and the RX 9000 series (`gfx1200`, `gfx1201`), and brings the ROCm libraries it needs. For any other
AMD card, and for every AMD card on Windows, it installs the CPU build; [build from source](build.md) to use the GPU.

The AMD build runs Llama, Mistral, Qwen 2.5, Qwen 3, Qwen 3.5, Qwen 3.6 and Qwen 4 models. Qwen 3.5, 3.6 and 4 are new there
and little tested: no Qwen 3.5 or 3.6 file has been compared with llama.cpp on an AMD card yet. It refuses Inkling 2, and
files that hold Q3_K, Q2_K, IQ or NVFP4 tensors. The installer's catalog doesn't know this yet, so it also offers files that
an AMD GPU refuses.

## Measured speeds

These are output tokens per second from our own benchmark runs, at Q4_K_M, over the whole run with prompt reading
included unless a cell says otherwise. "One chat" is one request at a time; "together" is the total over several at once. Each row links the run's report, with
the method and raw data. All of them were measured before v0.1.5.

| GPU | Model | One chat | Together | Source |
|---|---|---|---|---|
| RTX 5070 Ti, 16 GB, desktop | Llama 3.1 8B | 134 tok/s | 943 tok/s over 16 | [fresh sweep, 25 Nov 2026](../bench/results/fresh-sweep-2026-11-25.md) |
| RTX 5070 Ti, 16 GB, desktop | Qwen 2.5 7B | 143 tok/s | 1,058 tok/s over 16 | [fresh sweep, 25 Nov 2026](../bench/results/fresh-sweep-2026-11-25.md) |
| Apple M5, 24 GB | Llama 3.1 8B | 23 tok/s, or 26.5 once the prompt is read | 92 tok/s over 16, or 191 once all the prompts are read | [Metal performance, 9–10 Oct 2026](../bench/results/mac-m1-metal-perf.md) |
| RTX 3050 Laptop, 4 GB, 40 W | Llama 3.2 1B | 81 tok/s | 147 tok/s over 4 | [tuned profiles, 13 Nov 2026](../bench/results/tuned-profiles-m0-sm86.md) |

On an Apple M5 MacBook Pro (10-core GPU, 24 GB) with macOS 27.0 (build 26A428), plain `larch serve`
with no settings ran Qwen 4 35B-A3B at Q3_K_M (`m18` in `bench/models.toml`) over 16 conversations
at 129.6 tok/s on 13 Dec 2026, 18% more than Splash 1.8.0's best run on the same Mac (109.5 tok/s).
Splash ran with a 4,096-token context, and Larch sized its own. Splash led at 1 and 4 chats:

| Chats at once | Larch | Splash 1.8.0 | Runs |
|---|---|---|---|
| 1 | 43.5–45.2 tok/s | 50.2–54.2 tok/s | about 11 hours apart |
| 4 | 78.1 tok/s | 83.6–95.6 tok/s | about 11 hours apart |
| 8 | 104.5–105.4 tok/s | 92.2–97.7 tok/s | about 11 hours apart; provisional |
| 16 conversations ([W2's eight, twice](../bench/results/m18-splash-2026-12-13/w2-chats-16.jsonl)) | 129.3–129.8 tok/s | 52.3–109.5 tok/s | side by side |

The lead at 8 chats is provisional: run back to back on the earlier Larch build, Splash led there
(92.2–97.7 against 91.2–92.0 tok/s), and no paired run on this build exists yet. The
[report](../bench/results/m18-splash-2026-12-13.md) has the method and every run.

Your numbers depend on the prompt length, the answer length, the power limit and what else is using
the GPU. [Performance](performance.md#measure-it-yourself) shows how to run the same tests on
your machine. Other GPUs and models in the tables on this page run but have no published
measurement yet.

## What fits

A model needs room for its weights plus the conversations it holds. As a rule of thumb, a Q4_K_M
file needs its file size plus about 2 GB. The table below is a rough guide built from that rule, not
a measurement. Larch checks the real fit when it loads a model, and stops with a message if there isn't enough memory. The
installer goes by the computer's memory, not the GPU's, and `larch-setup model list` lists every model in the catalog.

| GPU memory | Comfortable | Possible |
|---|---|---|
| 4 GB | 1B to 3B models | |
| 8 GB | 7B and 8B models at Q4_K_M | Qwen3 30B-A3B with most experts on the CPU, slowly |
| 12 GB | 7B and 8B models with long chats or many at once | |
| 16 GB | Qwen3.5 35B-A3B with some experts in system RAM | |
| 24 GB and up | 35B-class mixture-of-experts models fully on the GPU | Inkling 2 Mini (`m16`) on a Mac, about 8,000 tokens of context |

When a model doesn't fit, Larch keeps some of a mixture-of-experts model's expert layers in system
RAM and runs them on the CPU. It does this on its own. Dense models must fit on the GPU, and so must
Inkling 2 Mini, whose experts can't stay in system RAM yet.

## Laptops

On laptops with two GPUs, make sure Windows runs the desktop on the integrated GPU, not the NVIDIA
one. When the NVIDIA GPU drives the screen, it has less memory and power left for the model. See
[A laptop is much slower than expected](troubleshooting.md#a-laptop-is-much-slower-than-expected).

Laptop GPUs also run under a power limit set by the manufacturer, so the same chip is slower than its
desktop version.
