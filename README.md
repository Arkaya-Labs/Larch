![Larch](docs/assets/larch-banner-light.svg#gh-light-mode-only)
![Larch](docs/assets/larch-banner-dark.svg#gh-dark-mode-only)

Larch runs GGUF language models on your own computer. It serves many chats from one graphics card,
answers questions about your documents with quotes (checked against the text on short or pinned
documents), and comes with a desktop app and an agent. The model runs on your machine. Larch only goes online when you download a model or use a
tool that needs the web, and [Privacy and network](docs/privacy.md) lists each of those.

Larch is made by [Arkaya Labs](https://arkaya-labs.com) and is free software under the Apache 2.0
licence. It is early: expect rough edges, and read [what isn't supported yet](#what-isnt-there-yet).

![The Larch app's Home screen, with sample chats](docs/assets/app-home-light.png#gh-light-mode-only)
![The Larch app's Home screen, with sample chats](docs/assets/app-home-dark.png#gh-dark-mode-only)

## Install

<!-- When 0.1.1 is promoted to stable, remove "--channel candidate" from the Windows and macOS
commands below (and "bash -s --" becomes "bash"), and drop the pre-release sentence. -->

Larch 0.1.1 is a pre-release, so these commands install it from the candidate channel.

On Windows, in PowerShell:

```powershell
& ([scriptblock]::Create((irm https://github.com/Arkaya-Labs/Larch/releases/latest/download/install.ps1))) --channel candidate
```

On macOS (Apple silicon), you have two options.

**Option 1: the terminal (no settings changes).** Open Terminal and run:

```sh
curl -fsSL https://github.com/Arkaya-Labs/Larch/releases/latest/download/install.sh | bash -s -- --channel candidate
```

**Option 2: the .dmg.** Before you download it: Larch is not yet signed by Apple, so the first time
you open Larch Setup, macOS blocks it. Click Done, go to System Settings > Privacy & Security and
click Open Anyway. Then open Larch Setup again. Download [Larch for Mac](https://github.com/Arkaya-Labs/Larch/releases/download/v0.1.1/larch-installer-aarch64-apple-darwin.dmg), open it and double-click Larch Setup.

On Linux there is no installer yet. Build Larch from source with
[Building from source](docs/build.md).

On Windows and macOS, the command opens the Larch Setup window, which asks whether you want the app, the command line
tools or both, picks the build for your GPU, and offers a model that fits your memory. Every file it
downloads is checked against a signed list before anything is installed. [More about installing](docs/install.md).

## First chat

Open Larch from the Start menu, Launchpad or your app launcher, pick a model, and type.

From a terminal:

```sh
larch chat -m path/to/model.gguf
```

[The quickstart](docs/quickstart.md) takes you from a fresh install to a chat, a document question
and a local API in about ten minutes.

## What it runs on

| GPU | Status |
|---|---|
| NVIDIA RTX 30, 40 and 50 series | Windows: installer. Linux: build from source. Most of the testing happens here |
| Apple silicon, macOS 26 or later | Installer |
| AMD Radeon, Windows and Linux | Preview. Tested on two GPUs only, not in the installer yet |
| Any 64-bit CPU | Works, slowly. Used as the reference for correctness tests |

Models: Llama 3.x, Mistral, Qwen 2.5, Qwen 3 and Qwen 3.5, dense and mixture-of-experts, as GGUF
files. The full list, and which sizes fit which cards, is in [Hardware](docs/hardware.md) and
[Models](docs/models.md).

## How fast it is

These numbers are from one RTX 5070 Ti 16 GB (Ryzen 7 9800X3D, Windows 11 with WSL2), measured on
25 and 28 November 2026 against llama.cpp b12723 and Ollama 0.40.18, with the same GGUF files on each
engine. Total throughput in tokens per second, 200 short prompts:

| Chats at once | Llama 3.1 8B Q4_K_M: Larch / llama.cpp | Qwen 2.5 7B Q4_K_M: Larch / llama.cpp |
|---|---|---|
| 1 | 134.0 / 135.8 (same, within noise) | 143.3 / 143.7 (same, within noise) |
| 4 | 430.5 / 404.0 (+6.5 %) | 462.4 / 441.8 (+4.7 %) |
| 8 | 662.8 / 565.7 (+17.2 %) | 734.6 / 627.2 (+17.1 %) |
| 16 | 943.0 / 718.0 (+31.3 %) | 1057.9 / 779.8 (+35.7 %) |

At 8 and 16 chats, Larch's p99 time per output token was 57 to 64 % lower. Over HTTP, against Ollama
with `OLLAMA_NUM_PARALLEL` set to the load, Larch had 46 to 76 % more total throughput at 8 and 16
chats.

Qwen3.5-35B-A3B at Q3_K_M on the same 16 GB card, with the experts that don't fit kept in system
memory. Larch's default settings against llama.cpp with `--n-cpu-moe 3`, the fastest setting we found
(it runs past llama.cpp's own reported free GPU memory):

| Chats at once | Larch | llama.cpp | Difference |
|---|---|---|---|
| 1 | 172.5 | 130.4 | +32 % |
| 4 | 331.5 | 262.4 | +26 % |
| 8 | 330.5 | 308.4 | +7 % |

Where Larch was slower:

- With one chat, its p99 time to first token was 33 to 35 % higher than llama.cpp's. At 8 chats it
  was 17 to 19 % higher.
- In llama.cpp's fixed pp512/tg128 test it was 10 to 16 % slower at 8 and 16 sequences. Reading the
  prompt (prefill) is the weak spot.
- vLLM 0.34.0 with AWQ weights (different weights from the GGUF, vLLM over HTTP, Larch in process) was
  6 to 11 % ahead on multi-turn chats at 4 and 8 chats.

What these numbers are: the llama.cpp rows come from our own small driver on llama.cpp's library
(`tools/llama-serve-bench`), which was within 1.4 % of llama-batched-bench. We have not run
llama-server with `-np N` yet. The driver build used on 25 November had not been committed; the
committed driver has not been rerun. The 7–8B rows are Larch dev `488cd91` (before 0.1.1); the 35B
rows are the MoE kernel build that shipped in 0.1.1.

The method, the commands, the raw data and every loss are in
[bench/results/fresh-sweep-2026-11-25.md](bench/results/fresh-sweep-2026-11-25.md) and
[bench/results/35b-moe-kernel-2026-11-28.md](bench/results/35b-moe-kernel-2026-11-28.md).
[Performance](docs/performance.md) explains how to run the same tests on your machine.

## What isn't there yet

- There is no Linux installer yet. Build from source ([Building from source](docs/build.md)).
- AMD GPUs are a preview and the installer doesn't offer them.
- Markdown formatting in the app is broken on Windows
  ([issue 9](https://github.com/Arkaya-Labs/Larch/issues/9)).
- Prefill (reading a long prompt) is slower than llama.cpp's when many requests arrive at once.
- With a single chat, llama.cpp returns the first token sooner.
- Quotes are checked against the text only on short or pinned documents. On long documents, check
  the quote yourself.
- Architectures other than Llama, Mistral and Qwen don't load. Gemma, Phi, DeepSeek and gpt-oss are
  not supported.

## Documentation

| | Pages |
|---|---|
| ![](docs/assets/icon-sprout-light.svg#gh-light-mode-only)![](docs/assets/icon-sprout-dark.svg#gh-dark-mode-only) | **Get started**: [Install](docs/install.md) · [Quickstart](docs/quickstart.md) · [Hardware](docs/hardware.md) · [Models](docs/models.md) |
| ![](docs/assets/icon-trail-light.svg#gh-light-mode-only)![](docs/assets/icon-trail-dark.svg#gh-dark-mode-only) | **Guides**: [The app](docs/app.md) · [Documents](docs/documents.md) · [The agent](docs/agent.md) · [Troubleshooting](docs/troubleshooting.md) |
| ![](docs/assets/icon-page-light.svg#gh-light-mode-only)![](docs/assets/icon-page-dark.svg#gh-dark-mode-only) | **Reference**: [CLI](docs/cli.md) · [HTTP API](docs/api.md) · [Configuration](docs/configuration.md) |
| ![](docs/assets/icon-cone-light.svg#gh-light-mode-only)![](docs/assets/icon-cone-dark.svg#gh-dark-mode-only) | **How it works**: [Architecture](larch-architecture.md) · [Performance](docs/performance.md) · [Privacy and network](docs/privacy.md) · [Building from source](docs/build.md) |

## Contributing

Bug reports, model requests and pull requests are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) lists
the checks each kind of change needs; kernel and model changes are checked against a CPU reference
and against llama.cpp on the same GGUF file. Report security problems privately, as described in
[SECURITY.md](SECURITY.md). For questions, see [SUPPORT.md](SUPPORT.md).

## Licence

Apache 2.0, see [LICENSE](LICENSE). Third-party code is listed in
[THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES). Model weights are not covered by this licence; each
model has its own terms.
