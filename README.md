![Larch](docs/assets/larch-banner-light.svg#gh-light-mode-only)
![Larch](docs/assets/larch-banner-dark.svg#gh-dark-mode-only)

Larch runs GGUF language models on your own computer. It serves many chats from one graphics card,
reads long documents and answers with quotes it has checked, and comes with a desktop app and an
agent. The model runs on your machine. Larch only goes online when you download a model or use a
tool that needs the web, and [Privacy and network](docs/privacy.md) lists each of those.

Larch is made by [Arkaya Labs](https://arkaya-labs.com) and is free software under the Apache 2.0
licence. It is early: expect rough edges, and read [what isn't supported yet](#what-isnt-there-yet).

![The Larch app's Home screen, with sample chats](docs/assets/app-home-light.png#gh-light-mode-only)
![The Larch app's Home screen, with sample chats](docs/assets/app-home-dark.png#gh-dark-mode-only)

## Install

On Windows, in PowerShell:

```powershell
& ([scriptblock]::Create((irm https://github.com/Arkaya-Labs/Larch/releases/latest/download/install.ps1)))
```

On macOS (Apple silicon), you have two options.

**Option 1: the terminal (no settings changes).** Open Terminal and run:

```sh
curl -fsSL https://github.com/Arkaya-Labs/Larch/releases/latest/download/install.sh | bash
```

**Option 2: the .dmg.** Before you download it: Larch is not yet signed by Apple, so the first time
you open Larch Setup, macOS blocks it. Click Done, go to System Settings > Privacy & Security and
click Open Anyway. Then open Larch Setup again. Download [Larch for Mac](https://github.com/Arkaya-Labs/Larch/releases/latest/download/larch-installer-aarch64-apple-darwin.dmg), open it and double-click Larch Setup.

On Linux (x86-64), the installer comes in the next release. Until then, [build Larch from
source](docs/build.md).

Each of these opens the Larch Setup window, which asks whether you want the app, the command line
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
| NVIDIA RTX 30, 40 and 50 series, Windows and Linux | Supported. Most of the testing happens here |
| Apple silicon, macOS 26 or later | Supported |
| AMD Radeon, Windows and Linux | Preview. Tested on two GPUs only, not in the installer yet |
| Any 64-bit CPU | Works, slowly. Used as the reference for correctness tests |

Models: Llama 3.x, Mistral, Qwen 2.5, Qwen 3, Qwen 3.5 and Qwen 4, dense and mixture-of-experts, as GGUF
files. The full list, and which sizes fit which cards, is in [Hardware](docs/hardware.md) and
[Models](docs/models.md).

## How fast it is

On one RTX 5070 Ti (16 GB), with Llama 3.1 8B and Qwen 2.5 7B at Q4_K_M, Larch served 8 chats at once
with 17 % more total throughput than llama.cpp and 16 chats with 31 to 36 % more, with 57 to 64 % lower
p99 time per output token. Over HTTP it served 46 to 76 % more than Ollama at 8 and 16 chats. On
Qwen 3.5 35B-A3B, a mixture-of-experts model larger than the card, it served 32 % more than llama.cpp
(with its tuned `--n-cpu-moe 3`) at 1 chat, 26 % more at 4 and 7 % more at 8, with the experts that don't fit read in place from
system memory.

It was slower in other cases. With one chat it was even with llama.cpp, and its p99 time to first
token was 33 to 35 % higher at 1 chat, 17 to 19 % higher at 8 and 7 % higher at 16 on Llama 3.1 8B.
In llama.cpp's fixed pp512/tg128 benchmark it was 10 to 16 % slower at 8 and 16 sequences. On
multi-turn chats at 4 and 8 it was 6 to 11 % behind vLLM, which ran AWQ weights rather than the same
GGUF.

The 8B and 7B numbers are from 25 November 2026 (Larch `488cd91`, llama.cpp b12723, Ollama 0.40.18,
vLLM 0.34.0), in [bench/results/fresh-sweep-2026-11-25.md](bench/results/fresh-sweep-2026-11-25.md).
The 35B numbers are from 26 to 28 November, in
[bench/results/35b-moe-kernel-2026-11-28.md](bench/results/35b-moe-kernel-2026-11-28.md). Each has the
method, the commands and the raw data, and [Performance](docs/performance.md) explains how to run the
same tests on your machine.

## What isn't there yet

- AMD GPUs are a preview and the installer doesn't offer them.
- Prefill (reading a long prompt) is slower than llama.cpp's when many requests arrive at once.
- The first token comes later than llama.cpp's, most of all with a single chat.
- Architectures other than Llama, Mistral, Qwen and Inkling 2 (on a Mac or the CPU) don't load.
  Gemma, Phi, DeepSeek and gpt-oss are not supported.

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
