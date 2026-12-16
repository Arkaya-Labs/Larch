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
p99 time per output token. Over HTTP it served 46 to 76 % more than Ollama at 8 and 16 chats.

On the same card it runs Qwen 3.5 35B-A3B, a mixture-of-experts model larger than the card, with the
experts that don't fit read in place from system memory. At IQ4_XS it served 60 % more than llama.cpp
at 1 and 4 chats and 55 % more at 8, with llama.cpp given the fewest `--n-cpu-moe` that fit its free
memory. At Q3_K_M it served 32 % more than llama.cpp with its tuned `--n-cpu-moe 3` at 1 chat, 26 % more
at 4 and 7 % more at 8.

On a 24 GB M5 MacBook Pro, plain `larch serve` ran Qwen 4 35B-A3B at Q3_K_M over 16 conversations at
129.6 tok/s, 18 % more than Splash 1.8.0's best run side by side (109.5 tok/s), and its median time to
first token was lower than Splash's at every load.

It was slower in other cases. With one chat it was even with llama.cpp on the 8B and 7B models, and its
p99 time to first token was 33 to 35 % higher at 1 chat, 17 to 19 % higher at 8 and 7 % higher at 16 on
Llama 3.1 8B. On Qwen 3.5 35B-A3B at IQ4_XS with 8 chats, its median first token came after 3.5 s
against llama.cpp's 0.36 s, because Larch queued requests that llama.cpp took all at once. On the Mac,
Larch served 16 % less than Splash at 1 chat and 13 % less at 4, with a higher time per output token at
every load (those runs were about 11 hours apart, not side by side). In llama.cpp's fixed pp512/tg128
benchmark it was 10 to 16 % slower at 8 and 16 sequences. On multi-turn chats at 4 and 8 it was 6 to
11 % behind vLLM, which ran AWQ weights rather than the same GGUF.

Where each number comes from, with the method, the commands and the raw data:

- 8B and 7B: 25 November 2026 (Larch `488cd91`, llama.cpp b12723, Ollama 0.40.18, vLLM 0.34.0), in
  [bench/results/fresh-sweep-2026-11-25.md](bench/results/fresh-sweep-2026-11-25.md).
- Qwen 3.5 35B-A3B at IQ4_XS: 8 and 9 December (Larch `7cc441a`, llama.cpp b12723), in
  [bench/results/iquants-m17-2026-12-05.md](bench/results/iquants-m17-2026-12-05.md).
- Qwen 3.5 35B-A3B at Q3_K_M: 26 to 28 November, in
  [bench/results/35b-moe-kernel-2026-11-28.md](bench/results/35b-moe-kernel-2026-11-28.md).
- Qwen 4 35B-A3B on the Mac: 13 and 14 December, in
  [bench/results/m18-splash-2026-12-13.md](bench/results/m18-splash-2026-12-13.md), which also says
  why its 8-chat lead is provisional.

[Performance](docs/performance.md) explains how to run the same tests on your machine.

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
