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

Larch is built to serve several chats at once, and the more chats there are, the bigger its lead. Total
tokens per second, Larch against each engine on the same machine and, except in the last row, the same model file:

| Model · machine | Against | 1 chat | 4 chats | 8 chats | 16 chats |
|---|---|---|---|---|---|
| Llama 3.1 8B · RTX 5070 Ti | llama.cpp | 134 vs 136 (even) | **431** vs 404 (+7 %) | **663** vs 566 (+17 %) | **943** vs 718 (+31 %) |
| Qwen 2.5 7B · RTX 5070 Ti | llama.cpp | 143 vs 144 (even) | **462** vs 442 (+5 %) | **735** vs 627 (+17 %) | **1,058** vs 780 (+36 %) |
| Llama 3.1 8B · RTX 5070 Ti | Ollama | 125 vs 118 (even) | – | **649** vs 445 (+46 %) | **924** vs 537 (+72 %) |
| Llama 3.1 8B · RTX 5070 Ti | vLLM | 125 vs 129 (even) | 365 vs 389 (−6 %) | 563 vs 629 (−11 %) | – |
| Qwen 3.5 35B-A3B IQ4_XS · RTX 5070 Ti | llama.cpp | **148** vs 93 (+60 %) | **263** vs 164 (+61 %) | **276** vs 178 (+55 %) | – |
| Qwen 3.5 35B-A3B Q3_K_M · RTX 5070 Ti | llama.cpp, tuned | **173** vs 130 (+32 %) | **332** vs 262 (+26 %) | **331** vs 308 (+7 %) | – |
| Qwen 4 35B-A3B Q3_K_M · M5 Mac, 24 GB | Splash 1.8.0 | 44 vs 53 (−16 %) | 78 vs 90 (−13 %) | **105** vs 95 (+10 %) | **130** vs 110 (+18 %) |
| Inkling 2 Mini UD-Q4_K_M · M5 Pro Mac, 24 GB | Strata 0.1.83 | **40** vs 34 (+16 %) | **80** vs 72 (+11 %) | neither reached | neither reached |
| Qwen 4 35B-A3B · M5 Pro Mac, 24 GB, not the same file, provisional | Strata 0.1.83, its Compact pack | 72 vs 54 (longer answers, see below) | **128** vs 48 (+165 %) | **140** vs 46 (+207 %) | **168** vs 57 (+193 %) |

Bold marks Larch's lead. "Even" is within run-to-run noise, and – is not measured. Qwen 3.5 35B-A3B is
larger than the card: Larch reads the experts that don't fit in place from system memory, and llama.cpp
had the fewest `--n-cpu-moe` that fit its free memory at IQ4_XS and its tuned `--n-cpu-moe 3` at Q3_K_M.
The Ollama row runs over HTTP, and its 1-chat cell is one multi-turn chat. The vLLM row is multi-turn
chats, with vLLM on AWQ weights rather than the same GGUF. The Mac cells average each side's runs, except
Splash's at 16 conversations, which is its best run. The Mac runs at 1, 4 and 8 chats were about 11 hours
apart, so the 8-chat lead is provisional. The Strata row compares engine against engine in llama.cpp's fixed
pp512/tg128 shape (decode tokens per second), because Strata's server takes no token-id prompts for this
model. Drafting is off on both: Larch has no drafter for Inkling yet, and Strata's default drafts with
DFlash 2. Strata fits 4 sequences only with FP8 K/V (Larch's is f16). Neither engine reached 8 sequences of this
16.6 GB file on a 24 GB Mac with the settings tried: each of Larch's Inkling sequences holds a state slot of about 194 MB.
The last row is not one file: neither engine loads the other's Qwen 4. Larch runs the Q3_K_M GGUF (29.7 GB) and
Strata its own Compact pack, both drafting with the model's MTP layer, through each server's chat API (W2, thinking
off, answers ending at the model's end of turn, as Strata's chat API has no `ignore_eos`). Strata's cells are its
better of one request at a time (its Mac default) and 8 batch slots, with the smaller context and the memory
reserve its own log asked for; the 8- and 16-chat cells are one run each. This row is throughput as seen through
each server's chat API, not engine speed on equal work: the files differ and their quality was not compared, and
the answers differ in length. At 1 chat Strata's answers were shorter (127 tokens a turn against 200 to 206) and it
finished the same 8 turns sooner, in 19 s against 22 to 24 s, so that cell is not a lead. At 4 to 16 chats the
answers were close in length and Larch finished the same turns in 2.2 to 2.8 times less time. The runs were not
interleaved, so the whole row is provisional.

Where Larch is slower: its first token comes later than llama.cpp's, with p99 33 to 35 % later at 1 chat
and 17 to 19 % later at 8 on Llama 3.1 8B. On Qwen 3.5 35B-A3B at IQ4_XS with 8 chats, its median first
token came after 3.5 s against llama.cpp's 0.36 s, because Larch queued requests that llama.cpp took all at
once. On the Mac it streamed each chat slower than Splash at every load. In llama.cpp's fixed pp512/tg128
benchmark it was 10 to 16 % slower at 8 and 16 sequences. Strata on its own SQ-15 pack for a 24 GB Mac, a
smaller file Larch can't load, read prompts 33 to 56 % faster than Larch on the Inkling GGUF, streamed one
chat 6 % faster and fitted 8 sequences. On Qwen 4 at 1 chat, Larch took 14 to 25 % longer than Strata on its Compact
pack to finish the same turns. Strata answering one chat at a time also streamed each answer faster
at 4 to 16 chats (13 to 15 ms a token against Larch's 22 to 78 ms), while its other chats waited 9 to 19 s for a
first token.

Where each number comes from, with the method, the commands and the raw data:

- 8B and 7B: 25 November 2026 (Larch `488cd91`, llama.cpp b12723, Ollama 0.40.18, vLLM 0.34.0), in
  [bench/results/fresh-sweep-2026-11-25.md](bench/results/fresh-sweep-2026-11-25.md).
- Qwen 3.5 35B-A3B at IQ4_XS: 8 and 9 December (Larch `7cc441a`, llama.cpp b12723), in
  [bench/results/iquants-m17-2026-12-05.md](bench/results/iquants-m17-2026-12-05.md).
- Qwen 3.5 35B-A3B at Q3_K_M: 26 to 28 November, in
  [bench/results/35b-moe-kernel-2026-11-28.md](bench/results/35b-moe-kernel-2026-11-28.md).
- Qwen 4 35B-A3B on the Mac: 13 and 14 December, in
  [bench/results/m18-splash-2026-12-13.md](bench/results/m18-splash-2026-12-13.md).
- Inkling 2 Mini on the Mac: 16 December (Larch `411b2d1`, Strata `strata-inkling` 0.1.83 at `4f07a6b`), in
  [bench/results/m16-strata-2026-12-16.md](bench/results/m16-strata-2026-12-16.md).
- Qwen 4 on the M5 Pro against Strata: 16 December (Larch `411b2d1`, Strata 0.1.83), in
  [bench/results/m18-strata-2026-12-16.md](bench/results/m18-strata-2026-12-16.md).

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
