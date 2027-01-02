# Models

Larch loads language models in the GGUF format, the same files llama.cpp and Ollama use. This page
covers which ones load, where to get them and their licences.

## Architectures

| Architecture (GGUF `general.architecture`) | Families |
|---|---|
| `llama` | Llama 3.x, Mistral |
| `qwen2` | Qwen 2.5 |
| `qwen3` | Qwen 3 |
| `qwen3moe` | Qwen 3 mixture-of-experts, for example Qwen3 30B-A3B |
| `qwen35` | Qwen 3.5 |
| `qwen35moe` | Qwen 3.5 mixture-of-experts, for example Qwen3.5 35B-A3B |
| `qwen4exp` | Qwen 4, for example Qwen4 35B-A3B |
| `inkling2_loop` | Inkling 2 Mini, on a Mac (Metal) or the CPU; not on NVIDIA or AMD GPUs yet |

On AMD GPUs only the first four rows run.

Any other architecture is refused when the file loads, with a message naming it. Gemma, Phi,
DeepSeek and gpt-oss are not supported yet. If you'd like one added,
[open a model request](https://github.com/Arkaya-Labs/Larch/issues/new?template=model_request.yml).

## Quantizations

Larch loads tensors in F32, F16, Q8_0, Q6_K, Q5_K, Q5_0, Q4_K, Q4_0, Q3_K and Q2_K, so files sold as
Q4_K_M, Q5_K_M, Q6_K, Q8_0, Q3_K_M and similar load. Q4_K_M is the format most testing happens on.

IQ4_NL, IQ4_XS, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_M and IQ1_S load on NVIDIA and AMD GPUs and
the CPU backend, so files such as Unsloth's UD-IQ4_XS and UD-IQ4_NL run there. Apple GPUs refuse them for now.
Larch takes Q2_K for the experts of a mixture-of-experts model only, and llama.cpp's quantizer stores the token
embedding of most IQ1 and IQ2 files (and some other tensors) in Q2_K, so many of those files are still refused.

NVFP4 loads on a Mac and the CPU, which is how Inkling 2 Mini's files store their experts. Inkling's
files also hold a few small BF16 tensors, which load.

Otherwise BF16, Q4_1, Q5_1 and MXFP4 are not supported. A file that uses one of them is
refused when it loads, with a message naming the type.

## Where to get models

**In the app:** Models > Discover searches Hugging Face and shows which files fit your GPU before you
download.

**With the installer:** `larch-setup model list` shows the catalog's models with their sizes, and
`larch-setup model get <file>` downloads one and checks its hash.

**By hand:** any GGUF file of a supported architecture works. Pass its path with `-m`:

```sh
larch chat -m path/to/model.gguf
```

The app downloads into the shared Hugging Face cache, the folder llama.cpp and the `huggingface_hub`
tools also use, so a file you already have there isn't downloaded twice.

**Models you already have:** `-m` on `chat`, `serve` and `launch` also takes a name, and reads the
file where it is, without copying or downloading it:

| You pass | Larch looks for |
|---|---|
| A path | That file |
| `m4` or `m4.gguf` | The file in Larch's models folder |
| `qwen3.5:9b` | The weights file of the Ollama model of that name, as `ollama run` takes it (`OLLAMA_MODELS` moves Ollama's folder) |
| `Qwen3.5-9B-Q4_K_M.gguf` | A file of that name, in any case, in the folders of LM Studio, the Hugging Face cache, llama.cpp, Jan and GPT4All |

A name that matches more than one file prints them all; pass the path of the one you want.

Ollama's weights file is a GGUF, but Ollama converts some newer models itself, and those files can
differ from the GGUFs llama.cpp makes. If one of them doesn't load, pass the GGUF from Hugging Face
instead.

## The tested models

These are the models Larch is tested and measured with. Their exact files and hashes are in
[bench/models.toml](../bench/models.toml), where each has a short alias (`m1`, `m5`) that the
benchmarks and the codebase use.

| Alias | Model | File size | Used for |
|---|---|---|---|
| `m10` | Qwen3.5 2B, Q4_K_M | 1.4 GB | Catalog, agent tests |
| `m11` | Qwen3 1.7B, Q4_K_M | 1.3 GB | Catalog, agent tests |
| `m12` | Qwen3.5 9B, Q4_K_M | 6.2 GB | Catalog, agent and long-document tests |
| `m18` | Qwen 4 35B-A3B, Q3_K_M | 29.7 GB | Catalog, benchmarks on a 24 GB Mac |
| `m1` | Llama 3.1 8B Instruct, Q4_K_M | 4.9 GB | Benchmarks, parity |
| `m5` | Qwen 2.5 7B Instruct, Q4_K_M | 4.7 GB | Benchmarks |
| `m13` | Qwen3.5 35B-A3B, Q3_K_M | 17.1 GB | Benchmarks on a 16 GB NVIDIA card |
| `m17` | Qwen3.5 35B-A3B, Unsloth's UD-IQ4_XS | 17.5 GB | Benchmarks on a 16 GB NVIDIA card |
| `m2` | Qwen 3 8B, Q4_K_M | 5.0 GB | Parity |
| `m7` | Mistral 7B Instruct v0.3, Q4_K_M | 4.4 GB | Parity |
| `m3` | Llama 3.2 1B Instruct, Q4_K_M | 0.8 GB | CPU tests |
| `m6` | Llama 3.2 3B Instruct, Q4_K_M | 2.0 GB | Small-GPU benchmarks |
| `m4`, `m8` | Qwen 2.5 0.5B Instruct, Q4_K_M and Q8_0 | 0.4 to 0.5 GB | Quick tests, parity |
| `m15` | Inkling 2 Mini, Unsloth's UD-Q4_K_XL | 17.6 GB | Parity on a Mac |
| `m16` | Inkling 2 Mini, Unsloth's UD-Q4_K_M | 16.6 GB | Parity and speed on a 24 GB Mac |

"Catalog" models are the ones the installer and `larch-setup model get` download.
"Parity" means the model's output was compared token by token with llama.cpp on the same file.

## Licences

Model weights are not part of Larch and are not covered by its Apache 2.0 licence. Each model has its
own licence and acceptable-use terms, set by its publisher. The installer shows the licence link
before it downloads a catalog model. For anything else, read the model card on Hugging Face first.
