# Troubleshooting

Find the symptom below. If it isn't here, see [Reporting a bug](#reporting-a-bug).

## Larch doesn't find my GPU

Run `larch info`. It prints one line per device. A working GPU shows as `device 0:` with its name,
`(Cuda)` or `(Metal)`, the driver version and free memory. The `device cpu` line is always there.
If it's the only line, or the GPU line shows an error instead:

- **NVIDIA:** update the driver from NVIDIA's site, then restart. Larch needs driver 580.65 or newer
  (the R580 branch, the first with CUDA 13). `nvidia-smi` shows the installed version, and the
  error on the GPU line names the minimum.
- **Installed the CPU build by mistake:** run `larch-setup status`. If it says `cpu`, reinstall
  and pick the CUDA build, or run `larch-setup install --flavour cuda`. The builds are `cuda`,
  `metal`, `hip` and `cpu`.
- **Built from source:** the build picks CUDA only if `nvcc` was on the `PATH` while building. See
  [Building from source](build.md#build-configuration).
- **AMD on Linux:** the installer picks the AMD build (`hip`) for the cards listed in [Hardware](hardware.md#gpus). If it
  says your account can't use the card, add yourself to the `render` group (`sudo usermod -aG render $USER`), log out and in,
  and run it again. For other cards, build from source with `LARCH_BACKEND=HIP`.
- **AMD on Windows:** the installer has only the CPU build. Build from source with `LARCH_BACKEND=HIP`.
- **`backend error 1` from `larch serve`:** this is the `cpu` build, which has no GPU code. Add `--cpu` to run on the
  processor, which is slow, or install the build for your GPU.
- **Older NVIDIA cards** (GTX 10 and 16, RTX 20 series) are not supported.

## `libcublas.so.13` not found (Linux)

This happens only with a build from source, which loads cuBLAS from your CUDA installation when it starts. A Larch
installed from a release brings its own. Install the CUDA 13 runtime
libraries from your distribution or NVIDIA, or point `LD_LIBRARY_PATH` at the CUDA `lib64` folder.

## The model doesn't fit

The error says how much memory the model needs and how much is free. Try, in order:

1. Close other apps that use the GPU, including games, browsers with hardware acceleration, and
   another Larch.
2. Lower the context: `--set max_context=4096`.
3. Use a smaller quantization (Q4_K_M instead of Q8_0) or a smaller model. See
   [Hardware](hardware.md#what-fits).

Don't run two Larch processes on one GPU at the same time. Each one sizes its memory from what's
free when it starts, so two that start together can both claim the same memory.

## A laptop is much slower than expected

On a laptop with an NVIDIA GPU and an integrated one, Windows sometimes runs the desktop on the
NVIDIA GPU. That takes memory and power away from the model.

1. Open **NVIDIA Control Panel > Manage 3D settings** and set the preferred GPU to **Auto-select**.
2. In **Settings > System > Display > Graphics**, leave Windows apps on **Let Windows decide**.
3. Restart.

Also plug the laptop in. On battery, most laptops cap the GPU's power, and speed drops with it.

## The first answer is slow

The first message after loading includes reading the system prompt and any documents. Later
messages in the same chat reuse that work and start faster. Long documents are kept ready across
restarts when **Keep documents ready after restart** is on; see [Documents](documents.md).

## Windows or macOS warns about the app

Larch's builds are not yet code-signed for Windows or macOS, so a warning is expected when you open a file you downloaded in a
browser, and doesn't mean the file was changed.

- **macOS** says it could not verify Larch Setup. [Install](install.md#macos) shows how to open it once.
- **Windows** may show a SmartScreen window. Click **More info**, then **Run anyway**.

The terminal commands in [Install](install.md#install) avoid the warning. They check the file's SHA-256 and size before
running it, and Larch Setup then checks the release's signature against the Larch release key before it installs anything. To check a file you downloaded yourself, see
[Check a download yourself](install.md#check-a-download-yourself). If that check fails, don't run the file.

## The engine stopped with exit code 3

Exit code 3 means the engine hit a GPU fault, a hang or an internal error and shut down on purpose:
active requests got an error, the telemetry was saved, and the process exited. Run it under the
supervisor to bring it back automatically:

```sh
larch supervise -- larch serve -m model.gguf
```

The supervisor restarts it at once after an engine fault. The restart loads the model again: 1 to 2 s for a 5 GB model
that the system still has in its file cache, longer for a larger model or a slow disk. If the same fault keeps happening, report it with the log.

The `larch fault detail:` line after `larch fault=` gives the GPU's own reason, when it gave one. On
a Mac, `Insufficient Memory` means the model and another app using the GPU, such as a 3D renderer or
a game, did not both fit. When other apps hold more of the GPU than a desktop does (about 1 GB),
Larch keeps that much free when it first loads a model, so start the other app first, then start
`larch serve` or open Larch; after starting it later, restart `larch serve` or quit and reopen
Larch. Lowering `--set max_context` also leaves more room.

## The agent won't use tools, or uses the wrong one

- Check the agent may use the folder: `--allow` on the command line, or **+ Attach > Folder…** in the app's chat.
- Try a larger model. Tool choice gets worse as models get smaller.
- From a source checkout, `larch-agent bench` measures how often a model picks the right tool on your machine.

## A PDF can't be read

Some PDFs open in a viewer but fail in every text reader. Larch says so instead of guessing. If the
pages are scans, make sure OCR is available: it's built into macOS and Windows; on Linux install
`tesseract` and `pdftoppm` (part of poppler).

## Reporting a bug

[Open a bug report](https://github.com/Arkaya-Labs/Larch/issues/new?template=bug_report.yml). The form
asks for:

- `larch --version` and `larch info --json`
- your OS, GPU and driver version
- the model file name, or its alias from [Models](models.md#the-tested-models)
- the exact command and what happened, with the full error

Remove anything private from logs and transcripts before you paste them. For security problems, use
the private route in [SECURITY.md](../SECURITY.md) instead.
