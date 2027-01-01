# omp-spotlight

Rank source lines, search results and test logs locally for [OMP](https://omp.sh). Sunbeam scores each line against your task to help OMP decide what to keep.

[Mac setup](#mac) · [Windows setup](#windows) · [Model weights](https://huggingface.co/dbcdhb/sunbeam-1-tiny-omp-spotlight-4bit/tree/beca7e2c048ef754d98fb52f5bd0ee8a30d81e88) · [Benchmarks](#benchmarks)

## Quick start

Extract the [release source archive](https://github.com/dbc-hbin/omp-spotlight/releases/latest) and open a terminal in its root. Install the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli) to download **Sunbeam 1 Tiny Medium 4-bit** (1.21 GB, no login). The `omp config set` commands below set OMP's Spotlight endpoint to this machine.

### Mac

Use an Apple Silicon Mac with [uv](https://docs.astral.sh/uv/). Run in a native ARM64 terminal.

```sh
hf download dbcdhb/sunbeam-1-tiny-omp-spotlight-4bit \
  --revision beca7e2c048ef754d98fb52f5bd0ee8a30d81e88 \
  --local-dir ./medium-g32
uv sync --locked
omp plugin link "$PWD"
omp config set spotlight.url http://127.0.0.1:8791/v1/spotlight
omp config set spotlight.experiment.enabled true
omp -e "$PWD/recall/index.ts"
```

The last command adds **Recall** to this session to restore source lines after compaction. Start `omp` without `-e` to skip Recall. OMP 19.9.1 needs a Stencil credential even for local ranking on Mac.

### Windows

Use PowerShell and Python 3.12 x64. The `rocm` directory supports both AMD and NVIDIA GPUs.

<details>
<summary>Install the Windows plugin and choose a GPU backend</summary>

```powershell
hf download dbcdhb/sunbeam-1-tiny-omp-spotlight-4bit `
  --revision beca7e2c048ef754d98fb52f5bd0ee8a30d81e88 `
  --local-dir .\rocm\medium-g32
if ($LASTEXITCODE -ne 0) { throw "Model download failed" }
Set-Location .\rocm
New-Item -ItemType Directory -Force checkpoint, recall | Out-Null
Copy-Item .\medium-g32\tokenizer.json .\checkpoint\
Copy-Item .\medium-g32\sunbeam_heads.safetensors .\checkpoint\
Copy-Item ..\ranking.py, ..\preferred.py, ..\spotlight_*.safetensors .
Copy-Item ..\recall\*.ts, ..\recall\adapter.py .\recall\
Copy-Item ..\recall\*.safetensors, ..\recall\*.json .\recall\
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install numpy safetensors tokenizers zstandard
```

Choose one backend in the same PowerShell session:

- **AMD ROCm:** Install the Windows wheels for `rocm-sdk-core`, `rocm-sdk-libraries` and `rocm-sdk-device-gfx1201` in `.venv`. The tested configuration was a Radeon RX 9070 XT with ROCm 10.2.0. Set `$env:OMP_SPOTLIGHT_BACKEND = "rocm"`.
- **NVIDIA CUDA (experimental):** Requires compute capability 8.0 or later and an NVIDIA driver. Install NVRTC with `.\.venv\Scripts\python.exe -m pip install nvidia-cuda-nvrtc-cu12` and set `$env:OMP_SPOTLIGHT_BACKEND = "cuda"`. GPU inference has not been verified on NVIDIA hardware.

```powershell
omp plugin link "$PWD\plugin"
omp config set spotlight.url http://127.0.0.1:8791/v1/spotlight
omp config set spotlight.experiment.enabled true
omp
```

The Windows plugin loads Recall automatically for Medium. It won't start local ranking if `STENCIL_API_KEY` already holds a cloud key.

</details>

### Enable local ranking

Before sending your first prompt, run these commands inside OMP. If the status says `from next session`, restart OMP and check again.

```text
/local-spotlight-ranking on
/local-spotlight-ranking status
```

Check for a ready Medium server at `127.0.0.1:8791`. Leave **Preferred Server** blank to rank on this machine. The `find` judge can still use a remote provider.

To stop ranking, run `/local-spotlight-ranking off`, then `omp config set spotlight.experiment.enabled false` in your terminal. Using `off` alone can send output to Stencil in a later session.

## Benchmarks

The SDK benchmark replayed **72 held-out repositories** in OMP 19.9.1, one session per repository. We stopped before a successful edit and checked for each required line at its original position in the tool output.

![Native G32 retained 480 of 577 source positions using 942,307 tokens. Adaptive retained all 577 using 876,438 tokens.](bench/charts/adaptive-coverage.svg)

Adaptive kept every labeled line in **72/72 sessions**, up from **62/72** with native Spotlight. Both used the same G32 scores, Recall extension and 53% context budget. Adaptive used more tokens in 19 sessions but fewer overall. The benchmark measures evidence retention, not whether the agent solved the issue.

[Results and model hashes](bench/results/adaptive-coverage.json) · [Public trajectories](https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories/tree/35455389ab51bf5e2306bfd436ef72d0f98bf882) · [Earlier benchmarks](bench/results/)

**Extension replay.** We ran the same 72 sessions through OMP's `context` hook with live local scoring and no recovery files. Adaptive retained 577/577 positions versus 480/577 for native Spotlight plus Recall. It used **5.49% fewer tokens** overall (888,242 vs. 939,820), but more in 22 sessions. Both met all budgets.

On an Apple M5 Pro, the original extension took 1.24 s on the first pass versus 1.06 s for native Spotlight plus Recall. In a separate paired run, preparing CPU features during ranking cut Adaptive's median from **1.25 s to 1.13 s**. All 72 outputs were byte-identical. Ranking itself took 22 ms longer per pair at the median. Repeating the same input took 2.20 ms without new inference. [Method and timings](bench/results/omp-adaptive-extension.json)

## Adaptive compaction

On Apple Silicon with OMP 19.9.1, enable local Medium ranking first. Then start a session with the [Adaptive extension](adaptive/extension.ts) **instead of** loading Recall separately:

```sh
OMP_ADAPTIVE_TARGET_TOKENS=64000 omp -e "$PWD/adaptive/extension.ts"
```

Run `/adaptive-status` to see the last projection. Above the target, the extension shortens eligible tool results in outgoing messages and runs Recall. It can reuse an unchanged prefix if appended results still fit. A new user request triggers a fresh plan. If no plan fits, the extension leaves the input unchanged. The target covers messages, not the system prompt or tool definitions.

The default target is 64,000 tokens. Set `OMP_ADAPTIVE_MODEL_DIR` to the absolute path of your Medium pack if it is outside `./medium-g32`.

This does not rewrite session history or replace `/compact spotlight`. The [standalone SDK planner](adaptive/index.ts) is also available to Bun callers:

```ts
import { planAdaptive } from "./adaptive/index";

const plan = await planAdaptive(entries, {
  sdk, client, targetTokens: 64_000,
});
```

The planner supports one user task followed by single command calls and successful text results. It returns `null` when it can't produce a supported plan. The caller applies `plan.items` and keeps the originals for recovery.

The [model card](https://huggingface.co/dbcdhb/sunbeam-1-tiny-omp-spotlight-4bit) lists the G32 backbone, Rank-8 Recall adapters, next-edit head and `adaptive/weights.json`.

## License

[Sunbeam 1 Tiny](https://huggingface.co/alexandernicholson/sunbeam-1-tiny) by Alexander Nicholson and its adaptations are for **noncommercial use** under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

[MIT license for original code](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES)
