# omp-spotlight

[omp](https://omp.sh)가 파일, 검색 결과, 테스트 로그를 줄일 때 질문에 필요한 줄을 찾는 로컬 랭커입니다. [Apple Silicon Mac](#mac에서-omp에-연결하기)에서는 MLX와 Metal로, [Windows](#windows에서-omp에-연결하기)에서는 AMD ROCm 또는 NVIDIA CUDA로 [Sunbeam 1 Tiny](https://huggingface.co/alexandernicholson/sunbeam-1-tiny)를 실행합니다. 문장을 생성하지 않고 입력 순서대로 줄마다 점수를 돌려줍니다.

**두 플랫폼 모두 Medium 4비트를 권장합니다.** 여러 파일을 검색하면 조건에 따라 파일별로 채점하고, 같은 파일에 다시 질문하면 문서 계산을 재사용합니다. 어떤 줄을 최종적으로 보여 줄지는 omp가 결정합니다.

`omp plugin list`에는 Mac에서 `omp-spotlight-mlx`, Windows에서 `omp-spotlight-rocm`으로 표시됩니다. **CUDA도 같은 Windows 플러그인을 사용합니다.** NVIDIA GPU에서는 아직 실제 채점과 성능을 검증하지 않았습니다.

**[Hugging Face에서 Medium 4비트 가중치 받기](https://huggingface.co/dbcdhb/sunbeam-1-tiny-omp-spotlight-4bit/tree/beca7e2c048ef754d98fb52f5bd0ee8a30d81e88)** · 약 1.21GB · 로그인 불필요

Mac과 Windows의 Medium 서버는 같은 15층 G32 팩을 사용합니다. **이번에 추가한 가중치는 다음 편집 위치를 예측하는 Recall 헤드와 Adaptive 압축용 헤드입니다.** 기존 4비트 백본과 LoRA는 바뀌지 않았습니다. [Model weights](#model-weights) · [Compaction benchmarks](#adaptive-compaction-benchmarks)

Downloading the pack does **not** replace OMP's compactor. The HTTP server ranks items. The optional [Adaptive SDK planner](#adaptive-sdk-planner) also needs the original tool results and the context budget, neither of which the ranking endpoint receives.

> Sunbeam 원본과 이식한 부분에는 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)이 적용됩니다. 비상업적 용도로만 사용하세요. 원본 모델 가중치는 저장소에 포함하지 않습니다.

## Model weights

Download `dbcdhb/sunbeam-1-tiny-omp-spotlight-4bit` using the pinned [Mac](#mac에서-로그-한-개로-실행하기) or [Windows](#windows에서-omp에-연결하기) command below. Paths in this table are relative to the Hugging Face pack.

| Files | Used by |
| --- | --- |
| `model.safetensors`, `embed_tokens.weight`, `embed_tokens_per_layer.weight` | Medium backbone: 15 layers, 4-bit linear weights, groups of 32 (G32), separate embedding tables |
| `tokenizer.json`, `sunbeam_config.json`, `sunbeam_heads.safetensors` | Tokenizer, model configuration and native readouts |
| `spotlight_medium.safetensors`, `spotlight_backbone.safetensors`, `spotlight_multifile.safetensors` | Calibrated Medium readout and query-side LoRA adapters |
| `recall/code.safetensors`, `recall/search.safetensors`, `recall/weights.json` | Rank-8 code and search adapters, readout corrections and span selection |
| `recall/edit-weights.json` | [Next-edit head](recall/edit-location.ts) for numbered source lines, used by Recall after compaction |
| `adaptive/weights.json` | [Adaptive planner](adaptive/index.ts): 11 parameter sets for region ranking, source lines, file and read selection, continuity and budget risk |

The server and Recall use the matching `spotlight_*.safetensors` and `recall/` files shipped with this repository. Adaptive loads `medium-g32/adaptive/weights.json` from the downloaded pack and [checks its SHA-256](adaptive/weights.py). Low and High require separate backbones. This is not a Transformers checkpoint.

### Adaptive SDK planner

This opt-in API targets **OMP 19.9.1, Bun and Apple Silicon MLX**. Run `uv sync --locked` at the repository root and download the Medium pack. Pass the installed `@oh-my-pi/pi-coding-agent` package directory, your local Medium `SpotlightRanker`, and the SDK message entries **before** compaction. The caller chooses where the ranker sends the briefs.

```ts
import { planAdaptive } from "./adaptive/index";

const plan = await planAdaptive(entries, { sdk, client, targetTokens: 64_000 });
if (plan) console.log(plan.cost, plan.items.length);
```

The supported input is one user task followed by pairs of single assistant tool calls with a string `arguments.command` and successful, uncompressed text results. The planner never runs recorded commands. It scores only the prefix, tries the native plan on a copy, then prices whole replacement messages with OMP's tokenizer. A `null` result means no supported plan was available. A result with no items means the input already fits.

The example only plans. The SDK caller owns the originals, any recovery `artifactId`, and applying `plan.items` through OMP's shake delta. Recall runs separately on the projected context. Neither `omp plugin link` nor the Recall hook installs Adaptive as OMP's default compactor. The Adaptive path has not been validated on Windows.

## Mac에서 로그 한 개로 실행하기

Apple Silicon Mac과 [uv](https://docs.astral.sh/uv/)가 필요합니다. 저장소 루트에서 [HF CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli)로 아래 리비전을 받으면 원본 약 5.3GB를 내려받거나 변환할 필요가 없습니다. `hf`가 없다면 `uv tool install huggingface-hub`로 설치하세요.

```sh
hf download dbcdhb/sunbeam-1-tiny-omp-spotlight-4bit --revision beca7e2c048ef754d98fb52f5bd0ee8a30d81e88 --local-dir ./medium-g32
uv run --python cpython-3.11-macos-aarch64-none --script inference_mlx.py --model ./medium-g32 --effort medium --4bit \
  --query 'What prevented login?' --file /dev/stdin <<'EOF'
connected
JWT expired: login failed
finished
EOF
```

실행 예시에서는 두 번째 줄만 남았습니다.

```text
Sunbeam 1 Tiny (medium) | max_ev=0.7346 | kept 1/3 lines
   2 [0.83] | JWT expired: login failed
```

`--file`에 실제 로그 경로를 넣어도 됩니다. CLI 기본값은 `high`와 BF16입니다. Low, High, BF16 또는 8비트를 사용하려면 `--model ./medium-g32`를 빼고 원본 체크포인트를 사용하세요. 원본에서 변환한 파일의 기본 경로는 `~/.cache/omp-local-spotlight`입니다.

## Mac에서 omp에 연결하기

확장과 HTTP 서버는 Apple Silicon에서 **Sunbeam 1 Tiny 4비트**만 실행합니다. 기본값은 Medium이며 새 설치에서는 랭킹이 꺼져 있습니다. Medium 서버는 위에서 받은 `medium-g32/`를 우선 사용합니다. 이 폴더가 없거나 Low 또는 High를 선택하면 기존처럼 원본 체크포인트를 사용합니다.

| 설정 단계 | `/local-spotlight-ranking`에 전달할 모델 ID |
| --- | --- |
| Low | `mlx-sunbeam-low-4bit` |
| Medium (기본값) | `mlx-sunbeam-medium-4bit` |
| High | `mlx-sunbeam-high-4bit` |

기존 `omp-local-spotlight-ranking`과 설정 키와 포트가 같습니다. 두 확장을 동시에 활성화하지 마세요. 저장된 모델 ID가 위 목록에 없으면 확장은 설정 파일을 덮어쓰지 않고 Medium으로 실행합니다. 서버에 `--model`을 직접 전달할 때는 위 세 ID만 허용합니다.

```sh
omp plugin link "$PWD"
omp plugin doctor
```

컴팩션 후 생략된 근거 줄을 복원하려면 저장소 루트에서 `omp -e "$PWD/recall/index.ts"`로 세션을 시작하세요. 이 확장은 기본 플러그인과 별개입니다. Mac에서 코드·검색용 Rank-8 LoRA를 사용하려면 먼저 `uv sync --locked`로 Python 환경을 준비하고 Medium 팩을 설치하세요.

새 omp 세션에서 모델을 먼저 선택하고 랭킹을 켭니다.

```text
/local-spotlight-ranking mlx-sunbeam-medium-4bit
/local-spotlight-ranking on
/local-spotlight-ranking status
```

`/settings`의 **Tools → Local Spotlight Ranking: Model**에서도 선택할 수 있습니다. `from next session`이 보이면 새 세션을 시작합니다. `spotlight-ranking: local`을 확인하세요. omp의 Spotlight 연동에는 Stencil 인증이 필요할 수 있습니다. 독립 CLI는 Stencil을 사용하지 않습니다.

로컬 랭킹을 켜면 Mac의 Medium 모델은 `find`에서 파일명과 질문을 대조해 상위 10개 파일 안에서 순서를 조정합니다. `find`의 최종 판정과 `eval`의 `judge()`는 omp에 설정한 Judge 모델을 그대로 사용합니다. 로컬 랭킹을 켜도 이 판정 요청은 외부로 전송될 수 있습니다.

확장은 `rg -n` 결과에서 파일 경로가 연속으로 반복되면 모델에 첫 경로만 보냅니다. 뒤따르는 `42:내용`은 같은 파일의 42번째 줄입니다. 경로를 줄여 확보한 토큰으로 검색 결과에서 생략된 줄을 복원할 수 있습니다. 복원에는 현재 세션의 `local://` 원본을 사용하며, 비밀값을 사용한 호출은 복원하지 않습니다.

셸 종료 코드가 0이면 실패 로그를 추가 채점하지 않습니다. 실패한 테스트는 규칙으로 진단 메시지를 먼저 복원합니다. 반복되는 진행 줄이 많으면 로컬 Sunbeam과 테스트 로그 전용 헤드로 최대 48줄을 채점합니다.

반복이 적은 테스트 로그와 일반 Bash 실패 출력에서도 OMP가 줄을 생략했다면 [누락 위험 헤드](recall/omission.ts)가 질문과 표시된 줄, 생략된 줄을 비교합니다. 누락 위험이 높고 기존 줄을 유지한 채 예산에 들어갈 후보가 있을 때만 Medium으로 추가 채점합니다. `…N…`은 원문에서 N줄을 생략한 표시입니다. 전체 내용은 마지막 `local://` 주소에서 읽을 수 있습니다. 로컬 채점을 사용할 수 없으면 기존 결과를 유지합니다.

pytest 실패 목록에서는 이미 보이는 줄의 공통 경로를 묶어 생략된 실패 줄을 원문 그대로 더 보여 줄 수 있습니다. 모델 문맥의 `[prepend to next N lines]` 뒤에 나온 접두사는 바로 다음 N줄에만 적용됩니다. 저장된 도구 출력과 원문 줄 번호는 바뀌지 않습니다.

일반 Bash 출력에서도 종료 코드와 관계없이 테스트 진행률, 예외 스택, 설치 결과처럼 구조가 분명한 구간은 기존 토큰 범위 안에서 복원합니다. `↺42:46`은 같은 문맥에 이미 나온 원문 42~46줄을 반복한다는 뜻이며, `↺42`는 한 줄만 반복합니다. `…N…`으로 생략한 줄은 참조하지 않습니다. 테스트 이름의 `{a,b×2}`는 같은 접두사 뒤에 `a`, `b`, `b`가 이어진다는 뜻입니다. `[tests/test_{}.py→%79]` 아래의 `example..F.75`는 `tests/test_example.py`의 결과 `..F.`와 79열에서 끝나는 `[ 75%]`를 나타냅니다.

pandas 비교 결과에서 긴 숫자 배열이 잘리면 원본의 인덱스와 양쪽 값을 대조합니다. 원문이 토큰 예산을 넘으면 `인덱스:공통부분{왼쪽|오른쪽}` 형태로 표시합니다. 예를 들어 `3:123.45{6|7}`은 인덱스 3의 값이 각각 `123.456`, `123.457`이라는 뜻입니다. 값이 같으면 한 번만 표시하고 숫자는 반올림하지 않습니다.

로컬 랭킹을 켜 두면 omp가 시작할 때 `127.0.0.1:8791`의 서버를 확인하고, 없으면 실행합니다. 여러 세션이 서버 하나를 공유합니다. 약 60초 동안 로컬 채점 요청이 없으면 추론 워커가 종료되어 모델 메모리와 문서 캐시를 반환합니다. 다음 요청에서 모델을 다시 불러옵니다.

선호 서버 주소를 비워 두면 이 Mac에서 채점합니다. 주소를 지정하면 도구 출력을 해당 서버에 보내고, 연결되지 않으면 이 Mac에서 채점합니다. `/local-spotlight-ranking off`로 로컬 랭킹을 꺼도 omp의 Spotlight Experiment가 켜져 있으면 Stencil을 사용할 수 있습니다.

### Mac HTTP 서버를 따로 확인하기

확장이 같은 포트에서 서버를 실행 중이면 별도 서버를 시작하지 마세요. 첫 번째 터미널에서 실행합니다.

```sh
uv sync --locked --python cpython-3.11-macos-aarch64-none
uv run --frozen python -c 'import platform; print(platform.machine())'
uv run --frozen server.py --model mlx-sunbeam-medium-4bit
```

두 번째 명령은 `arm64`를 출력해야 합니다. `x86_64`라면 Rosetta가 아닌 네이티브 터미널에서 위의 `uv sync`부터 다시 실행하세요.

`ready on http://127.0.0.1:8791/v1/spotlight`가 나오면 다른 터미널에서 `uv run --frozen smoke.py`를 실행합니다. 이 검사는 긴 입력의 정답 순위와 시간 초과 뒤 복구를 확인합니다. CLI는 문서 전체를 한 번에 채점하지만 서버는 긴 입력을 토큰 창으로 나누고 요청 기한을 적용합니다.

## Windows에서 omp에 연결하기

Windows에서는 GPU 제조사와 관계없이 [rocm/](rocm/)의 서버와 `rocm\plugin`을 사용합니다. 저장소 루트의 플러그인은 Mac용입니다.

| GPU | 실행 조건 | 검증 범위 |
| --- | --- | --- |
| AMD ROCm | HIP 커널 대상 `gfx1201` | Windows 11, Radeon RX 9070 XT, ROCm 10.2.0, Python 3.12.10 x64, omp 19.8.16에서 실측 |
| NVIDIA CUDA (실험적) | Compute Capability 8.0 이상, 64비트 Python, NVIDIA 드라이버와 NVRTC | SM80·SM90용 PTX 오프라인 컴파일. Windows GPU 실행은 미검증 |

두 경로는 같은 G32 4비트 모델 팩과 채점 헤드, Medium LoRA, 문서 캐시를 사용합니다. 기존 ROCm 팩을 CUDA용으로 다시 변환할 필요는 없습니다.

### 1. 4비트 모델 파일 준비

**Medium만 사용한다면 Mac이 필요 없습니다.** [HF CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli)를 설치한 뒤 저장소 루트의 PowerShell에서 실행하세요. 다운로드가 끝나면 2단계로 넘어갑니다.

```powershell
hf download dbcdhb/sunbeam-1-tiny-omp-spotlight-4bit --revision beca7e2c048ef754d98fb52f5bd0ee8a30d81e88 --local-dir .\rocm\medium-g32
if ($LASTEXITCODE -ne 0) { throw "HF download failed" }
New-Item -ItemType Directory -Force .\rocm\checkpoint | Out-Null
Copy-Item .\rocm\medium-g32\tokenizer.json, .\rocm\medium-g32\sunbeam_heads.safetensors -Destination .\rocm\checkpoint\
```

**Low 또는 High도 사용할 때**는 해당 단계의 팩을 따로 준비합니다. Windows 서버에는 변환기가 없습니다. Apple Silicon Mac의 저장소 루트에서 다음 명령을 실행하면 원본 체크포인트로 세 단계의 캐시를 만들고 PC로 옮길 파일의 위치를 출력합니다.

```sh
uv run --frozen python - <<'PY'
from model import fetch
from sunbeam_mlx import SunbeamScorer

folder = fetch()
print("checkpoint:", folder)
for level in ("low", "medium", "high"):
    scorer = SunbeamScorer(folder, f"mlx-sunbeam-{level}-4bit")
    print(level, scorer.depth, "layers")
    del scorer
PY
ls -d "${XDG_CACHE_HOME:-$HOME/.cache}"/omp-local-spotlight/sunbeam-v2-*-fit4-g32
```

아래 경로는 Windows의 `rocm\` 폴더 기준입니다. 캐시가 여러 세대라면 같은 체크포인트로 만든 동일한 해시의 세 폴더를 사용하세요. Hugging Face 캐시에서 복사할 때는 심볼릭 링크가 아니라 실제 파일을 옮기세요.

| Mac에서 가져올 파일 또는 폴더 | Windows 대상 | AMD 모델 ID | NVIDIA 모델 ID |
| --- | --- | --- | --- |
| `checkpoint:` 경로의 `tokenizer.json`, `sunbeam_heads.safetensors` | `checkpoint\` | 공통 | 공통 |
| `sunbeam-v2-…-L10-fit4-g32` | `low-g32\` | `rocm-sunbeam-low-4bit` | `cuda-sunbeam-low-4bit` |
| `sunbeam-v2-…-L15-fit4-g32` | `medium-g32\` | `rocm-sunbeam-medium-4bit` | `cuda-sunbeam-medium-4bit` |
| `sunbeam-v2-…-L20-fit4-g32` | `high-g32\` | `rocm-sunbeam-high-4bit` | `cuda-sunbeam-high-4bit` |

각 `*-g32` 폴더에 `model.safetensors`, `embed_tokens.weight`, `embed_tokens_per_layer.weight`가 바로 있어야 합니다. **서버는 Medium으로 시작하므로 `medium-g32`는 필수**입니다. Low와 High는 사용할 단계만 추가해도 됩니다. 모델 캐시와 원본 체크포인트는 배포 파일에 포함하지 않습니다.

### 2. Windows 런타임과 플러그인 연결

PowerShell에서 저장소 루트로 이동합니다. 루트의 공통 모듈과 보정 가중치를 Windows 서버 옆에 복사하세요. `rocm\model.py`와 `rocm\server.py`는 Windows 전용이므로 루트 파일로 덮어쓰지 마세요.

```powershell
Copy-Item .\ranking.py, .\preferred.py, .\spotlight_*.safetensors -Destination .\rocm\
New-Item -ItemType Directory -Force .\rocm\recall | Out-Null
Copy-Item .\recall\*.ts, .\recall\adapter.py, .\recall\*.safetensors, .\recall\weights.json, .\recall\edit-weights.json -Destination .\rocm\recall\
Set-Location .\rocm
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy safetensors tokenizers zstandard
```

`recall\`을 설치하면 플러그인이 Medium에서 컴팩션 후 근거 복원을 자동으로 켭니다. 코드·검색 후보가 여러 줄일 때 해당 Rank-8 LoRA와 판독 헤드를 적용합니다. 복원 후보는 이 PC에서만 채점하며, `Preferred Server`로 보내지 않습니다. 기존 설치를 갱신할 때는 서버와 플러그인을 함께 갱신하고 다시 시작하세요.

이제 GPU에 맞는 런타임 **하나**를 준비하세요. 두 경로 모두 PyTorch가 필요하지 않습니다.

**NVIDIA CUDA**: NVIDIA 드라이버를 설치한 뒤 아래 명령을 실행합니다. `CUDA_PATH`가 NVRTC를 포함한 CUDA Toolkit을 가리킨다면 첫 줄은 생략할 수 있습니다. [CUDA 드라이버 코드](rocm/cuda_driver.py)는 Toolkit의 `bin`, `bin\x64`, 가상환경의 `nvidia\cuda_nvrtc\bin` 순으로 NVRTC를 찾습니다.

```powershell
.\.venv\Scripts\python.exe -m pip install nvidia-cuda-nvrtc-cu12
$env:OMP_SPOTLIGHT_BACKEND = "cuda"
```

**AMD ROCm**: 같은 `.venv`에 AMD의 Windows용 `rocm-sdk-core`, `rocm-sdk-libraries`, `rocm-sdk-device-gfx1201` 휠을 설치하세요. 검증한 세 패키지의 버전은 모두 `10.2.0`입니다. [device.py](rocm/device.py)는 가상환경의 `_rocm_sdk_core\bin`에서 `amdhip64_7.dll`과 `hiprtc0717.dll`을 불러옵니다.

```powershell
$env:OMP_SPOTLIGHT_BACKEND = "rocm"
```

환경 변수는 현재 PowerShell과 여기서 시작한 omp에 적용됩니다. 지정하지 않으면 가상환경에 `amdhip64_7.dll`이 있을 때 ROCm을 우선합니다. 이 파일이 없고 Windows `System32`에 `nvcuda.dll`이 있으면 CUDA를 선택합니다. 두 드라이버가 모두 없으면 기본값인 ROCm으로 시작하려다 실패합니다.

다음 명령은 Medium으로 실제 채점을 한 번 수행한 뒤 플러그인을 연결합니다. 마지막 두 명령은 omp의 Spotlight 주소를 이 PC로 지정하고 실험 기능을 켭니다. 기존 Stencil API 키가 있으면 확장은 이를 로컬 키로 덮어쓰지 않습니다.

```powershell
.\.venv\Scripts\python.exe -B -c "from native_score import Scorer; print(Scorer().score(['connected', 'login failed'], ['What failed?']))"
omp plugin link "$PWD\plugin"
omp config set spotlight.url http://127.0.0.1:8791/v1/spotlight
omp config set spotlight.experiment.enabled true
```

### 3. 설정 변경과 확인

새 omp 세션에서 `/settings`를 열고 `local spotlight`를 검색합니다. **Tools**에 다음 세 항목이 표시됩니다.

| 설정 | 동작 |
| --- | --- |
| Local Spotlight Ranking | 로컬 랭킹을 켜거나 끕니다. `off`는 omp의 Spotlight Experiment를 끄지 않습니다. 실험이 켜져 있으면 다음 세션에서 도구 출력이 Stencil로 전송될 수 있습니다. |
| Local Spotlight Ranking: Preferred Server | 비워 두면 이 PC에서 채점합니다. 주소를 입력하면 해당 서버로 도구 출력을 보내고, 연결되지 않으면 PC에서 채점합니다. 평문 HTTP는 신뢰하는 네트워크에서만 사용하세요. |
| Local Spotlight Ranking: Model | Low 10층, Medium 15층, High 20층 중 선택합니다. 보정 헤드와 LoRA는 Medium에만 적용합니다. |

NVIDIA에서 Medium을 선택하는 예입니다. AMD에서는 `rocm-sunbeam-medium-4bit`를 사용하세요.

```text
/local-spotlight-ranking on
/local-spotlight-ranking cuda-sunbeam-medium-4bit
/local-spotlight-ranking status
```

모델 명령은 **현재 백엔드에서** Low·Medium·High를 선택합니다. Mac의 `mlx-sunbeam-…-4bit` 명령도 같은 단계로 해석합니다. `status`에서 선택한 모델과 실제 서버 모델을 비교하세요. `from next session`이 보이면 omp를 다시 시작합니다. 설정 항목이 보이지 않으면 `omp plugin list`에서 `omp-spotlight-rocm`이 활성화됐는지 확인하세요.

GPU 백엔드를 바꾸려면 공유 서버를 쓰는 다른 세션의 작업을 먼저 마치세요. 기존 세션에서 `/local-spotlight-ranking off`로 서버를 종료하고, PowerShell에서 `OMP_SPOTLIGHT_BACKEND`를 변경한 후 새 omp 세션에서 `on`을 실행합니다. 서버를 직접 실행할 때는 `.\.venv\Scripts\python.exe -B server.py --backend cuda` 또는 `--backend rocm`을 사용합니다. 두 서버를 같은 포트에 동시에 실행할 수 없습니다.

서버는 `127.0.0.1:8791`에서만 수신하며 여러 세션이 공유합니다. 채점과 설정 변경에는 로컬 인증이 필요합니다. 시작할 때 서버가 없으면 확장이 실행합니다. 약 12초 동안 사용하지 않으면 문서와 응답 캐시를 비우고, 45초 뒤에는 GPU 워커를 종료합니다. 다음 요청에 다시 준비합니다.

### Windows validation results

**CUDA**: Generated PTX for SM80 and SM90 using CUDA 12.8 headers and Clang. For both targets, the names and argument widths of the 26 kernels matched the HIP path. Windows NVRTC execution, actual scoring results, speed, and VRAM usage have not been verified yet.

**ROCm**: Compared Medium on a Radeon RX 9070 XT before and after adding model selection on the same 80 tool outputs. **All 14,420 line scores and the input token counts matched.** When comparing Low and High between the Mac and this PC on 4 cases each, all 8 cases gave the same top-1 line and input token count, but the scores differed. These numbers were measured before the CUDA port and come from a different sample from the Mac benchmarks below.

## Adaptive compaction benchmarks

On **72 held-out repositories**, Adaptive kept all **577** labeled source lines and used **6.99% fewer context tokens** than the native G32 plan. All 72 sessions fit their individual budgets. This measures source evidence available before the next edit, not whether an agent solves the issue.

| Planner | Source positions retained | Complete sessions | Delivered tokens |
| --- | ---: | ---: | ---: |
| Native Spotlight + Medium G32 | 480/577 | 62/72 | 942,307 |
| Peer (region ranking) | 577/577 | 72/72 | 954,346 |
| FilePool (file-level allocation) | 577/577 | 72/72 | 816,876 |
| Coherent (read and line continuity) | 577/577 | 72/72 | 847,147 |
| **Adaptive (risk-adjusted budget)** | **577/577** | **72/72** | **876,438** |

FilePool used the fewest tokens here. Adaptive spent 7.29% more than FilePool and exceeded the native plan's token count in 19 of 72 sessions. Its extra budget helped on earlier cases: it restored all 15 positions that Peer had kept and FilePool had dropped on panel B.

### Earlier regression panels

These panels were available during development. They are **not** additional independent tests.

| Panel | G32 → Adaptive positions | Complete sessions | G32 → Adaptive tokens |
| --- | ---: | ---: | ---: |
| 80 SWE-Next and 18 long OpenHands prefixes | 660/792 → 792/792 | 78/98 → 98/98 | 1,534,810 → 1,382,489 |
| OpenHands A | 579/832 → 832/832 | 83/120 → 120/120 | 986,324 → 978,001 |
| OpenHands B | 699/974 → 974/974 | 87/120 → 120/120 | 1,031,111 → 1,009,815 |
| Earlier validation replay | 693/771 → 771/771 | 70/88 → 88/88 | 867,609 → 823,717 |

**Method.** We froze the policy before evaluating the 72 new repositories from [Nebius SWE-rebench OpenHands trajectories](https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories/tree/35455389ab51bf5e2306bfd436ef72d0f98bf882). Each prefix included the task, short tool commands and full results up to, but not including, a successful edit. Only uniquely identifiable, substantive source lines from the edit's old text counted. A hit required the same tool step and line index. A complete session retained every labeled position.

OMP 19.9.1 replayed the same frozen Medium G32 scores for each planner. We applied the SDK shake delta and the same Recall extension, then counted delivered tokens with OMP's tokenizer. The target was 53% of the input, rounded down, except for the 18 long prefixes with a 64,000-token target. The new inputs ranged from 8,085 to 49,674 tokens. [Aggregate counts and checkpoint hashes](bench/results/adaptive-coverage.json) exclude session contents. No billing or latency claim follows from these counts.

### Tool-output answer quality (separate experiment)

OMP's Synthetic provider ran `DeepSeek-V4.1-Flash-1214` on 16 selected public logs and one numeric comparison. Each item had to be correct in **both** runs. The 35 individual pairs also appeared in grouped questions, so the columns are not additive.

| Input shown to DeepSeek | Exact answers | Exact numeric pairs |
| --- | ---: | ---: |
| Raw output | 24/24 | 35/35 |
| Truncated output | 8/24 | 13/35 |
| Recovered output | 24/24 | 35/35 |

All 354 calls completed at a 2,048-token output limit. Earlier limits of 48, 80 or 192 tokens truncated 276 of 354 calls. The [aggregate report](bench/results/adaptive-coverage.json) keeps both runs separate. This tests the tool-output representation, **not** answers after Adaptive compaction.

## Tool output comparison

In a separate multi-file search benchmark on 12 public Python packages, the number of searches retaining all required evidence rose from 130/180 to 135/180 with shorter questions and to 140/180 after score calibration. OMP 19.8.15's default selector delivered 93,832 of 692,866 tokens, a reduction of **86.46%**. This measured evidence retention, not answer accuracy. The following historical comparison used different inputs.

With the source and logs held fixed, we compared whether a model that sees the tool output only once can supply all the required values. We counted answers that got only some of the values right as wrong.

| Same 23 inputs | Delivered tokens | Reduction vs. raw | Evidence lines kept | Fully correct answers |
| --- | ---: | ---: | ---: | ---: |
| Raw output | 78,588 | 0% | 46/46 | 23/23 |
| Original compaction (`928c98c`) | 18,762 | 76.1% | 41/46 | 18/23 |
| After config-value calibration | 18,874 | 76.0% | 45/46 | 22/23 |

### Re-measuring multi-file search

We compared results from multi-file `rg -n` searches separately. **Out of 22 questions, 6 changed from wrong to correct and 1 changed from correct to wrong.** The total number of tokens delivered increased by 265.

| Search questions | Fully correct: before → after | Evidence lines: before → after | Delivered tokens: before → after |
| --- | ---: | ---: | ---: |
| Existing search S1–S6 | 2/6 → 6/6 | 8/12 → 12/12 | 2,985 → 3,062 |
| Additional development H1–H8 | 6/8 → 6/8 | 14/17 → 15/17 | 4,134 → 4,386 |
| V1–V8 (not used for tuning) | 6/8 → 7/8 | 13/16 → 14/16 | 4,500 → 4,436 |
| **Total** | **14/22 → 19/22** | **35/45 → 41/45** | **11,619 → 11,884** |

The reduction relative to the raw 103,047 tokens changed from 88.7% to 88.5%. S1–S6 overlaps between the earlier 23 questions and the 22 search questions. Do not add the two samples together.

It recovered the input window size, model config key, GPU split count, and lines per request that were previously missed. Conversely, in H3 more constant declarations remained while the executable code containing `[-2048:]` was dropped. It also missed the number of file sections in H8 and the split criterion in V7. In V5 the required line was dropped, but the answer was still correct because the same value remained on another line.

We recorded the actual answers and missing locations in [per-question results and run conditions before and after the change](bench/results/omp-multifile-retention.json). Both versions searched the same revision fixed at `928c98c`. For each version we ran every question twice in fresh sessions, varying the execution order each time. All 88 calls succeeded. Repeated runs of the same version produced identical hashes of the delivered text and identical answers. The table counts each run once without duplicates. The only questions not used during development are the 8 from the same repository.

We also reran the original 24 questions with the revised version. S8, which previously failed on an incorrectly specified tool path, answered correctly this time. However, one required evidence line was already absent before compaction because `grep` itself limits each file to 50 matches. We used the same 23 pairs as before for the before-and-after comparison.

### Earlier per-tool measurements (`928c98c`)

The next table is from **before** config-value calibration. We passed raw tool output in one session and omp's compacted output in another session.

| Tool and input | Pairs | Raw → delivered tokens | Reduction | Evidence lines kept | Correct answers: raw → compacted |
| --- | ---: | ---: | ---: | ---: | ---: |
| `read` on a source file | 8 | 16,870 → 7,952 | 52.9% | 17/18 | 8 → 7 |
| `rg -n` across files via `bash` | 6 | 29,530 → 2,985 | 89.9% | 8/12 | 6 → 2 |
| omp built-in `grep` | 1 | 1,162 → 527 | 54.6% | 2/2 | 1 → 1 |
| Reading an error log with `bash` | 8 | 31,026 → 7,298 | 76.5% | 14/14 | 8 → 8 |
| **Total** | **23** | **78,588 → 18,762** | **76.1%** | **41/46** | **23 → 18** |

### Evidence missed before config-value calibration

In 4 of the 6 `rg` searches, only one of the two values in different files survived. For example, when S3 asked for the input window size and the remote server connection timeout, `0.7` in `preferred.py` remained, but `WINDOW_TOKENS = 8000` in `ranking.py` was dropped. The answer changed from `8000|0.7` to `?|0.7`.

The remaining miss was a single `read` case. The cache count and size appeared, but `4096`, the minimum length needed for compression, did not. Counting individual values, 47 of 52 (90.4%) were correct.

All 5 omitted lines were still in each session's retained raw output. **If you need an exact configuration value, read the omitted range again.** For example, when `[cut: local://0.log]` appears, specify a line number in that output, as in `local://0.log:4:raw`. If you know the source location, you can also read it directly, as in `ranking.py:16:raw`. We did not re-fetch omitted lines in this comparison.

### Measurement conditions and interpretation

- We recorded [per-question raw and compacted answers, evidence locations, run arguments, and how to regenerate the logs](bench/results/omp-tool-retention-928c98c.json). The inputs were 8 source reads, 8 searches, and 8 logs created by mixing 220 noise lines into [existing error cases](calibrate.py) with fixed seed 84.
- On omp 19.8.15, `openai-codex/gpt-6.3-astra` called a tool once per question. Local `mlx-sunbeam-medium-4bit` did the scoring. We used 48 fresh sessions for 24 questions × 2 conditions, alternating the run order between raw and compacted inputs. Per-session settings fixed `scoreFree=0`, with `holdout=1` for raw input and `holdout=0` for compacted input.
- In S8 on the compacted side, the model appended explanation text to the `grep` path, so tool execution failed before running. We excluded it from the table because the two inputs could not be compared. Including this failure, first-attempt correct counts were 24/24 for raw input and 18/24 for compacted input. For the remaining 23 pairs, the text before compaction was identical on both sides.
- The reduction rate is `1 − total delivered tokens / total raw tokens`. We checked `plainTokens` and `outTokens` from `spotlight:shape` against the actual lengths delivered to the model. This includes the 2 cases that were delivered unchanged because they were short. It is not the reduction rate for the full conversation or for billed tokens.
- We fixed the questions, correct answers, and required lines in advance. To check that an evidence line was present in full, we ignored indentation and the tool's position markers. An answer counted as correct only if both its values and their order matched after trimming leading and trailing whitespace. This was a small one-off comparison in a single repository. It does not isolate the effect of per-file scoring or measure general task success rates.

## What changes when searching across multiple files

When omp asks local Sunbeam to pick important lines without a specific question, the [server](server.py) prefers `intent` and falls back to `task` if it is absent. It applies [per-file scoring](ranking.py) only when all of these conditions hold, and it uses only the first line as the question so appended tool commands or output instructions do not mix in.

- Every line has the form `path:line:content`, and there are 2–8 contiguous runs of the same path. Each run must have at least 16 lines.
- The question is omp's single default `line` question, and `intent` or `task` holds the actual request.

It scores each run separately and returns scores in the original line order. To reduce the chance of keeping only runs crowded with short lines, it multiplies each score by `√(min(line length, 256) / 256)`. Length is the character count including the path and line number.

Lines like `WINDOW_TOKENS: Final = 8000`, which assign a value starting with a number, string, or boolean to an uppercase constant, get no length penalty. For questions that ask about quantities, it also takes numbers and boundary conditions into account. It then readjusts scores using rank within the file, score differences from surrounding lines, question words, code shape, and other signals. It does not unconditionally keep any specific line. It does not apply this multi-file adjustment when a specific question is present or the format is mixed.

The 4-bit [document cache](sunbeam_kv.py) keeps up to 8 recently used documents per worker. When the sum of stored arrays exceeds 64MiB, it drops the least recently used documents first. This limit is not a cap on total worker memory. Only documents that fit in one token window are cached, and scores for each question are recomputed every time. The cache disappears if the [worker](sunbeam_worker.py) exits after receiving no requests for about 60 seconds.

On an M5 Pro, we alternately scored 218 lines from a 3-file search plus a separate new input using a single cache and a multi-document cache. The table below shows median local HTTP round-trip times after warmup. Per-file scoring was enabled for both.

| Input | Pairs | Single cache | Multi-document cache |
| --- | ---: | ---: | ---: |
| Repeat the same results and question | 10 | 510.4ms | 65.1ms |
| Different question on the same results | 6 | 483.0ms | 33.0ms |
| Change only one of the three files | 6 | 521.6ms | 231.7ms |
| A fresh 208-line search result every time | 6 | 328.6ms | 341.1ms |

Line-level scores were identical between the two modes in this comparison. When all documents are new, there is no computation to reuse, so in this sample the multi-document cache was slower.

## Earlier single-document benchmarks

The following numbers come from commit `52da06c`, before per-file scoring and the multi-document cache were introduced. They do not measure how many tokens omp currently delivers or how well it preserves correct answers.

Measurements ran on an Apple M5 Pro with MLX 0.33.0. The model used in [the measurement summary and source hashes](bench/results/sunbeam-original-g32-queue-headroom-audit.json) was Medium 4-bit. We did not route requests to a separate student model or omit parts of the input.

| Measurement | Result | Evidence |
| --- | ---: | --- |
| 161 new documents after warmup, median / p95 | 232.68 / 463.00ms | [Per-response worker log](bench/results/sunbeam-original-g32-worker-queue-headroom.json) |
| 25 different questions on the same document, median | 13.15ms | [Same-process run](bench/results/sunbeam-original-g32-queue-headroom-coeval.json) |
| 25 resends of the same question, median | 12.05ms | [Same-process run](bench/results/sunbeam-original-g32-queue-headroom-coeval.json) |
| Peak physical memory right after responses over 384 forward and reverse passes | 156.91MB | [Repeat runs](bench/results/sunbeam-original-g32-queue-headroom-repeat.json) |
| Peak right after responses observed across several validation runs | 156.99MB | [Consolidated results](bench/results/sunbeam-original-g32-queue-headroom-audit.json) |
| Peak MLX active memory during computation | 326.09MB | [Per-request peaks](bench/results/sunbeam-original-g32-queue-headroom-coeval.json) |

Times measure from when the parent process sends a request to the worker until it receives the result. They include worker communication and exclude HTTP round-trip time. Follow-up question measurements came from a separate run, so we do not mix them with new-document performance.

Physical memory is `ri_phys_footprint` reported by macOS for **a single inference worker process** immediately after receiving a response. It differs from the HTTP listener, the file cache, and total system usage. The MLX peak counts active arrays during computation. Do not add the two numbers together. MB in the table means 10⁶ bytes. 150MiB is the threshold at which the worker starts reclaiming its Metal queue. It does not guarantee a memory cap.

### Model and quantization comparison

`Recall@25%` is the fraction of required lines that remain when keeping the top 25% of lines by score. We averaged the per-document ratios. For example, if 3 of 4 required lines remain in a document, that document's value is 75%. This differs from both token reduction rate and agent task success rate.

| Experiment | Recall@25% | Median |
| --- | ---: | ---: |
| [MiniCPM5 1B BF16](bench/results/model-mlx-minicpm5-1b-bf16.json) | 68.32% | 198.35ms |
| [Qwen3 1.7B 8-bit](bench/results/model-mlx-qwen3-1.7b-8bit.json) | 88.86% | 471.92ms |
| [Qwen3 1.7B 4-bit](bench/results/model-mlx-qwen3-1.7b-4bit.json) | 85.29% | 447.19ms |
| [Sunbeam Low 4-bit, group 64](bench/results/model-mlx-sunbeam-low-4bit.json) | 90.28% | 176.90ms |
| [Sunbeam Medium 4-bit, group 64](bench/results/model-mlx-sunbeam-medium-4bit.json) | 91.61% | 242.91ms |
| [Sunbeam High 4-bit, group 64](bench/results/model-mlx-sunbeam-high-4bit.json) | 91.38% | 359.33ms |
| [Sunbeam Medium 4-bit, group 32, single-document worker](bench/results/sunbeam-original-g32-queue-headroom-quality.json) | 92.20% | 237.61ms |

The table above is a historical record of an experiment that used the same 161 evaluation inputs. Check the current model IDs in the [Mac](#mac에서-omp에-연결하기) and [Windows](#windows에서-omp에-연결하기) installation guides. Each model uses a different question format and execution path, so you cannot attribute timing differences to quantization alone. The last row shows timings from a quality-validation run and is separate from the worker-speed-only runs above.

In [final quality validation](bench/results/sunbeam-original-g32-queue-headroom-quality.json), the standard 161 cases scored 92.20% and the 160 JS, TS, search, JSON, and error log cases scored 80.44%. Compared with the **same group 32 model** before optimization, all 321 cases had the same top-1 line and the same Recall. The maximum score difference was `2.98e-7`. This does not mean every score matches the BF16 original.

### Speed gains from using more memory

In a separate experiment, we selected 30 documents and compared them in the same order with the same questions. Extra memory was used to keep weight mappings for the first 4 layers resident and to retain an additional 96MiB of GPU scratch buffers between requests. The figures below are medians from that comparison and are not provided as a product setting.

| Input | Default | Uses extra memory |
| --- | ---: | ---: |
| First question on a general document | 246.50ms | 239.67ms |
| Follow-up question on a general document | 11.51ms | 9.16ms |
| First question on JS-family output | 245.97ms | 254.51ms |
| Follow-up question on JS-family output | 19.23ms | 17.24ms |

Peak physical memory observed right after responses rose from 156MB to 254MB for general documents and from 155MB to 258MB for JS-family output. Speed differences on new documents stayed within the variation range of repeat runs. We kept the default setting for scoring different output on every request. We ran this comparison on a temporary worker and did not include per-request logs in the distribution.

## Optimizations kept

- [Quantization and weight loading](sunbeam_pack.py): For each group of 32 weights in a linear layer, it fits the scale and offset with four refinement passes. It reads only the embedding rows used by the given document. It never overwrites the original checkpoint.
- [MLX execution](sunbeam_mlx.py) and [Metal kernels](sunbeam_gates.py): On the supported M5 Pro path, the two FFN projections share their input. They keep BF16 rounding and compute final per-line scores in FP32.
- [Document cache](sunbeam_kv.py) and [worker](sunbeam_worker.py): When the question changes on the same document, it reuses the document computations. It compresses global keys and values losslessly for long documents. When the worker exceeds the memory reclamation threshold, it replaces the command queue while keeping the documents cached.
- [Separate MPSGraph comparison](bench/results/sunbeam-original-g32-queue-headroom-mpsgraph-dual.json): Even after pre-combining the weights of both projections, the median was 8.04ms. The existing fused kernel, which also includes activation, took 6.49ms, so we kept it.

The bottleneck for new documents is matrix multiplication over all tokens. Based on [the per-input operation counts](bench/results/sunbeam-original-g32-coeval-matrix-work.json), finishing within 24.29ms would require about 145TFLOPS at the median. [Measured BF16 throughput on the device](bench/results/sunbeam-original-g32-tileaff-device-audit.json) was about 31TFLOPS. These are measured comparisons, not the theoretical hardware limit.

## Verifying results and rerunning

The earlier RaceIQ comparison tool for Windows and the legacy model chart generator are in the [bench directory from an earlier revision](https://github.com/dbc-hbin/omp-spotlight/tree/928c98cc112c60dfa444ebfb1fc0cc715ca054f1/bench). Experimental inputs, results, and graphs also remain in the current `bench/` directory.

To verify the timings and memory of the earlier single-document experiment plus the SHA-256 hashes of the worker and inference modules, run the following command in a Git repository that contains the commit from when the measurements were taken. It neither changes current files nor downloads weights.

```sh
python3 - <<'PY'
import hashlib, json, statistics, subprocess
from pathlib import Path
p = Path('bench/results')
a = json.loads((p / 'sunbeam-original-g32-queue-headroom-audit.json').read_text())
w = json.loads((p / 'sunbeam-original-g32-worker-queue-headroom.json').read_text())
for path, digest in a['module_sha256'].items():
    source = subprocess.check_output(['git', 'show', f'52da06c29607908d35230c8ac08cd7363a45cf76:{path}'])
    assert hashlib.sha256(source).hexdigest() == digest, path
print('fresh p50 (ms):', statistics.median(x['ms'] for x in w['measurements']))
print('max observed (MB):', round(a['max_observed_mb'], 2))
for name, run in a['quality'].items():
    print(name, run['n'], f"{run['quality']['all']['recall']:.2%}")
PY
```

To run the standard evaluation yourself, run `uv run --frozen calibrate.py mlx-sunbeam-medium-4bit`. This command overwrites `bench/results/model-mlx-sunbeam-medium-4bit-optimized.json`. It does not regenerate response memory for a separate worker or the JS evaluation data. The original JS input sets are not included in this repository.

## 출처와 라이선스

- dbc-hbin이 직접 작성한 코드에는 [MIT 라이선스](LICENSE)가 적용됩니다. 아래의 Sunbeam 이식 코드와 파생물은 제외합니다.
- [Alexander Nicholson의 Sunbeam 1 Tiny](https://huggingface.co/alexandernicholson/sunbeam-1-tiny/tree/a6d6fd088b6dd351fcf74deec42318e86d4e2c72)와 [원본 추론 코드](https://huggingface.co/alexandernicholson/sunbeam-1-tiny/blob/a6d6fd088b6dd351fcf74deec42318e86d4e2c72/inference.py)를 MLX, ROCm, CUDA로 이식했습니다. 모델, 이식 코드와 파생물에는 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)이 적용됩니다.
- 원본 확장과 로컬 서버의 출처 및 MIT 고지는 [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES)에 있습니다.
- 모델 구조는 [MLX LM의 Gemma 4 구현](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/models/gemma4_text.py)을, 융합 커널의 열 배치는 [ippon의 qgemm](https://github.com/sqwishai/ippon/blob/2d6e588d3ec4677a62c30a3bff6d24ccea5debf5/src/ippon/kernels/qgemm.py)을 참고했습니다.
