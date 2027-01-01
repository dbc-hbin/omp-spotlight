# omp-spotlight

[omp](https://omp.sh)가 파일, 검색 결과, 테스트 로그를 줄일 때 질문에 필요한 줄을 찾는 로컬 랭커입니다. [Apple Silicon Mac](#mac에서-omp에-연결하기)에서는 MLX와 Metal로, [Windows](#windows에서-omp에-연결하기)에서는 AMD ROCm 또는 NVIDIA CUDA로 [Sunbeam 1 Tiny](https://huggingface.co/alexandernicholson/sunbeam-1-tiny)를 실행합니다. 문장을 생성하지 않고 입력 순서대로 줄마다 점수를 돌려줍니다.

**두 플랫폼 모두 Medium 4비트를 권장합니다.** 여러 파일을 검색하면 조건에 따라 파일별로 채점하고, 같은 파일에 다시 질문하면 문서 계산을 재사용합니다. 어떤 줄을 최종적으로 보여 줄지는 omp가 결정합니다.

`omp plugin list`에는 Mac에서 `omp-spotlight-mlx`, Windows에서 `omp-spotlight-rocm`으로 표시됩니다. **CUDA도 같은 Windows 플러그인을 사용합니다.** NVIDIA GPU에서는 아직 실제 채점과 성능을 검증하지 않았습니다.

**[Hugging Face에서 Medium 4비트 가중치 받기](https://huggingface.co/dbcdhb/sunbeam-1-tiny-omp-spotlight-4bit)** · 약 1.21GB · 로그인 불필요

공개 팩에는 15층 G32 백본, 임베딩, 토크나이저, 채점 헤드와 LoRA가 들어 있습니다. Mac과 Windows에서 같은 팩을 사용합니다. 서버는 저장소에 포함된 `spotlight_*.safetensors`와 `recall/`의 보정 가중치를 사용합니다. 공개 팩의 보정 가중치와 내용이 같으므로 따로 교체할 필요가 없습니다.

공개 Python 패키지 12개의 다중 파일 검색 180건에서, 필요한 근거 줄이 모두 남은 검색은 보정 전 130건에서 질문 단축 후 135건, 추가 점수 보정 후 140건으로 늘었습니다. 최종 출력은 원문 692,866토큰에서 93,832토큰으로 **86.46%** 줄었습니다. 같은 로컬 모델과 omp 19.8.15의 기본 출력 선택기로 비교한 근거 보존 실험이며, 최종 답변 정확도나 omp 본체의 선택기 변경 결과가 아닙니다. 아래 [기존 도구 출력 측정](#실제-도구-출력-비교)은 이전 버전의 별도 표본입니다.

> Sunbeam 원본과 이식한 부분에는 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)이 적용됩니다. 비상업적 용도로만 사용하세요. 원본 모델 가중치는 저장소에 포함하지 않습니다.

## Mac에서 로그 한 개로 실행하기

Apple Silicon Mac과 [uv](https://docs.astral.sh/uv/)가 필요합니다. 저장소 루트에서 [HF CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli)로 아래 리비전을 받으면 원본 약 5.3GB를 내려받거나 변환할 필요가 없습니다. `hf`가 없다면 `uv tool install huggingface-hub`로 설치하세요.

```sh
hf download dbcdhb/sunbeam-1-tiny-omp-spotlight-4bit --revision 99f8ce5191c0b8676464286ed9d197be8e9d0af2 --local-dir ./medium-g32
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

이 확장은 Spotlight의 줄별 관련성만 채점합니다. `find`의 최종 판정과 `eval`의 `judge()`는 omp에 설정한 Judge 모델을 그대로 사용합니다. 로컬 랭킹을 켜도 이 판정 요청은 외부로 전송될 수 있습니다.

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
hf download dbcdhb/sunbeam-1-tiny-omp-spotlight-4bit --revision 99f8ce5191c0b8676464286ed9d197be8e9d0af2 --local-dir .\rocm\medium-g32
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
Copy-Item .\recall\*.ts, .\recall\adapter.py, .\recall\*.safetensors, .\recall\weights.json -Destination .\rocm\recall\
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

### Windows 검증 결과

**CUDA**: CUDA 12.8 헤더와 Clang으로 SM80·SM90용 PTX를 생성했습니다. 두 대상 모두 26개 커널의 이름과 인수 너비가 HIP 경로와 일치했습니다. Windows NVRTC 실행, 실제 채점 결과, 속도, VRAM 사용량은 아직 검증하지 않았습니다.

**ROCm**: Radeon RX 9070 XT에서 모델 선택 기능 추가 전후의 Medium을 같은 도구 출력 80건으로 비교했습니다. **줄 점수 14,420개와 입력 토큰 수가 모두 일치**했습니다. Mac과 이 PC의 Low·High를 각각 4건씩 비교했을 때 8건 모두 1위 줄과 입력 토큰 수가 같았지만 점수에는 차이가 있었습니다. 이 수치는 CUDA 이식 전의 측정값이며 아래 Mac 벤치마크와는 다른 표본입니다.

## 실제 도구 출력 비교

소스와 로그를 고정하고, 도구 결과를 한 번만 본 모델이 정해진 값을 모두 답할 수 있는지 비교했습니다. 일부 값만 맞힌 답은 오답으로 셌습니다.

| 같은 입력 23건 | 전달 토큰 | 원문 대비 절감률 | 남은 근거 줄 | 완전한 정답 |
| --- | ---: | ---: | ---: | ---: |
| 원문 | 78,588 | 0% | 46/46 | 23/23 |
| 기존 축약 (`928c98c`) | 18,762 | 76.1% | 41/46 | 18/23 |
| 설정값 보정 후 | 18,874 | 76.0% | 45/46 | 22/23 |

### 다중 파일 검색 재측정

`rg -n`으로 여러 파일에서 찾은 결과만 따로 비교했습니다. **22문제 중 6문제는 오답에서 정답으로, 1문제는 정답에서 오답으로 바뀌었습니다.** 전달량은 합계 265토큰 늘었습니다.

| 검색 질문 | 완전한 정답: 전 → 후 | 근거 줄: 전 → 후 | 전달 토큰: 전 → 후 |
| --- | ---: | ---: | ---: |
| 기존 검색 S1~S6 | 2/6 → 6/6 | 8/12 → 12/12 | 2,985 → 3,062 |
| 추가 개발 H1~H8 | 6/8 → 6/8 | 14/17 → 15/17 | 4,134 → 4,386 |
| 조정에 쓰지 않은 V1~V8 | 6/8 → 7/8 | 13/16 → 14/16 | 4,500 → 4,436 |
| **합계** | **14/22 → 19/22** | **35/45 → 41/45** | **11,619 → 11,884** |

원문 103,047토큰 대비 절감률은 88.7%에서 88.5%로 바뀌었습니다. 기존 23건과 검색 22건에는 S1~S6이 겹칩니다. 두 표본을 합산하지 마세요.

기존에 놓친 입력 창 크기, 모델 설정 키, GPU 분할 수, 요청당 줄 수를 모두 복구했습니다. 반대로 H3에서는 상수 선언이 더 많이 남으면서 `[-2048:]`이 있는 실행 코드가 빠졌습니다. H8의 파일 구간 수와 V7의 분할 기준도 놓쳤습니다. V5는 지정한 줄이 빠졌지만 같은 값이 다른 줄에 남아 정답을 맞혔습니다.

[수정 전후 질문별 결과와 실행 조건](bench/results/omp-multifile-retention.json)에 실제 답과 누락 위치를 기록했습니다. 검색 대상은 두 버전 모두 `928c98c`로 고정했습니다. 매번 새 세션에서 실행 순서를 바꿔 질문당 각 버전을 두 번씩 측정했습니다. 88회 모두 호출에 성공했고, 같은 버전의 반복 실행에서 전달본 해시와 답이 일치했습니다. 표에는 중복 없이 한 번씩만 셌습니다. 개발에 쓰지 않은 질문은 같은 저장소의 8건뿐입니다.

기존 24문제도 수정본으로 다시 실행했습니다. 이전에 도구 경로를 잘못 지정한 S8은 이번에 정답을 맞혔지만, `grep` 자체의 파일당 50건 제한으로 지정한 근거 한 줄이 축약 전부터 없었습니다. 전후 비교에는 기존과 같은 23쌍만 사용했습니다.

### 기존 도구별 측정 (`928c98c`)

다음 표는 설정값 보정 **전**의 기록입니다. 한 세션에는 도구 원문을, 다른 세션에는 omp가 줄인 결과를 전달했습니다.

| 도구와 입력 | 비교 쌍 | 원문 → 전달 토큰 | 절감률 | 남은 근거 줄 | 정답 수: 원문 → 축약 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `read` 소스 파일 | 8 | 16,870 → 7,952 | 52.9% | 17/18 | 8 → 7 |
| `bash`로 여러 파일에서 `rg -n` 검색 | 6 | 29,530 → 2,985 | 89.9% | 8/12 | 6 → 2 |
| omp 내장 `grep` | 1 | 1,162 → 527 | 54.6% | 2/2 | 1 → 1 |
| `bash`로 오류 로그 읽기 | 8 | 31,026 → 7,298 | 76.5% | 14/14 | 8 → 8 |
| **합계** | **23** | **78,588 → 18,762** | **76.1%** | **41/46** | **23 → 18** |

### 보정 전에는 어떤 근거가 빠졌나

`rg` 검색 6건 중 4건에서 서로 다른 파일에 있는 값 두 개 중 하나만 남았습니다. 예를 들어 S3에서 입력 창 크기와 원격 서버 연결 제한 시간을 물었을 때 `preferred.py`의 `0.7`은 남았지만 `ranking.py`의 `WINDOW_TOKENS = 8000`은 빠졌습니다. 답은 `8000|0.7`에서 `?|0.7`로 바뀌었습니다.

나머지 누락은 `read` 한 건입니다. 캐시 개수와 용량은 보였지만 압축에 필요한 최소 길이 `4096`은 보이지 않았습니다. 값 단위로 세면 전체 52개 중 47개(90.4%)가 맞았습니다.

빠진 5줄은 모두 각 세션의 보관 원문에 있었습니다. **정확한 설정값이 필요하면 생략 구간을 다시 읽으세요.** 예를 들어 `[cut: local://0.log]`가 있으면 `local://0.log:4:raw`처럼 해당 출력의 줄 번호를 지정합니다. 소스 위치를 알면 `ranking.py:16:raw`처럼 직접 읽을 수도 있습니다. 이번 비교에서는 재조회하지 않았습니다.

### 측정 조건과 해석

- [질문별 원문·축약 답변, 근거 위치, 실행 인자와 로그 생성법](bench/results/omp-tool-retention-928c98c.json)을 기록했습니다. 소스 읽기 8건, 검색 8건, [기존 오류 사례](calibrate.py)에 고정 시드 84로 잡음 220줄씩을 섞은 로그 8건입니다.
- omp 19.8.15에서 `openai-codex/gpt-6.3-astra`가 질문당 도구를 한 번 호출했습니다. 채점은 로컬 `mlx-sunbeam-medium-4bit`가 맡았습니다. 24문제 × 2조건으로 새 세션 48개를 사용했고, 원문과 축약본의 실행 순서를 번갈아 바꿨습니다. 세션별 설정으로 `scoreFree=0`, 원문은 `holdout=1`, 축약은 `holdout=0`으로 고정했습니다.
- S8은 축약 쪽에서 모델이 `grep` 경로에 설명을 붙여 도구 실행부터 실패했습니다. 두 입력을 비교할 수 없어 표에서는 제외했습니다. 이 실패까지 포함한 최초 시도 정답은 원문 24/24, 축약 18/24입니다. 나머지 23쌍은 양쪽의 축약 전 텍스트가 일치했습니다.
- 절감률은 `1 − 전달 토큰 합계 / 원문 토큰 합계`입니다. `spotlight:shape`의 `plainTokens`와 `outTokens`를 실제 전달 길이와 대조했습니다. 짧아서 그대로 전달된 2건도 포함합니다. 전체 대화나 과금 토큰의 절감률은 아닙니다.
- 질문과 정답, 필요한 줄을 먼저 정했습니다. 들여쓰기와 도구의 위치 표시를 제외하고 근거 줄 전체가 있는지 확인했습니다. 답은 양끝 공백을 제외하고 값과 순서가 모두 일치해야 정답입니다. 한 저장소의 소규모 단발 비교로, 파일별 채점만의 효과나 일반적인 작업 성공률을 나타내지는 않습니다.

## 여러 파일을 검색할 때 달라지는 점

로컬 Sunbeam에서 omp가 구체적인 질문 없이 중요한 줄을 골라 달라고 할 때는 [서버](server.py)가 `intent`를 우선하고, 없으면 `task`를 씁니다. 다음 조건을 모두 만족할 때만 [파일별 채점](ranking.py)을 적용하며, 뒤에 붙은 도구 명령이나 출력 지시가 섞이지 않도록 첫 줄만 질문으로 사용합니다.

- 모든 줄이 `경로:행번호:내용` 형식이고 같은 경로가 연속된 구간이 2~8개입니다. 각 구간은 16줄 이상이어야 합니다.
- 질문은 omp의 기본 `line` 질문 하나이고, `intent`나 `task`에 실제 요청이 있습니다.

각 구간을 따로 읽고 원래 줄 순서대로 점수를 돌려줍니다. 짧은 행이 몰린 구간만 남는 현상을 줄이기 위해 점수에 `√(min(행 길이, 256) / 256)`을 곱합니다. 길이는 경로와 행 번호를 포함한 문자 수입니다.

`WINDOW_TOKENS: Final = 8000`처럼 대문자 상수에 숫자, 문자열, 불리언으로 시작하는 값을 대입하는 줄에는 길이 감점을 적용하지 않습니다. 수량을 묻는 질문에는 숫자와 경계 조건을 추가로 반영합니다. 이후 파일 안에서의 순위, 주변 줄과의 점수 차이, 질문 단어와 코드 형태 등을 반영해 점수를 다시 조정합니다. 특정 줄을 무조건 남기지는 않습니다. 구체적인 질문이 있거나 형식이 섞이면 이 다중 파일 보정을 적용하지 않습니다.

4비트 [문서 캐시](sunbeam_kv.py)는 워커마다 최근에 쓴 문서 최대 8개를 보관합니다. 저장한 배열의 합계가 64MiB를 넘으면 가장 오래 쓰지 않은 문서부터 뺍니다. 이 한도는 워커 전체 메모리가 아닙니다. 한 토큰 창에 들어가는 문서만 캐시하고, 질문별 점수는 매번 다시 계산합니다. [워커](sunbeam_worker.py)가 약 60초간 요청을 받지 않아 종료되면 캐시도 사라집니다.

M5 Pro에서 파일 3개를 검색한 결과 218줄과 별도의 새 입력을 단일 캐시와 다중 캐시로 번갈아 채점했습니다. 아래는 워밍업 후 로컬 HTTP 왕복 시간의 중앙값입니다. 파일별 채점은 양쪽에서 동일하게 켰습니다.

| 입력 | 비교 쌍 | 단일 캐시 | 다중 캐시 |
| --- | ---: | ---: | ---: |
| 같은 결과와 질문 반복 | 10 | 510.4ms | 65.1ms |
| 같은 결과에 다른 질문 | 6 | 483.0ms | 33.0ms |
| 세 파일 중 한 파일만 변경 | 6 | 521.6ms | 231.7ms |
| 매번 새로운 검색 결과 208줄 | 6 | 328.6ms | 341.1ms |

이 비교에서 두 방식의 줄별 점수는 같았습니다. 문서가 전부 새로우면 재사용할 계산이 없어 이 표본에서는 오히려 느렸습니다.

## 이전 단일 문서 벤치마크

아래는 파일별 채점과 다중 문서 캐시 도입 전인 `52da06c`의 기록입니다. 현재 omp가 실제로 전달하는 토큰 수나 정답 보존율을 측정한 값은 아닙니다.

측정 장치는 Apple M5 Pro, 런타임은 MLX 0.33.0입니다. [측정 요약과 소스 해시](bench/results/sunbeam-original-g32-queue-headroom-audit.json)에 사용한 모델은 Medium 4비트입니다. 별도 학생 모델로 요청을 보내거나 입력 일부를 생략하지 않았습니다.

| 측정 | 결과 | 근거 |
| --- | ---: | --- |
| 워밍업 후 새 문서 161건, 중앙값 / p95 | 232.68 / 463.00ms | [워커 응답별 기록](bench/results/sunbeam-original-g32-worker-queue-headroom.json) |
| 같은 문서에 다른 질문 25건, 중앙값 | 13.15ms | [동일 프로세스 측정](bench/results/sunbeam-original-g32-queue-headroom-coeval.json) |
| 같은 질문을 다시 보낸 25건, 중앙값 | 12.05ms | [동일 프로세스 측정](bench/results/sunbeam-original-g32-queue-headroom-coeval.json) |
| 정순·역순 384회 중 응답 직후 물리 메모리 최대 | 156.91MB | [반복 측정](bench/results/sunbeam-original-g32-queue-headroom-repeat.json) |
| 여러 검증 실행에서 관측한 응답 직후 최대 | 156.99MB | [종합 결과](bench/results/sunbeam-original-g32-queue-headroom-audit.json) |
| 계산 중 MLX 활성 메모리 피크 | 326.09MB | [요청별 피크](bench/results/sunbeam-original-g32-queue-headroom-coeval.json) |

시간은 부모 프로세스가 워커에 요청한 뒤 결과를 받을 때까지입니다. 워커 통신을 포함하며 HTTP 왕복 시간은 제외합니다. 후속 질문 측정은 별도 실행이므로 새 문서 성능과 섞지 않았습니다.

물리 메모리는 응답을 받은 직후 macOS가 보고한 **추론 워커 한 프로세스**의 `ri_phys_footprint`입니다. HTTP 리스너, 파일 캐시, 전체 시스템 사용량과 다릅니다. MLX 피크는 계산 중 활성 배열 기준입니다. 두 값은 합산하지 않습니다. 표의 MB는 10⁶바이트입니다. 150MiB는 워커가 Metal 큐를 회수하기 시작하는 기준이며 메모리 상한을 보장하지 않습니다.

### 모델과 양자화 비교

`Recall@25%`는 점수가 높은 상위 25%의 줄을 남겼을 때 정답 줄 중 얼마나 남는지 나타냅니다. 문서별 비율을 평균했습니다. 예를 들어 정답 줄 4개 중 3개가 남으면 그 문서의 값은 75%입니다. 토큰 절감률이나 에이전트의 작업 성공률과는 다릅니다.

| 실험 | Recall@25% | 중앙값 |
| --- | ---: | ---: |
| [MiniCPM5 1B BF16](bench/results/model-mlx-minicpm5-1b-bf16.json) | 68.32% | 198.35ms |
| [Qwen3 1.7B 8비트](bench/results/model-mlx-qwen3-1.7b-8bit.json) | 88.86% | 471.92ms |
| [Qwen3 1.7B 4비트](bench/results/model-mlx-qwen3-1.7b-4bit.json) | 85.29% | 447.19ms |
| [Sunbeam Low 4비트, 그룹 64](bench/results/model-mlx-sunbeam-low-4bit.json) | 90.28% | 176.90ms |
| [Sunbeam Medium 4비트, 그룹 64](bench/results/model-mlx-sunbeam-medium-4bit.json) | 91.61% | 242.91ms |
| [Sunbeam High 4비트, 그룹 64](bench/results/model-mlx-sunbeam-high-4bit.json) | 91.38% | 359.33ms |
| [Sunbeam Medium 4비트, 그룹 32, 단일 문서 워커](bench/results/sunbeam-original-g32-queue-headroom-quality.json) | 92.20% | 237.61ms |

위 표는 같은 161개 평가 입력을 사용한 과거 실험 기록입니다. 현재 모델 ID는 [Mac](#mac에서-omp에-연결하기)과 [Windows](#windows에서-omp에-연결하기) 설치 안내에서 확인하세요. 모델별 질문 형식과 실행 경로가 달라 시간 차이를 양자화만의 효과로 해석할 수 없습니다. 마지막 행은 품질 검증 실행의 시간이며 위의 워커 속도 전용 실행과 구분했습니다.

[최종 품질 검증](bench/results/sunbeam-original-g32-queue-headroom-quality.json)에서 표준 161건은 92.20%, JS·TS·검색·JSON·오류 로그 160건은 80.44%였습니다. 최적화 전의 **같은 그룹 32 모델**과 비교하면 321건 모두 1위와 Recall이 같았습니다. 최대 점수 차이는 `2.98e-7`이었습니다. BF16 원본과 모든 점수가 같다는 뜻은 아닙니다.

### 메모리를 더 쓰면 얼마나 빨라지나

별도 실험에서 문서 30개를 골라 같은 순서와 질문으로 비교했습니다. 추가 메모리는 앞쪽 4개 층의 가중치 매핑을 유지하고 GPU 임시 버퍼를 요청 사이에 96MiB 더 보관하는 데 썼습니다. 아래 수치는 해당 비교의 중앙값이며 제품 설정으로 제공하지 않습니다.

| 입력 | 기본 | 추가 메모리 사용 |
| --- | ---: | ---: |
| 일반 문서 첫 질문 | 246.50ms | 239.67ms |
| 일반 문서 후속 질문 | 11.51ms | 9.16ms |
| JS 계열 출력 첫 질문 | 245.97ms | 254.51ms |
| JS 계열 출력 후속 질문 | 19.23ms | 17.24ms |

응답 직후 관측한 최대 물리 메모리는 일반 문서에서 156MB에서 254MB로, JS 계열에서 155MB에서 258MB로 늘었습니다. 새 문서의 속도 차이는 반복 측정의 변동 범위 안이었습니다. 매번 다른 출력을 채점하는 용도에서는 기본 설정을 유지했습니다. 이 비교는 임시 워커에서 실행했으며 개별 요청 기록은 배포본에 포함하지 않았습니다.

## 어떤 최적화를 남겼나

- [양자화와 가중치 로딩](sunbeam_pack.py): 선형층 가중치 32개마다 배율과 오프셋을 네 번 반복해 맞춥니다. 임베딩은 해당 문서가 쓰는 행만 읽습니다. 원본 체크포인트를 덮어쓰지 않습니다.
- [MLX 실행](sunbeam_mlx.py)과 [Metal 커널](sunbeam_gates.py): 지원하는 M5 Pro 경로에서 두 FFN 투영이 입력을 공유합니다. BF16 반올림을 유지하고 마지막 줄별 점수는 FP32로 계산합니다.
- [문서 캐시](sunbeam_kv.py)와 [워커](sunbeam_worker.py): 같은 문서의 질문이 바뀌면 문서 계산을 재사용합니다. 긴 문서의 전역 키와 값을 무손실로 압축합니다. 워커가 메모리 회수 기준을 넘으면 문서는 남기고 명령 큐를 교체합니다.
- [별도 MPSGraph 비교](bench/results/sunbeam-original-g32-queue-headroom-mpsgraph-dual.json): 두 투영의 가중치를 미리 합쳐도 중앙값은 8.04ms였습니다. 활성화까지 포함한 기존 융합 커널은 6.49ms여서 유지했습니다.

새 문서의 병목은 전체 토큰에 대한 행렬곱입니다. [입력별 연산량](bench/results/sunbeam-original-g32-coeval-matrix-work.json)을 기준으로 24.29ms 안에 끝내려면 중앙값 기준 약 145TFLOPS가 필요합니다. [실제 장치에서 측정한 BF16 처리량](bench/results/sunbeam-original-g32-tileaff-device-audit.json)은 약 31TFLOPS였습니다. 이는 실측 비교이며 하드웨어의 이론적 한계는 아닙니다.

## 결과 확인과 재실행

기존 Windows용 RaceIQ 비교 도구와 구형 모델 차트 생성기는 [이전 버전의 bench 디렉터리](https://github.com/dbc-hbin/omp-spotlight/tree/928c98cc112c60dfa444ebfb1fc0cc715ca054f1/bench)에 있습니다. 실험 입력과 결과, 그래프는 현재 `bench/`에도 남아 있습니다.

이전 단일 문서 실험의 시간과 메모리, 워커와 추론 모듈의 SHA-256을 확인하려면 측정 당시 커밋이 있는 Git 저장소에서 아래 명령을 실행합니다. 현재 파일을 바꾸거나 가중치를 다운로드하지 않습니다.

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

표준 평가를 직접 실행하려면 `uv run --frozen calibrate.py mlx-sunbeam-medium-4bit`를 사용합니다. 이 명령은 `bench/results/model-mlx-sunbeam-medium-4bit-optimized.json`을 덮어씁니다. 별도 워커의 응답 메모리나 JS 평가 자료를 다시 생성하는 명령은 아닙니다. 원래의 JS 입력 모음은 이 저장소에 포함하지 않았습니다.

## 출처와 라이선스

- dbc-hbin이 직접 작성한 코드에는 [MIT 라이선스](LICENSE)가 적용됩니다. 아래의 Sunbeam 이식 코드와 파생물은 제외합니다.
- [Alexander Nicholson의 Sunbeam 1 Tiny](https://huggingface.co/alexandernicholson/sunbeam-1-tiny/tree/a6d6fd088b6dd351fcf74deec42318e86d4e2c72)와 [원본 추론 코드](https://huggingface.co/alexandernicholson/sunbeam-1-tiny/blob/a6d6fd088b6dd351fcf74deec42318e86d4e2c72/inference.py)를 MLX, ROCm, CUDA로 이식했습니다. 모델, 이식 코드와 파생물에는 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)이 적용됩니다.
- 원본 확장과 로컬 서버의 출처 및 MIT 고지는 [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES)에 있습니다.
- 모델 구조는 [MLX LM의 Gemma 4 구현](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/models/gemma4_text.py)을, 융합 커널의 열 배치는 [ippon의 qgemm](https://github.com/sqwishai/ippon/blob/2d6e588d3ec4677a62c30a3bff6d24ccea5debf5/src/ippon/kernels/qgemm.py)을 참고했습니다.
