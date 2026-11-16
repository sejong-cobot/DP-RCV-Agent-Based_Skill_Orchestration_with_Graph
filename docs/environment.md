# 환경 설정 상세

처음 설치할 때는 [README의 환경 설정](../README.md#환경-설정)을 위에서부터 실행합니다. 아래는 설치 구성과 재시작 방법입니다.

## 드라이버가 없는 새 PC

Ubuntu 24.04 x86_64의 RTX PRO 6000 Blackwell 기준입니다. `nvidia-smi`가 정상 실행되는 PC에서는 생략합니다. 아래 명령은 시스템 드라이버를 설치한 뒤 재부팅합니다. [NVIDIA 공식 설치 안내](https://docs.nvidia.com/datacenter/tesla/driver-installation-guide/ubuntu.html)를 따릅니다.

```bash
sudo apt-get update
sudo apt-get install -y curl "linux-headers-$(uname -r)"
sudo install -d -o "$(id -u)" -g "$(id -g)" "/DATA/$USER"
mkdir -p "/DATA/$USER/installers"
curl -fL https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb \
  -o "/DATA/$USER/installers/cuda-keyring_1.1-1_all.deb"
sudo dpkg -i "/DATA/$USER/installers/cuda-keyring_1.1-1_all.deb"
sudo apt-get update
sudo apt-get install -y nvidia-open
sudo reboot
```

재접속 후 `nvidia-smi`를 확인하고 README 1단계부터 진행합니다. CUDA Toolkit은 README의 설치 명령으로 `/DATA`에 별도 설치합니다.

## 설치되는 구성

| 환경 | 설치 항목 | 주요 버전 |
|---|---|---|
| `envs/tools` | 그래프·설치·다운로드 도구 | Python 3.12.13, uv 0.11.32 |
| `envs/env_isaaclab` | Isaac Sim, IsaacLab 및 기본 패키지 | Isaac Sim 6.0.1.0, Torch 2.11.0+cu128 |
| `envs/isaac-overlay` | 시뮬레이터 실행 환경 | NumPy 2.5.3 |
| `envs/perception` | 공통 인지 패키지 | scikit-learn 1.8.0 |
| `envs/foundationpose` | FoundationPose, PyTorch3D, nvdiffrast, mycpp | PyTorch3D 0.7.9, nvdiffrast 0.4.0 |
| `envs/wapr` | WAPR OpenGL/Torch pose layer; 공통 perception/Isaac 상속 | WAPR source `4e591be`, kornia 0.8.3, pybind11 3.1.0 |
| `envs/graspgen` | GraspGen·6컵 학습 모델 지원 | Torch 2.11.0+cu128 |
| `envs/sam3-lift100-01` | SAM3 | Torch 2.10.0+cu128, NumPy 1.26.4 |
| `envs/curobo-v080` | cuRobo native v2 API | nvidia-curobo 0.8.0 |

Python은 모든 환경에서 3.12.13입니다. 환경별 패키지 목록은 [environment-lock.json](../environments/environment-lock.json)에 고정하며, SAM3와 시뮬레이터의 Torch·NumPy를 서로 섞지 않습니다. ROS2는 이 실행 경로의 필수 설치 항목이 아닙니다.

## 설치 명령의 범위

| 명령 | 작업 |
|---|---|
| `setup_environment … init` | 새 데이터 경로, 전체 binding, 환경변수 스크립트 생성 |
| `setup_environment --pose-backend … sources` | 공통 소스와 선택한 FoundationPose 또는 WAPR 소스를 고정 commit으로 설치 |
| `setup_environment --pose-backend … packages` | 공통 6개 layer와 선택한 pose layer 패키지 설치 |
| `setup_environment --pose-backend … native` | FoundationPose native 확장 또는 WAPR OpenGL renderer 빌드 |
| `download_resources --pose-backend …` | 공통 모델/자산과 선택한 pose 가중치만 다운로드·해시 검사 |
| `setup_environment --pose-backend … links` | 공통 환경 연결; FoundationPose일 때만 weights 심볼릭 링크 생성 |
| `setup_environment … check` | 환경 버전과 확장 파일 확인 |
| `palletizing.py configure …` | 현재 저장소의 `.local/config.json` 연결 |
| `palletizing.py doctor --hash-assets` | 실행에 필요한 경로·모델·자산·소스 검사 |

설치기는 자신이 생성한 환경만 수정합니다. 기존 환경을 복사하거나 다른 실험 환경의 `.pth`를 바꾸지 않습니다. 패키지 다운로드는 PyPI·NVIDIA·PyTorch 인덱스를 분리하고, 같은 파일을 쓰는 CUDA 12/13 패키지는 CUDA 12 라이브러리가 마지막에 설치되도록 처리합니다.

## 모델 다운로드와 자산 연결

README의 모델 환경 설치가 끝난 터미널에서 실행합니다. SAM3 접근 승인을 받은 Hugging Face 계정으로 로그인합니다. 6컵 GraspGen은 공개 모델이며, 장면 자산은 Git 저장소에서 복사하므로 별도의 Hugging Face 장면 저장소 권한이 필요하지 않습니다.

```bash
huggingface-cli login
python3 -m release_tools.download_resources \
  --pose-backend "${POSE_BACKEND:-foundationpose}" \
  --bindings "$GAP_DATA/config/bindings.json"
python3 -m release_tools.setup_environment \
  --pose-backend "${POSE_BACKEND:-foundationpose}" \
  --data-root "$GAP_DATA" --cuda-toolkit "$CUDA_TOOLKIT" links
```

모델 다운로드 위치와 자산 원본·SHA-256은 [downloads.lock.json](../environments/downloads.lock.json)에 고정되어 있습니다.

WAPR 설치는 `--pose-backend wapr`을 `init`, `sources`, `packages`, `native`, `links`, `check`, resource download, `configure`, `doctor`, run에 일관되게 사용합니다. 전용 layer는 generic perception/Isaac package만 상속하고 FoundationPose layer/repository/weights 및 nvdiffrast를 참조하지 않습니다. 기본 renderer는 OpenGL이며 `WAPR_RENDERER=nvdiffrast`를 지원 설치 경로로 제공하지 않습니다. Linux system prerequisite는 `g++`, CMake, CUDA 12.8 `nvcc`, OpenGL/EGL development headers와 libraries입니다.

| 항목 | 출처 | 저장 위치 |
|---|---|---|
| SAM3 | `facebook/sam3` | `$GAP_DATA/models/sam3/` |
| FoundationPose scorer/refiner | 공식 공개 Google Drive | `$GAP_DATA/models/foundationpose/` |
| WAPR 공식 4 weights (CC BY-ND 4.0) | `SEU-WYL/WAPR` revision `676c54f…` | `$GAP_DATA/wapr/cache/weights/` |
| GraspGen 원본 YAML·가중치 | `adithyamurali/GraspGenModels` | `$GAP_DATA/models/graspgen/pretrained/` |
| 6컵 GraspGen | `kimyg119/graspgen-sixcup-h2017-v1` | `$GAP_DATA/models/graspgen/finetuned_six_cup_v1/` |
| 로봇·Lift100·Zivid·텍스처·상자·배치 | 이 Git 저장소의 [`assets/`](../assets/) | `$GAP_DATA/assets/`, `$GAP_DATA/release-assets/` |

6컵 모델은 generator·discriminator와 3개의 원본 설정 파일을 포함합니다. 추론 경로가 원본 초기 가중치도 참조하므로 GraspGen 공식 가중치도 함께 받습니다. 이전 실행 영상이나 전체 학습 데이터는 필요하지 않습니다.

SAM3 접근 승인은 자동으로 부여되지 않습니다. 승인받은 계정으로 `huggingface-cli login`을 실행합니다. 토큰은 코드·README에 기록하지 않습니다.

## 설치 재시작

패키지 다운로드나 빌드가 중단되면 실패한 단계의 같은 명령을 다시 실행합니다. 이미 일치하는 패키지·가중치는 재사용하며, 내용이 다른 기존 자산은 덮어쓰지 않습니다.

`configure`까지 마친 설치는 저장소 루트에서 `source ./activate.sh`로 다시 활성화합니다. 설치 도중 중단됐다면 처음 지정했던 `GAP_DATA`를 설정하고 다음 명령부터 이어갑니다.

```bash
source "$GAP_DATA/config/environment.sh"
source "$GAP_DATA/envs/tools/bin/activate"

python3 -m release_tools.setup_environment \
  --pose-backend "${POSE_BACKEND:-foundationpose}" \
  --data-root "$GAP_DATA" --cuda-toolkit "$CUDA_TOOLKIT" packages
python3 -m release_tools.setup_environment \
  --pose-backend "${POSE_BACKEND:-foundationpose}" \
  --data-root "$GAP_DATA" --cuda-toolkit "$CUDA_TOOLKIT" native
python3 -m release_tools.download_resources \
  --pose-backend "${POSE_BACKEND:-foundationpose}" \
  --bindings "$GAP_DATA/config/bindings.json"
```

GPU가 보이지 않는 빌드 서버에서는 아키텍처를 직접 지정합니다. RTX PRO 6000 Blackwell은 `12.0`입니다.

```bash
python3 -m release_tools.setup_environment \
  --pose-backend "${POSE_BACKEND:-foundationpose}" \
  --data-root "$GAP_DATA" --cuda-toolkit "$CUDA_TOOLKIT" \
  --cuda-arch-list 12.0 --jobs 8 native
```

GPU 종류를 확인할 수 있는 호스트에서는 자동 감지합니다. `FORCE_CUDA=1`로 빌드하며 `CUDA_HOME`·`CUDA_PATH`는 지정한 toolkit으로 통일합니다.

다운로드 없이 파일 상태만 확인할 수 있습니다.

```bash
python3 -m release_tools.download_resources \
  --pose-backend "${POSE_BACKEND:-foundationpose}" \
  --bindings "$GAP_DATA/config/bindings.json" --verify-only
```

## 확인 단계

파일·패키지 점검과 실제 실행은 구분합니다.

기본 Run은 GUI를 엽니다. GUI는 Isaac Sim이 실행되는 컴퓨터의 X11/XWayland `DISPLAY`를 사용합니다. 화면 없는 서버에서는 Run 명령에 `--headless`를 붙입니다. `--dry-run`은 GUI 설정을 포함한 실행 명령만 출력합니다.

```bash
python3 -m release_tools.setup_environment \
  --pose-backend "${POSE_BACKEND:-foundationpose}" \
  --data-root "$GAP_DATA" --cuda-toolkit "$CUDA_TOOLKIT" check
python3 palletizing.py doctor --pose-backend "${POSE_BACKEND:-foundationpose}" --hash-assets
python3 palletizing.py check-policy
python3 palletizing.py build-graph
python3 palletizing.py run-in-simulator --boxes 1 --name smoke_001
python3 palletizing.py evaluate --run "$GAP_DATA/artifacts/runs/smoke_001"
```

`check`와 `doctor`는 GPU 추론을 하지 않습니다. 마지막 두 명령이 Isaac Sim·SAM3·FoundationPose·GraspGen·cuRobo의 실제 실행과 오프라인 물리 결과를 확인합니다. 모델 추론과 시뮬레이션은 공유 GPU의 메모리·부하 영향을 받습니다.

2026-10-10, Ubuntu 24.04·RTX PRO 6000 Blackwell 서버의 기존 드라이버와 CUDA 12.8 컴파일러를 사용해 새 `/DATA` 경로에 7개 실행 환경을 설치했습니다. 모델·자산 52개의 다운로드 해시, 설치 점검 111항목, 도구 테스트 68개(선택 검사 1개 제외), 정책 테스트 136개가 통과했습니다.

새 환경의 `setup_smoke_001`은 SAM3 → FoundationPose → 6컵 GraspGen → cuRobo → Isaac Sim을 실행해 상자 1/1개를 정상 배치했습니다. 종료 후 평가에서 위치 오차 0.68mm와 원본 배치 일치를 확인했습니다. 이번 설치 확인의 실행 범위는 상자 1개입니다.

## 공식 설치 문서

[Isaac Sim](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/install_python.html) · [CUDA](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/) · [FoundationPose](https://github.com/NVlabs/FoundationPose#data-prepare) · [uv](https://docs.astral.sh/uv/getting-started/installation/)

공식 문서의 최신 버전 대신 이 저장소에 기록된 고정 버전을 사용합니다.
