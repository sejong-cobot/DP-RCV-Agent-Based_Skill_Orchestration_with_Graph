<div align="center">

<img src="docs/images/gap-icon.svg" width="64" height="64" alt="GaP graph icon" />

# 에이전트 기반 디팔레타이징 스킬셋 운영 연구

[환경 설정](#환경-설정) · [실행](#실행) · [구조](#구조)

</div>

## Overview

[![디팔레타이징 시뮬레이션](docs/media/overview.gif)](docs/media/graph_based_depalletizing_full_x32.mp4)

클릭하면 원본 MP4를 확인할 수 있습니다.

두산 **H2017 + OnRobot Lift100 + 6컵 석션 그리퍼**로 정돈된 상자 24개를 이송하는 Isaac Sim 코드입니다. 두 대의 overhead Zivid 3 카메라와 **SAM3 → FoundationPose / WAPR → GraspGen → cuRobo v2**를 사용합니다.

## 환경 설정

**Ubuntu 24.04, CUDA 12.8** 기준으로 진행했습니다.

### 1. 시스템 도구와 CUDA

`GAP_STORAGE`를 설치할 컴퓨터의 저장 경로로 지정합니다. 아래 예시는 `/DATA/$USER`이며 다른 디스크 경로로 바꿀 수 있습니다. CUDA 12.8이 이미 설치되어 있다면 CUDA 설치 명령은 생략하고 다음 단계에서 해당 경로를 지정합니다.

```bash
set -e
export GAP_STORAGE="/DATA/$USER"
nvidia-smi
sudo apt-get update
sudo apt-get install -y python3 git gh curl build-essential pkg-config cmake \
  libeigen3-dev libboost-system-dev libboost-program-options-dev \
  libgl1 libegl1 libglvnd-dev libglib2.0-0t64 ffmpeg graphviz

sudo install -d -o "$(id -u)" -g "$(id -g)" "$GAP_STORAGE"
mkdir -p "$GAP_STORAGE/installers/tmp" "$GAP_STORAGE/toolchains"
curl -fL --retry 3 -C - \
  https://developer.download.nvidia.com/compute/cuda/12.8.1/local_installers/cuda_12.8.1_570.124.06_linux.run \
  -o "$GAP_STORAGE/installers/cuda_12.8.1_linux.run"
sh "$GAP_STORAGE/installers/cuda_12.8.1_linux.run" --silent --toolkit \
  --toolkitpath="$GAP_STORAGE/toolchains/cuda-12.8" \
  --defaultroot="$GAP_STORAGE/toolchains/cuda-12.8" \
  --tmpdir="$GAP_STORAGE/installers/tmp"
"$GAP_STORAGE/toolchains/cuda-12.8/bin/nvcc" --version
```

### 2. 코드와 설치 도구

`GAP_DATA`에는 새 설치용 경로를 지정합니다. 최초 `init` 전에 `POSE_BACKEND`를 `foundationpose`(기본) 또는 `wapr`로 선택하고, 아래 모든 단계에서 같은 값을 사용합니다. 이미 다른 backend로 초기화한 경로는 별도 설치 경로로 구분합니다.

```bash
gh auth login --hostname github.com --git-protocol https --web
gh auth setup-git
git clone https://github.com/sejong-cobot/DP-RCV-Agent-Based_Skill_Orchestration_with_Graph.git gap-h2017-palletizing
cd gap-h2017-palletizing

export POSE_BACKEND=foundationpose  # WAPR 경로는 여기서 wapr로 변경
export GAP_DATA="$GAP_STORAGE/gap-h2017-$POSE_BACKEND"
export CUDA_TOOLKIT="$GAP_STORAGE/toolchains/cuda-12.8"

python3 -m release_tools.setup_environment \
  --pose-backend "$POSE_BACKEND" \
  --data-root "$GAP_DATA" --cuda-toolkit "$CUDA_TOOLKIT" init
source "$GAP_DATA/config/environment.sh"

curl -LsSf https://astral.sh/uv/0.11.32/install.sh \
  | env UV_INSTALL_DIR="$GAP_DATA/bin" UV_NO_MODIFY_PATH=1 sh
uv python install 3.12.13
uv venv --python 3.12.13 "$GAP_DATA/envs/tools"
uv pip install --python "$GAP_DATA/envs/tools/bin/python" -r requirements-setup.txt
source "$GAP_DATA/envs/tools/bin/activate"
```

### 3. Isaac Sim과 모델 환경

Isaac Sim 6.0.1, IsaacLab, SAM3, 선택한 FoundationPose 또는 WAPR, GraspGen, cuRobo를 설치합니다.

```bash
python3 -m release_tools.setup_environment \
  --pose-backend "$POSE_BACKEND" \
  --data-root "$GAP_DATA" --cuda-toolkit "$CUDA_TOOLKIT" sources
python3 -m release_tools.setup_environment \
  --pose-backend "$POSE_BACKEND" \
  --data-root "$GAP_DATA" --cuda-toolkit "$CUDA_TOOLKIT" packages
python3 -m release_tools.setup_environment \
  --pose-backend "$POSE_BACKEND" \
  --data-root "$GAP_DATA" --cuda-toolkit "$CUDA_TOOLKIT" native
```

WAPR 선택은 **FoundationPose의 연구·평가 목적 비상업용 제한이 있는 의존성을 대체**하기 위한 경로입니다. WAPR 설치에서는 FoundationPose 코드·가중치·환경과 nvdiffrast를 제외합니다. 소스 LGPL-2.1-only, 가중치 CC BY-ND 4.0 조건과 전체 스택 검토 범위는 [자세 추정기와 라이선스](docs/pose-backends.md)에 정리했습니다.

WAPR는 별도 `$GAP_DATA/envs/wapr` interpreter와 `$GAP_DATA/wapr/cache/weights`를 사용하며 `WAPR_BACKEND=torch`, `WAPR_RENDERER=ogl`로 실행됩니다. Linux 빌드에는 CUDA toolkit 외에 C++17 compiler, CMake, OpenGL 및 EGL 개발 header/library가 필요합니다. 이 최소 경로는 detector/TensorRT extras나 GroundingDINO·Ultralytics를 설치하지 않고 기존 SAM3를 사용합니다.

### 4. 연결과 설치 확인

먼저 [모델 다운로드와 자산 연결](docs/environment.md#모델-다운로드와-자산-연결)을 실행한 뒤 확인합니다.

```bash
python3 -m release_tools.setup_environment \
  --pose-backend "$POSE_BACKEND" \
  --data-root "$GAP_DATA" --cuda-toolkit "$CUDA_TOOLKIT" check
python3 palletizing.py configure --pose-backend "$POSE_BACKEND" \
  --bindings "$GAP_DATA/config/bindings.json" \
  --data-root "$GAP_DATA/artifacts"
python3 palletizing.py doctor --pose-backend "$POSE_BACKEND" --hash-assets
```

설치 구성과 오류별 재시작 명령은 [환경 설정 상세](docs/environment.md)에 있습니다. `doctor`는 파일·버전·연결을 검사합니다. 실제 GPU 추론과 물리 동작은 아래 상자 1개 실행으로 확인합니다.

## 실행

이 README의 설치를 마친 뒤, 새 터미널에서는 저장소 루트에서 실행합니다. `configure`로 저장한 이 컴퓨터의 설치 경로를 자동으로 읽습니다.

```bash
source ./activate.sh
```

### 1. Build graph

```bash
python3 palletizing.py build-graph
```

### 2. Visualize graph

```bash
python3 palletizing.py visualize-graph --open
```

서버에서는 `--open`을 생략하고 `.local/graph/index.html`을 열면 됩니다.

### 3. Run in simulator

기본 실행은 Isaac Sim GUI를 엽니다. 실행하는 컴퓨터의 데스크톱 세션(X11/XWayland)이 필요합니다. SSH 등 화면 없는 환경에서는 `--headless`를 추가합니다.

```bash
python3 palletizing.py run-in-simulator --boxes 1 --name smoke_001
python3 palletizing.py evaluate --run "$GAP_DATA/artifacts/runs/smoke_001"
```

상자 1개의 실제 배치 결과를 확인한 뒤 전체 실행을 시작합니다.

```bash
python3 palletizing.py run-in-simulator --boxes 24 --name organized24_001
```

실행 이름은 매번 새로 지정합니다. 실제 실행 없이 명령만 확인하려면 `--dry-run`을 붙입니다. 각 실행은 초기 장면에서 시작합니다.

## 구조

스킬을 그래프로 연결하는 구조는 [GaP (Graph-as-Policy)](https://graph-robots.github.io/gap/)를 참고했습니다.

Zivid RGB-D 관측에서 로봇 동작까지의 흐름을 기능별 스킬과 입출력으로 구분합니다.

```mermaid
flowchart TD
    Camera["Zivid RGB-D 관측"]

    subgraph Perception["대상 인지 및 파지 자세 결정"]
        S1["01 목표 후보 분할<br/>SAM3"]
        S2["02 대상 선정<br/>규칙 기반 · Agent 연동 예정"]
        S3["03 대상 자세 추정<br/>FoundationPose"]
        S4["04 파지 자세 추정<br/>6컵 GraspGen"]

        S1 -->|"파지 후보 상자별 마스크"| S2
        S2 -->|"파지 대상 상자"| S3
        S2 -->|"파지 대상 상자의 pointcloud"| S4
        S3 -->|"파지 대상 상자의 로봇 기준 6D 자세"| S4
    end

    Camera -->|"RGB"| S1
    Camera -->|"Depth · 카메라 보정값"| S2
    Camera -->|"RGB-D · 카메라 내부 파라미터"| S3

    S4 -->|"로봇 기준 end effector 자세"| Approach

    subgraph Motion["계획 및 동작 실행"]
        Approach["05 접근"]
        Suction["06 흡착"]
        Lift["07 인양"]
        Transfer["08 이송"]
        Descend["09 하강"]
        Release["10 해제"]
        Home["11 HOME 복귀"]

        Approach --> Suction --> Lift --> Transfer --> Descend --> Release --> Home
    end

    Home -->|"다음 상자 관측"| Camera
    Home -.-> Verify["12 성공·실패 검증<br/>Agent 연동 예정"]

    style Verify fill:#f5f5f5,stroke:#999,stroke-dasharray:5 5,color:#666
```

| 스킬 | 입력 | 출력 |
|---|---|---|
| 01 목표 후보 분할<br/>SAM3 | RGB 영상 및 텍스트 프롬프트 (“box”) | 파지 후보 상자별 고유 ID·마스크 및 score |
| 02 대상 선정<br/>규칙 기반 or Agent | 파지 후보 상자별 고유 ID·크기·위치 및 <br/>우선 순위 선정 규칙 | 파지 후보 상자 우선 순위 및 <br/>파지 대상 상자 고유 ID |
| 03 대상 자세 추정<br/>FoundationPose | 파지 대상 상자의 RGB-D 마스크 및 <br/>3D 모델 | 파지 대상 상자의 카메라 기준 6D 자세<br/>→ 로봇 기준으로 후처리 |
| 04 파지 자세 추정<br/>GraspGen | 파지 대상 상자의 pointcloud 및 <br/>로봇 기준 6D 자세 | 석션 그리퍼 기준 파지 자세 후보 및 score<br/>→ 로봇 기준 end effector 자세로 후처리 |
| 05 접근 | 로봇의 관절 상태, 파지 목표의 로봇 기준 end effector 자세 | 파지 전 대기 위치와 접촉 위치까지의 관절 궤적·동작 명령 처리 결과 |
| 06 흡착 | 석션 ON 명령 | 흡착 명령 처리 결과 |
| 07 인양 | 로봇의 관절 상태, 인양 목표 높이, 운반할 상자 정보 | 인양 관절 궤적·동작 명령 처리 결과 |
| 08 이송 | 로봇의 관절 상태, 배치 지점 상공의 로봇 기준 end effector 자세, 운반할 상자 정보 | 이송 관절 궤적·동작 명령 처리 결과 |
| 09 하강 | 로봇의 관절 상태, 배치 목표의 로봇 기준 end effector 자세, 운반할 상자 정보 | 하강 관절 궤적·동작 명령 처리 결과 |
| 10 해제 | 석션 OFF 명령 | 해제 명령 처리 결과 |
| 11 HOME 복귀 | 로봇의 관절 상태, HOME 목표 관절 자세 | HOME 복귀 관절 궤적·동작 명령 처리 결과 |
| 12 성공·실패 검증<br/>규칙 기반 or Agent | 실행 전·후 관측 정보 및 목표·상태 GT | 성공 / 실패 / 판정불가<br/>판정 근거·실패 원인 |

대상 선정은 가장 높은 층의 상자 중 로봇과 가까운 상자를 우선합니다. GraspGen 모델의 직접 입력은 대상 포인트클라우드이며, FoundationPose의 6D 자세는 입력 점군과 출력 파지 자세의 좌표 변환에 사용합니다.

01–11은 각각 독립된 실행 그래프 스킬입니다. 접근·인양·이송·하강·HOME 복귀는 각 스킬 안에서 CuRobo v2로 관절 궤적을 계획하고 Isaac Sim에서 실행합니다. 접근은 파지 전 대기 위치와 접촉 위치까지 두 번의 이동 명령을 실행합니다. 흡착과 해제는 석션 ON/OFF 명령을 실행합니다.

모델 추론·계획·명령 실행 중 오류가 발생하면 해당 스킬에서 중단하고 `skill`, `skill_id`, `skill_label`, `operation`, `error_type`, `error`를 기록합니다. 실행 보고서의 `failed_skill`에서 실패한 스킬을 확인할 수 있습니다. 스킬별 시작·완료·오류는 `atomic_events.jsonl`, 스킬별 소요 시간은 `stage_timings.jsonl`, 이동별 소요 시간은 `motion_timings.jsonl`에 남깁니다.

스킬 완료는 해당 추론 또는 명령 처리가 끝났다는 의미이며, 실제 파지·배치 성공 판정과 구분합니다. 요청한 상자 수만큼 명령 시퀀스를 완료하면 종료합니다. 12 성공·실패 검증은 향후 확장 단계이며 현재 실행 루프에는 포함되지 않습니다.

기본 설정은 [organized24.json](configs/organized24.json)입니다. H1 한 대, 카메라 높이 3.2m, 상자 24개(400×300×240mm·3kg)를 사용합니다. 모듈별 입출력은 [모듈 설명](docs/modules.md)에 있습니다.



```bash
python3 palletizing.py evaluate \
  --run "$GAP_DATA/artifacts/runs/organized24_001"
```


