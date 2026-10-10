<div align="center">

<img src="docs/images/gap-icon.svg" width="64" height="64" alt="GaP graph icon" />

# 에이전트 기반 디팔레타이징 스킬셋 운영 연구

[환경 설정](#환경-설정) · [실행](#실행) · [구조](#구조)

</div>

두산 **H2017 + OnRobot Lift100 + 6컵 석션 그리퍼**로 정돈된 상자 24개를 이송하는 Isaac Sim 연구 코드입니다. 두 대의 overhead Zivid 3 카메라와 **SAM3 → FoundationPose → GraspGen → cuRobo v2**를 사용합니다.

## 환경 설정

**Ubuntu 24.04, CUDA 12.8** 기준으로 진행했습니다.

GitHub 비공개 저장소의 읽기 권한과 [SAM3](https://huggingface.co/facebook/sam3) 접근 승인이 필요합니다. [6컵 모델](https://huggingface.co/kimyg119/graspgen-sixcup-h2017-v1)은 공개되어 있으며, 장면 자산은 이 저장소의 [assets/](assets/)에 포함되어 있습니다.

### 1. 시스템 도구와 CUDA

`GAP_STORAGE`를 설치할 컴퓨터의 저장 경로로 지정합니다. 아래 예시는 `/DATA/$USER`이며 다른 디스크 경로로 바꿀 수 있습니다. CUDA 12.8이 이미 설치되어 있다면 CUDA 설치 명령은 생략하고 다음 단계에서 해당 경로를 지정합니다.

```bash
set -e
export GAP_STORAGE="/DATA/$USER"
nvidia-smi
sudo apt-get update
sudo apt-get install -y python3 git gh curl build-essential pkg-config cmake \
  libeigen3-dev libboost-system-dev libboost-program-options-dev \
  libgl1 libegl1 libglib2.0-0t64 ffmpeg graphviz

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

`GAP_DATA`에는 새 설치용 경로를 지정합니다. 기존 실험 환경을 덮어쓰지 않습니다.

```bash
gh auth login --hostname github.com --git-protocol https --web
gh auth setup-git
git clone https://github.com/kimyg119/test_GaP.git gap-h2017-palletizing
cd gap-h2017-palletizing

export GAP_DATA="$GAP_STORAGE/gap-h2017"
export CUDA_TOOLKIT="$GAP_STORAGE/toolchains/cuda-12.8"

python3 -m release_tools.setup_environment \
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

Isaac Sim 6.0.1, IsaacLab, SAM3, FoundationPose, GraspGen, cuRobo를 설치합니다.

```bash
python3 -m release_tools.setup_environment \
  --data-root "$GAP_DATA" --cuda-toolkit "$CUDA_TOOLKIT" sources
python3 -m release_tools.setup_environment \
  --data-root "$GAP_DATA" --cuda-toolkit "$CUDA_TOOLKIT" packages
python3 -m release_tools.setup_environment \
  --data-root "$GAP_DATA" --cuda-toolkit "$CUDA_TOOLKIT" native
```

### 4. 연결과 설치 확인

먼저 [모델 다운로드와 자산 연결](docs/environment.md#모델-다운로드와-자산-연결)을 실행한 뒤 확인합니다.

```bash
python3 -m release_tools.setup_environment \
  --data-root "$GAP_DATA" --cuda-toolkit "$CUDA_TOOLKIT" check
python3 palletizing.py configure \
  --bindings "$GAP_DATA/config/bindings.json" \
  --data-root "$GAP_DATA/artifacts"
python3 palletizing.py doctor --hash-assets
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

```mermaid
flowchart LR
    Start([Start]) --> Select[select]
    Select -->|next| Pick[pick]
    Pick --> Place[transfer_place]
    Place --> Advance[advance]
    Advance --> Select
    Select -->|done| Finish[finish]
    Finish --> Done([Done])
```

| Skill | 역할 |
|---|---|
| `select` | Zivid RGB-D → SAM3 분할 → 최고 층·가까운 대상 선정 → FoundationPose → 6컵 GraspGen |
| `pick` | cuRobo 접근 계획 → 이동 → 석션 → 인양 |
| `transfer_place` | cuRobo 이송·하강 계획 → 배치 → 석션 해제 → HOME |


기본 설정은 [organized24.json](configs/organized24.json)입니다. H1 한 대, 카메라 높이 3.2m, 상자 24개(400×300×240mm·3kg)를 사용합니다. 모듈별 입출력은 [모듈 설명](docs/modules.md)에 있습니다.



```bash
python3 palletizing.py evaluate \
  --run "$GAP_DATA/artifacts/runs/organized24_001"
```



## 개발 확인

코드를 수정한 개발자를 위한 선택적 테스트입니다. 일반 실행에는 필요하지 않습니다. 첫 명령은 설치·실행 도구를, 두 번째는 그래프·배치 계산·모션 인터페이스를 검사합니다. GPU 모델 추론이나 실제 상자 이송 성공을 확인하는 명령은 아닙니다.

```bash
python3 -m unittest discover -s tests -v
python3 palletizing.py check-policy
```
