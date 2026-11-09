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
| `envs/graspgen` | GraspGen·6컵 학습 모델 지원 | Torch 2.11.0+cu128 |
| `envs/sam3-lift100-01` | SAM3 | Torch 2.10.0+cu128, NumPy 1.26.4 |
| `envs/curobo-v080` | cuRobo native v2 API | nvidia-curobo 0.8.0 |

Python은 모든 환경에서 3.12.13입니다. 환경별 패키지 목록은 [environment-lock.json](../environments/environment-lock.json)에 고정하며, SAM3와 시뮬레이터의 Torch·NumPy를 서로 섞지 않습니다. ROS2는 이 실행 경로의 필수 설치 항목이 아닙니다.

## 설치 명령의 범위

| 명령 | 작업 |
|---|---|
| `setup_environment … init` | 새 데이터 경로, 전체 binding, 환경변수 스크립트 생성 |
| `setup_environment … sources` | IsaacLab·SAM3·FoundationPose·GraspGen·cuRobo·Doosan·Zivid·open-robot-skills 소스를 고정 commit으로 설치 |
| `setup_environment … packages` | Python과 7개 실행 환경의 패키지 설치 |
| `setup_environment … native` | 소스 패키지 설치, FoundationPose CUDA/C++ 확장 빌드 |
| `download_resources --bindings …` | 모델 다운로드, 저장소 `assets/` 설치 및 해시 검사 |
| `setup_environment … links` | 환경 간 연결 및 FoundationPose weights 심볼릭 링크 생성 |
| `setup_environment … check` | 환경 버전과 확장 파일 확인 |
| `palletizing.py configure …` | 현재 저장소의 `.local/config.json` 연결 |
| `palletizing.py doctor --hash-assets` | 실행에 필요한 경로·모델·자산·소스 검사 |

설치기는 자신이 생성한 환경만 수정합니다. 기존 환경을 복사하거나 다른 실험 환경의 `.pth`를 바꾸지 않습니다. 패키지 다운로드는 PyPI·NVIDIA·PyTorch 인덱스를 분리하고, 같은 파일을 쓰는 CUDA 12/13 패키지는 CUDA 12 라이브러리가 마지막에 설치되도록 처리합니다.

## 모델 다운로드와 자산 연결

README의 모델 환경 설치가 끝난 터미널에서 실행합니다. SAM3 접근 승인을 받은 Hugging Face 계정으로 로그인합니다. 6컵 GraspGen은 공개 모델이며, 장면 자산은 Git 저장소에서 복사하므로 별도의 Hugging Face 장면 저장소 권한이 필요하지 않습니다.

```bash
huggingface-cli login
python3 -m release_tools.download_resources \
  --bindings "$GAP_DATA/config/bindings.json"
python3 -m release_tools.setup_environment \
  --data-root "$GAP_DATA" --cuda-toolkit "$CUDA_TOOLKIT" links
```

모델 다운로드 위치와 자산 원본·SHA-256은 [downloads.lock.json](../environments/downloads.lock.json)에 고정되어 있습니다.

| 항목 | 출처 | 저장 위치 |
|---|---|---|
| SAM3 | `facebook/sam3` | `$GAP_DATA/models/sam3/` |
| FoundationPose scorer/refiner | 공식 공개 Google Drive | `$GAP_DATA/models/foundationpose/` |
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
  --data-root "$GAP_DATA" --cuda-toolkit "$CUDA_TOOLKIT" packages
python3 -m release_tools.setup_environment \
  --data-root "$GAP_DATA" --cuda-toolkit "$CUDA_TOOLKIT" native
python3 -m release_tools.download_resources \
  --bindings "$GAP_DATA/config/bindings.json"
```

GPU가 보이지 않는 빌드 서버에서는 아키텍처를 직접 지정합니다. RTX PRO 6000 Blackwell은 `12.0`입니다.

```bash
python3 -m release_tools.setup_environment \
  --data-root "$GAP_DATA" --cuda-toolkit "$CUDA_TOOLKIT" \
  --cuda-arch-list 12.0 --jobs 8 native
```

GPU 종류를 확인할 수 있는 호스트에서는 자동 감지합니다. `FORCE_CUDA=1`로 빌드하며 `CUDA_HOME`·`CUDA_PATH`는 지정한 toolkit으로 통일합니다.

다운로드 없이 파일 상태만 확인할 수 있습니다.

```bash
python3 -m release_tools.download_resources \
  --bindings "$GAP_DATA/config/bindings.json" --verify-only
```

## 확인 단계

unchecked cuRobo 실행은 초기 충돌 검사 쌍 구성을 CPU 텐서 연산으로 처리한다.
원본의 상삼각 쌍과 순서·int16 형식을 유지하고, 충돌 구·padding·ignore 설정과
이후 네이티브 충돌 계산을 그대로 사용한다. 설정 생성 동안만 생성 함수를 교체하며
종료 시 복원한다. `check-policy`에는 고정된 원본 구현과의 출력·경계 동작 비교가 포함된다.

파일·패키지 점검과 실제 실행은 구분합니다.

기본 Run은 GUI를 엽니다. GUI는 Isaac Sim이 실행되는 컴퓨터의 X11/XWayland `DISPLAY`를 사용합니다. 화면 없는 서버에서는 Run 명령에 `--headless`를 붙입니다. `--dry-run`은 GUI 설정을 포함한 실행 명령만 출력합니다.

```bash
python3 -m release_tools.setup_environment \
  --data-root "$GAP_DATA" --cuda-toolkit "$CUDA_TOOLKIT" check
python3 palletizing.py doctor --hash-assets
python3 palletizing.py check-policy
python3 palletizing.py build-graph
python3 palletizing.py run-in-simulator --boxes 1 --name smoke_001
python3 palletizing.py evaluate --run "$GAP_DATA/artifacts/runs/smoke_001"
```

`check`와 `doctor`는 GPU 추론을 하지 않습니다. 마지막 두 명령이 Isaac Sim·SAM3·FoundationPose·GraspGen·cuRobo의 실제 실행과 오프라인 물리 결과를 확인합니다. 모델 추론과 시뮬레이션은 공유 GPU의 메모리·부하 영향을 받습니다.

공유 GPU에서 모든 모델의 동시 상주가 어려우면 `--profile configs/organized24-phased.json`을
사용합니다. unchecked 그래프에서 SAM3·FoundationPose·GraspGen을 각 추론 뒤 해제하고,
첫 모션 직전에 cuRobo를 시작합니다. 다음 상자의 관측 전에 계획기를 종료합니다.
관측·모델·후보 수·충돌 구·속도 제한은 같으며, 상자마다 모델을 다시 읽는 시간이 듭니다.
각 모델 세션의 증거는 별도 디렉터리에 보존하고, 초기화 시간은 해당 스킬에 기록합니다.
기본 설정은 모델을 계속 상주시킵니다.

GPU 메모리가 충분한 환경의 반복 시험에는 `configs/organized24-resident.json`을
사용할 수 있습니다. 모델과 계획기를 유지하면서 아래의 render 경계 출력도 사용합니다.
프로필에 `--curobo-cuda-visible-devices`를 지정하면 계획기 자식 프로세스에만 해당
`CUDA_VISIBLE_DEVICES`를 적용합니다. 인식 프로세스는 부모의 GPU 설정을 유지합니다.
GPU UUID를 쓰면 호스트 번호와 컨테이너 내부 번호의 혼동을 피할 수 있습니다.
준비 완료 기록은 `h1/model_startup.json`, 이후 실제 인식·계획·이동 시간은
`stage_timings.jsonl`과 `motion_timings.jsonl`에 따로 남습니다.

서로 다른 호스트를 사용하는 시험에서는 `--policy-worker-launcher`로 외부 실행 파일을
선택할 수 있습니다. 실행 파일은 원래 Python·worker 경로와 모든 인수를 각각의 argv로
받으며, 기존 Unix 소켓 연결과 결과 파일의 경로를 제공해야 합니다. 시뮬레이터는
같은 센서·제어 계약으로 동작하고, 실행 파일의 종료 코드도 기존대로 기록합니다.
이 옵션을 지정하지 않으면 기존 로컬 실행을 사용합니다.

공유 GPU용 phased 프로필은 `--scene-updates render`도 사용합니다. unchecked 자동
이동 중에는 USD 위치·속도 쓰기를 미루고, 화면·카메라를 갱신하기 전과 이동 종료·예외
발생 시 네이티브 PhysX 상태를 Fast Cache와 USD에 함께 반영한 뒤 원래 출력 설정을
복원합니다. USD만 반영하면 저장 위치와 물리가 일치해도 상자의 화면 위치가 남을 수
있으므로, 네이티브 `update_transformations`의 Fast Cache 갱신도 활성화합니다.
최종 이미지 저장은 고정 횟수의 화면 갱신 뒤 최신 프레임의 완료도 기다립니다.
이때 앱의 물리 실행을 잠시 끄고 `delta_time=0`으로 렌더링하며 원래 설정을 복원합니다.
관절 제어와 인코더는 계속 PhysX 텐서를 사용하며 물리 240Hz·형상·충돌·속도 제한은
같습니다. 이동 외 구간과 기본 프로필은 매 물리 스텝의 USD 출력을 유지합니다.
이 모드는 unchecked/none 실행에 한정합니다. 출력 갱신이 없으면 USD를 읽는 화면과
저장 파일은 과거 위치를 보므로, 갱신 경계와 오프라인 물리 결과를 함께 검증합니다.
출력 방식은 [NVIDIA Simulation Output 문서](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/latest/dev_guide/simulation_control/simulation_control.html#simulation-output)를 참고합니다.

unchecked 실행에서 뒤쪽 속도가 낮아지는 공간별 구간은 네이티브 cuRobo가 만든 하나의
경로에 구간별 시계를 적용합니다. 하강의 마지막 5cm·1cm에 각각 0.05·0.01m/s를 적용하며,
이 저속 제한 때문에 하강 전체를 균일하게 늘리지 않습니다. 관절 속도 설정과 가속도
2rad/s²·저크 10rad/s³, 제어 240Hz는 유지합니다. 측정된 시작 관절 속도를 포함한
네이티브 경계 제어점을 보존하고 첫 스팬은 원래 시간으로 실행합니다.
이후에는 CPU에서 단조 5차 시계를 합성해 위치·속도·가속도·저크 명령을 함께 생성합니다.
이는 네이티브 CUDA 보간과 구분해 실행 증거에 기록합니다. 연속 미분·TCP 속도 상계는
시계 생성에 사용하며, 별도 온라인 물리·작업 승인 검사는 추가하지 않습니다.
유한한 시간 계산 후보 안에서 시작 속도와 제한을 함께 유지하지 못하면 기존 균일
네이티브 생성 방식을 사용하고 `spatial_clock_fallback_reason`에 이유를 남깁니다.
실제 이송 성공 여부는 종료 후 오프라인 평가로 확인합니다.
초기 구간만 느린 인양은 기존 네이티브 생성 방식을 유지해 불필요한 시간 계산과
계획 응답 지연을 추가하지 않습니다.
균일 시간 확대 후 네이티브 보간은 측정된 시작 속도로 경계 제어점을 다시 만들기
때문에 속도가 단순 비례로 줄지 않을 수 있습니다. 균일 시간 확대에 1% 여유를
포함하며, 기존 한 번의 재보간과 시작 속도·제한·네이티브 계획 호출 수를 유지합니다.
실제 전송 명령의 속도·가속도·저크는 시험 종료 후 별도로 재생해 확인합니다.

unchecked 경로 계획은 네이티브 TrajOpt의 고정 반복 설정만 해제해 기존 정체 종료
판정을 사용합니다. 이미 구성된 개선 임계값(절대·상대 모두 0), 최대 반복 수와
최적 결과 선택, 충돌·동역학·최종 네이티브 성공 판정은 유지합니다. 단순히 반복 수를
낮추는 방식이 아니며, 개선이 계속되면 기존 반복 예산까지 계산합니다. 네이티브
미세 조정 호출마다 당시 최대 반복 수와 실행 반복 수를 계획 증거의
`native_convergence_stopping`에 기록합니다. 별도 IK·경로 계획 재시도는 추가하지 않습니다.

unchecked 접촉 기록은 네이티브 Float3의 세 성분을 명시적으로 읽어 NumPy의 암묵적
배열 변환 비용을 줄입니다. 고정된 stage의 actor 경로·스테이션 정보만 캐시하고,
매 이벤트의 충격량·접촉점·인코더는 계속 새로 읽습니다. 원래 norm 합과 엄격한
0.01Ns 초과 조건, 기록 형식·순서·빈도는 유지합니다. 접촉 보고를 끄거나 물리
계산을 생략하지 않으며, full 모드의 기존 접촉 분류도 유지합니다.

unchecked FoundationPose의 메시 초기화는 네이티브와 같은 NumPy 표본을 뽑아 최대
거리를 128행씩 계산합니다. 좌표별 제곱합과 최대값 뒤의 제곱근으로 같은 직경을
구하며, 큰 `(N,N,3)` 중간 배열을 만들지 않습니다. native reset 메서드의 본문은
유지하고 해당 인스턴스의 거리 계산 함수만 교체합니다. 다른 인스턴스·전역 모듈,
학습 가중치·회전 후보·등록/정제 호출은 유지합니다. 표본과 RNG 상태, float32/64
결과는 CPU 기준과 대조하며, A100에서는 실제 native 메시 생성도 확인합니다.
이 변경은 준비 단계에 해당하므로 모델 준비 후 사이클의 개선으로 계산하지 않습니다.

RGB-D 좌표 변환은 픽셀별 XYZ를 세 개의 연속된 좌표 평면에서 계산한 뒤 C 순서
바이트로 묶어 기존의 쓰기 가능한 H×W×3 연속 배열로 제공합니다. 작은 축의 행렬 곱과
교차된 열 쓰기, 기록용 해시에서의 반복 배열 변환을 피하며, 깊이·보정값의 연산 정밀도와
원래 픽셀 순서·잘못된 깊이의 전파를 유지합니다. 프레임 간 캐시는 사용하지 않습니다.
CPU 검사와 실제 기록 프레임의 전체 픽셀을 원래 계산과 대조합니다.
기록용 깊이 미리보기는 같은 색상식에서 채널마다 uint8 변환을 먼저 수행한 뒤
합칩니다. 큰 부동소수 RGB 중간 배열을 피하며, 원래 미리보기 픽셀과 원시 RGB-D
저장 배열은 그대로 보존합니다.

2026-10-10, Ubuntu 24.04·RTX PRO 6000 Blackwell 서버의 기존 드라이버와 CUDA 12.8 컴파일러를 사용해 새 `/DATA` 경로에 7개 실행 환경을 설치했습니다. 모델·자산 52개의 다운로드 해시, 설치 점검 111항목, 도구 테스트 68개(선택 검사 1개 제외), 정책 테스트 136개가 통과했습니다.

새 환경의 `setup_smoke_001`은 SAM3 → FoundationPose → 6컵 GraspGen → cuRobo → Isaac Sim을 실행해 상자 1/1개를 정상 배치했습니다. 종료 후 평가에서 위치 오차 0.68mm와 원본 배치 일치를 확인했습니다. 이번 설치 확인의 실행 범위는 상자 1개입니다.

## 공식 설치 문서

[Isaac Sim](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/install_python.html) · [CUDA](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/) · [FoundationPose](https://github.com/NVlabs/FoundationPose#data-prepare) · [uv](https://docs.astral.sh/uv/getting-started/installation/)

공식 문서의 최신 버전 대신 이 저장소에 기록된 고정 버전을 사용합니다.
