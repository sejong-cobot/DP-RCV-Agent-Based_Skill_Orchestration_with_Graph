# 같은 시뮬레이션 장면에서 VR 사용자 개입

키보드로 먼저 복구 흐름을 시험하려면 [키보드 개입 절차](keyboard-intervention.md)의
`--keyboard-intervention`을 사용합니다. 두 모드는 같은 중단·복원·재개 경로를 사용합니다.

`--vr-intervention`을 켜면 자동 그래프의 H2017을 Quest 3로 넘겨받을 수 있습니다.
`DP-RCV-VR_Teleoperation`의 상대 pose, 클러치, 수직 인양 제약, A 버튼,
Doosan FK/IK 코드를 사용하며, 현재 `WarehousePlant`의 로봇과 그리퍼를 조작합니다.
VR 데모의 USD를 다시 열거나 두 번째 시뮬레이터를 실행하지 않습니다.

```mermaid
flowchart LR
    A[자동 그래프] --> B{사용자 요청 또는 실행 오류}
    B --> C[명령 중단 · 현재 관절 유지]
    C --> D[같은 장면에서 Quest 조작]
    D --> E{사용자 종료 선택}
    E -->|중단| F[실행 종료 · 개입 기록 보존]
    E -->|복원 확인 + 그리퍼 해제| G[기존 계획 폐기 · 새 RGB-D]
    G --> A
```

## 준비

기존 README의 시뮬레이터·모델·`configure` 준비가 필요합니다. 추가로:

- 새 `embedded.py` API가 있는 VR 저장소를 설치합니다. 기본 경로는 형제 폴더
  `../DP-RCV-VR_Teleoperation`이며 `--vr-teleop-repo`로 지정할 수 있습니다.
- 그래프의 Isaac 실행 환경에 `isaaclab_teleop`, `isaacteleop.cloudxr`와 OpenXR Kit 확장이
  있어야 합니다. 기존 환경 lock에 이 패키지들이 포함되어 있습니다. VR 저장소의 별도
  Torch·Isaac 환경 전체를 그래프 환경에 병합하지 않습니다.
- `ISAACLAB_REPOSITORY` binding의 `apps/isaaclab.python.xr.openxr.kit`를 사용합니다.
  binding이 없으면 VR 저장소 옆의 `../IsaacLab/apps/`를 찾습니다. 다른 설치에는
  `--vr-xr-experience /설치된/IsaacLab/apps/isaaclab.python.xr.openxr.kit`를 지정합니다.
  `--headless`에서는 기본적으로 `.headless.kit`를 선택합니다.
- VR 저장소의 설치 문서대로 SDK 브리지를 빌드합니다. 기본 `virtual` IK는
  해당 저장소의 `.ros2/sdk/libdoosan_ik.so`와 Doosan Docker 이미지를 사용합니다.
  `--vr-controller existing --vr-host ... --vr-port ...` 또는
  `--vr-controller ros --vr-namespace dsr01`도 지원합니다. 이 연결은 FK/IK 계산용이며
  실제 로봇 관절 명령을 보내지 않습니다.
- CloudXR 이용약관은 VR 저장소의 기존 수락 상태를 사용합니다. 개입 코드가 수락
  값을 강제로 설정하지 않습니다. Quest 접속은 VR 저장소의 운영 문서를 따릅니다.

그래프의 IsaacLab 고정 버전에는 최신 `cloudxr_eula_accepted` 보조 함수가 없으므로
동일한 `ISAACLAB_CXR_ACCEPT_EULA` opt-in을 VR 연결 모듈에서 읽습니다. 사용자가 약관을
검토·수락한 경우에만 이 값을 설정합니다. CloudXR 1.3/1.4의 공통 생성자 API를 사용합니다.

현재 기능은 단일 스테이션의 `unchecked` 그래프 실행에 연결됩니다.

## 실행과 사용자 요청

그래프 저장소 루트에서 기존 실행 환경을 활성화한 뒤:

```bash
source ./activate.sh
python3 palletizing.py build-graph
python3 palletizing.py run-in-simulator --boxes 1 --name vr_smoke_001 \
  --vr-intervention --vr-teleop-repo ../DP-RCV-VR_Teleoperation
```

`--intervention-trigger both`가 기본입니다. `request`는 사용자 요청만,
`error`는 스킬의 모델·계획·명령 실행 오류만 개입으로 연결합니다.
검출되지 않은 실제 파지 실패를 자동 판정하는 기능은 추가하지 않습니다.
수동 세션의 기본 제한은 실제 시간 900초이며 `--intervention-timeout`으로 바꿉니다.

다른 터미널에서 실행 로그에 출력된 `run` 경로를 지정합니다. README의
`--data-root "$GAP_DATA/artifacts"` 구성에서는 다음과 같습니다.

```bash
RUN="$GAP_DATA/artifacts/runs/vr_smoke_001"
python3 palletizing.py intervene --run "$RUN" --action status
python3 palletizing.py intervene --run "$RUN" --action request --reason "박스 정렬 수정"
```

상태가 `manual`이 되면 오른손 트리거로 상대 pose 조작을 시작합니다.
트리거와 그립을 함께 누르면 컵을 수평으로 유지한 수직 조작을 사용합니다.
A 버튼을 새로 누를 때 흡착과 해제를 전환합니다. 개입 시작 시 기존 흡착 상태는 유지됩니다.
트리거 해제·추적 손실·그립 모드 전환 이전에 요청한 IK 응답은 반영하지 않습니다.

추론·계획 계산 중 요청하면 다음 스킬/명령 경계에서 넘겨받습니다.
관절 궤적 실행 중 요청하면 물리 스텝 사이에 나머지 궤적 명령을 폐기합니다.
모델 초기화 자체를 비동기로 취소하지는 않습니다.

## 종료와 재개

중단한 사이클을 다시 시도하려면 현재 박스를 소스 작업 영역으로 돌려놓고,
이전에 완료한 목표 팔레트의 배치를 유지한 상태에서 그리퍼를 해제합니다.
그 뒤 작업자가 복원을 확인합니다.

```bash
python3 palletizing.py intervene --run "$RUN" --action resume \
  --scene-restored --reason "현재 박스를 소스에 복원하고 그리퍼 해제"
```

이 확인은 **사용자 진술**로 기록하며 자동 검증이나 물리 성공 라벨로 바꾸지 않습니다.
그리퍼가 `Open`이 아니면 재개 요청을 거부하고 수동 조작을 유지합니다.
현재 사이클의 pose·파지·이송 계획과 중간 배치 기록을 폐기한 뒤 `cycle → segment`에서
새 RGB-D를 취득합니다. 이전 자동 완료 횟수와 이전 사이클의 기록은 유지합니다.

현재 재개 방식은 **중단한 사이클의 복원 후 재시도**입니다. VR로 현재 박스를 목표에
이송한 뒤 이를 자동 완료로 계수하는 방식은 지원하지 않습니다. 목표 배치를 바꾸거나
작업을 종료한 경우에는 중단하고 새 실행을 준비합니다.

```bash
python3 palletizing.py intervene --run "$RUN" --action abort --reason "수동 조작 종료"
```

중단·시간 초과·XR/IK 오류에서는 자동 실행을 재개하지 않습니다.
관절 목표를 현재 상태에 맞춰 유지하고 진공을 자동으로 해제하지 않습니다.
예전 세션의 `resume`/`abort`는 세션 ID를 대조해 거부합니다.

## 기록과 소스

- `intervention/state.json`: `automatic`, `requested`, `starting`, `manual`, `closed` 상태.
- `intervention/events.jsonl`: 요청, 실행 오류, 재개 거부, 개입 결과.
- `intervention/<session>/teleop.jsonl`: 시뮬레이션 시각, 입력 pose·버튼, 측정·명령 관절,
  진공 상태와 IK 진단. 개입 전후 RGB-D는 `before.npz`와 `after.npz`에 저장합니다.
- `policy_result.json`: 각 그래프 시도와 `intervention_history`. 기존 오류 근거를 보존하고
  VR 조작을 자동 명령 완료나 검증된 파지로 계수하지 않습니다.
- `snapshots/<name>/graph-as-policy/vr-teleop/`: 실행에 사용한 VR Python 소스의 복사본과
  SHA-256. 설치된 SDK/ROS 자원은 원래 `.ros2`에 연결하며 `source_receipt.json`에 기록합니다.

## CPU 검증

```bash
uv venv --python 3.12 .venv-tests
uv pip install --python .venv-tests/bin/python -r requirements-test.txt
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv-tests/bin/python -B -m unittest discover -s tests -v
```

실제 GaP 그래프의 오류·개입·새 관측 재시작, 궤적 중단, IPC 오류 구분,
배치 기록 무효화, 세션 ID와 복원·그리퍼 조건을 CPU에서 검사합니다.
VR 저장소의 `test_embedded.py`는 늦은 IK 응답·트리거·그립·버튼·속도 제한을 검사합니다.
이 검사는 Quest·CloudXR 연결, 같은 장면의 실제 PhysX 조작이나 파지 성공을 대신하지 않습니다.
