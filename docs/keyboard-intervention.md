# 키보드로 디팔레타이징에 개입하기

기존 자동 그래프가 실행 중인 장면의 H2017과 그리퍼를 키보드로 조작합니다.
`--keyboard-intervention`을 켜면 Quest, OpenXR, CloudXR, VR 저장소, Doosan SDK/ROS 없이
개입·복구·재개 흐름을 먼저 시험할 수 있습니다. 기존 Isaac Sim·인식 모델·cuRobo와
README의 `configure` 준비는 그대로 필요합니다. GUI 창이 필요하므로 `--headless`와
함께 사용할 수 없습니다. VR 모드와 키보드 모드는 실행할 때 하나를 선택합니다.

## 첫 시험

그래프 저장소에서 기존 실행 환경을 활성화한 뒤 상자 하나로 시작합니다.

```bash
source ./activate.sh
python3 palletizing.py build-graph
python3 palletizing.py run-in-simulator --boxes 1 --name keyboard_smoke_001 \
  --keyboard-intervention --intervention-trigger request --no-record-video
```

실행 이름은 매번 새로 지정합니다. 먼저 정상 작업 중 `F1`을 눌러 개입 경로를 시험합니다.
그 다음 사람이 화면에서 흡착 실패·낙하·위치 오류 등을 발견했을 때 같은 키로 개입합니다.
현재 이러한 물리적 실패의 자동 감지 기능은 없습니다.

`--no-record-video`는 영상과 뷰 녹화를 끕니다. GUI는 최대 20Hz의 공유 갱신 주기로
입력을 처리하며, 이미 카메라·영상 렌더링이 화면을 갱신했다면 같은 주기의 GUI 갱신을
생략합니다. 인식에 필요한 RGB-D 캡처는 계속 수행합니다. 영상을 남기려면
`--no-record-video`를 빼서 프로필 설정을 따르거나 `--record-video`를 지정합니다.

`--intervention-trigger request`는 사람이 요청할 때만 개입합니다.
기본값인 `both`는 요청과 스킬 실행 예외를 모두 허용하며, `error`는 스킬 실행 예외만
허용합니다. 예외 개입을 시험하려면 `--intervention-trigger both`로 실행합니다.
인식 결과 누락, 계획 또는 명령 처리 예외가 이 경로로 들어옵니다.
모델/시뮬레이터 자체의 시작 실패는 개입 대상이 아닙니다.

## 조작

Isaac Sim 창을 활성화합니다. `Keyboard intervention` 패널에 현재 제어 상태와
조작 방법이 나타납니다. `manual` 상태에서만 로봇 조작 키가 동작합니다.
키보드 개입 모드가 켜진 동안 조작 키를 Isaac Sim의 뷰포트 단축키보다 먼저 처리합니다.
따라서 `Shift+W`로 이동해도 와이어프레임 표시로 바뀌지 않습니다. 자동 실행·개입 대기
중에도 이 키들을 예약하지만 로봇 명령은 만들지 않습니다. 마우스로 카메라를 조작할 수
있으며, 개입 입력기를 닫으면 일반 뷰포트 키가 다시 동작합니다.

- `F1`: 자동 동작을 중단하고 키보드 제어 요청.
- **`Shift`를 누른 채** `W/S`: 로봇 베이스 X축 +/−, `A/D`: Y축 +/−, `R/F`: Z축 +/−.
- **`Shift`를 누른 채** `Z/X`: X축 회전 +/−, `↑/↓`: Y축 회전 +/−, `←/→`: Z축 회전 +/−.
- **`Shift+V`**: 흡착/해제 전환. 길게 누르거나 키 반복이 발생해도 한 번만 전환.
- `J`: TCP 이동/관절 이동 모드 전환. 관절 모드에서 `1`~`6`으로 관절을 선택하고
  **`Shift+↑/↓`**로 해당 관절을 +/− 방향으로 움직임.
- `F5`: 현재 사이클을 복원했다는 작업자 확인과 함께 자동 작업 재개 요청.
- `Esc`: 실행 중단. 자동 작업을 재개하거나 그리퍼를 자동 해제하지 않음.

이동 방향은 화면이 아닌 **로봇 베이스 좌표계** 기준입니다. 기본 TCP 이동 속도는
0.05m/s, 회전 요청 속도는 15°/s이며, 관절 속도는 URDF 제한과 10°/s 중 작은 값으로
제한합니다. TCP 이동은 현재 URDF의 TCP(공구 오프셋 포함)로 수치 Jacobian을 계산합니다.
관절 제한이나 특이점 부근에서는 요청 방향으로 덜 움직일 수 있어 관절 모드를 제공합니다.
수동 조작에는 자동 충돌 회피 경로 계획을 적용하지 않습니다.

`Shift` 또는 이동 키를 놓으면 측정된 현재 관절을 유지합니다. 창 포커스를 잃으면
입력을 비우며, 창으로 돌아온 후 키를 다시 눌러야 움직입니다. 개입 전 누르고 있던 키는
수동 제어 시작 시 지웁니다. 개입할 때 기존 흡착 상태를 유지하고 새 `Shift+V` 입력에서만
흡착 상태를 바꿉니다.

추론·계획 중 `F1` 요청은 다음 스킬/명령 경계에서 반영됩니다. 궤적 실행 중에는
물리 스텝 사이에서 나머지 명령을 취소합니다. 모델 초기화·추론 자체를 비동기로
취소하는 방식은 아니므로 패널이 `manual`이 될 때까지 기다립니다.

## 복구 후 재개

1. 현재 사이클에서 잡거나 떨어뜨린 박스를 소스 작업 영역으로 돌려놓습니다.
2. 이전에 완료한 목표 팔레트 배치는 유지하고 그리퍼를 해제합니다.
3. `Shift`를 놓고 `F5`를 누릅니다. 이는 **현재 사이클을 복원했다는 작업자의 확인**입니다.

그리퍼의 실제 상태가 `Open`이어야 재개할 수 있습니다. 흡착 중이면 재개 요청을 거부하고
수동 상태를 유지합니다. 복원 여부 자체는 센서로 자동 검증하지 않고 작업자 진술로
기록합니다. 중단했던 사이클의 인식·파지·경로와 중간 배치 기록을 버린 뒤
`cycle → segment`에서 새 RGB-D로 재시도합니다. 기존에 완료한 사이클은 유지합니다.

현재 지원하는 흐름은 **실수 수정 → 소스 복원 → 같은 사이클 재시도**입니다.
키보드로 박스를 목표 팔레트까지 옮긴 다음 이를 자동 완료로 계수하는 기능은 없습니다.
수동으로 작업을 완료했거나 이전 목표 배치를 바꾼 경우에는 `Esc`로 종료합니다.
세션 제한은 실제 시간 900초이며 `--intervention-timeout`으로 조절합니다.

키 대신 다른 터미널의 기존 명령도 사용할 수 있습니다. 실제 실행 로그의 run 경로를
`--run`에 지정합니다. README의 `$GAP_DATA/artifacts` 구성에서는 다음과 같습니다.

```bash
RUN="$GAP_DATA/artifacts/runs/keyboard_smoke_001"
python3 palletizing.py intervene --run "$RUN" --action status
python3 palletizing.py intervene --run "$RUN" --action request --reason "파지 위치 수정"
python3 palletizing.py intervene --run "$RUN" --action resume --scene-restored
python3 palletizing.py intervene --run "$RUN" --action abort
```

## 기록과 검증 범위

`intervention/state.json`과 `events.jsonl`에 개입 상태·요청·재개 거부·결과를 남깁니다.
`intervention/<session>/teleop.jsonl`에는 눌린 키, 측정/명령 관절, 그리퍼 명령과 상태를,
`before.npz`와 `after.npz`에는 개입 전후 RGB-D와 관절을 기록합니다.
수동 동작을 검증된 파지·배치 성공으로 계수하지 않습니다.

완료된 자동 궤적의 `motion_audit.jsonl`에는 실제 실행 시간, 진행한 시뮬레이션 시간,
실시간 배율과 이동별 물리·GUI·녹화 시간 차분도 남깁니다. `step_total`은 내부 구성요소를
포함하므로 구성요소 시간에 다시 더하지 않습니다. 작업 시작·수동 대기의 시간은 각
궤적 시간 차분에서 제외하며, 이 진단 정보는 정책 입력에 전달하지 않습니다.

CPU 회귀 검사는 다음과 같습니다.

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -B -m unittest discover -s tests -v
```

검사는 키 입력·해제·반복·포커스, TCP/관절 이동과 제한, 같은 plant의 제어권 전환,
흡착 유지와 명시적 해제, 복원 후 재시작을 다룹니다. OS 입력과 PhysX는 이 검사에서
대체하므로 실제 GUI 이벤트 전달과 물리 조작은 Isaac Sim에서 별도로 확인해야 합니다.

입력 연결은 NVIDIA의 [키보드 구독 API](https://docs.omniverse.nvidia.com/dev-guide/latest/programmer_ref/input-devices/keyboard.html),
[현재 키 상태 API](https://docs.omniverse.nvidia.com/kit/docs/kit-manual/latest/carb.input/carb.input.IInput.html),
[창 포커스 API](https://docs.omniverse.nvidia.com/kit/docs/omni.appwindow/latest/omni.appwindow/omni.appwindow.IAppWindow.html)를 사용합니다.
