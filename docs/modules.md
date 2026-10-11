# 실행 구조와 데이터 계약

README의 01–11 스킬을 각각 독립된 그래프 노드와 호출 함수로 실행합니다. `cycle`, `advance`, `finish`는 반복 횟수와 종료를 관리하는 제어 노드입니다.

```mermaid
flowchart TD
  Start([시작]) --> Cycle{"cycle<br/>요청 횟수 완료 여부"}
  Cycle -->|다음 상자| Segment["01 목표 후보 분할<br/>segment · SAM3"]
  Segment --> Select["02 대상 선정<br/>select_target · 규칙 기반"]
  Select --> Pose["03 대상 자세 추정<br/>estimate_pose · FoundationPose"]
  Pose --> Grasp["04 파지 자세 추정<br/>estimate_grasp · 6컵 GraspGen"]
  Grasp --> Approach["05 접근<br/>approach"]
  Approach --> Suction["06 흡착<br/>suction"]
  Suction --> Lift["07 인양<br/>lift"]
  Lift --> Transfer["08 이송<br/>transfer"]
  Transfer --> Descend["09 하강<br/>descend"]
  Descend --> Release["10 해제<br/>release"]
  Release --> Home["11 HOME 복귀<br/>home"]
  Home --> Advance["advance<br/>완료한 명령 시퀀스 기록"]
  Advance --> Cycle
  Cycle -->|요청 횟수 완료| Finish["finish<br/>실행 결과 저장"]
  Finish --> Done([종료])
```

`cycle`은 카메라 관측 전에 요청 횟수 완료 여부를 판단합니다. 다음 상자가 필요할 때만 `segment`에서 RGB-D를 관측합니다. 각 인지 스킬은 같은 관측과 정책 상태를 이어받으며, 동작 중 추가 관측이나 자세 보정은 수행하지 않습니다. `advance`는 HOME 복귀까지 명령 시퀀스가 끝났을 때 횟수를 증가시킵니다.

## 스킬별 입출력

| ID · 실행 스킬 | 입력 | 출력 및 역할 |
|---|---|---|
| 01 `segment` | Zivid RGB-D 관측, 텍스트 프롬프트 (“box”) | SAM3 상자 후보 ID·마스크·score. ID는 해당 관측에서 후보를 구분하는 값입니다. |
| 02 `select_target` | 후보 마스크, depth, 카메라 보정값, 로봇 위치 | 가장 높은 보이는 층에서 로봇과 가까운 후보 선정, 파지 대상 상자와 pointcloud |
| 03 `estimate_pose` | 선택한 마스크, RGB-D, 카메라 내부 파라미터, 상자 3D 모델 | FoundationPose의 카메라 기준 6D 자세를 같은 관측에 맞춰 후처리한 로봇 기준 상자 자세 |
| 04 `estimate_grasp` | 파지 대상 상자의 pointcloud, 로봇 기준 6D 자세, 6컵 모델 | GraspGen 파지 후보·score와 로봇 기준 end effector 자세. 관측한 상자 크기와 설정된 목표 팔레트로 배치 목표를 준비합니다. |
| 05 `approach` | 현재 관절 상태, 파지 목표의 로봇 기준 end effector 자세 | 파지 전 대기 위치 → 접촉 위치까지 두 번의 계획·이동 명령 |
| 06 `suction` | 석션 ON 명령 | 석션 명령 처리 결과. 실제 부착 성공은 검증하지 않습니다. |
| 07 `lift` | 현재 관절 상태, 인양 목표 높이, 운반할 상자 정보 | 석션 명령 후 관절 상태로 운반 계획용 상자 부착 변환을 계산하고, 인양 관절 궤적과 실행 명령 처리 결과를 반환 |
| 08 `transfer` | 현재 관절 상태, 배치 지점 상공의 로봇 기준 end effector 자세, 운반할 상자 정보 | 이송 관절 궤적과 실행 명령 처리 결과 |
| 09 `descend` | 현재 관절 상태, 배치 목표의 로봇 기준 end effector 자세, 운반할 상자 정보 | 하강 관절 궤적과 실행 명령 처리 결과 |
| 10 `release` | 석션 OFF 명령, 배치 목표 | 해제 명령 처리 결과와 명령한 배치 위치의 이력. 실제 상자 위치를 확인한 이력이 아닙니다. |
| 11 `home` | 현재 관절 상태, HOME 목표 관절 자세 | HOME 복귀 관절 궤적과 실행 명령 처리 결과 |

GraspGen 모델의 직접 입력은 대상 pointcloud입니다. FoundationPose의 6D 자세는 입력 점군과 출력 파지 자세의 좌표 변환에 사용합니다. FoundationPose 모델은 메모리에 유지하며, 선택한 상자마다 자세를 다시 추정합니다.

이동 스킬인 `approach`, `lift`, `transfer`, `descend`, `home`은 공통 cuRobo v2 클라이언트를 호출해 계획한 뒤 Isaac Sim으로 궤적을 전달합니다. cuRobo는 여러 스킬이 사용하는 계획 모듈이며, 별도의 단일 모션 플래닝 스킬로 묶지 않습니다. `suction`과 `release`는 궤적 계획 없이 석션 명령을 전달합니다.

## 공통 모듈과 좌표계

| 모듈 | 입력 | 출력 및 좌표계 |
|---|---|---|
| Zivid | scene render, camera intrinsics/extrinsics | RGB, optical-axis depth(m), K, 카메라→로봇 변환 |
| SAM3 | RGB, carton text prompt | 상자 후보 mask, score; pixel 좌표 |
| FoundationPose + RGB-D fitting | 선택 mask, RGB-D, K, A/B/C mesh model | 추정한 상자 자세를 같은 관측의 상면·외곽선에 맞춘 로봇 기준 6D 자세 |
| GraspGen | 선택 대상 pointcloud, 6컵 학습 모델 | 석션 파지 자세 후보와 score; 후처리에서 로봇 기준 end effector 자세로 연결 |
| cuRobo v2 | 현재 관절 위치·속도, 로봇 기준 end effector 목표 자세, 충돌 환경, 운반할 상자 정보 | 시간별 관절 위치·속도·가속도와 native solver 결과 |
| Isaac control | 시간별 관절 궤적, vacuum 명령 | 실제 articulation 동작, RGB-D/영상, 명령 처리 결과 |
| Offline evaluation | 종료 snapshot 및 state, 명령 이력, original source layout | source 잔여 수, 유효 target 배치 수, 자세·지지·중첩 검사 |

## 실패 구분과 실행 기록

모델 추론, 계획, 명령 전달 또는 실행 과정에서 예외가 발생하면 현재 스킬의 실행 오류로 기록하고 그래프를 중단합니다. 실패 정보에는 다음 항목을 포함합니다.

| 필드 | 의미 |
|---|---|
| `skill` | 실행 스킬 이름: `segment`, `approach`, `lift` 등 |
| `skill_id` | README의 스킬 번호 |
| `skill_label` | README의 스킬 이름 |
| `operation` | 오류가 발생한 스킬 내부 작업 |
| `error_type` | 예외 종류 |
| `error` | 오류 메시지 |

`policy_result.json`의 `failed_skill`에는 실패한 스킬 이름을, `failure`에는 위 필드를 포함한 상세 오류 기록을 보존합니다. `approach`의 두 이동처럼 스킬 안에 여러 작업이 있어도 `operation`으로 구분합니다. 예를 들어 `approach.contact.plan`은 접촉 위치까지의 계획 오류, `approach.contact.execute`는 해당 궤적의 명령 전달·실행 오류입니다. 제어 노드의 `skill_id`는 `null`입니다.

| 기록 파일 | 내용 |
|---|---|
| `atomic_skill_catalog.json` | 등록된 스킬과 실행 그래프 정보 |
| `atomic_events.jsonl` | 스킬별 시작·완료·실행 오류 |
| `stage_timings.jsonl` | 스킬별 소요 시간과 완료·오류 상태 |
| `motion_timings.jsonl` | 이동별 계획·명령 실행 소요 시간 |
| `trajectory_commands/commands.jsonl` | 전달한 궤적 명령의 이력 |
| `command_completions.jsonl` | HOME 복귀까지 완료한 명령 시퀀스 |

로그의 스킬 완료는 추론이나 명령 호출이 끝났다는 의미입니다. 석션 ON 응답은 흡착 성공, 석션 OFF 응답은 배치 성공을 의미하지 않습니다. 따라서 실행 완료 횟수와 실제 성공한 배치 수를 구분합니다.

README의 12 성공·실패 검증은 Agent 연동 예정 단계입니다. 현재 실행 그래프에는 물리적 작업 성공을 판정하는 스킬, 실패 탐지 스킬, 복구 분기를 추가하지 않습니다. 실행 후 물리 결과는 별도 `evaluate` 명령으로 평가합니다.

