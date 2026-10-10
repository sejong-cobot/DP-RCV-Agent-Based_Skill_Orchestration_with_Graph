# 실행 구조와 데이터 계약

```mermaid
flowchart LR
  RGBD[Zivid RGB-D] --> Select[select: SAM3 + 대상 규칙 + FoundationPose + GraspGen]
  Select --> Pick[pick: 접근·흡착·들기]
  Pick --> Place[transfer_place: 이송·하강·해제·HOME]
  Place --> Advance[advance: 명령 수 증가]
  Advance --> Select
  Select -->|요청 수 완료| Finish[finish]
  Pick --> Plan[cuRobo native planning]
  Place --> Plan
  Plan --> Control[Isaac joint controller]
```

| 모듈 | 입력 | 출력 및 좌표계 |
|---|---|---|
| Zivid | scene render, camera intrinsics/extrinsics | RGB, optical-axis depth(m), K, camera→robot transform |
| SAM3 | RGB, carton text prompt | 상자 후보 mask, score; pixel 좌표 |
| 대상 선정 | mask별 RGB-D points, source ROI, robot 위치 | 가장 높은 보이는 층 → robot XY 거리가 가까운 후보 순서 |
| FoundationPose + RGB-D fitting | 선택 mask, RGB-D, K, A/B/C mesh model | learned object pose를 같은 관측의 상면·외곽선에 맞춘 robot-frame pose |
| GraspGen | 선택 대상 pointcloud, 6컵 학습 모델 | suction grasp pose 후보와 score; 후처리에서 robot-frame TCP pose로 연결 |
| cuRobo v2 | 현재 q/qd, 목표 TCP pose, cuboid world, held payload | 시간별 q/qd/qdd와 native solver 결과 |
| Isaac control | 시간별 관절 궤적, vacuum 명령 | 실제 articulation 동작, RGB-D/영상, 실행 로그 |
| Offline evaluation | 종료 snapshot 및 state, 명령 이력, original source layout | source 잔여 수, 유효 target 배치 수, 자세·지지·중첩 검사 |

