# 이송 시간 단축 옵션

기본값 `legacy`는 기존 명령 시간 배분을 유지합니다. `optimized`는 동일한 native 궤적에 대해 기본 시간 배분과 두 가지 구간별 시간 배분을 비교하고, 검사에 통과한 후보 중 명령 시간이 가장 짧은 것을 선택합니다. 원본 24개 장면·박스 순서·목적지·충돌 형상은 변경하지 않습니다.

## 사용

기존 Ubuntu 설치, configure, doctor를 완료한 저장소에서 실행합니다. 각 실행은 새 장면에서 시작하며 실행 이름은 중복되지 않아야 합니다.

```bash
python3 palletizing.py run --boxes 24 --name timing_legacy_01 --motion-timing legacy
python3 palletizing.py run --boxes 24 --name timing_local_01 --motion-timing optimized --motion-speed-factor 1
python3 palletizing.py run --boxes 24 --name timing_fast_01 --motion-timing optimized --motion-speed-factor 10
```

먼저 `--boxes 1`로 확인한 뒤 24개로 확대하세요. 시뮬레이션 검토용 변경이며 실제 로봇에 바로 적용하는 설정이 아닙니다.

## 변경 내용

| 항목 | legacy | optimized |
| --- | --- | --- |
| 명령 시간 | 가장 제한적인 구간에 맞춰 전체 시간 확대 | native 직접 시간과 구간별 clock 2종을 검사 후 선택 |
| TCP·관절 속도 요청 | 기존 요청 유지 | 요청에 배수 적용; TCP 1 m/s, 관절 설정값 100% 이내 |
| 접촉 구간 | 원래 저속 요청 | 배수를 동일하게 적용: factor 10이면 0.01→0.1 m/s. 0.01 유지가 필요하면 factor 1 사용 |
| 가속도·저크 | 기존 설정 | 기존 2 rad/s²·10 rad/s³ 검사 유지 |
| 토크 | 기존 native 제약 | 기존 native 제약 및 240 Hz 명령 샘플 역동역학 검사 |
| 계획 거절 | 기존 동작 | 적재 시 시간 여유 1/1.2/1.5/2 후보, 충돌 거절은 각 최대 3회. 비적재는 최대 3회 |

재시도는 로봇 명령 전송 전의 계획 함수 안에서만 수행합니다. 실행 중 실패를 반복 실행하는 복구가 아닙니다. 기존의 nominal 시간 확대 경로를 자동 fallback으로 실행하지 않으며 후보가 전부 거절되면 중단합니다.

구간별 clock은 native 시작 속도 control을 명시적으로 전달합니다. 공용 함수를 일시 교체하는 실험용 처리는 사용하지 않습니다. `optimized` 설정은 CLI가 worker 프로세스에 환경변수로 전달하며, 환경변수만으로 legacy CLI 기본값을 덮어쓰지 않습니다.

## 결과 확인

- `plan_*.request.json`: 조정된 요청 상한
- `plan_*.retime.json`: 후보별 검사 결과, native 후보 시간과 선택된 명령 시간
- `plan_*.final_torque.npz`: 선택한 후보의 샘플별 계산 토크
- `plan_*.retime_controls.npz`, `plan_*.retime_certificate.json`: local clock이 선택된 경우 그 제어점과 연속 기구학 경계
- `plan_*.json`: 선택 모드·속도 배수·계획 재시도 기록 및 실제 전송할 명령 시간

`plan_*.controls.npz`는 native 후보 제어점 기록입니다. local clock이 선택되면 최종 시간 배분 재생에는 `retime_controls`를 사용해야 합니다. 실제 전송 배열은 `plan_*.npz`입니다.

비교할 때는 성공률, 명령 시뮬레이션 시간, 계획 계산 시간, 전체 실제 경과 시간을 각각 기록하세요. 후보 평가 때문에 계획 계산 시간이 늘 수 있으므로 명령 시간이 짧아져도 전체 작업 시간이 반드시 짧아지는 것은 아닙니다. 동일한 인지·녹화·렌더링 조건과 여러 회 반복이 필요합니다.

## 검사 범위

기본 분기, 요청 상한, 실패 시 거절과 재시도, local clock 입력을 CPU 테스트로 확인합니다. 샘플 기반 토크 검사는 연속 시간 토크 보증이 아니며, native 충돌 모델을 유지하는 것이 새로운 독립 충돌 인증을 뜻하지 않습니다.

과거 Windows 실험에서 가져온 로직을 Ubuntu 소스 구조로 이식한 변경입니다. 이 PR 수정본의 Ubuntu GPU 실행과 실제 24개 이송은 아직 수행하지 않았습니다. 기존 실험 수치를 이번 수정본의 결과로 해석하면 안 됩니다.

```bash
python3 -m unittest discover -s tests -p test_motion_timing.py -v
python3 palletizing.py check-policy
```
