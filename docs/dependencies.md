# 모델과 장면 자산 연결

설치 명령은 [downloads.lock.json](../environments/downloads.lock.json)의 고정 버전과 SHA-256을 사용해 모델·자산을 `/DATA`로 받습니다. [README](../README.md#환경-설정)의 절차에 포함되어 있습니다.

```bash
python3 -m release_tools.download_resources \
  --bindings "$GAP_DATA/config/bindings.json"
```

- 모델: SAM3, FoundationPose scorer/refiner, GraspGen 공식 가중치와 6컵 generator/discriminator.
- 장면: H2017·A0912·Lift100·Zivid 외형, 텍스처, 상자 모델, 원본 정돈 배치, 로봇 충돌 형상.
- 소스: `sources.lock.json`의 고정 commit을 설치 명령으로 받습니다. 실행에 필요한 `.git`은 유지합니다.

다른 위치를 사용할 때는 `$GAP_DATA/config/bindings.json`의 절대경로를 수정한 뒤 다시 연결합니다.

```bash
python3 palletizing.py configure \
  --bindings "$GAP_DATA/config/bindings.json" \
  --data-root "$GAP_DATA/artifacts"
python3 palletizing.py doctor --hash-assets
```

원본 checkpoint·설정·자산의 내용은 바꾸지 않습니다. 실행기는 현재 PC 경로를 사용하는 별도 사본과 심볼릭 링크를 만들고, 실행 당시 코드와 설정을 snapshot으로 보존합니다. 학습 데이터 전체·예전 영상·복사한 가상환경은 필요하지 않습니다.
