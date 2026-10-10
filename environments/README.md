# 고정 환경과 다운로드 목록

설치는 [README](../README.md#환경-설정)의 명령을 사용합니다. 상세 구성은 [환경 설정](../docs/environment.md)에 있습니다.

| 파일 | 용도 |
|---|---|
| [environment-lock.json](environment-lock.json) | 7개 환경의 순서와 주요 버전 |
| 각 환경의 `lock.json` | 해당 환경이 직접 설치하는 패키지와 소스 정보 |
| 각 환경의 `own-pins.txt` | 패키지 버전 목록 |
| [layering.json](layering.json) | 환경 간 상속 순서 |
| [sources.lock.json](sources.lock.json) | 외부 저장소의 고정 commit |
| [models.lock.json](models.lock.json) | 원본 모델·설정의 SHA-256 |
| [downloads.lock.json](downloads.lock.json) | 실제 다운로드 위치·commit·크기·SHA-256 |
| [native-extensions.lock.json](native-extensions.lock.json) | 원본 확장 파일과 Python ABI |
| [path-tokens.json](path-tokens.json) | 경로 binding 설명 |

환경을 하나로 합쳐 설치하지 않습니다. 소스에서 다시 빌드한 확장 파일의 해시는 원본과 달라질 수 있으며, ABI·import·실제 GPU 실행을 따로 확인합니다. 설치·평가 보고서는 Git에서 제외합니다.
