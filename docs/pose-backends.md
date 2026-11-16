# 자세 추정기 선택과 라이선스

WAPR 선택 경로를 추가한 목적은 **FoundationPose의 연구·평가 목적 비상업용 제한이 있는 의존성을 대체**하는 것이다. 기존 FoundationPose 기본값은 비교와 기존 실행 재현을 위해 유지한다. WAPR를 선택한 설치와 실행에서는 FoundationPose 소스·가중치·Python 환경을 사용하지 않는다.

## 라이선스 범위

- 이 저장소가 고정한 [FoundationPose LICENSE §3.3](https://github.com/NVlabs/FoundationPose/blob/a1b694b83e633c2cb6115b9063d940a687759392/LICENSE)는 연구·평가 목적의 비상업적 사용으로 제한한다. WAPR 선택은 이 특정 의존성을 제거하기 위한 경로다.
- [WAPR 소스](https://github.com/WangYuLin-SEU/WAPR/tree/4e591be318a828c91980c58ef8bbdc34e6599881)는 **LGPL-2.1-only**다. 라이브러리와 그 수정본을 배포할 때에는 저작권·라이선스 고지, 해당 소스 제공, 사용자가 수정한 라이브러리를 사용할 수 있는 조건 등 적용 조항을 준수해야 한다. 소스 라이선스는 가중치 라이선스와 다르다.
- WAPR의 네 공식 가중치 `wapr_w_mask.pth`, `wapr_wo_mask.pth`, `sapr.pth`, `wbps.pth`는 **CC BY-ND 4.0**이다. [저자 고지](https://github.com/WangYuLin-SEU/WAPR/blob/4e591be318a828c91980c58ef8bbdc34e6599881/WEIGHTS_LICENSE.txt)는 상업적 사용과 원본 가중치 재배포를 허용하며 Yulin Wang의 저작자 표시와 라이선스·출처 고지를 요구한다. 수정·미세조정한 가중치의 공유는 이 라이선스로 허용되지 않는다. 자세한 조건은 [CC 법적 본문](https://creativecommons.org/licenses/by-nd/4.0/legalcode.en)을 따른다.
- **OpenGL 렌더러를 사용한다.** 이 저장소가 고정한 [nvdiffrast LICENSE §3.3](https://github.com/NVlabs/nvdiffrast/blob/253ac4fcea7de5f396371124af597e6cc957bfae/LICENSE.txt)에도 비상업용 제한이 있다. 따라서 WAPR 설치에서 nvdiffrast를 제외하고, 이 어댑터는 `ogl`만 허용한다. CUDA 렌더러를 사용한 과거 실험 성공을 이 경로의 라이선스 검증으로 취급하지 않는다.

원문 고지는 [third_party/wapr](../third_party/wapr/)에 고정 commit에서 변경 없이 보존했다. WAPR 소스와 가중치는 외부 다운로드이며 이 PR에 포함하지 않는다. WAPR의 전체 third-party 고지는 비교 방법과 선택 의존성도 포함하므로 그대로 보존한다. 그 고지에 FoundationPose가 등장한다는 사실은 이 어댑터가 FoundationPose를 호출한다는 뜻이 아니다.

이 변경만으로 **전체 스택의 상업적 사용 조건을 모두 충족했다고 판단할 수는 없다.** SAM3, GraspGen, Isaac Sim, CUDA 및 장면·학습 자산의 조건은 별도다. 특히 선택 감지기나 추가 의존성을 설치하면 그 조건도 추가된다. 이 경로는 기존 SAM3 마스크를 사용하며 WAPR의 별도 감지기 패키지를 설치하지 않는다.

## 입력과 좌표계

WAPR에는 현재 RGB-D, 현재 SAM3 마스크, 카메라 내부 파라미터와 카메라→로봇 베이스 보정, 미터 단위의 물체 3D mesh가 필요하다. 박스의 크기와 mesh 원점·상단 중심을 reference catalog에 맞춰야 한다. 색·텍스처가 있는 mesh도 사용할 수 있다. 이 기능은 텍스처 생성이나 카메라 보정을 수행하지 않는다.

출력은 원래 mesh 좌표계의 물체→OpenCV 카메라 **6D pose**다. 이를 기존 공통 경로에서 베이스 기준 상단 중심으로 변환하고 관측 depth fitting을 한 번 적용한다. 공유 reference catalog는 NVIDIA의 학습 가중치가 아니다. 기존 `FOUNDATIONPOSE_REFERENCE_ROOT`라는 경로 이름은 자산 호환을 위한 별칭으로 유지한다.

`--wapr-initialization native`는 upstream 초기화를 사용한다. `upright_surface_center`는 상자가 베이스의 +Z를 따라 서 있고 관측 상면이 알려진 높이의 상단이라는 조건에서만 사용한다. 보이는 상면 깊이를 mesh 중심 깊이로 넣으면 두 점 사이에 반높이만큼 차이가 생기므로 다음 보정을 사용한다.

```text
center_camera = surface_camera
              - R_camera_to_base.T @ [0, 0, 1] * norm(top_center_in_model)
```

이는 현재 관측·보정·mesh 치수만 사용하며 시뮬레이터의 정답 pose를 읽지 않는다. 기울어진 물체나 원점이 중심이 아닌 임의 mesh에는 그대로 적용하면 안 된다. `organized24-wapr` 프로필은 기존 직립 박스 장면을 위해 이 초기화를 명시적으로 선택한다.

## 실행 계약

설치는 [환경 설정](environment.md), 다운로드와 자산 연결은 [의존성 안내](dependencies.md)를 따른다. 설치와 실행 모두 `wapr`를 선택해야 하며, 실제 실행 명령은 [README](../README.md)에 있다.

WAPR 경로는 외부 checkout, 별도 `WAPR_PYTHON` 환경, `WAPR_CACHE_DIR/cache/weights/`의 네 원본 가중치를 사용한다. 기본 추론은 PyTorch, 회전 가설 12개, WAPR 3회와 SAPR 2회다. TensorRT는 필수가 아니다.

OpenGL context에는 스레드 소유권이 있으므로 모델 초기화, mesh 준비, 추론, 정리를 하나의 지속적인 추론 스레드에서 수행한다. 메인 실행과 선행 관측 스레드는 여기에 요청하고 결과나 예외를 받는다. 다른 스레드에서 같은 OpenGL context를 직접 사용하지 않는다.

기본 unchecked 그래프에서 매 관측마다 WAPR registration을 수행한다. 이 어댑터는 FoundationPose tracking API를 구현하지 않으며 추적 요청은 명시적으로 거절한다. FoundationPose나 기하 추정으로 자동 전환하지 않는다. 출력에는 선택한 backend, 렌더러, 초기화 방식과 추정 시간이 기록된다.

## 검증 해석

이 저장소의 CPU 테스트는 backend 선택, FoundationPose 의존성 제외, 입력·좌표 변환, 단일 추론 스레드와 예외 전달, 설치·다운로드·실행 라우팅을 확인한다. GPU 추론과 전체 이송 성공은 별도 검증이다. 다른 저장소에서 실행한 FoundationPose/WAPR 24개 이송 비교를 이 PR의 새 OpenGL 구현에 대한 전체 이송 검증으로 대체하지 않는다.

2026-11-17 검증: 저장소 CPU **90개 + 하위 56개**, 생성 runtime의 FoundationPose·WAPR·GraspGen 입력·unchecked 연결·depth fitting **54개**를 통과했다. FoundationPose binding 없이 configure→resource view→materialize→WAPR 실행 명령 생성도 CPU에서 확인했다. 전체 설치를 새 머신에서 완료했다는 뜻은 아니다.

RTX 3090에서는 저장된 박스 RGB-D·마스크 하나를 메인 호출과 백그라운드 호출에서 각각 추론했다. 초기화·mesh 준비·두 추론·종료가 같은 소유 스레드에서 수행됐고, FoundationPose 및 nvdiffrast import 차단 상태에서 **2/2 완료**했다. 기존 depth fitting도 적용됐으며 결과는 직립·관측 상면 높이 조건을 만족했다. GPU에 실행한 adapter/helper 5개 파일은 PR 소스와 SHA-256이 일치한다. 입력 SHA-256은 `05538b2f764cc8f50e875261338727dc34958a77e3585827ff94e47089227030`이다. 정답 pose 오차나 전체 이송 성공률을 측정한 검사는 아니다. 이 OpenGL 구현의 새 전체 이송 시뮬레이션은 아직 실행하지 않았다.
