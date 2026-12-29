# CVPR 2026 ACCIDENT Challenge

블랙박스 영상에서 **첫 충돌 시점, 화면상 위치, 사고 유형**을 추정하는 프로젝트입니다. VLM이 영상과 충돌 주변 프레임을 분석하고, 별도 실험에서는 Optical Flow가 움직임 후보를 찾아 VLM 예측을 보정합니다.

**대회 결과** · **108팀 중 Public 10위, Private 13위**. 아래 실행 절차는 저장소의 **3단계 VLM 베이스라인**에 해당합니다. [Kaggle 대회](https://www.kaggle.com/competitions/accident) · [Optical Flow 실험](Experiment/Qwen3.5_3stage_zeroshot/opticalflow/)

## 실행

CUDA용 PyTorch가 설치된 Python 환경에서 실행합니다. 모델은 `Qwen/Qwen3-VL-8B-Instruct`이며, Qwen3-VL을 지원하는 Transformers, `bitsandbytes`, 모델 가중치가 필요합니다. Kaggle에서 받은 테스트 영상과 메타데이터는 아래 구조로 배치합니다.

```text
Experiment/raw/accident/
├── test_metadata.csv
└── videos/
    └── *.mp4
```

저장소 루트에서 다음을 실행합니다.

```bash
python -m pip install pandas numpy opencv-python pillow transformers accelerate bitsandbytes qwen-vl-utils
runner=Experiment/Qwen3.5_3stage_zeroshot/3stage_baseline/run.py
python "$runner" --preflight
python "$runner" --rank 0 --world-size 1
python "$runner" --merge-only --world-size 1
```

**출력** · `Experiment/outputs/baseline_3stage_full/submission_full.csv`와 `debug_results_full.csv`. 제출 CSV 열은 `path`, `accident_time`(초), `center_x`, `center_y`(0~1), `type`입니다. `--preflight`는 모델을 불러오기 전에 영상 목록과 샤드 구성을 확인합니다.

## 코드

| 경로 | 내용 |
| --- | --- |
| [3단계 베이스라인](Experiment/Qwen3.5_3stage_zeroshot/3stage_baseline/) | VLM 추론, 샤드별 체크포인트 저장, 제출 CSV 병합 |
| [Optical Flow 실험](Experiment/Qwen3.5_3stage_zeroshot/opticalflow/) | 움직임 후보 생성과 Qwen3.5 기반 보정. 실험용 `pipeline.optical_flow` 모듈이 별도로 필요합니다. |
| [데이터 전처리](Data_transformation/) | 프레임 크롭, 증강, 세그멘테이션 |

사고 유형은 `rear-end`, `head-on`, `sideswipe`, `t-bone`, `single` 중 하나입니다.
