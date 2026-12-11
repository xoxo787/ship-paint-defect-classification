# 🚢 선박 도장 결함 분류 (Ship Paint Defect Classification)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5%2B-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![timm](https://img.shields.io/badge/timm-0.9%2B-orange.svg)](https://github.com/huggingface/pytorch-image-models)
[![Elice Public Score](https://img.shields.io/badge/Elice%20Public%20Macro%20F1-0.9943-brightgreen.svg)]()
[![Local OOF F1](https://img.shields.io/badge/5--Fold%20OOF%20Macro%20F1-0.9948-success.svg)]()

> **엘리스 AI 경진대회 플랫폼 최고 기록 달성 (제출 당시 기준)**  
> **Public Macro F1: `0.994299` | 5-Fold OOF Macro F1: `0.994753` (Accuracy 99.50%) | 추론 속도: 2.9초 (1,000장)**

---

### 📖 프로젝트 핵심 문서 안내

- 📝 **[미니프로젝트: 선박 도장 결함 분류 - 미니경진대회 도전스토리 (docs/ENGINEERING_STORY.md)](./docs/ENGINEERING_STORY.md)**: 초반 실패부터 데이터 중심 전환까지의 문제 해결 과정
- 🔬 **[전체 실험 및 트러블슈팅 기술 보고서 (FINAL_EXPERIMENT_REPORT_GITHUB.md)](./FINAL_EXPERIMENT_REPORT_GITHUB.md)**: 실험별 상세 수치와 무결성 검증 내역서

---

## 📌 1. 프로젝트 개요

조선·해양 현장에서 촬영된 고해상도($2851 \times 2138$) 철판 도장 표면 이미지로부터 **5가지 도장 상태**를 자동 분류하는 컴퓨터 비전 파이프라인을 구축했습니다.

### 데이터셋 구성
| 클래스명 | Train 수량 | 비율 | 난제 및 특징 |
|---|---:|---:|---|
| **양품 (Good)** | 400 | 33.3% | 결함이 없는 정상 도장 표면 |
| **도막떨어짐 (Peeling)** | 200 | 16.7% | 도막 단차 및 박리 경계 형성 (스크래치와 경계 혼동 빈발) |
| **스크래치 (Scratch)** | 200 | 16.7% | 선형 손상 및 미세 홈 (축소 시 픽셀 소실 위험) |
| **부풀음 (Blister)** | 200 | 16.7% | 도장면 내부 가스/수분 융기 (F1 1.0000 달성) |
| **이물질포함 (Foreign)** | 200 | 16.7% | 도장 도포 중 혼입된 이물질 (F1 1.0000 달성) |
| **합계** | **1,200** | **100%** | **2:1 클래스 불균형** |

*Test Set: 1,000장 (`00001.jpg` ~ `01000.jpg`)*

---

## 🧭 2. 문제 해결 흐름 요약 (3분 읽기)

```mermaid
flowchart TD
    A["[초반 탐색] EXP-01/02 (F1 0.962~0.981)<br>224 강제 축소로 미세 스크래치 선 픽셀 소실"] --> B["[베이스라인] EXP-03~05 (Public 0.9889)<br>BORDER_REFLECT 반사패딩 + ConvNeXt + 5-Fold"]
    B --> C["[TTA 도입] EXP-06/07 (Public 0.9908)<br>4-Way TTA로 0.99 돌파 후 추가 튜닝 한계 확인"]
    C --> D["[실패 분석] EXP-08 CNN+ViT 하이브리드 (Public 0.9897 하락)<br>OOF는 상승했으나 Public 하락: 5장의 경계 결함 오답 전이"]
    D --> E["[방향 전환] EXP_PREPROC_V1 (Data-Centric)<br>모델 복잡도 대신 640 Native 해상도 + 전처리 보존 집중"]
    E --> F["[최종 챔피언] P3_light640 (TTA-Free 5-Fold)<br>Public F1 0.9943 / OOF 0.9948 달성 (추론 2.9초)"]
```

1. **미세 결함 정보 보존**: 단순 리사이즈 시 픽셀이 뭉개지는 문제를 막기 위해 종횡비 보존(`LongestMaxSize`)과 주변 철판 질감을 이어붙이는 반사 패딩(`cv2.BORDER_REFLECT`)을 적용했습니다.
2. **하이브리드 앙상블 실패와 교훈**: ConvNeXt와 DeiT-III(ViT)를 섞었을 때 OOF는 올랐지만 Public이 하락했습니다. 1,000장을 전수 대조해 본 결과 바뀐 5장이 모두 `스크래치 ↔ 도막떨어짐`이었으며, ViT의 전역 어텐션이 국소 결함을 희석시켰음을 확인했습니다.
3. **입력 해상도(640) 확장**: 모델을 복잡하게 만드는 대신 입력을 640으로 키우고 과도한 강증강을 덜어내자, 가장 까다롭던 스크래치↔도막 혼동이 3건으로 줄어들며 최고 기록을 달성했습니다.

---

## 🏆 3. 최종 모델 파이프라인 (`P3_light640`)

- **백본**: `convnext_small.fb_in22k_ft_in1k_384` (640 적응)
- **입력 해상도**: $640 \times 640$ (`LongestMaxSize` + `BORDER_REFLECT`)
- **데이터 증강**: `Light Augmentation` (HorizontalFlip + 미세 Brightness/Contrast)
- **손실 함수**: `SmoothFocalLoss` ($\gamma=1.5, \text{smoothing}=0.05$)
- **추론 방식**: Stratified 5-Fold Soft Voting (**TTA-Free**)
- **테스트셋 추론 속도**: **2.918초** (1,000장 기준)
- **최종 제출 SHA-256**: `b778a86b529c90c4b70671f308378086dcd37a1dce59f2b38a55262eeb150640`

---

## 📊 4. 실험 단계별 결과 요약

| 단계 | 모델 및 실험 전략 | 해상도 | 검증 / 추론 정책 | OOF Macro F1 | Elice Public F1 | 주요 내용 및 의사결정 |
|:---:|:---|:---:|:---|:---:|:---:|:---|
| **EXP-01** | EfficientNet-B0 | 224 | 5-Fold, Center Crop | 0.9620 | - | 초기 베이스라인. 미세 결함 특징 소실 확인 |
| **EXP-02** | Swin-Base | 384 | 5-Fold, Random Crop | 0.9810 | - | 성능 향상 확인했으나 연산 비용 과다 |
| **EXP-03** | ConvNeXt-Small | 384 | 반사패딩 + SmoothFocal | 0.9935 | - | 주력 백본 확정 |
| **EXP-04** | ConvNeXt-Small | 384 | 단일 Fold 배포 검증 | 0.9840 | 0.983249 | 플랫폼 배포 파이프라인 점검 |
| **EXP-05** | ConvNeXt-Small | 384 | Stratified 5-Fold | 0.9920 | 0.988965 | 앙상블을 통한 분산 감소 |
| **EXP-06** | ConvNeXt-Small | 384 | Weighted TTA (4-Way) | 0.9940 | 0.990877 | 0.99 벽 돌파 |
| **EXP-07** | ConvNeXt-Small | 384 | TTA Grid Ablation | - | 개선 없음 | TTA 추가 튜닝 한계 확인, TTA-free 결정 |
| **EXP-08** | ConvNeXt + DeiT-III | 384 | CNN + ViT 이종 블렌딩 | 0.9940 | 0.989738 🔻 | **실패 분석**: OOF 상승에도 Public 하락 (5건 경계 오답 전이) |
| **P2** | ConvNeXt-Small | 512 | Light Aug + 5-Fold | 0.9942 | - | 해상도 확장의 유효성 확인 |
| **P3** | **ConvNeXt-Small** | **640** | **Light Aug + TTA-Free** | **0.994753** | **0.994299** | **최종 챔피언**: 스크래치↔도막 오류 3건으로 최소화 |

---

## 💡 5. 주요 트러블슈팅

1. **Stale 제출 파일 문제**: 새 모델 결과가 이전 제출 CSV와 동일한 점수로 나오는 현상을 발견하고, SHA-256 해시값과 예측 차이를 자동 확인하는 절차를 추가했습니다.
2. **체크포인트 탐색 오류**: 가중치 자동 탐색 시 서로 다른 실험 가중치가 섞이는 문제를 확인하고, 체크포인트 내부 메타데이터(`experiment`, `fold`) 검증을 의무화했습니다.
3. **일관된 전처리 유지**: Explainability(Grad-CAM) 분석이나 평가 시에도 실제 훈련/추론 파이프라인과 동일한 전처리를 유지해야 올바른 해석이 가능하다는 점을 확립했습니다.

---

## 📂 6. 디렉토리 구조

```text
ship-paint-defect-classification/
│
├── README.md                           # GitHub 메인 설명 문서
├── code.ipynb                          # [공식 배포본] P3_light640 단일 자가완결 재현 노트북
├── submission.csv                      # [공식 제출 답안] 1,000장 최종 예측 파일
├── pyproject.toml                      # 프로젝트 의존성 설정
├── requirements.txt                    # 설치용 패키지 목록
├── .gitignore                          # 모델 가중치(*.pt), 데이터, 캐시 제외
│
├── docs/                               # 문서 및 회고록
│   ├── ENGINEERING_STORY.md            # [핵심] 미니경진대회 도전스토리
│   ├── FINAL_EXPERIMENT_REPORT_GITHUB.md # 전체 실험·진단·트러블슈팅 최종 기술 보고서
│   ├── TEAM_EXPERIMENT_REPORT.md       # 팀 실험 종합 보고서
│   ├── TROUBLESHOOTING_AND_LESSONS.md  # 핵심 문제 해결 내역
│   └── FINAL_HANDOFF.md                # 챔피언 모델 최종 핸드오프 문서
│
├── notebooks/                          # 실험 단계별 주피터 노트북
│   ├── 01_champion_p3_light640.ipynb   # 0.9943 챔피언 전체 실행 노트북
│   ├── 02_preprocessing_redesign.ipynb # 전처리 해상도 실험 (P0 ~ P3)
│   ├── 03_hybrid_diagnostic.ipynb      # ConvNeXt + DeiT-III 진단 노트북
│   └── 04_tta_ablation.ipynb           # TTA 조합 실험 노트북
│
├── src/                                # 모듈화된 파이썬 코드
│   ├── dataset.py                      # 전처리 및 데이터로더
│   ├── models.py                       # 모델 아키텍처 및 손실 함수
│   ├── train.py                        # 5-Fold 학습 엔진
│   └── infer.py                        # 추론 및 앙상블 엔진
│
├── artifacts/                          # 최종 제출 파일 및 무결성 검증서
│   ├── final_submission_sha256.txt     # SHA-256 및 클래스 분포 검증서
│   └── submission.csv                  # 검증용 동기화 제출 CSV
│
├── models/                             # 모델 가중치 폴더 (.gitignore 대상)
│   └── README.md                       # 가중치 관리 안내
│
└── data/                               # 데이터셋 폴더 (.gitignore 대상)
    └── README.md                       # 데이터셋 안내
```

---

## 🚀 7. 빠른 시작 (Quickstart)

```bash
# uv 설치: https://docs.astral.sh/uv/getting-started/installation/
# uv.lock에 고정된 실험 당시 버전으로 .venv를 만들고 설치 (실험 환경: Python 3.10)
uv sync --python 3.10

# 노트북 실행
uv run jupyter notebook code.ipynb
```

> PyTorch는 CUDA 12.1 빌드(`torch==2.5.1+cu121`)로 고정되어 있어 Linux(x86_64)와 Windows에서만 설치됩니다.  
> uv 없이 `pip install -r requirements.txt`로도 설치할 수 있지만, 최소 버전만 지정되어 있어 결과가 실험과 다를 수 있습니다.

> **의존성 버전 안내**: `uv.lock`의 패키지 버전은 실험 결과를 재현할 수 있도록 실험 당시 버전으로 고정되어 있습니다.  
> 이 중 일부 오래된 버전에는 알려진 보안 권고가 있으며, GitHub에서 Dependabot 알림으로 표시됩니다.  
> 격리된 가상환경에서만 실행하고, 실험 재현 외의 용도로 코드를 재사용할 때는 패키지를 먼저 업그레이드하세요.

### 모델 재현 실행
`code.ipynb`를 실행하면 데이터 탐색부터 Stratified 5-Fold 학습, OOF 검증 및 최종 `submission.csv` 생성이 단일 환경에서 완료됩니다.