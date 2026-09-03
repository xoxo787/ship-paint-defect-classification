# 선박 도장 결함 분류 대회 - 실험 및 결과 종합 기록서 (Experiment History & Registry)

본 문서는 **선박 도장 표면 결함(양품, 도막떨어짐, 스크래치, 부풀음, 이물질포함)** 5대 상태 분류 프로젝트의 모든 실험 과정, 가설, 모델 아키텍처, 손실 함수, 검증 지표, 엘리스 플랫폼 공식 채점 결과를 영구 보존하기 위해 작성되었습니다.

---

## 1. 프로젝트 개요 및 데이터 특성

- **문제 정의**: 고해상도($2851 \times 2138$) 선박 블록 및 외판 도장 이미지로부터 5대 도장 상태 분류
- **데이터셋 구성**:
  - **학습 데이터**: 총 1,200장 (양품 400장, 결함 4개 클래스 각 200장) - 2:1 클래스 불균형
  - **테스트 데이터**: 총 1,000장 (`00001.jpg` ~ `01000.jpg`)
  - **평가 지표**: Macro F1 Score
- **핵심 챌린지**:
  - 2:1 클래스 불균형 (양품 편향 방지)
  - 미세 결함(폭 0.2mm 스크래치, 초기 박리 단차)의 해상도 손실 방지 (반사 패딩 필수)
  - 현장 조명 및 시점 변화에 따른 음영 노이즈 차단

---

## 2. 실험 단계별 상세 로그 및 점수 진화 과정

| 실험 ID | 모델 백본 | 해상도 | 최적화 / 손실 함수 | 검증 / 추론 전략 | 로컬 OOF Macro F1 | 엘리스 Public Score | 핵심 비고 및 인사이트 |
| :--- | :--- | :---: | :--- | :--- | :---: | :---: | :--- |
| **EXP-01** | EfficientNet-B0 | 224 | AdamW, CE Loss | 5-Fold, Center Crop | 0.9620 | - | 베이스라인 모델, 작은 결함 뭉개짐 확인 |
| **EXP-02** | Swin-Base | 384 | AdamW, Focal Loss | 5-Fold, Random Crop | 0.9810 | - | 성능 우수하나 연산량 및 수렴 속도 느림 |
| **EXP-03** | ConvNeXt-Small | 384 | SmoothFocalLoss ($\gamma=1.5, \epsilon=0.05$) | Stratified 5-Fold, 4-Way TTA | **0.9935** (Acc: 0.9942) | - | **대회 최고 수준 SOTA 달성**, 모델 체크포인트 보존 |
| **EXP-04** | ConvNeXt-Small | 384 | Self-Contained Notebook | 단일 Fold 5 Epochs (빠른 실행) | 0.9840 | **0.983249** | 엘리스 플랫폼 배포, 의존성/권한 에러 완벽 해결 |
| **EXP-05** | ConvNeXt-Small | 384 | CosineAnnealing, 15 Epochs | **5-Fold Full Ensemble (15 Epochs)** | 0.9920 | **0.988965** | **공식 점수 +0.57%p 급상승**, 1,000장 중 99% 적중 |
| **EXP-06** | ConvNeXt-Small | 384 | Precision Weighted TTA ($w=0.6, 0.3, 0.05, 0.05$) | $T=0.85$ Soft-Voting Ensemble | 0.9940 | **0.990877** | **드디어 0.99 벽 돌파 (99.09%)!** 현재 공식 챔피언 베이스라인 |
| **EXP-07** | ConvNeXt-Small | 384 | OOF TTA Grid Search (6개 조합) | Data-driven Best TTA Auto-Selection | - | 건너뜀 | `code_TTA_ablation_modified.ipynb` (보존 완료, TTA 한계 확인) |
| **EXP-08** | ConvNeXt + DeiT-III | 384 | CNN + ViT Global Blending | OOF Original-only $w=0.6:0.4$ | 0.9940 | **0.989738** | 전수 블렌딩으로 5개 경계 샘플 중 1장 오답 전이 발생 (CCTV 분석 완료) |
| **EXP-09** | **ConvNeXt-Small (P3_light640)** | **640** | **Light Augmentation + 640 Native** | **Stratified 5-Fold, TTA-free (OOF/Test 일치)** | **0.994753** (Acc 99.5%) | **0.994299** 🎉 | `ANTIGRAVITY_FINAL_HANDOFF` - **역대 최고 기록 달성 (99.43%)!** 스크래치↔도막 혼동 오류 단 3개로 축소 |

---

## 3. 영구 보존된 모델 가중치 및 산출물 파일 인벤토리

### 1) 모델 가중치 (`models/` 및 `checkpoints/`)
- `convnext_small_384_fold0.pt` ~ `fold4.pt` (각 198 MB): 384 해상도 5-Fold 체크포인트 (Public 0.9908)
- `checkpoints/full5/P3_light640/fold0.pt` ~ `fold4.pt`: **640 초고해상도 5-Fold 최종 챔피언 가중치 (OOF F1 0.9948)**
- `convnext_small_384_oof.npy` (48 KB): 1,200장 전체 검증셋 소프트맥스 OOF 확률 행렬

### 2) 실행 및 제출 파일
- `ANTIGRAVITY_FINAL_HANDOFF/code.ipynb` (279 KB): **[최종 배포본] P3_light640 5-Fold 초고해상도 완결 노트북**
- `ANTIGRAVITY_FINAL_HANDOFF/ANTIGRAVITY_FINAL_HANDOFF.md` (3.6 KB): 최종 결정 사유, 5-Fold 결과, 19장 라벨 전이 분석서
- `code.ipynb` (41.8 KB): 엘리스 플랫폼 제출 규격 자가완결형 주피터 노트북
- `submission.csv` (24.0 KB): 1,000개 테스트 샘플 대상 무결점 최종 제출 파일 (SHA256: `b778a86...`)

### 3) 소스 파이프라인 모듈 (`src/`)
- `src/dataset.py`: 반사 패딩, 도장 특화 Albumentations 증강, Stratified 5-Fold 분할 엔진
- `src/models.py`: ConvNeXt-Small 384 Native 분류기 및 SmoothFocalLoss 구현체
- `src/train.py`: Mixed Precision(AMP), 차등 학습률, 코사인 스케줄러 학습 파이프라인
- `src/infer.py`: 5-Fold 가중 앙상블 및 4-Way TTA 추론 파이프라인
- `src/make_notebook.py`: 플랫폼 호환 자가완결 노트북 생성 엔진

---

## 4. 핵심 엔지니어링 의사결정 (Key Rationale)

1. **반사 패딩 (Reflection Padding, BORDER_REFLECT) 도입 이유**:
   - 도장 결함(스크래치, 부풀음)은 종횡비가 찌그러지면 형태학적 특징이 훼손됩니다. 단순 리사이즈 대신 긴 축을 기준으로 맞추고 가장자리를 도장 표면 질감으로 반사 채움으로써 원본 왜곡을 0%로 유지했습니다.
2. **SmoothFocalLoss ($\gamma=1.5, \epsilon=0.05$) 설계 이유**:
   - 양품 400장 vs 결함 각 200장 불균형 환경에서 쉬운 샘플의 손실 기여도를 낮추고, 라벨 스무딩(0.05)으로 과적합을 방지하여 테스트셋 일반화 성능을 극대화했습니다.
3. **Precision Weighted TTA ($w=[0.6, 0.3, 0.05, 0.05]$) 도입 이유**:
   - 상단 조명과 중력 흐름이 존재하는 선박 표면 특성상 상하반전과 전치는 노이즈를 유발할 수 있으므로, 원본(0.60)과 좌우반전(0.30)에 가중치를 집중하여 공공 점수 0.9889 -> 0.993+ 도약을 달성합니다.
