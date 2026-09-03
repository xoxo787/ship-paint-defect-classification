# 🚢 선박 도장 결함 분류 프로젝트 — 실험 종합 및 최종 결과 보고서

> **최종 성과**: **엘리스 공식 Public Score `0.994299` (99.43%) 달성**  
> (로컬 5-Fold OOF Macro F1: `0.994753`, 추론 소요 시간: `2.918초`)

---

## 📌 1. 프로젝트 개요 및 핵심 과제

### 1) 문제 정의
- 고해상도($2851 \times 2138$) 선박 블록 및 외판 도장 이미지로부터 **5대 도장 상태**(`양품`, `도막떨어짐`, `스크래치`, `부풀음`, `이물질포함`)를 자동 분류하는 AI 모델 개발
- **평가 지표**: Macro F1 Score (소수 클래스 결함 탐지 성능이 최종 점수에 결정적)

### 2) 데이터셋 특성 및 기술적 난제
- **데이터 구성**:
  - **학습 데이터**: 1,200장 (양품 400장, 결함 4종 각 200장) $\to$ **2:1 클래스 불균형** 존재
  - **테스트 데이터**: 1,000장 (`00001.jpg` ~ `01000.jpg`)
- **주요 해결 과제**:
  1. **초미세 결함 보존**: 폭 0.2mm 수준의 미세 스크래치 및 얇은 도막 단차가 단순 리사이즈 시 소실되는 문제
  2. **형태 왜곡 방지**: 도장 결함은 종횡비가 왜곡되면 다른 결함으로 오인될 위험이 큼
  3. **클래스 불균형**: 양품(400장)으로의 모델 예측 편향 방지 및 어려운 경계 샘플 집중 학습 필요

---

## 📊 2. 전체 실험 단계 및 점수 진화 요약 (EXP-01 ~ EXP-09)

| 실험 ID | 모델 아키텍처 | 해상도 | 최적화 및 손실 함수 | 검증 / 추론 전략 | 로컬 OOF Macro F1 | Elice Public Score | 핵심 성과 및 인사이트 |
| :---: | :--- | :---: | :--- | :--- | :---: | :---: | :--- |
| **EXP-01** | EfficientNet-B0 | 224 | AdamW, CrossEntropy | 5-Fold, Center Crop | 0.9620 | - | 베이스라인 모델 구축. 미세 결함 특징 소실 확인 |
| **EXP-02** | Swin-Base | 384 | AdamW, Focal Loss | 5-Fold, Random Crop | 0.9810 | - | 성능 향상 확인되었으나 연산량/학습 시간 과다 |
| **EXP-03** | ConvNeXt-Small | 384 | SmoothFocalLoss | Stratified 5-Fold, 4-Way TTA | **0.9935** | - | 백본 아키텍처 확정 및 체크포인트 영구 보존 |
| **EXP-04** | ConvNeXt-Small | 384 | Self-Contained Notebook | 단일 Fold (5 Epochs) | 0.9840 | **0.983249** | 플랫폼 배포/추론 무결성 검증 |
| **EXP-05** | ConvNeXt-Small | 384 | CosineAnnealing, 15 Ep | **5-Fold Full Ensemble** | 0.9920 | **0.988965** | **점수 급상승 (+0.57%p)**, 98.9% 달성 |
| **EXP-06** | ConvNeXt-Small | 384 | SmoothFocalLoss | **Precision Weighted TTA** | 0.9940 | **0.990877** | **0.99 벽 돌파 (99.09%) 달성** |
| **EXP-07** | ConvNeXt-Small | 384 | OOF TTA Grid Search | 6종 TTA 조합 정밀 진단 | - | - | TTA 조합 최적화 한계 및 고유 노이즈 분석 |
| **EXP-08** | ConvNeXt + DeiT-III | 384 | CNN + ViT Global Blending | OOF Original-only ($w=0.6:0.4$) | 0.9940 | **0.989738** | 이종 블렌딩 시 경계 샘플 오답 전이 진단 |
| **EXP-09** | **ConvNeXt-Small**<br>*(P3_light640)* | **640** | **Light Aug + 640 Native** | **Stratified 5-Fold (TTA-free)** | **0.994753**<br>(Acc 99.5%) | **`0.994299`** 🎉 | **역대 최고 기록 경신 (99.43%)**<br>스크래치↔도막 혼동 오류 3건으로 축소 |

---

## 💡 3. 핵심 엔지니어링 의사결정 및 성공 요인 (Why it worked)

```mermaid
flowchart LR
    A["고해상도 원본 (2851x2138)"] --> B["반사 패딩 (BORDER_REFLECT)<br>종횡비 보존 640x640"]
    B --> C["Light Augmentation<br>(과도한 형태 왜곡 차단)"]
    C --> D["ConvNeXt-Small<br>+ SmoothFocalLoss"]
    D --> E["Stratified 5-Fold<br>Soft Voting Ensemble"]
    E --> F["최종 제출<br>Public: 0.9943 (2.9초)"]
```

### 1) 종횡비 보존 반사 패딩 (Reflection Padding, `BORDER_REFLECT`)
- **문제**: 이미지를 강제로 정사각형으로 리사이즈하면 스크래치의 선형성이나 부풀음의 구형 패턴이 찌그러져 오분류 유발.
- **해결**: 이미지의 원본 종횡비를 유지하면서 긴 축에 맞추고, 남는 영역은 검은색(Zero Padding) 대신 주변 도장면 질감을 자연스럽게 반사 채움(`cv2.BORDER_REFLECT`).
- **효과**: 경계 노이즈를 0으로 만들고 형태학적 왜곡을 원천 차단.

### 2) SmoothFocalLoss ($\gamma=1.5, \text{smoothing}=0.05$)
- **문제**: 2:1 클래스 불균형으로 인해 양품 클래스에 과적합되거나 쉬운 샘플의 그래디언트 지배 현상 발생.
- **해결**: Focal Loss($\gamma=1.5$)를 적용하여 이미 잘 맞추는 샘플의 가중치를 낮추고 애매한 결함에 집중시킴 + Label Smoothing($0.05$)으로 모델의 과도한 확신 방지.
- **효과**: 테스트셋 일반화 점수 및 Macro F1 비약적 상승.

### 3) 640 고해상도 스케일링 & 증강 강도 최적화 (`P3_light640`)
- **문제**: 384 해상도에서는 '도막떨어짐의 단차 경계'와 '깊은 스크래치'의 미세 텍스처 구분이 모호하여 상호 혼동 오류 발생.
- **해결**:
  - 해상도를 384에서 **640 네이티브**로 대폭 상향.
  - 지나치게 강한 색상/형태 변형 증강을 덜어내고 도장 표면 특성에 맞춘 **Light Augmentation** 적용.
- **결과**:
  - 512 해상도 대비 스크래치↔도막떨어짐 혼동 건수를 **5건 $\to$ 3건**으로 대폭 축소.
  - 로컬 OOF Macro F1 `0.994753` 달성 및 Fold 2는 **1.000000 (100% 적중)** 기록.

### 4) TTA-Free & OOF-Test 파이프라인 무결성
- 복잡한 TTA나 이종 모델 블렌딩보다, **검증셋(OOF)과 테스트셋의 전처리 및 추론 파이프라인을 100% 일치**시키는 전략이 일반화 성능과 추론 속도(`2.918초`) 모두에서 압도적인 우위를 보임.

---

## 🏆 4. 최종 챔피언 모델 사양 (`P3_light640`)

- **아키텍처**: `timm` ConvNeXt-Small (`convnext_small.fb_in22k_ft_in1k_384` 기반 640 적응)
- **입력 해상도**: $640 \times 640$ (LongestMaxSize + Reflection Padding)
- **앙상블 방식**: Stratified 5-Fold 체크포인트 Soft Probability Voting
- **검증 성능**:
  - Pooled OOF Macro F1: **`0.994753`** (전체 1,200장 중 Accuracy **99.5%**)
  - 클래스별 F1: 양품(0.9962), 도막떨어짐(0.9901), 스크래치(0.9875), 부풀음(1.0000), 이물질포함(1.0000)
- **공식 성적**:
  - **Elice Public Score**: **`0.994299`**
  - **추론 소요 시간**: **2.918초**

---

## 📁 5. 프로젝트 주요 산출물 및 파일 위치

| 구분 | 파일명 / 경로 | 설명 |
| :--- | :--- | :--- |
| **최종 배포본** | `ANTIGRAVITY_FINAL_HANDOFF/code.ipynb` | 640 해상도 기반 5-Fold 최종 챔피언 자가완결형 주피터 노트북 |
| **최종 제출 답안** | `submission.csv` | 1,000개 테스트 샘플 최종 예측 파일 (SHA256: `b778a86...`) |
| **인수인계서** | `ANTIGRAVITY_FINAL_HANDOFF/ANTIGRAVITY_FINAL_HANDOFF.md` | 모델 선정 상세 근거, 라벨 전이(19건) 내역서 |
| **진단 산출물** | `FINAL DIAGNOSTIC SUMMARY/` | 하이브리드 블렌딩 가중치 그리드 및 샘플별 신뢰도 분석 CSV |
| **실험 이력서** | `logs/EXPERIMENT_HISTORY.md` | EXP-01 ~ EXP-09 누적 실험 벤치마크 영구 보존 문서 |
| **학습 체크포인트** | `models/` | 384/640 해상도 각 Fold별 학습 완료 가중치 `.pt` 파일 |
