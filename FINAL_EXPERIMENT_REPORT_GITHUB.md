# 🚢 선박 도장 결함 분류 프로젝트 — 실험·진단·트러블슈팅 최종 기록

> 이 문서는 Antigravity에서 수행한 실험 기록과 ChatGPT와 병행한 후속 진단을 합쳐,
> **무엇을 왜 실험했고, 어떤 결과를 얻었으며, 어떤 실수와 실패를 거쳐 최종 파이프라인에 도달했는지**
> 재현 가능한 형태로 정리한 기술 보고서다.

---

## 0. Executive Summary

### 최종 성과

- **Elice Public Macro F1:** `0.994299032784622`
- **최종 5-Fold OOF Macro F1:** `0.994753`
- **최종 OOF Accuracy:** `0.995`
- **Train:** 1,200 images
- **Test:** 1,000 images
- **Final model:** `convnext_small.fb_in22k_ft_in1k_384`
- **Final input size:** `640 × 640`
- **Final strategy:** `P3_light640`, Stratified 5-Fold, light augmentation, TTA-Free, probability soft voting
- **Final submission SHA-256:**  
  `b778a86b529c90c4b70671f308378086dcd37a1dce59f2b38a55262eeb150640`

> 주의: `0.994299`는 **Public Macro F1**이며 "테스트 이미지 99.43%를 맞혔다"는 의미의 Accuracy가 아니다.
> Public test의 개별 정답은 공개되지 않으므로 정확한 test accuracy나 어떤 한 장이 맞고 틀렸는지는 알 수 없다.

### 프로젝트의 핵심 결론

이 프로젝트에서 가장 큰 성능 향상은 **더 복잡한 모델을 추가했을 때가 아니라,
모델이 보는 입력 정보를 덜 훼손하도록 전처리와 해상도를 다시 설계했을 때** 발생했다.

특히:

1. 384 입력에서는 미세 결함 정보가 손실될 가능성이 있었다.
2. 512/640으로 해상도를 높이자 Scratch ↔ Peeling 경계 성능이 개선됐다.
3. ConvNeXt + DeiT 이종 앙상블은 OOF에서는 좋아 보였지만 Public에서는 악화됐다.
4. 최종적으로 단순한 `ConvNeXt-Small + 640 + light augmentation + 5-Fold soft voting`이 가장 강했다.

---

# 1. Problem Definition

조선·해양 현장의 도장 표면 이미지를 다음 5개 클래스로 분류한다.

| Class | Train count |
|---|---:|
| 양품 | 400 |
| 도막떨어짐 | 200 |
| 스크래치 | 200 |
| 부풀음 | 200 |
| 이물질포함 | 200 |
| **Total** | **1,200** |

Test set은 1,000장이다.

주요 난점은 다음과 같았다.

### 1.1 Fine-grained defect

스크래치, 박리 경계, 작은 부풀음 등은 이미지 전체 크기에 비해 차지하는 면적이 작다.

따라서 지나친 축소는 분류에 필요한 국소 정보가 사라지는 원인이 될 수 있다.

### 1.2 Scratch ↔ Peeling ambiguity

실험 전반에서 가장 반복적으로 등장한 혼동은:

`스크래치 ↔ 도막떨어짐`

이었다.

두 클래스는 손상의 길이, 면적, 경계, 깊이, 박리 여부가 연속적인 형태를 보일 수 있어
fine-grained classification이 필요했다.

### 1.3 Small dataset

총 1,200장이기 때문에 모델 복잡도를 무작정 늘리는 것보다:

- pretrained backbone
- augmentation
- cross validation
- input representation
- ensemble variance reduction

이 더 중요하다고 판단했다.

---

# 2. Experimental Philosophy

전체 실험은 다음 순환 구조로 진행했다.

```mermaid
flowchart LR
    A[Baseline] --> B[가설]
    B --> C[통제 실험]
    C --> D[OOF / Public 비교]
    D --> E[오류 진단]
    E --> F[다음 가설]
    F --> C
```

핵심 원칙은:

- Public leaderboard 하나만 보고 튜닝하지 않는다.
- 한 번에 가능한 한 하나의 큰 변수를 바꾼다.
- OOF와 Public을 분리해서 본다.
- 실패한 실험도 기록한다.
- 모델을 추가하기 전에 데이터/전처리 문제를 먼저 의심한다.

---

# 3. Experiment Timeline

## Phase 1 — Early baselines

> 아래 EXP-01/02의 세부 수치는 Antigravity 초기 실험 로그 기준이다.

### EXP-01 — EfficientNet-B0 / 224

- Backbone: EfficientNet-B0
- Input: 224
- Loss: CrossEntropy
- OOF Macro F1: 약 `0.9620`

관찰:

- 미세 스크래치와 경계 정보가 작은 입력에서 충분히 보존되지 않는 것으로 판단했다.

### EXP-02 — Swin-Base / 384

- Input: 384
- OOF Macro F1: 약 `0.9810`

성능은 올라갔지만 데이터 크기 대비 모델 비용과 학습 효율 측면에서 최종 후보가 되지 못했다.

---

# 4. ConvNeXt Baseline Establishment

## EXP-03 — ConvNeXt-Small 384

채택한 주요 요소:

```text
LongestMaxSize
    ↓
Reflect Padding
    ↓
384 × 384
    ↓
ConvNeXt-Small
    ↓
SmoothFocalLoss
```

### Aspect ratio preserving resize

직접적인 강제 resize 대신:

```python
A.LongestMaxSize(max_size=384)
A.PadIfNeeded(
    min_height=384,
    min_width=384,
    border_mode=cv2.BORDER_REFLECT
)
```

를 사용했다.

목적은 defect의 기하학적 형태를 불필요하게 찌그러뜨리지 않는 것이었다.

> "형태를 100% 보존한다"거나 "padding noise를 0으로 만든다"는 식의 표현은 과도한 주장이다.
> 정확한 표현은 **종횡비 왜곡을 피하고 zero-padding보다 자연스러운 주변 패턴을 제공하려는 설계**다.

### SmoothFocalLoss

```text
gamma = 1.5
label smoothing = 0.05
```

쉬운 샘플의 gradient 영향은 줄이고,
어려운 경계 샘플에 상대적으로 더 집중하도록 설계했다.

이 단계에서 ConvNeXt-Small이 주력 backbone으로 자리 잡았다.

---

# 5. 5-Fold Ensemble

## EXP-04 — Elice deployment check

자가완결형 notebook이 실제 Elice 환경에서 동작하는지 우선 확인했다.

- 단일/축소 학습 구성
- Public: `0.983249`

이 실험의 의미는 최고 성능보다 **플랫폼 배포 파이프라인 검증**이었다.

---

## EXP-05 — Full Stratified 5-Fold

각 Fold를 독립적으로 학습한 뒤 test probability를 평균했다.

```text
Fold0 ─┐
Fold1 ─┤
Fold2 ─┼─ probability mean → argmax
Fold3 ─┤
Fold4 ─┘
```

- Epoch: 15 / Fold
- Optimizer: AdamW
- Scheduler: CosineAnnealingLR
- Public: `0.988965`

여기서 중요한 점은 Public score를 Accuracy처럼 해석하지 않는 것이다.

`0.988965`는 competition metric인 Macro F1이며
"1,000장 중 정확히 몇 장을 맞혔다"는 정보는 알 수 없다.

---

# 6. TTA Experiments

## EXP-06 — Weighted TTA

사용한 대표 조합:

```text
Original  : 0.60
HFlip     : 0.30
VFlip     : 0.05
Transpose : 0.05
```

해당 계열의 제출에서 Public:

`0.990877192982456`

을 기록했다.

다만 이후 실험에서 여러 TTA 조합을 다시 비교한 결과,
TTA 변경만으로는 안정적인 추가 개선이 확인되지 않았다.

따라서 최종 P3에서는 TTA를 제거했다.

### Lesson

TTA는 항상 성능을 높이는 무료 점수가 아니다.

특히 방향성/질감 정보가 중요한 defect image에서는
flip이나 transpose가 모델의 decision boundary를 오히려 흔들 수 있다.

---

# 7. Heterogeneous Ensemble Failure

## EXP-08 — ConvNeXt + DeiT-III

가설:

> CNN과 Transformer가 다른 representation을 학습하므로
> 서로의 오류를 보완할 수 있지 않을까?

사용 모델:

- ConvNeXt-Small
- DeiT-III Small 384

### OOF

Hybrid OOF Macro F1:

`0.9940`

ConvNeXt 단독보다 좋아 보였다.

### Public

그러나 실제 제출:

`0.9897382590123197`

로 하락했다.

### Test disagreement diagnostic

Conv-only와 Hybrid의 최종 label vector를 비교했을 때
**1,000장 중 5장만 변경**됐다.

```text
00280.jpg
00345.jpg
00379.jpg
00613.jpg
00822.jpg
```

그리고 5장 모두:

`스크래치 ↔ 도막떨어짐`

방향의 변화였다.

### 중요한 해석상의 주의

Public test의 개별 정답을 모르기 때문에:

- "995장은 모두 맞았다"
- "DeiT가 바꾼 5장은 모두 틀렸다"

라고 단정할 수는 없다.

정확히 말할 수 있는 것은:

> **Hybrid는 Conv-only 대비 test label을 단 5장 바꿨고,
> 그 5개가 모두 Scratch ↔ Peeling 경계였으며,
> 전체 Public Macro F1의 순효과는 음수였다.**

### Lesson

모델 다양성 자체가 목적이 되면 안 된다.

OOF 개선이 있어도:

- inference mismatch
- small-sample noise
- decision boundary transfer
- validation overfitting

등으로 Public에서는 나빠질 수 있다.

---

# 8. Data-Centric Redesign

## EXP_PREPROC_V1

Hybrid 실패 뒤 architecture를 더 늘리는 대신
입력 representation을 다시 검토했다.

핵심 질문:

> **"모델이 필요한 정보를 학습하지 못하는 것이 아니라,
> 우리가 384로 축소하면서 이미 정보를 버리고 있는 것 아닐까?"**

---

# 9. Controlled Preprocessing Experiments

| ID | Resolution | Augmentation |
|---|---:|---|
| P0_current384 | 384 | 기존 strong |
| P1_light384 | 384 | light |
| P2_light512 | 512 | light |
| P3_light640 | 640 | light |

Light augmentation:

```text
HorizontalFlip
+
mild RandomBrightnessContrast
```

Strong augmentation에서 사용하던:

- VFlip
- Rotate90
- RGBShift
- Noise
- CoarseDropout

등을 제거했다.

---

## 9.1 Fold-0 Pilot

기록된 pilot 결과:

| Config | Fold0 Macro F1 | Scratch↔Peel |
|---|---:|---:|
| P0_current384 | 0.994999 | 1 |
| P1_light384 | 0.994999 | 1 |
| P2_light512 | 0.996273 | 0 |
| P3_light640 | 1.000000 | 0 |

### Corrected interpretation

초기 보고서에서는:

> P0 → P1에서 augmentation을 가볍게 한 것만으로 F1이 개선됐다

고 표현했지만 Fold0 Macro F1은 실제로 둘 다 `0.994999`였다.

따라서 Fold0만 놓고 보면:

**light augmentation 단독 개선은 입증되지 않았다.**

반면 512/640으로 해상도를 올렸을 때는 명확한 개선 신호가 있었다.

이 결과 때문에 최종적으로
**"augmentation보다 resolution/input information preservation이 더 중요한 축"**
이라는 가설이 강해졌다.

---

# 10. Full 5-Fold Resolution Test

공식 handoff 기준:

### P2_light512

- pooled OOF Macro F1: `0.994246`
- Scratch ↔ Peel errors: `5`

### P3_light640

- pooled OOF Macro F1: `0.994753`
- Accuracy: `0.995`
- Scratch ↔ Peel errors: `3`
- Fold F1 std: `0.005123`

P3가 근소하지만 최종적으로 더 좋았다.

---

# 11. Final Champion

## P3_light640

```text
Backbone
ConvNeXt-Small

Input
640 × 640

Train augmentation
HorizontalFlip
Mild Brightness / Contrast

Validation/Test
LongestMaxSize + Reflect Padding
Normalization

Loss
SmoothFocalLoss

Optimizer
AdamW

Scheduler
CosineAnnealingLR

CV
Stratified 5-Fold

Test TTA
None

Final prediction
5-Fold probability soft voting
```

### Final result

- OOF Macro F1: `0.994753`
- Public Macro F1: `0.994299032784622`

OOF와 Public이 비교적 가깝다는 점은
train/validation과 Public 환경 간 큰 붕괴가 없었다는 긍정적 신호로 해석했다.

다만 이것을 "과적합이 0"이라고 표현할 수는 없다.

---

# 12. Troubleshooting & Failure Log

이 프로젝트에서 실제로 가장 배울 가치가 컸던 부분이다.

---

## T01. Stale `submission.csv`를 다시 제출한 문제

### Symptom

새 모델을 실험했는데 Public score가 계속:

`0.989738...`

로 동일하게 나왔다.

### Root cause

작업 폴더에 남아 있던 Hybrid 버전의 `submission.csv`가
새 inference 결과로 덮어써지지 않은 상태에서 다시 제출됐다.

### Fix

최종 generation 단계에서:

1. 기존 `submission.csv` backup
2. 새 파일 overwrite
3. SHA-256 비교
4. old/new changed-label count 확인

을 추가했다.

### Lesson

ML competition에서는 model code뿐 아니라
**artifact provenance**도 모델 성능의 일부다.

파일명이 같다는 이유로 동일한 실험 산출물이라고 가정하면 안 된다.

---

## T02. Checkpoint auto-discovery가 서로 다른 실험을 섞음

### Symptom

Grad-CAM audit에서 자동 checkpoint 탐색을 사용했더니:

```text
Fold0 → pilot/P0_current384/fold0.pt
Fold1~4 → full5/P2_light512/fold*.pt
```

처럼 서로 다른 experiment의 모델이 한 세트로 선택됐다.

결과적으로 OOF prediction과 재추론 prediction이 서로 모순됐다.

### Root cause

recursive search 후 filename/fold 번호만 보고
"complete 5-fold set"을 구성하려 했기 때문이다.

### Fix

최종 champion checkpoint를 명시적으로 고정했다.

```text
experiments/
└── EXP_PREPROC_V1/
    └── checkpoints/
        └── full5/
            └── P3_light640/
                ├── fold0.pt
                ├── fold1.pt
                ├── fold2.pt
                ├── fold3.pt
                └── fold4.pt
```

또 checkpoint 내부 metadata:

- experiment
- fold
- img_size
- model_name

를 검증하는 방식으로 변경했다.

### Lesson

Checkpoint discovery는 **파일명보다 provenance metadata**가 중요하다.

---

## T03. `fivefold_predictions.csv`의 2,400행을 Train duplicate로 오해

### Symptom

OOF prediction CSV:

```text
rows = 2400
unique filepath = 1200
```

을 보고 처음에는 데이터가 2배 중복된 것으로 의심했다.

### What actually mattered

전처리 실험 notebook은 여러 promoted experiment의 OOF prediction을:

```python
pd.concat(five_preds, ignore_index=True)
```

로 하나의 `fivefold_predictions.csv`에 합치는 구조였다.

따라서 분석할 때 반드시:

```python
df[df["experiment"] == "P3_light640"]
```

처럼 experiment를 먼저 필터링해야 한다.

### Lesson

**prediction table의 row 수 ≠ training sample 수**

실험 레지스트리형 CSV에서는 `experiment`, `fold`, `seed` 등의
identity column을 항상 먼저 확인해야 한다.

---

## T04. OOF metric discrepancy

### Symptom

공식 handoff:

```text
P3 OOF Macro F1 = 0.994753
Scratch↔Peel = 3
```

과 후속 audit에서 계산한 값이 다르게 나왔다.

### Causes encountered

후속 분석 과정에서 두 문제가 섞였다.

1. aggregate prediction CSV를 P3 단일 OOF처럼 읽은 문제
2. exact P3 validation preprocessing과 다른 transform을 사용한 문제

즉 metric mismatch를 바로 "checkpoint가 잘못됐다"거나
"공식 결과가 틀렸다"고 결론 내릴 수 없었다.

### Lesson

모델 재현 검증은 반드시 다음 4가지를 동시에 고정해야 한다.

```text
checkpoint
+
sample list
+
preprocessing
+
fold assignment
```

---

## T05. Grad-CAM diagnostic의 첫 번째 실패

### Goal

최종 P3가 왜 틀리는지:

> "결함 위치를 못 찾는가?"
> vs
> "결함은 찾지만 클래스를 잘못 해석하는가?"

를 시각적으로 확인하려 했다.

### First failure

앞서 설명한 checkpoint auto-discovery 오류 때문에
처음 생성된 CAM은 신뢰할 수 없었다.

OOF에서는 틀렸다고 기록된 이미지가
로드한 모델에서는 높은 confidence로 정답을 맞히는 등의 모순이 발생했다.

### Resolution

P3 checkpoint 경로를 직접 고정한 뒤 다시 분석했다.

---

## T06. Grad-CAM exact preprocessing mismatch

이 부분은 GitHub 기록에서 반드시 남겨야 한다.

후속 GPT audit 셀 중 하나에서는 이미지 입력을:

```python
Resize((640, 640))
```

로 직접 정사각형 resize했다.

하지만 실제 P3 validation/test pipeline은:

```text
LongestMaxSize(640)
+
Reflect Padding to 640×640
```

이다.

따라서 그 Grad-CAM에서 관찰한:

- small defect vs global normal signal
- Scratch/Peel localization pattern

은 **흥미로운 탐색적 가설**이지만,
최종 champion의 정확한 inference pipeline을 100% 재현한 설명으로 간주하면 안 된다.

### Correct next step

Grad-CAM을 다시 수행하려면 반드시:

```python
build_transform(640, "light", train=False)
```

와 동일한 validation preprocessing을 사용해야 한다.

### Lesson

Explainability도 prediction과 마찬가지로
**preprocessing provenance가 맞아야 의미가 있다.**

---

# 13. Grad-CAM에서 얻은 탐색적 가설

> 아래는 정확한 P3 preprocessing으로 재검증이 필요한 exploratory observation이다.

대표 오류 사례를 봤을 때 두 가지 패턴이 관찰됐다.

### Pattern A — Scratch ↔ Peeling

모델이 실제 defect 위치를 보고 있으면서도
Scratch와 Peeling을 다르게 해석하는 사례가 있었다.

가능한 병목:

- local texture
- boundary shape
- damage width
- linearity
- peeled area

즉 localization보다 fine-grained class boundary의 문제일 가능성이 있다.

### Pattern B — Small defect → Good

작은 Scratch/Blister에서는 defect feature가 존재하더라도
넓은 정상 표면의 global signal에 밀리는 듯한 패턴이 관찰됐다.

이 때문에 다음 가설로:

**Global + Local multi-scale inference**

를 고려했다.

---

# 14. Multi-scale / Local Crop Attempt

시간이 거의 남지 않은 상태에서
새 학습 없이 기존 P3 checkpoint를 그대로 사용해:

```text
Global 640
+
90% center crop
+
80% center crop
```

probability를 blending하는 inference-only 실험을 시도했다.

---

## T07. CUDA allocator / NVML error

첫 구현에서는:

```python
batch = torch.cat([x90, x80], dim=0)
```

를 사용했다.

원래 `BATCH_SIZE=16`이었기 때문에 실제 forward에는:

```text
16 × 2 views = 32 images
```

의 640px tensor가 동시에 들어갔다.

그 결과:

```text
RuntimeError:
NVML_SUCCESS == r INTERNAL ASSERT FAILED
CUDACachingAllocator
```

가 발생했다.

### Fix prepared

안전 버전에서는:

```text
batch size: 16 → 4
two views simultaneous → sequential
FP16 autocast
num_workers = 0
pin_memory = False
fold마다 empty_cache()
```

로 수정했다.

### Final decision

deadline 때문에 실험을 최종 제출에 반영하지 않았다.

**최종 submission은 multi-scale을 전혀 사용하지 않는다.**

이 점은 "실패"라기보다:

> **실험 아이디어는 있었지만 충분히 검증되지 않았으므로 채택하지 않은 것**

으로 기록한다.

---

# 15. Elice Runbox Reproducibility

실험 과정에서는 로컬 경로:

```text
/home/elicer/unzipped_data
```

가 사용된 흔적이 있었다.

이 경로를 그대로 제출 notebook에 남기면
다른 Runbox에서 재현되지 않을 수 있다.

최종 제출용 notebook에서는 Elice Runbox dataset mount:

```text
/mnt/elice/dataset
```

을 기준으로 사용하도록 변경했다.

그리고 학습을 시작하기 전에:

```text
Train = 1200
Test = 1000

Good = 400
Peeling = 200
Scratch = 200
Blister = 200
Foreign Material = 200
```

을 assert하도록 했다.

### Lesson

"데이터를 찾았다"가 아니라
**"의도한 데이터셋을 찾았다는 것을 검증했다"**가 중요하다.

---

# 16. Final Artifact Validation

최종 `submission.csv`:

```text
rows = 1000
columns = [filename, label]
missing = 0
```

Final SHA-256:

```text
b778a86b529c90c4b70671f308378086dcd37a1dce59f2b38a55262eeb150640
```

클래스 예측 분포:

| Predicted class | Count |
|---|---:|
| 스크래치 | 357 |
| 도막떨어짐 | 315 |
| 양품 | 161 |
| 부풀음 | 88 |
| 이물질포함 | 79 |

이 분포는 **model prediction distribution**이며
실제 test label distribution을 의미하지 않는다.

---

# 17. What Actually Moved the Score?

실험 전체를 정리하면 다음과 같다.

## High-value

### 1. Stronger backbone

EfficientNet/Swin 계열 초기 실험에서
ConvNeXt-Small로 이동하며 큰 개선.

### 2. 5-Fold ensemble

작은 데이터셋의 prediction variance 감소.

### 3. Input resolution

384 → 512/640에서 가장 의미 있는 후반 개선 신호.

### 4. Controlled preprocessing

architecture를 더 쌓는 대신
입력 representation을 직접 통제해서 비교한 것이 최종 개선으로 연결됐다.

---

## Low / negative value

### Excessive TTA tuning

추가 개선이 제한적이었다.

### Heterogeneous ensemble

OOF는 좋아졌지만 Public은 악화됐다.

### Unverified complexity

검증되지 않은 local crop/multi-scale은 deadline 때문에 최종 모델에 넣지 않았다.

---

# 18. Key Engineering Lessons

## Lesson 1 — "모델이 약하다"는 가설을 너무 빨리 세우지 않는다

후반부의 가장 큰 개선은 model architecture 교체가 아니라
**input resolution**에서 나왔다.

---

## Lesson 2 — OOF improvement is not enough

Hybrid:

```text
OOF ↑
Public ↓
```

라는 결과가 실제로 발생했다.

따라서 OOF는 필수지만
OOF 하나만으로 모든 일반화를 보장하지 않는다.

---

## Lesson 3 — Pipeline consistency matters

다음 중 하나라도 바뀌면 사실상 다른 모델이다.

```text
weights
preprocessing
fold
TTA
temperature
class order
```

---

## Lesson 4 — Artifact management is ML engineering

잘못된 `submission.csv` 하나가
좋은 모델 전체를 무효화할 수 있다.

SHA, backup, provenance 확인은
사소한 부가 기능이 아니라 final pipeline의 일부다.

---

## Lesson 5 — Explainability also requires reproducibility

Grad-CAM도 inference preprocessing이 다르면
champion model의 실제 decision을 설명한다고 볼 수 없다.

---

## Lesson 6 — Stop criteria are important

deadline 직전의 multi-scale 실험은
가능성이 있었지만 검증되지 않았다.

"좋아 보인다"는 이유로 넣지 않고
검증된 P3를 그대로 제출한 판단이 중요했다.

---

# 19. Remaining Limitations

### 1. Scratch ↔ Peeling label boundary

여전히 가장 어려운 class pair다.

향후에는:

- label audit
- expert review
- defect area crop
- patch-level classifier

등으로 검증할 수 있다.

### 2. Explainability audit needs exact rerun

Grad-CAM은 정확한 P3 preprocessing으로 다시 수행해야
최종 모델 해석 자료로 사용할 수 있다.

### 3. Strict environment reproducibility

GitHub 공개 시 추가로 남기면 좋은 것:

- exact Python version
- PyTorch version
- timm version
- albumentations version
- CUDA version
- GPU type
- `requirements.txt` 또는 `environment.yml`

현재 notebook은 package 자동 설치가 가능하지만
버전을 완전히 pin한 strict reproduction은 별도 작업이 필요하다.

### 4. Pretrained weight dependency

`timm.create_model(..., pretrained=True)`는
pretrained weight 접근이 필요할 수 있다.

완전한 offline reproduction을 원한다면
pretrained initialization provenance도 별도 관리해야 한다.

### 5. Public score reproduction

Public Macro F1은 Elice가 보유한 test ground truth가 있어야 계산된다.

따라서 GitHub에서 재현 가능한 것은:

```text
training
OOF
test prediction
submission.csv
```

까지이며,

`0.994299032784622`

라는 Public score 자체는 Elice evaluator에서 검증된 외부 결과다.

---

# 20. Recommended GitHub Structure

```text
ship-paint-defect-classification/
│
├── README.md
├── requirements.txt
│
├── notebooks/
│   └── code.ipynb
│
├── docs/
│   ├── FINAL_EXPERIMENT_REPORT.md
│   └── TROUBLESHOOTING.md
│
├── artifacts/
│   ├── final_submission_sha256.txt
│   └── experiment_summary.csv
│
└── images/
    └── gradcam/
```

대용량 checkpoint는 repository에 직접 넣기보다:

- Git LFS
- GitHub Release
- external artifact storage

등을 사용하는 것이 적절하다.

---

# 21. Final Experiment Table

| Stage | Model / Strategy | Local evidence | Public | Decision |
|---|---|---:|---:|---|
| EXP-01 | EfficientNet-B0 224 | ~0.9620 | - | Stop |
| EXP-02 | Swin-Base 384 | ~0.9810 | - | Stop |
| EXP-03 | ConvNeXt-Small 384 | ~0.9935 | - | Promote |
| EXP-04 | Elice deployment check | ~0.984 | 0.983249 | Pipeline validated |
| EXP-05 | ConvNeXt 5-Fold | ~0.992 | 0.988965 | Promote |
| EXP-06 | 384 + weighted TTA family | ~0.994 | 0.990877 | 384 champion |
| EXP-07 | TTA ablation | no robust gain | no gain | Stop TTA tuning |
| EXP-08 | ConvNeXt + DeiT | 0.9940 | 0.989738 | Reject hybrid |
| P2 | 512 + light | 0.994246 | - | Runner-up |
| **P3** | **640 + light, TTA-Free** | **0.994753** | **0.994299** | **FINAL** |
| Local multi-scale | inference-only attempt | incomplete | not submitted | Not adopted |

---

# 22. One-sentence Conclusion

> **이 프로젝트의 최종 성능 향상은 모델을 계속 복잡하게 만든 결과가 아니라,
> 실패한 앙상블과 TTA를 분석한 뒤 입력 해상도와 전처리라는 더 근본적인 병목으로 돌아간 결과였다.**
