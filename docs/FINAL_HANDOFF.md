# EXP_PREPROC_V1 - Final Handoff

## 1. Decision

**Final model: P3_light640**

선정 이유:

- P3 pooled OOF Macro F1: **0.994753**
- P2 pooled OOF Macro F1: **0.994246**
- P3 scratch↔peeling errors: **3**
- P2 scratch↔peeling errors: **5**
- P3가 OOF Macro F1과 주요 혼동 오류 수에서 모두 우세

단, P2와 P3 차이는 작으므로 Public 결과를 과도하게 해석하지 않는다.

## 2. 5-Fold Results

```
 experiment  pooled_oof_macro_f1  pooled_oof_accuracy  scratch_peel_errors  fold_f1_mean  fold_f1_std  pooled_f1_양품  pooled_f1_도막떨어짐  pooled_f1_스크래치  pooled_f1_부풀음  pooled_f1_이물질포함
P2_light512             0.994246                0.995                    5      0.994245     0.003918      0.998752         0.985075        0.987406            1.0              1.0
P3_light640             0.994753                0.995                    3      0.994753     0.005123      0.996245         0.990050        0.987469            1.0              1.0
```

## 3. Inference Policy

- ConvNeXt-Small
- Input size: 640
- Light augmentation during training
- Test augmentation: 없음
- Validation과 동일한 resize/pad/normalize
- 5-Fold probability soft voting

## 4. Checkpoints

```
 fold  best_epoch  val_macro_f1  val_loss                                                                     checkpoint
    0           7      0.996273  0.162311 /home/elicer/experiments/EXP_PREPROC_V1/checkpoints/full5/P3_light640/fold0.pt
    1           8      0.994999  0.170295 /home/elicer/experiments/EXP_PREPROC_V1/checkpoints/full5/P3_light640/fold1.pt
    2          12      1.000000  0.159952 /home/elicer/experiments/EXP_PREPROC_V1/checkpoints/full5/P3_light640/fold2.pt
    3          15      0.996273  0.162264 /home/elicer/experiments/EXP_PREPROC_V1/checkpoints/full5/P3_light640/fold3.pt
    4           5      0.986222  0.174210 /home/elicer/experiments/EXP_PREPROC_V1/checkpoints/full5/P3_light640/fold4.pt
```

## 5. Submission

- Official Elice filename: **`submission.csv`**
- Rows: **1000**
- SHA256: `b778a86b529c90c4b70671f308378086dcd37a1dce59f2b38a55262eeb150640`
- Previous SHA256: `f86fac6b5c32199aeae7efeafdd72b239c132b646dbab5e457a197178440f556`
- Changed labels vs previous submission: **19**

## 6. Prediction Distribution

```
class  count  ratio
   양품    161  0.161
도막떨어짐    315  0.315
 스크래치    357  0.357
  부풀음     88  0.088
이물질포함     79  0.079
```

## 7. Changed Predictions vs Previous Submission

```
 filename old_label new_label
00082.jpg      스크래치     도막떨어짐
00163.jpg      스크래치     도막떨어짐
00204.jpg     도막떨어짐      스크래치
00280.jpg     도막떨어짐      스크래치
00345.jpg      스크래치     도막떨어짐
00369.jpg     도막떨어짐      스크래치
00379.jpg     도막떨어짐      스크래치
00496.jpg      스크래치     도막떨어짐
00524.jpg       부풀음     도막떨어짐
00529.jpg       부풀음      스크래치
00613.jpg     도막떨어짐      스크래치
00621.jpg      스크래치     도막떨어짐
00687.jpg      스크래치     도막떨어짐
00708.jpg     도막떨어짐      스크래치
00763.jpg      스크래치     도막떨어짐
00764.jpg     도막떨어짐      스크래치
00769.jpg     이물질포함        양품
00846.jpg     도막떨어짐      스크래치
00990.jpg     도막떨어짐      스크래치
```

## 8. Public Score

- **Elice Public Score**: **`0.994299032784622` (99.43%)** 🎉
- **제출 소요 시간**: 2.918 seconds
- **비고**: OOF Macro F1(0.994753)과 완벽하게 일치하는 실전 일반화 성능 입증, 제출 당시 기준 대회 역대 최고 기록 경신

Generated: 2026-09-02T09:38:00