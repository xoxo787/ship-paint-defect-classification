# Troubleshooting & Lessons Learned

이 문서는 선박 도장 결함 분류 프로젝트에서 실제로 발생한 문제와 해결 과정을
GitHub issue / engineering log 형태로 정리한 문서다.

---

## 1. Stale submission.csv

**증상**
- 새 실험을 했는데 Public score가 Hybrid 점수 `0.989738...`로 반복됨.

**원인**
- 이전 Hybrid `submission.csv`가 작업 폴더에 남아 있었고 새 결과가 제대로 overwrite되지 않음.

**해결**
- 기존 파일 backup
- overwrite
- SHA-256 출력
- old/new changed labels 비교

**최종 CSV SHA**
`b778a86b529c90c4b70671f308378086dcd37a1dce59f2b38a55262eeb150640`

**교훈**
- 모델뿐 아니라 artifact provenance를 관리해야 한다.

---

## 2. Checkpoint auto-discovery contamination

**증상**
- Grad-CAM 결과가 OOF prediction과 모순됨.

**원인**
- recursive checkpoint 탐색이:
  - P0 pilot fold0
  - P2 full5 fold1~4
  를 하나의 5-Fold set처럼 섞음.

**해결**
- P3 checkpoint directory를 explicit하게 고정.
- checkpoint metadata 검증.

**교훈**
- filename/fold 번호만으로 모델 lineage를 판정하지 않는다.

---

## 3. 2400 OOF rows vs 1200 images

**증상**
- `fivefold_predictions.csv`는 2400행, unique filepath는 1200.

**초기 오해**
- Train duplicate 가능성을 의심.

**실제 분석 포인트**
- 실험 notebook이 여러 promoted experiment의 prediction을 concat하는 구조.
- 분석 시 `experiment == "P3_light640"` filtering 필요.

**교훈**
- 실험 aggregate table을 단일 run output으로 착각하지 않는다.

---

## 4. OOF metric mismatch

**증상**
- official handoff OOF와 후속 재계산 값이 다름.

**원인 후보가 실제로 발견됨**
1. aggregate prediction CSV filter 누락
2. preprocessing mismatch

**교훈**
- checkpoint, preprocessing, fold, samples를 모두 고정해야 재현 검증이다.

---

## 5. Grad-CAM preprocessing mismatch

**증상**
- exact P3 weight를 사용했지만 audit cell이 `Resize((640,640))` 사용.

**실제 P3**
- `LongestMaxSize(640)`
- `Reflect Padding`
- Normalize

**판정**
- 생성된 CAM은 hypothesis-generating 수준.
- 최종 champion 설명 자료로는 exact transform rerun 필요.

**교훈**
- Explainability pipeline도 inference pipeline과 같아야 한다.

---

## 6. CUDA NVML / CUDACachingAllocator error

**상황**
- inference-only local crop experiment.
- 90% crop + 80% crop을 한 batch에 concat.

**문제 코드 개념**
```python
batch = torch.cat([x90, x80], dim=0)
```

Batch size 16이 사실상 32개의 640px image forward가 됨.

**에러**
`NVML_SUCCESS == r INTERNAL ASSERT FAILED ... CUDACachingAllocator`

**수정**
- batch 4
- views sequential
- FP16 autocast
- num_workers=0
- pin_memory=False
- fold마다 `torch.cuda.empty_cache()`

**최종 판단**
- deadline으로 실험 미채택.
- final model에는 영향 없음.

---

## 7. Local path dependency

**문제**
- 실험 중 `/home/elicer/unzipped_data` 같은 개인 작업 경로 사용.

**해결**
- 최종 notebook은 `/mnt/elice/dataset` 기준.
- Train/Test counts와 class counts assert.

**교훈**
- reproducible notebook은 path discovery보다 dataset identity validation이 중요하다.

---

## 8. Public score interpretation

**잘못된 표현**
- Public 0.994299 = 99.43% accuracy
- 1000장 중 몇 장 정답

**정확한 표현**
- competition metric인 Public Macro F1 = 0.994299.
- test labels가 없으므로 test accuracy와 per-image correctness는 알 수 없음.

---

## 9. Hybrid disagreement interpretation

**관찰**
- Conv-only와 Hybrid가 다른 label을 낸 test image는 5장.
- 모두 Scratch ↔ Peeling.

**말할 수 있는 것**
- 5개의 변경과 전체 Public score 하락 사이에 net negative association이 존재.

**말할 수 없는 것**
- 5장이 모두 오답이었다.
- 나머지 995장이 모두 정답이었다.

---

## 10. Final safe submission checklist

- [ ] Final model = P3_light640
- [ ] Input = 640
- [ ] Validation/Test transform identical
- [ ] TTA disabled
- [ ] 5 P3 checkpoints only
- [ ] Test rows = 1000
- [ ] Columns = filename, label
- [ ] Missing = 0
- [ ] SHA-256 checked
- [ ] stale submission backed up
- [ ] Elice Runbox dataset path verified
