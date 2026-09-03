# Models Directory & Weights Management

이 디렉토리는 모델 체크포인트 가중치(`.pt`), OOF 예측 캐시(`.npy`), 그리고 모델 아티팩트를 보존하는 공간입니다.

## ⚠️ GitHub 업로드 정책 (.gitignore)
- GitHub의 단일 파일 크기 제한(100MB)과 저장소 용량 권장 사항에 따라, 대용량 가중치 파일(`*.pt`, `*.pth`)은 Git 추적에서 제외되어 있습니다.
- 대용량 가중치는 **Git LFS (Large File Storage)** 또는 **GitHub Releases**를 통해 배포/공유하는 것을 권장합니다.

## 로컬에 보관된 가중치 목록 (EXP-03 / EXP-05 계열)
- `convnext_small_384_fold0.pt` ~ `fold4.pt` (각 ~198MB): ConvNeXt-Small 384 Stratified 5-Fold 가중치
- `convnext_small_384_oof.npy` (48KB): ConvNeXt 384 OOF 예측 확률 행렬
- `efficientnet_b0_fold0.pt` ~ `fold2.pt` (각 ~16MB): 초기 베이스라인 가중치
- `swin_base_384_fold0.pt` (~348MB): Swin Transformer 베이스라인 가중치

## 최종 챔피언 가중치 (P3_light640)
- 최종 대회 우승 모델인 `P3_light640` (640x640 Native) 5-Fold 가중치는 엘리스 GPU 런박스 클러스터에서 학습 및 검증되었으며, `notebooks/01_champion_p3_light640.ipynb`를 실행하여 100% 동일하게 재학습 및 생성할 수 있습니다.
