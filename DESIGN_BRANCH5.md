# LAIN_3branch_5 — Text↔Image Fusion (이미지 통합)

작성: 2026-06-20 (Opus 4.8 + grappler@postech)
기반: `LAIN_3branch_4` (T3 분화 텍스트) → 그 위에 이미지-텍스트 융합 레이어.
관련: [DESIGN_T123.md](DESIGN_T123.md), branch4의 [T123_DECISIONS.md](T123_DECISIONS.md)

---

## 0. 한 줄 요약

branch4는 텍스트 3-aspect를 인코딩 후 **mean으로 합쳐 한 번 매칭**했다. branch5는 그
3-aspect를 **분화한 채로 매칭 단계까지 끌고 가서**, HO pair의 시각 피처와 (1) 이미지-조건부
gate로 결합하고, (2) 박스 기하 정보를 aspect와 직접 매칭한다. 미팅의 세 아이디어(통신/기하
매칭/관계특화 앙상블)를 한 구조로 통합.

---

## 1. 미팅 3 아이디어 → 구현 매핑

| 아이디어 | branch5 구현 | 플래그 |
|---|---|---|
| **1. Cross-branch 통신** | HO pair 시각 피처 `global_feat`로 3 aspect 가중치를 **이미지가 결정**(image-conditioned gate) | `--fuse xgate` |
| **2. 기하 ↔ LLM 매칭** | h/o/union 박스 → 11-d 기하벡터 → MLP 임베딩 → **contact·spatial aspect와 매칭** 항 추가 | `--geom` |
| **3. 관계특화 앙상블** | aspect별 logit을 따로 계산해 결합 = **3-aspect 앙상블** (mean 또는 image-gate 가중) | `--fuse mean`/`xgate` |

> 통찰: 모듈 1·3은 같은 메커니즘 — "aspect별 logit을 따로 구한 뒤 결합". 결합 가중치가
> 이미지 조건부면 모듈 1, 균등(평균)이면 모듈 3의 기본형.

---

## 2. 매칭 단계 재구성 (핵심)

branch4: `text = mean(3 aspect)` → `logits = global_feat · text`  (한 번)
branch5(fuse): aspect를 분화 유지 →
```
logits_a = global_feat · aspect_a      # a ∈ {pose, contact, spatial}, [A, P, C]
w        = softmax(img_gate(global_feat))   # [P, A]  (xgate)  /  1/A (mean)
logits   = Σ_a w_a · logits_a               # [P, C]
# module 2 (--geom):
geo      = geom_enc(boxes geometry)         # [P, D]
logits  += geom_scale · mean_a∈{contact,spatial}( geo · aspect_a )
```
- `logits = mean(global·aspect_a) = global·mean(aspect_a)` (내적 선형) → **fuse=mean은
  branch4 mean과 사실상 동치**(정규화 차이만), 깨끗한 baseline.
- **img_gate / geom_enc 둘 다 zero-init** → 학습 시작점이 mean 앙상블과 동일(= branch4),
  이후 이미지/기하 신호를 학습. 안전한 출발.
- 모든 변경은 **매칭 직전**에서만 일어남: DETR·CLIP 이미지 인코더·HO 토큰·loss 등 **LAIN
  내부 경로는 그대로**. `--fuse none`이면 branch4와 100% 동일.

기하벡터(11-d, **스케일 불변**): `props['boxes']`는 DETR PostProcess 출력이라
**xyxy 절대 픽셀**이므로, 이미지 크기 의존을 없애려고 상대 피처만 사용 —
human-크기 정규화 offset(dx,dy)·거리, log 크기비(ow/hw, oh/hh), log 종횡비(h, o),
IoU, overlap 비율(inter/ah, inter/ao), log 면적비. 모두 clamp로 finite 보장.
aspect 순서 = [pose, contact, spatial] → 기하는 contact·spatial aspect에 매칭.

> ⚠️ 수정 이력: 초기 구현은 박스를 정규화 cxcywh로 **오인**(실제는 xyxy 픽셀)했고
> 이미지 크기에 의존했음 → xyxy 해석 + 스케일 불변 상대 피처로 교정. (안정성 점검에서 발견)

---

## 3. 코드 변경 (branch4 대비)

| 파일 | 변경 |
|---|---|
| `utils/args.py` | `--fuse {none,mean,xgate}`, `--geom` 추가 |
| `models/LAIN.py` | `_geom_feature`, `_fuse_logits` 메서드 추가 / `compute_sim_scores`: fuse면 raw aspect 유지 + per-pair `_fuse_logits` / `build_detector`: `img_gate`·`geom_enc`·`geom_scale` 생성(zero-init), `detector.fuse` 설정 |
| 신규 | `scripts/check_fuse.py`(단위테스트), `scripts/check_build_branch5.py`(빌드체크), `scripts/training/run_branch5.sh` |

학습 파라미터(img_gate 132K / geom_enc 68K / geom_scale 1)는 detector에 붙어 main.py
param group-2(lr_head)에 자동 포함 — main.py 수정 불필요.

---

## 4. 검증 상태

- ✅ **fusion 단위테스트**(`check_fuse.py`, CPU): mean/xgate×geom 전부 shape [P,C]·finite,
  **xgate zero-init == mean 앙상블**, A=1 fallback, **img_gate·geom gradient 흐름** 확인.
- ✅ **빌드 체크**(`check_build_branch5.py`, CPU): T3+xgate+geom 빌드, 세 모듈 생성·trainable·
  optimizer group-2 포함 확인.
- ✅ **안정성 점검**: 퇴화 박스(영-면적/동일/전체이미지) → 출력 finite(NaN 안전),
  **기하 스케일 불변**(박스×2 → 동일 피처) 확인. geom_scale=0·img_gate zero-init →
  init 시 branch5 == mean 앙상블(안정적 출발). `--fuse none` == branch4.
- ⏳ **GPU end-to-end 학습 스모크**: 현재 GPU 전부 사용 중(branch4 스윕+타 작업)이라 보류.
  한 레인이 비면 `bash scripts/training/run_branch5.sh 66 <gpu> xgate 1`로 ~5분 확인 예정.

---

## 5. 실행 / 비교 설계

```bash
cd /home/ht/masterdegree/LAIN_3branch_5; conda activate lain
# run_branch5.sh <SEED> <GPU> [FUSE] [GEOM]
bash scripts/training/run_branch5.sh 66 0 none 0   # = branch4 baseline (T3-mean 경로)
bash scripts/training/run_branch5.sh 66 0 xgate 0  # 모듈1: image-conditioned gate
bash scripts/training/run_branch5.sh 66 0 xgate 1  # 모듈1+2: + geometry
```
- wandb: project `LAIN`, group **`LAIN_3branch_5`**, run명 = output-dir.

**Ablation (baseline = branch4 = T3-mean):**
- `+xgate` : 이미지가 aspect를 고르게 하면 오르나 (모듈1)
- `+geom`  : 기하 매칭 추가 기여 (모듈2)
- 각각 끄고 켜서 모듈별 기여 분리. 시드 0/42/66 평균±std.

⚠️ branch5는 파라미터·구조를 추가하는 **아키텍처 기여**라, baseline은 원본 LAIN이 아니라
**branch4(T3-mean)**. "텍스트 효과"(branch4)와 "이미지 통합"(branch5)은 별개 claim.

---

## 6. 향후 (모듈 3 심화)

지금 앙상블은 **같은 `global_feat`**을 3 aspect 텍스트와 비교. 다음 단계: aspect별로 **다른
시각 영역**을 뽑아(pose→human 영역, contact→겹침 영역, spatial→union 영역) 각자 매칭 →
진짜 "관계특화 앙상블". `_fuse_logits`의 per-aspect 구조가 그 훅 포인트.
