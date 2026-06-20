# LAIN_3branch_4 — T1/T2/T3 텍스트 풍부도 실험 (clean redo)

작성: 2026-06 (Opus 4.8 + grappler@postech)
기반: `OreoChocolate/LAIN` (CVPR2025) fresh clone. 원본 코드 + 가드된 추가만.

---

## 0. 한 줄 요약

원본 LAIN 위에서, 동사(117) zero-shot(unseen_verb) classname 텍스트를 세 가지로 바꿔
비교한다. **T1 = 원본 baseline(바이트 동일)**, **T2 = pose/contact/spatial 3설명을 한
문장에 모두 붙임(단일 브랜치)**, **T3 = 3설명을 따로 인코딩해 학습되는 비율(gate)로
결합(분화)**. T2 vs T3 가 "모두 합치기 vs 분화"의 순수 차이를 가른다.

---

## 1. 세 변형 (명명)

| 변형 | 의미 | classname (verb=ride 예) | 브랜치 | 학습 결합 |
|---|---|---|---|---|
| **T1** | baseline (= 원본 LAIN) | `a photo of a person is riding the object` | 1 | — |
| **T2** | 모두 붙임 (single sentence) | `...riding the object. Pose: seated astride, upright. Contact: legs grip, hands hold the object. Spatial: person mounted on top of the object.` | 1 | — |
| **T3** | 분화 (differentiated) | pose / contact / spatial 3문장을 각각 따로 | 3 | **gate (학습)** |

- T3 의 3문장(각 117개 → 총 351개)은 **하나의 PromptLearner 로 1회 배치 인코딩**
  (3회 따로 인코딩·grad checkpointing 없음 → 빠름). 인코딩 후 클래스별로 **학습되는
  softmax gate** 로 비율 가중합 (zero-init → 시작은 균등 1/3 = 평균, 이후 비율 학습).
- gate 는 *텍스트 임베딩* 을 입력받으므로 unseen 동사에도 비율이 동적으로 적용됨
  (per-class scalar gate 가 unseen 에서 1/3 로 collapse 하던 구 T4 약점을 회피).
- `--branch_combine mean` 으로 gate 대신 단순 평균(ablation) 가능.

---

## 2. 설명 데이터 (Opus 직접 생성)

- `data/text_assets/verb_attributes.json` — 117 verb × {pose, contact, spatial}.
- **동사 의미만으로 오프라인 생성** (테스트 이미지/annotation 접근 0 → 누수 없음).
- 객체 비특정("the object")으로 통일 (verb-level 117 분류기에 맞춤).
- 토큰 예산(77 − N_CTX36 − 2 = 39) 내로 14개 긴 항목을 다듬어 **T2 최대 38, 잘림 0**.

---

## 3. 코드 변경 (최소 침습, 전부 가드)

원본 LAIN 대비 추가만 있고 변경/삭제 없음. T1 실행 시 모든 가드가 no-op → 원본 그대로.

| 파일 | 변경 |
|---|---|
| `utils/args.py` | `--text_variant {T1,T2,T3}`, `--text_assets_dir`, `--branch_combine {gate,mean}` (+가이드 주석) |
| `models/LAIN.py` | `build_detector`: T1≠일 때만 classname 교체 + `model.n_aspect` + T3 gate 생성(zero-init). `compute_sim_scores`: `_combine_aspects()` 호출(평균/게이트), n_aspect=1이면 no-op |
| `main.py` | `wandb.init` 에 `WANDB_PROJECT`/`WANDB_RUN_GROUP` 환경변수 반영 (group="fresh"용) |
| 신규 | `utils/text_assets.py`(빌더), `data/text_assets/verb_attributes.json`(설명), `scripts/verify_variants.py`, `scripts/check_design.py`, `scripts/training/run_one.sh`, `UV_T123_sweep.sh` |

gate 는 `clip_head` 가 아니라 LAIN 모듈에 붙여(`detector.aspect_gate`) main.py 의 기존
param_dicts[1](lr_head) 에 자동 포함 → main.py 필터 수정 불필요.

---

## 4. 검증 결과 (scripts/verify_variants.py, scripts/check_design.py)

- **클래스명 매칭**: T1/T2/T3 모두 117 정렬(hico_verbs 순서), n_aspect=1/1/3, prompts=117/117/351.
- **토큰 잘림 0**: T1 max 11 / T2 max 38 / T3 max 21 (budget 39).
- **ctx 바이트 동일**: T1==T2==T3 (Δ=0), 그리고 **T1(신규) == 원본 LAIN baseline (Δ=0)**
  → classname 교체가 학습 궤적을 안 흔듦.
- **gate**: zero-init → 초기 softmax 균등 1/3. 학습 파라미터 394,243개가 optimizer
  group-2(lr_head) 에 포함 → 비율이 실제로 학습됨.
- **데이터셋 매칭**: T1/T2/T3 모두 실제 hicodet 으로 end-to-end 학습(loss 하강) 확인.
- **데이터/체크포인트는 심볼릭 링크 아님 — 전부 물리 복사** (이미지 47,776장 일치).

### 바틀넥 (per-iter ~1.29s 기준)
- 데이터로딩 ~0.04s (~3%) — 병목 아님.
- 텍스트 인코딩: T1/T2 58ms(~5%), T3 170ms(~13%) — T3 의 유일한 추가 비용(3×).
- **지배적 비용 = 시각 경로**(CLIP ViT-B/16 @336 × batch8 + DETR + HO 트랜스포머).
- 속도: T1=T2 ≈ **1.29 s/iter**, T3 ≈ **1.59 s/iter (+23%)**. (T2 는 baseline 과 동일 속도.)

---

## 5. 실행

```bash
cd /home/ht/masterdegree/LAIN_3branch_4
conda activate lain

# 사전 검증 (ctx 바이트 동일 + 토큰 + gate, ~40s)
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python scripts/verify_variants.py --baseline_ctx /tmp/ctx_orig.pt
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python scripts/check_design.py

# 단일 실행:  run_one.sh <T1|T2|T3> <seed> <gpu>
bash scripts/training/run_one.sh T3 66 0

# 전체 스윕 (T1/T2/T3 x seed 0,42,66 = 9런, GPU 0/1/3 레인, nohup)
nohup bash scripts/training/UV_T123_sweep.sh > UV_T123_sweep_$(date +%Y%m%d).log 2>&1 &
```

- 출력: `checkpoints/UV_{T1,T2,T3}_seed{0,42,66}/`
- 로그: `logs/UV_T123_sweep_<date>/`
- wandb: project `LAIN`, group **`LAIN_3branch_4`**, run = output-dir
- 진행: `grep "full mAP" logs/UV_T123_sweep_*/T3_seed66_gpu3.log | tail`

## 5.5 text_encode: step vs once (속도/방법 트레이드오프)

`--text_encode {step,once}` 로 텍스트 인코딩 방식을 고른다.

| 모드 | 동작 | 학습형 ctx | 속도(s/iter) |
|---|---|---|---|
| **step** (기본) | 매 스텝 프롬프트 재인코딩 (LAIN 충실) | 학습 | T1 1.26 / T2 1.28 / **T3 1.56 (+24%)** |
| **once** | frozen CLIP 로 1회 인코딩 후 피쳐 고정, gate 만 학습 | **없음(고정)** | **T3-once 1.16 (≈T1, 매 스텝 텍스트 인코딩 0)** |

- once 는 매 스텝 텍스트 인코딩이 사라져 **T3 가 T1 과 같은 속도**가 된다 (3× 재인코딩 제거).
- 대신 학습형 프롬프트(ctx)를 포기하므로, **공정 비교는 같은 모드 안에서**: step 끼리(T1/T2/T3),
  또는 once 끼리(T2-once 모두붙임 vs T3-once 분화+gate).
- 사용 예: `TEXT_ENCODE=once bash scripts/training/run_one.sh T3 66 0`

## 6. 비교 가설
- **T1 vs T2**: LLM 설명을 그냥 더 붙이는 것만으로 unseen 이 오르는가.
- **T2 vs T3**: 같은 정보를 *분화* 해 학습 gate 로 결합하면 단순 합치기보다 우월한가 (핵심).
- **T3-step vs T3-once**: 매 스텝 프롬프트 학습 vs frozen 피쳐+gate — 속도/성능 트레이드오프.
- 시드 0/42/66 평균±std 로 unseen 분산(±1~2) 위에서 신호를 판정.
