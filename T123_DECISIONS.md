# T1/T2/T3 실험 — 설계 결정 및 원본 LAIN 대비 변경 기록

작성: 2026-06-20 (Opus 4.8 + grappler@postech)
대상: `/home/ht/masterdegree/LAIN_3branch_4` (OreoChocolate/LAIN fresh clone 기반)
관련: [DESIGN_T123.md](DESIGN_T123.md) (설계 스펙), 이 문서 = **결정 근거/변경 로그**

---

## 0. 목적

원본 LAIN과 **완전히 같은 메커니즘**을 유지한 채, classname에 들어가는 **LLM 설명 텍스트만**
바꿔서 그 효과(특히 "설명을 3개로 분화해 넣는 것")가 zero-shot(UV, unseen_verb) 성능에
도움이 되는지를 본다.

---

## 1. 세 변형 (최종 명명)

| 변형 | 텍스트 | 프롬프트/클래스 | 비고 |
|---|---|---|---|
| **T1** | 원본 LAIN 문장 (설명 없음) | 1 | 기준선 = 원본과 바이트 동일 |
| **T2** | 설명 3개를 **한 문장에 합침** | 1 | "그냥 설명 추가" |
| **T3** | 설명 3개를 **분화**(따로 인코딩 → 평균) | 3 | 핵심 가설 |

예시(`ride`):
- T1: `a photo of a person is riding the object`
- T2: `... riding the object. Pose: seated astride, upright. Contact: legs grip, hands hold the object. Spatial: person mounted on top of the object.`
- T3: 위 3개 aspect 문장을 **따로** 인코딩 → 평균

---

## 2. 핵심 결정과 근거 (이 대화의 결론)

### 결정 1 — 결합은 **gate 아니라 mean** (파라미터 0 추가)
- 목적이 "LLM 설명 텍스트의 효과"이므로, baseline과 **달라지는 게 텍스트뿐**이어야 함.
- gate(학습 결합기)는 **학습 파라미터를 추가**해서, 성능이 올라도 "설명 덕인지 추가 용량 덕인지"
  혼재됨(과거 구 T4-gate가 비교 불능이던 원인).
- mean = 파라미터 0 추가 → 학습 구조가 LAIN과 동일 → **성능 변화 = 순수 텍스트 효과**.
- gate는 곁가지 ablation으로만 (`--branch_combine gate`).

### 결정 2 — 인코딩은 **step (매 iter 재인코딩) = LAIN 충실**
- LAIN은 **원래 매 iter(스텝)마다** 텍스트를 재인코딩한다 (epoch 단위가 아님: 20ep × 4444 = 88,880회).
- 이유: 앞에 붙는 **학습형 ctx(CoOp 프롬프트)가 매 iter 업데이트**되므로 텍스트 feature가 매 iter 바뀜.
  → "처음에 한 번만 뽑아두기"는 ctx가 고정일 때만 가능 = **frozen(once) 모드 = LAIN과 다른 메커니즘**.
- "LAIN과 똑같이"가 목표이므로 **step 채택**. (once/hybrid는 §4 참고, 메인 아님)

### 결정 3 — ctx는 세 변형 모두 **1개 공유 `[36,512]`**
- T1/T2/T3 전부 **학습 ctx 1세트(36 벡터)**. T3도 3개로 안 늘어남 — 같은 ctx 하나가 351개 프롬프트
  앞에 똑같이 붙음.
- 초기값 **바이트 동일** (검증: `max|T1−T2| = max|T1−T3| = 0`).
- 차이는 "그 1개 ctx가 무엇으로 학습되느냐"뿐: T3는 3 aspect 평균 신호로 ctx가 학습됨.
- (구 T4는 ctx를 3개 따로 뒀음 → 용량 오염. 지금은 1개 공유라 깨끗.)

### 결정 4 — T3는 LAIN과 "텍스트만 다른" 비교가 **아님** → 기준선은 T2
- 3개를 따로 인코딩 후 합치는 단계가 추가되므로(LAIN엔 없음), T3를 T1과 직접 비교하면
  "텍스트 vs 결합구조"가 섞임.
- 따라서 비교 논리:
  - **T1 → T2**: 설명을 넣으면 도움 되나 (순수 텍스트 효과)
  - **T2 → T3**: 같은 설명을 합치기 vs 분화 (← 핵심 가설). 텍스트·파라미터 고정, "분화"만 다름.
- T2와 T3는 같은 설명을 쓰지만 `평균(enc(a),enc(b),enc(c)) ≠ enc(a+b+c)` (인코더 비선형)라 **실제로 다른 표현**.

### 결정 5 — 데이터/체크포인트는 **심볼릭 링크 아니라 물리 복사**
- 링크에서 오는 오류/오차 의심을 제거하기 위해 hicodet 이미지(47,776장)·사전학습 가중치를 전부 복사.
- 새 폴더 심볼릭 링크 **0개**.

---

## 3. 원본 LAIN(OreoChocolate git) 대비 코드 변경 — 전부 가드된 추가, T1엔 no-op

`git show HEAD:<file>` (원본) vs 현재 폴더 diff 요약:

| 파일 | 변경 | T1 영향 |
|---|---|---|
| `engine.py` | **변경 0 (완전 동일)** | — |
| `CLIP/`, `datasets/`, `models/adapters.py`, `utils/hico_list.py` | **byte-identical** | — |
| `main.py` | `wandb.init`에 `WANDB_PROJECT`/`WANDB_RUN_GROUP` 환경변수 반영 (로깅만) | 학습 무관 |
| `utils/args.py` | `--text_variant`, `--text_assets_dir`, `--branch_combine`, `--text_encode` 추가 | 기존 동작 변화 0 |
| `models/LAIN.py` | `_combine_aspects()` 추가 / `build_detector` classname 교체·n_aspect·(once·gate) / `compute_sim_scores` 결합 호출 | 전부 가드 → T1에서 no-op |

T1 실행 시: `if text_variant != 'T1'` 건너뜀 → classname = `hico_verbs_sentence`(원본), `_combine_aspects`는 `n_aspect=1`이라 입력 그대로 반환, once·gate 미발동, step 재인코딩.
→ **T1 학습 궤적 = 원본 LAIN과 바이트 동일** (ctx Δ=0 실측). 다른 건 wandb 라벨뿐.

신규 파일: `utils/text_assets.py`(빌더), `data/text_assets/verb_attributes.json`(설명),
`scripts/verify_variants.py`, `scripts/check_design.py`, `scripts/training/run_one.sh`,
`scripts/training/UV_T123_sweep.sh`.

---

## 4. 논의했지만 메인에 안 넣은 옵션 (선택지로만 보존)

| 옵션 | 설명 | 위치 | 상태 |
|---|---|---|---|
| **gate** | 학습되는 per-branch 결합기 (frozen 피쳐 위 비율 학습) | `--branch_combine gate` | 곁가지 ablation (용량 통제 필요) |
| **once (frozen)** | 텍스트를 1회만 frozen 인코딩, ctx 학습 버림 → T3도 ≈T1 속도 | `--text_encode once` | LAIN과 다른 메커니즘이라 메인 제외 |
| **hybrid** | verb는 LAIN대로 재인코딩 + 설명 3개만 1회 고정 → 속도≈T1, 비주얼 융합 발판 | (미구현) | 향후 후보 |

"처음 한 번만 인코딩"(빠름)과 "LAIN 그대로"(매 iter 재인코딩)는 **동시 불가** — ctx를 학습시키면
매 iter 바뀌므로 캐시 불가. 그래서 LAIN 충실(step)을 택하면 속도 증가는 불가피.

---

## 5. 속도 / 바틀넥 (실측)

| 변형 | s/iter | vs T1 | epoch당 |
|---|---|---|---|
| T1 | 1.26 | — | ~93분 |
| T2 | 1.28 | +1.9% | ~95분 |
| T3 (step+mean) | 1.56 | **+24%** | ~116분 |

- T3 +24%의 원인 = 매 iter 텍스트 **3배 인코딩**(117→351, 58ms→170ms). "매 iter라서"가 아니라
  "매 iter 3배라서". 데이터로딩은 ~3%로 병목 아님. 지배 비용은 시각 경로(CLIP ViT@336×8 + DETR + HO).
- 병렬(GPU당 1변형)이라 T3 레인만 ~7h 늦게 끝남, T1/T2엔 영향 없음.

---

## 6. 검증 결과

- 클래스명 매칭: T1/T2/T3 모두 117 정렬, prompts 117/117/351, n_aspect 1/1/3.
- 토큰 잘림 0 (T1 max 11 / T2 max 38 / T3 max 21, budget 39). T2 14개 항목 다듬어 ≤38로 맞춤.
- ctx 바이트 동일: T1=T2=T3, 그리고 **T1 = 원본 LAIN baseline (Δ=0)**.
- 데이터셋 end-to-end 학습(loss 하강) 확인, 심볼릭 링크 0개.
- 평가 매핑(verb→object→600 HOI, unseen 84-HOI)은 원본 그대로 보존.

---

## 7. 실험 셋업 (현재 실행 중)

- 스윕: `scripts/training/UV_T123_sweep.sh` (nohup 백그라운드)
- 배치: **T1@GPU0 / T2@GPU1 / T3@GPU3**, 각 레인 **시드 0 → 42 → 66** 순차 (총 9런)
- 설정: `text_encode=step`, `branch_combine=mean` (LAIN 충실)
- wandb: project `LAIN`, group **`LAIN_3branch_4`**, run명 = `UV_{T1,T2,T3}_seed{0,42,66}`
- 산출: `checkpoints/UV_{변형}_seed{시드}/`, 로그 `logs/UV_T123_sweep_<date>/`
- 판정: 시드 3개 **평균±std** (unseen은 ±1~2 분산이라 단일 시드 불가)

---

## 8. 향후 방향

T3에서 3 aspect feature가 평균 직전 `[3,117,D]`로 존재 → 나중에 평균 대신 **각 aspect를
비주얼/HO feature와 융합**(cross-attention 등)하는 확장의 자연스러운 훅 포인트.
지금 mean-pool은 그 발판이며, 분화 구조를 유지하는 이유.
