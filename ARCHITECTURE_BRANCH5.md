# branch5 — 구조 명세 (ARCHITECTURE)

> 작성: 2026-06-21 (Opus 4.8 + grappler@postech)
> 목적: branch5에 **실제로 구현된 구조**를 코드(`models/LAIN.py`) 기준으로 정확히 기술.
> 설계 의도·배경은 [DESIGN_BRANCH5.md](DESIGN_BRANCH5.md), 텍스트 변형은 [DESIGN_T123.md](DESIGN_T123.md).
> 이 문서는 "무엇이 어떤 조건에서 켜지고, 데이터가 어떻게 흐르며, 원본 LAIN을 깨지 않는가"에 집중.

---

## 0. 한 줄 요약

원본 LAIN의 매칭은 `logits = global_feat · text`(한 번). branch5는 **매칭 단계에서만**
(1) 텍스트 3-aspect를 분화 유지하고, (2) aspect마다 **의미에 맞는 다른 시각/기하 소스**를
매칭하며(`--region`), (3) 이미지-조건부 gate로 결합(`--fuse xgate`)한다. DETR·CLIP
인코더·HO 토큰·loss·학습 루프(`engine.py`)는 **건드리지 않는다**.

---

## 1. 활성화 조건 매트릭스 (무결성의 핵심)

branch5의 모든 신규 경로는 **플래그 + 텍스트 변형**에 의해 가드된다. 아래 조건이 아니면
코드는 원본 LAIN 경로로 환원된다.

| 기능 | 코드 게이트 | 활성 조건 | 비활성 시 |
|---|---|---|---|
| `branch5_fuse` (분화 유지) | `(fuse!='none' or region) and n_aspect>1` | T3 + (region 또는 fuse) | `_combine_aspects`로 합쳐 원본 매칭 |
| `--region` (모듈3) | `region and local_feat is not None and A>=3` | T3(A=3) + `--region` | 모든 aspect가 같은 `global_feat` 매칭 |
| `--fuse xgate` (모듈1) | `fuse=='xgate' and n_aspect>1` | T3 + `--fuse xgate` | mean 앙상블(1/A) |
| `--geom` 가산 (모듈2) | `geom_scale is not None and not used_region` | T3 + `--geom`, region 아닐 때 | 가산 안 함 |

> **결론**: `n_aspect=1`(T1/T2)이면 branch5 신규 경로는 **전부 꺼진다**.
> branch5 융합은 **T3 전용**이다. 그리고 `--fuse none` + region off = branch4 = 원본 경로.

```
n_aspect 설정 (build_detector, LAIN.py:706-715)
  T1 -> n_aspect 1   (원본 문장)
  T2 -> n_aspect 1   (3설명 한 문장 병합)
  T3 -> n_aspect 3   (pose/contact/spatial 분화), aspect order = [pose, contact, spatial]
```

---

## 2. 순전파 데이터 흐름 (compute_sim_scores)

```
입력: region_props(박스/피처), image, priors
        │
        ├─ 텍스트:  prompt_learner(CoOp ctx) → text_encoder → normalize     [LAIN.py:308-327]
        │           branch5_fuse?  raw [A*C, D] 유지  :  _combine_aspects → [C, D]
        │
        └─ HO pair 루프 (배치별):                                          [LAIN.py:332-403]
              ho_tokens = query_proj(cat(feat_h, feat_o))
              clip_img  = image.decompose()[0][b]                          # 좌표계 기준
              global_feat, local_feat = clip_head.image_encoder(           # ★ local_feat 사용
                              clip_img, prior, ho_tokens, mask, (boxes,x_keep,y_keep))
              global_feat = normalize(global_feat)[:, :-1]                 # CLS 제거 → [1,P,D]
                    │
                    ├─ branch5_fuse:  _fuse_logits(global_feat, text, boxes,
                    │                     x_keep, y_keep, local_feat, img_hw=clip_img.hw)
                    └─ else        :  global_feat @ text.T  (원본 한 줄)
```

핵심: 원본은 `image_encoder`가 주던 **`local_feat`[1,D,14,14]를 버렸다.** branch5 region은
이 공간 피처맵을 RoI 풀링해 aspect별 시각 소스로 쓴다. `clip_img`를 변수로 추출한 것은
그 픽셀 크기(`img_hw`)를 RoI 좌표 매핑에 재사용하기 위함(값은 원본과 동일).

---

## 3. 매칭 단계 핵심: `_fuse_logits`  (LAIN.py:248-292)

입력 `global_feat`[1,P,D](정규화), `text_features` raw [A·C,D], `boxes`(xyxy 픽셀),
`x_keep`/`y_keep`(pair의 human/object 인덱스), `local_feat`, `img_hw`.

```
A = n_aspect
if A == 1:  return global_feat @ text.T * scale        # 원본 환원 (T1/T2)
aspect = text.view(A, C, D)                             # [A,C,D]

# ── 시각 SOURCE per aspect ──────────────────────────────
if region and local_feat is not None and A>=3:          # 모듈3
    hroi, oroi, croi = _region_rois(local_feat, boxes, x_keep, y_keep, img_hw)
    v_pose    = pose_head(cat(hroi, oroi))               # 객체-맥락 자세
    v_contact = croi                                     # 교집합 RoI (안 겹치면 0)
    v_spatial = _geom_feature(boxes, x_keep, y_keep)     # 좌표 기하벡터
    src = normalize(stack[v_pose, v_contact, v_spatial]) # [3,P,D]
    logits_asp = einsum('apd,acd->apc', src, aspect[:3]) # a↔a 정렬 매칭
else:
    logits_asp = einsum('pd,acd->apc', g, aspect)        # 모든 aspect가 같은 global

# ── 결합 ────────────────────────────────────────────────
if fuse=='xgate':  w = softmax(img_gate(g)); logits = Σ_a w_a · logits_asp   # 모듈1
else:              logits = mean_a logits_asp                                 # mean

# ── 가산 기하항 (모듈2, region 아닐 때만; 이중계산 방지) ──
if geom_scale is not None and not used_region:
    geo = normalize(_geom_feature(...)); logits += geom_scale · (geo·aspect[contact,spatial]).mean
return logits * logit_scale_text.exp()
```

### aspect ↔ 소스 정렬 (1:1 보장)

| index | aspect (텍스트) | 시각/기하 소스 (region) | 의미 |
|---|---|---|---|
| 0 | pose 설명문 | `pose_head(human RoI ⊕ object RoI)` | 물체를 향한 자세 |
| 1 | contact 설명문 | 교집합 RoI (**Hard Gate**) | 접촉 — 안 겹치면 0 |
| 2 | spatial 설명문 | 박스 기하벡터(`geom_enc`) | 좌표 관계 |

`src=[v_pose,v_contact,v_spatial]`와 `aspect[:3]`를 `einsum('apd,acd->apc')`로 같은 a끼리
매칭 → 텍스트 aspect와 시각 소스가 어긋나지 않는다.

---

## 4. 모듈 명세

### `_geom_feature` (LAIN.py:174-207) — spatial 소스 / 모듈2 가산항
- 입력: `boxes`(xyxy 절대 픽셀, DETR PostProcess), pair 인덱스
- 11-d **스케일 불변** 벡터: human-크기 정규화 offset(dx,dy), 거리, log 크기비·종횡비,
  IoU, overlap 비율(inter/ah, inter/ao), log 면적비 — 전부 clamp로 finite.
- `geom_enc`(Linear 11→128→D, ~68K) → [P,D]
- ⚠️ 스케일 불변이라 이미지 해상도에 무관 (박스×2 → 동일 피처, 단위테스트 검증).

### `_region_rois` (LAIN.py:210) — pose/contact 시각 소스 (param-free)
- 입력: `local_feat`[1,D,gh,gw], boxes, 인덱스, `img_hw`
- 풀링: **`torchvision.ops.roi_align`** (`output_size=(1,1)`, `spatial_scale=gw/W=14/224`,
  `aligned=True`) — LAIN 자신의 박스 풀링([adapters.py:104](models/adapters.py#L104))과 **동일 convention**.
  (이전 hard-cell 평균풀링 → roi_align bilinear로 교체, LAIN 충실도 ↑)
- 반환 `(human_roi, object_roi, inter_roi)` 각 [P,D]
  - human/object: roi_align (bilinear, sub-cell; 중심셀 fallback 불필요)
  - intersection: **Hard Gate** — 안 겹치면 교집합 박스 음수 면적 → `valid=0` 곱 → **0 벡터** = "접촉 아님" 강신호.

### `pose_head` (LAIN.py:787-789) — 모듈3 학습부
- `Linear(2D→D) → GELU → Linear(D→D)` (~787K). human+object RoI 결합.

### `img_gate` (LAIN.py:774-776) — 모듈1
- `Linear(D→256) → GELU → Linear(256→A)`, **마지막 layer zero-init** → softmax 균등(1/A) = mean 앙상블에서 출발. 이후 이미지가 aspect 비중 학습.

### `geom_scale` (LAIN.py:784) — 모듈2 가산 스케일
- `Parameter(0)` → init 시 가산항 0(no-op). geom 전용(region 시 미사용).

### `aspect_gate` (LAIN.py:752-762, branch4 계승) — T3 합치기용
- branch5_fuse일 땐 **안 씀**(분화 유지). `--fuse none`(=branch4)일 때만 `_combine_aspects`에서 사용.

---

## 5. 무결성 보장 (원본 LAIN 대비)

| 항목 | 상태 | 근거 |
|---|---|---|
| `engine.py`(loss·학습 루프) | **byte 동일** | `diff` 결과 same |
| `main.py` | wandb.init만 변경 | env 없으면 원본 'LAIN'으로 폴백 (후방호환) |
| `utils/args.py` | **순수 추가** | 신규 argparse 플래그만, 원본 0줄 변경 |
| `models/LAIN.py` 텍스트 분기 (158) | 원본 보존 | `if 'once'` 추가, 원본 `if not training`은 `elif`로 유지(기본 'step') |
| `models/LAIN.py` clip_img (222) | 순수 리팩터 | 동일 값 변수 추출 |
| `models/LAIN.py` 스코어 분기 (232) | 가드됨 | `if branch5_fuse: _fuse_logits() else: <원본 한 줄>` |
| `_combine_aspects` | T1/T2 no-op | `g<=1`이면 입력 텐서 그대로 반환 |
| 신규 모듈 생성 | 조건부 | `build_detector`에서 해당 플래그일 때만 생성 |

**환원 보장**: `--fuse none` + region off + T1 = 원본 LAIN 수치 경로와 동일.
(경험적으로도 T1 궤적이 원본과 거의 포개짐 — ep1 full mAP 25.52 vs 25.55.)

**학습 파라미터 귀속**: 신규 모듈은 detector(LAIN 모듈)에 붙어 `requires_grad=True` 기본,
main.py의 param group-2(lr_head)에 자동 포함 — main.py 필터 수정 불필요.

---

## 6. cold-start 성질 (버그 아님, 알아둘 것)

xgate/geom은 zero-init → **학습 시작점이 branch4 baseline과 동일**. 그러나 **region은
다르다**: `pose_head`·`geom_enc`가 랜덤 초기화라 init 시 v_pose·v_spatial는 의미 없는 방향
(v_contact만 raw CLIP 피처라 처음부터 신호). 즉 region은 "baseline에서 출발해 미세조정"이
아니라 pose/spatial 투영을 **처음부터 학습**한다. 학습형 투영이 동시에 no-op이면서 의미
있을 수는 없으므로 불가피. 그래서 region은 수렴이 느릴 수 있고 **시드 평균·`--fuse mean`
ablation이 중요**하다.

---

## 7. 검증 상태

| 검증 | 방법 | 결과 |
|---|---|---|
| 융합 수식 | `scripts/check_fuse.py` (CPU) | ✅ ALL PASSED |
| ├ xgate@init==mean | zero-init 동치 | ✅ |
| ├ geometry 스케일 불변 | 박스×2 동일 | ✅ |
| ├ contact Hard Gate | 비겹침→0 | ✅ |
| ├ region≠shared-global | 실제 소스 분화 | ✅ |
| └ pose_head/geom_enc grad | backward | ✅ |
| 빌드·trainable | `scripts/check_build_branch5.py` (CPU) | ✅ pose_head 787K 등 group-2 포함 |
| 정적 무결성 | 원본 LAIN과 3-way diff | ✅ 가드/리팩터만 |
| **GPU end-to-end 학습** | — | ⏳ **미실행** (GPU 가용 대기) |

---

## 8. 코드 맵 (앵커)

```
models/LAIN.py
  148  _combine_aspects      T3 합치기 / T1·T2 no-op
  174  _geom_feature         11-d 스케일불변 기하 → geom_enc  (spatial / 모듈2)
  209  _region_rois          local_feat RoI 풀링 (human/object/교집합 Hard Gate)
  248  _fuse_logits          aspect별 매칭 + region/xgate/geom 결합
  294  compute_sim_scores    branch5_fuse 분기, local_feat·img_hw 전달
  660  build_detector        n_aspect, 모듈 조건부 생성 (img_gate/geom_enc/geom_scale/pose_head)
utils/args.py               --text_variant / --fuse / --geom / --region / --text_encode / --branch_combine
utils/text_assets.py        T1/T2/T3 classname, aspect order [pose, contact, spatial]
scripts/check_fuse.py       융합 단위테스트
scripts/check_build_branch5.py  빌드·trainable 체크
scripts/training/run_branch5.sh <SEED> <GPU> [FUSE] [GEOM] [REGION] [VARIANT]
```

---

## 9. 실행 (요약)

```bash
cd LAIN_3branch_5; conda activate lain
# run_branch5.sh <SEED> <GPU> [FUSE] [GEOM] [REGION]  (VARIANT 기본 T3)
bash scripts/training/run_branch5.sh 66 0 none  0 0   # = branch4 baseline
bash scripts/training/run_branch5.sh 66 0 mean  0 1   # 모듈3: aspect별 영역 매칭 (핵심)
bash scripts/training/run_branch5.sh 66 0 xgate 1 1   # 전부 (region+gate+geom)
```
baseline은 원본 LAIN이 아니라 **branch4(T3-mean)** — branch5는 파라미터를 추가하는
아키텍처 기여이므로. ablation은 +region / +xgate / +geom 각각 토글, 시드 0/42/66 평균±std.
