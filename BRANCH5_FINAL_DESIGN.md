# branch5 — 최종 설계 문서 (Text↔Image Fusion)

> 작성: 2026-06-21 · Opus 4.8 + grappler@postech
> 이 문서가 branch5의 **최종 권위 설계 문서**입니다. 설계 목표·방법론, 아이디어↔코드 매칭,
> 학습 순환(forward→매칭→loss), 원본 LAIN 무결성을 코드(`models/LAIN.py`) 기준으로 정확히 기술.
> 보조: [DESIGN_BRANCH5.md](DESIGN_BRANCH5.md)(서술형 배경), [ARCHITECTURE_BRANCH5.md](ARCHITECTURE_BRANCH5.md)(모듈 스펙).

---

## 1. 설계 목표 (왜 만드는가)

LAIN의 verb 매칭은 **HO-pair 시각 피처 하나 × 텍스트 하나**의 단일 매칭이다. UV(unseen-verb)
제로샷에서, 본 적 없는 동사를 일반화하려면 동사를 **구성 요소(자세·접촉·공간관계)로 분해**하고,
각 요소를 **그에 맞는 시각 증거**와 따로 맞춰보는 편이 낫다는 가설.

- **branch4 (선행)**: 텍스트만 분해(pose/contact/spatial 설명) → mean으로 합쳐 단일 매칭. 텍스트 효과 검증.
- **branch5 (본 문서)**: 그 3 요소를 **분화한 채 매칭 단계까지** 끌고 가서, 각 요소를
  **서로 다른 시각/기하 소스**와 맞추고(관계특화), 이미지가 요소 비중을 정하게 한다(통신).

핵심 제약: **LAIN의 메커니즘은 그대로 두고 매칭 직전만 확장**한다(무결성, §5).

---

## 2. 방법론 → 코드 매칭 (아이디어가 코드 어디에 어떻게)

### 2-A. 미팅의 3 아이디어

| # | 아이디어 | 구현 | 플래그 | 코드 |
|---|---|---|---|---|
| 1 | **Cross-branch 통신** | HO-pair 시각피처가 3요소 가중치를 결정(image-conditioned gate) | `--fuse xgate` | `img_gate`, [_fuse_logits:279-281](models/LAIN.py#L279-L281) |
| 2 | **기하 ↔ LLM 매칭** | 박스 기하벡터를 contact·spatial 텍스트에 가산 매칭 | `--geom` | `geom_enc`,`geom_scale`, [286-291](models/LAIN.py#L286-L291) |
| 3 | **관계특화 앙상블** | 요소마다 **다른 시각/기하 소스** 매칭 | `--region` | [_region_rois](models/LAIN.py#L209), [263-275](models/LAIN.py#L263-L275) |

### 2-B. 관계특화(모듈3)의 방법론 — 전문가 분해

각 요소를 그 의미에 맞는 소스와 매칭한다. 이것이 branch5의 **핵심 아이디어**.

| 요소 | 의미 | 시각/기하 소스 | 가공 | 코드 |
|---|---|---|---|---|
| **spatial** | 사람·물체 좌표 관계 | 박스 기하벡터(11-d, 스케일 불변) | `geom_enc`(Linear) | [_geom_feature:174](models/LAIN.py#L174) |
| **pose** | 물체를 향한 자세 | **human RoI ⊕ object RoI** (`roi_align`) | `pose_head`(Linear) | [270](models/LAIN.py#L270) |
| **contact** | 접촉 여부 | **교집합 RoI** (`roi_align`) | **Hard Gate**: 안 겹치면 0 벡터 | [271](models/LAIN.py#L271), [_region_rois:245](models/LAIN.py#L245) |

> Hard Gate = 두 박스가 안 겹치면 교집합 박스가 음수 면적 → `valid=0` 곱으로 정확히 0 벡터
> → "접촉 아님"의 강한 신호. 검증: 비겹침 → croi==0 (check_fuse.py).

### 2-B′. LAIN 충실도 — region 풀링 = LAIN의 `roi_align` 그대로

> **핵심 원칙**: "LAIN을 최대한 그대로 두고 *내 아이디어만* 더한 효과를 본다." 그래서 region
> 풀링도 LAIN 자신이 쓰는 연산과 동일하게 맞췄다.

- **연산**: `torchvision.ops.roi_align(local_feat, [box], output_size=(1,1),
  spatial_scale=gw/W(=14/224), aligned=True)`. 이는 LAIN이 박스 피처를 뽑는
  [adapters.py:104](models/adapters.py#L104)의 `roi_align(..., spatial_scale=14/224, aligned=True)`와
  **같은 연산자·같은 좌표 convention**. (이전엔 hard-cell 평균풀링이었음 → roi_align bilinear로 교체.)
- **피처 공간**: `local_feat = x[:,-196:]` = `ln_post`+`proj` 거친 **CLIP joint space**(512-d) 패치 토큰
  ([clip.py:328](CLIP/clip.py#L328)). LAIN의 global 매칭이 쓰는 `global_feat = x[:,:-196]`(HO 토큰)과
  **같은 마지막 레이어 출력** → region 매칭이 LAIN global 매칭과 **완전 대칭**(HO 토큰 대신 패치 영역).
  > LAIN adapter의 roi_align은 중간 768-d(`la_im_tokens`, 텍스트와 다른 공간)에 쓰지만, 우리는
  > **텍스트와 매칭**하므로 반드시 joint space인 최종 `local_feat`를 써야 함.
- **결과**: 풀링 메커니즘·좌표·피처공간이 모두 LAIN과 동일 → 새로운 것은 **아이디어(요소별 다른 영역
  + Hard Gate)뿐**. 비교 실험의 귀속이 깨끗(차이 = 아이디어, 구현 차이 아님).
- 클램프 없음: LAIN roi_align도 박스를 클램프하지 않으므로(in-bounds 신뢰), 충실도 위해 동일하게 둠.

### 2-C. 텍스트 측 (branch4에서 계승, T3)

`n_aspect=3`, 순서 `[pose, contact, spatial]` 고정 ([text_assets.py:64](utils/text_assets.py#L64)).
T1/T2는 `n_aspect=1`이라 branch5 융합이 **자동 비활성**(§5).

---

## 3. 학습 순환 (forward 한 iteration, 정확한 흐름)

```
forward(images, targets)                                              [LAIN.py:566]
  images = (orig 이미지 → DETR,  clip 이미지 → CLIP)
  │
  ├─[1] DETR  backbone→transformer→class/bbox   (FROZEN, no-grad)     [588-593]
  │        └ postprocessor → prepare_region_proposals
  │             → region_props: boxes(xyxy 절대픽셀)·scores·labels·feat [599-600]
  │        └ get_prior → priors                                        [602]
  │
  ├─[2] compute_sim_scores(region_props, clip_img, priors)            [607 → 294]
  │     │
  │     ├ 텍스트: prompt_learner()(CoOp ctx, 학습됨) → text_encoder    [308-327]
  │     │         re-encode 매 step(default 'step').
  │     │         branch5_fuse? raw [A·C,D] 유지 : _combine_aspects→[C,D]
  │     │
  │     └ HO-pair 루프 (배치별):                                       [332-403]
  │          ho_tokens = query_proj(cat(feat_h, feat_o))
  │          clip_img  = image.decompose()[0][b]            # 좌표계 기준
  │          global_feat, local_feat = clip_head.image_encoder(        [381]
  │                       clip_img, prior, ho_tokens, mask, (boxes,x_keep,y_keep))
  │                       # ★ local_feat[1,D,14,14] = 원본이 버리던 패치맵 (CLIP/clip.py:328)
  │          global_feat = normalize(global_feat)[:, :-1]   # CLS 제거 → HO 토큰 [1,P,D]
  │          ┌ branch5_fuse: logits = _fuse_logits(global_feat, text,  [392]
  │          │                  boxes, x_keep, y_keep, local_feat, img_hw)
  │          └ else        : logits = global_feat @ text.T  (원본 한 줄)[395]
  │
  └─[3] compute_interaction_loss(boxes, bh, bo, logits, prior, tgt)   [611 → 435]
           prior-fusion → binary_focal_loss_with_logits                [458-463]
           (원본 그대로)
```

### backward로 갱신되는 파라미터 (학습 무결성)

| 학습됨 | 동결 |
|---|---|
| CoOp ctx(prompt_learner), CLIP adapter/visual_prompt/ln_post/proj | **DETR 전체** |
| **branch5: `pose_head`·`geom_enc`·`img_gate`·`geom_scale`**(group-2) | CLIP 나머지 블록 |

`local_feat`은 `global_feat`과 **같은 텐서 x의 슬라이스**([CLIP/clip.py:328](CLIP/clip.py#L328)),
detach 없음 → region 매칭 gradient가 `pose_head`·`geom_enc`(항상)와 학습형 CLIP 시각 파라미터로
실제 전파. (검증: §6)

---

## 4. 매칭 단계 정밀 (`_fuse_logits`, [248-292](models/LAIN.py#L248-L292))

입력: `global_feat`[1,P,D](정규화), `text`[A·C,D](행별 정규화), `boxes`(xyxy px),
`x_keep`/`y_keep`(pair의 human/object 인덱스), `local_feat`[1,D,14,14], `img_hw`.

```
A = n_aspect;  g = global_feat.squeeze(0)            # [P,D]
if A==1: return g @ text.T * scale                   # 원본 환원 (T1/T2)
aspect = text.view(A, C, D)                           # [A,C,D] = [pose,contact,spatial]

# ── 요소별 시각 SOURCE ──
if region and local_feat and A>=3:                    # 모듈3 (핵심)
    hroi, oroi, croi = _region_rois(local_feat, boxes, x_keep, y_keep, img_hw)
    v_pose    = pose_head(cat(hroi, oroi))            # [P,D] 객체-맥락 자세
    v_contact = croi                                  # [P,D] 교집합 (안 겹치면 0)
    v_spatial = _geom_feature(boxes, x_keep, y_keep)  # [P,D] 좌표 기하
    src = normalize(stack[v_pose, v_contact, v_spatial])          # [3,P,D]
    logits_asp = einsum('apd,acd->apc', src, aspect[:3])          # a↔a 정렬
else:
    logits_asp = einsum('pd,acd->apc', g, aspect)     # 모든 요소 같은 global

# ── 결합 ──
if fuse=='xgate':  w = softmax(img_gate(g)); logits = Σ_a w[:,a]·logits_asp[a]   # 모듈1
else:              logits = logits_asp.mean(0)                                    # mean

# ── 가산 기하 (모듈2; region 아닐 때만, 이중계산 방지) ──
if geom_scale is not None and not region:
    logits += geom_scale · (normalize(geom)·aspect[contact,spatial]).mean

return logits * logit_scale_text.exp()
```

### 4-A. 정렬이 인덱스로 증명됨 (요소↔소스 1:1)
```
text_assets.py:64  groups = [pose_block, contact_block, spatial_block]     순서 고정
build_detector     classnames = flatten(groups)  → text[0:C]=pose, [C:2C]=contact, [2C:3C]=spatial
_fuse_logits:261   aspect = text.view(A,C,D)      → aspect[0/1/2] = pose/contact/spatial
_fuse_logits:273   src = [v_pose, v_contact, v_spatial]
_fuse_logits:275   einsum('apd,acd->apc')         → 같은 a끼리: pose↔pose, contact↔contact, spatial↔spatial ✓
```

### 4-B. 수치 안정성 (왜 폭발하지 않는가)
`src`·`aspect` 모두 행별 정규화 → einsum은 **코사인 유사도 ≤ 1**. `w`는 softmax(∈[0,1], 합 1).
따라서 `logits ∈ [-1,1] × scale`. **항상 bounded.** (검증: in-bounds 랜덤 박스 50회 worst |out|=0.0924.)
교집합 RoI=0(hard gate, `valid=0` 곱) → 정규화 후에도 0 → contact logit 0(중립). 안전.

> 박스는 [0,224] in-bounds 가정(LAIN과 동일). 범위 밖이면 roi_align이 zero-padding을 샘플하므로
> region 피처가 0에 가까워짐 — 실제 DETR 검출은 in-bounds라 문제 없음(LAIN도 클램프 안 함).

### 4-C. zero-init warm-start (학습 출발점 = branch4)
`img_gate` 마지막 레이어 zero-init([build_detector:775](models/LAIN.py#L775)) → init 시
`softmax([0,0,0])=균등 1/3` = mean 앙상블. `geom_scale=0` → 가산항 0. 즉 **학습 시작점이
branch4(T3-mean)와 동일**, 이후 이미지/기하 신호를 학습.
- 함의: init에서 게이트가 균등이라 global_feat이 출력에 영향 0(grad 0)인 건 **의도된 warm-start**이며,
  `img_gate` 가중치는 grad를 받아 학습되므로 학습이 진행되면 global_feat 영향이 켜진다.
- 단 `--region`의 `pose_head`·`geom_enc`는 랜덤 init이라 cold-start(§7).

---

## 5. 원본 LAIN 무결성 (코드 레벨)

3-way diff(원본 `db24ae4` / branch4 / branch5) + 순환 추적 결과 — **무결성 유지**.

| 항목 | 상태 | 근거 |
|---|---|---|
| `engine.py`(학습 루프) | **byte 동일** | diff same |
| `compute_interaction_loss`(focal loss) | **무변경** | [458](models/LAIN.py#L458), 원본 prior-fusion 그대로 |
| DETR 경로(forward 588-600) | **무변경·frozen** | main.py [163-164](main.py#L163) detector 전체 freeze |
| CLIP image_encoder | **무변경** | `clip_model.visual`; local_feat은 원본도 반환(버려졌을 뿐) |
| region 풀링 연산 | **LAIN과 동일** | `roi_align(spatial_scale=14/224, aligned=True)` = adapters.py:104 convention |
| `main.py` | wandb.init만 | env 없으면 원본 'LAIN' 폴백(후방호환) |
| `utils/args.py` | **순수 추가** | 신규 플래그만, 원본 0줄 변경 |
| `models/LAIN.py` | 가드/리팩터만 | 158 elif 보존 · 222 변수추출 · 232 `if branch5_fuse else 원본` |

**가드 체인 — 기본값이면 원본과 동일:**
```
branch5_fuse = (fuse!='none' or region) and n_aspect>1
  T1/T2 → n_aspect=1 → branch5_fuse=False → _combine_aspects(no-op) → 원본 매칭
  region 분기는 추가로 A>=3 요구 → 실질적으로 T3 전용
```
- `_combine_aspects`는 n_aspect=1에서 입력 텐서 그대로 반환(no-op) → T1 궤적 byte 동일.
- 신규 모듈은 `build_detector`에서 해당 플래그일 때만 생성, top-level `detector`에 부착 →
  frozen DETR(`lain.detector`)·CLIP 필터 침범 없이 optimizer group-2에만 추가.
- **경험적 확인**: T1 학습 궤적이 원본과 거의 포개짐(ep1 full mAP 25.52 vs 25.55).

---

## 6. 검증 상태 (정직하게)

| 검증 | 방법 | 결과 |
|---|---|---|
| 융합 수식·shape·finite | `scripts/check_fuse.py` (CPU) | ✅ ALL PASSED |
| 요소↔소스 정렬, Hard Gate, region≠shared-global | 단위테스트 | ✅ |
| region 풀링 = roi_align (LAIN convention) | 좌표 14/224 대조 | ✅ adapters.py:104와 동일 |
| 출력 boundedness | in-bounds 랜덤 박스 50회 | ✅ worst \|out\|=0.0924 |
| pose_head·geom_enc·img_gate·local_feat gradient | backward 추적(roi_align 경유) | ✅ 모두 전파 |
| 빌드·trainable·optimizer group-2 | `scripts/check_build_branch5.py` | ✅ pose_head 787K 등 |
| 원본 무결성 | 3-way diff + 순환 추적 | ✅ 가드/리팩터만 |
| **GPU end-to-end 학습** | — | ⏳ **미실행** (GPU 가용 대기) |

---

## 7. 알아둘 성질 (버그 아님)

- **region은 cold-start**: `pose_head`·`geom_enc` 랜덤 init이라 init 시 pose/spatial 시각소스는
  의미 없는 방향(contact만 raw CLIP RoI라 신호 있음). 학습형 투영이 동시에 no-op이면서 의미 있을
  수 없으므로 불가피 → 수렴 느릴 수 있고 **시드 평균·`--fuse mean` ablation 중요**.
- **region 모드는 HO 토큰을 매칭 소스로 안 씀**: verb logit이 3개 region 소스로 결정됨(mean),
  또는 게이트 입력으로만 쓰임(xgate). LAIN의 강점인 HO 토큰을 매칭에서 빼는 큰 변화이므로,
  baseline을 원본이 아니라 **branch4(T3-mean)**로 두고 ablation으로 기여를 분리해야 함.

---

## 8. 실행 / Ablation 설계

```bash
cd LAIN_3branch_5; conda activate lain
# run_branch5.sh <SEED> <GPU> [FUSE] [GEOM] [REGION]  (VARIANT 기본 T3)
bash scripts/training/run_branch5.sh 66 0 none  0 0   # = branch4 T3-mean (baseline)
bash scripts/training/run_branch5.sh 66 0 mean  0 1   # +region (모듈3, 핵심·param은 pose_head/geom_enc)
bash scripts/training/run_branch5.sh 66 0 xgate 0 1   # +region +gate (모듈1)
bash scripts/training/run_branch5.sh 66 0 xgate 1 1   # 전부 (region+gate+geom)
```
- baseline = **branch4(T3-mean)**, 원본 LAIN 아님(파라미터 추가 아키텍처 기여라서).
- +region / +xgate / +geom 각각 토글로 모듈 기여 분리, 시드 0/42/66 평균±std.
- claim 분리: "텍스트 효과"=branch4, "이미지 통합"=branch5.

---

## 9. 코드 맵

```
models/LAIN.py
  149  _combine_aspects    T3 합치기 / T1·T2 no-op
  175  _geom_feature       11-d 스케일불변 기하 → geom_enc   (spatial 소스 / 모듈2)
  210  _region_rois        roi_align RoI 풀링 (human/object/교집합 Hard Gate) ← LAIN convention
  250  _fuse_logits        요소별 매칭 + region/xgate/geom 결합  ← 매칭 핵심
  296  compute_sim_scores  텍스트 인코딩 + HO-pair 루프 + local_feat·img_hw 전달
  437  compute_interaction_loss   원본 focal loss (무변경)
  568  forward             DETR(frozen)→CLIP→매칭→loss 순환
  662  build_detector      n_aspect 설정 + 모듈 조건부 생성(zero-init)
utils/args.py             --text_variant/--fuse/--geom/--region/--text_encode/--branch_combine
utils/text_assets.py      T1/T2/T3 classname, 순서 [pose,contact,spatial]
CLIP/clip.py:328          visual encoder가 (global_feat, local_feat) 반환
models/adapters.py:104    LAIN 자신의 roi_align(spatial_scale=14/224) — region 풀링이 이걸 따름
scripts/check_fuse.py / check_build_branch5.py   CPU 검증
```
