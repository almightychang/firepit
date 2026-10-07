# E6 설계 초안: qwen4_exp 로더와 두 모델 공존

상태: 초안 (2026-10-07). Sam 승인 전이며 구현하지 않았다. 범위는 6.0~6.2가 기대는 골격이다. QSA(6.4~6.5), n-gram PLE(6.6~6.7), prefill(6.9)은 이 골격 위에 op와 state를 더하는 자리만 정한다.

근거: HF `modeling_qwen4_exp.py`(transformers v5.16.0), `Qwen/Qwen3.8-Flash-Next` rev `de4b8e4`와 `nvidia/Qwen3.8-Flash-Next-NVFP4` rev `fc694b5`의 config·safetensors header, firepit `95510e5`. [확인]은 코드나 header를 직접 읽은 것이고, [추정]은 읽은 것에서 추론한 것이다.

## 1. Flash-Next forward에서 3.6과 다른 것

```
 3.6 (qwen3_5_moe)                          Flash-Next (qwen4_exp)
 ─────────────────                          ──────────────────────
 R [H] = embed(tok)                         R [S, H] = embed(tok) 를 S개 stream에 복사       S = hc_count = 4
 layer:                                     layer:
   x = rms(R)·(1+γ_in)                        (PLE 층이면 R += ple(R, tok))                   layer 1 하나
   R += mixer(x)                              x, g = hc_mix(R) ; R_s += g_s · mixer(x)
   x = rms(R)·(1+γ_post)                      x, g = hc_mix(R) ; R_s += g_s · moe(x)
   R += moe(x)
 x = rms(R)·(1+γ_final)                     x = hc_mix(R)  (주입 계수 없음, final norm 없음)
 logits = lm_head · x                       logits = lm_head · x
```

HC 한 자리(`Qwen4ExpTextGatedResidual`) [확인: HF 995–1030]:

```
 n   = group_rms(R)                [S, H]   stream마다 RMSNorm, γ_s = 1 + w[s·H .. (s+1)·H]
 a   = silu(W_down · n / S)        [L]      n을 [S·H]로 펴서 GEMV, L = hc_lowrank = 320
 m   = sigmoid(W_up · a)           [S, H]
 x   = (1/S) Σ_s m_s ⊙ n_s         [H]      block 입력 (mixer 또는 MoE)
 g   = 2 · sigmoid(W_inj · n / S)  [S]      주입 계수. final mixer에는 없다
 R'_s = R_s + g_s · block(x)                R은 norm 전 값
```

- layer에 `input_layernorm`, `post_attention_layernorm`이 없고 모델에 `norm`이 없다. HC의 group norm이 그 자리를 맡는다. [확인: header]
- attention은 3.6과 같은 gated attention(q_proj에 gate, q/k norm, sigmoid output gate)에 indexer가 붙은 것이다. indexer는 attention mask만 바꾼다. [확인: HF 811–893]
- GDN의 gated norm 활성 함수가 config `output_gate_type: "sigmoid"`다. 3.6은 이 필드가 없어 `hidden_act`(silu)다. [확인: HF 492, config] 6.3에서 다룬다.

## 2. 먼저 풀 문제: hidden 2560은 2의 거듭제곱이 아니다

3.6의 hidden 2048, MoE intermediate 512는 2의 거듭제곱이었다. Flash-Next는 hidden 2560, intermediate 640, HC 폭 10240이다. 행 전체를 tile 하나(`[1, H]`)로 읽는 커널이 이 값을 받지 못한다. [확인: `MoeDims::new`가 `hidden.is_power_of_two()`를 요구한다, `moe.rs:189`]

| 커널 | 행 tile | 6.x에서 필요 |
|---|---|---|
| `embedding<H>` | `[1, H]` | 6.1 |
| `rms_norm<H>`, `add_norm<H>`, `add<H>` | `[1, H]` | 6.1 (HC group norm), 6.2 |
| `combine`, `combine_add_norm` | `[1, H]` | 6.2 |
| `swiglu<I>` | `[1, I]` | 6.2 (I = 640) |
| GEMV·expert GEMV | K를 32 단위로 반복 | 그대로 됨 |

**우회:** 행을 `[H / C, C]`로 본다. C는 H를 나누는 가장 큰 2의 거듭제곱이다(2560 → 512, 640 → 128, 10240 → 2048). C는 config에서 계산하므로 하드코딩이 아니다.

- 원소별 커널(embedding, add, combine, swiglu)은 grid에 chunk 축을 더한다. block마다 `[1, C]` 하나다.
- norm은 block 하나가 chunk를 순서대로 돈다. 1차 반복에서 제곱합을 모으고, 2차 반복에서 scale·γ를 곱해 쓴다.
- 3.6은 C = H라 chunk가 하나다. 연산 순서가 지금과 같아 결과 비트가 같을 것으로 본다. [추정] 3.6 회귀(engine_verify 3종, decode 속도, PPL)로 확인한다.

이 변경은 3.6 커널을 바꾸는 것이라 6.1 앞에 별도 커밋으로 둔다.

## 3. 두 모델 공존: 입구 한 곳, 축만 선언

### 입구

`ModelConfig::new`가 config 최상위 `model_type`을 한 번 읽어 `Architecture`를 만든다. 그 아래 코드는 모델 이름을 묻지 않고 축만 본다.

```
 config.json ─► ModelConfig::new
                  model_type ─┬─ "qwen3_5_moe" ─► Architecture { residual: Single,         attention: Gated,  ple: [] }
                              └─ "qwen4_exp"   ─► Architecture { residual: Hyper(HcDims),  attention: Sparse(IndexerDims), ple: [1] }
                  그 밖        ─► 에러
                         │
                         ▼
                ModelDims { …, arch: Architecture }  ─► 로더 · plan · session · flow
```

- 축의 값(stream 수, lowrank, indexer 크기, PLE 층)은 모두 text_config에서 읽는다. `qwen4_exp`인데 `hc_count`가 없거나, `qwen3_5_moe`인데 `hc_count`가 있으면 에러다.
- `ple_layer_ids`는 1-based다(`[2]` → layer 1). [확인: HF 1260]
- 테스트 fixture `small-qwen.json`에는 `model_type`이 없다. `"qwen3_5_moe"`를 넣는다.

### 내부 이름

| 후보 | 예 | 장단 |
|---|---|---|
| A. 모델 이름 | `Family::Qwen36`, `Family::FlashNext` | 읽기 쉽다. 하지만 코드 곳곳에 "어느 모델인가" 분기가 생기고, 같은 구조의 다른 모델(Qwen3.8-27B dense 등)이 오면 이름이 거짓이 된다 |
| B. HF `model_type` 그대로 | `ModelType::Qwen35Moe`, `ModelType::Qwen4Exp` | 입구와 1:1이다. 아래 코드에서는 A와 같은 문제가 있다 |
| C. 구조 축 | `Residual::{Single, Hyper}`, `AttentionKind::{Gated, Sparse}`, `ple` | 분기가 "무엇이 다른가"를 말한다. 축 조합이 같은 새 모델은 입구 한 줄만 더하면 된다 |

**추천: C.** `model_type` 문자열은 입구의 `match` 한 곳에만 남는다.

```rust
pub enum Residual { Single, Hyper(HcDims) }            // HcDims { streams, lowrank }
pub enum AttentionKind { Gated, Sparse(IndexerDims) }  // IndexerDims { heads, kv_heads, head_dim, budget, compress_ratio }
pub struct Architecture { pub residual: Residual, pub attention: AttentionKind, pub ple: Vec<usize> }
```

축이 아닌 config 값(GDN gate 활성 함수, rope, expert 수 등)은 지금처럼 각 `*Dims`가 읽는다.

### 갈리는 축과 공통 부품

```
                     Single (3.6)                    Hyper (Flash-Next)
 residual 폭          [B, H]                          [B, S·H]
 block 앞             Norm / AddNorm / CombineAddNorm HcNorm → [down|inject] GEMV → HcLowRank → up GEMV → HcMix
 block 뒤             (위 fusion에 포함)               HcInject
 MoE 끝               CombineAddNorm                  Combine → HcInject
 exit                 final_norm                      final mixer (HcNorm … HcMix)

 attention            Gated                           Sparse = Gated + indexer (6.4)
 PLE                  없음                             layer 1 (6.7)

 공통 (한 벌)          GDN · MoE(router, top-k, expert GEMV, combine) · GEMV · Engine · Session · StepPlan
                      · CUDA graph · DecodeStore/Ctx 접근자 · flow
```

3.6의 `AddNorm`, `CombineAddNorm` fusion은 Single 경로에 그대로 남는다. Hyper 경로는 fusion 없이 시작한다. `HcInject` → 다음 `HcNorm` fusion은 성능 단계(6.10)에서 flow의 생산→소비 기록을 보고 정한다.

## 4. 타입 as-is / to-be

### 가중치

```
as-is
 Model { embedding, layers: Vec<LayerWeights>, final_norm, lm_head, projection_layouts }
 LayerWeights { input_norm, mixer: MixerWeights, post_norm, moe: MoeWeights }

to-be
 Model { embedding, layers: Vec<LayerWeights>, exit: ExitWeights, lm_head, projection_layouts }
 LayerWeights { residual: ResidualWeights, mixer: MixerWeights, moe: MoeWeights }

 enum ResidualWeights {
     Single { input_norm, post_norm },                 // 3.6
     Hyper  { mixer: HcWeights, moe: HcWeights },      // attn_hyper_connection, mlp_hyper_connection
 }
 enum ExitWeights { Norm(Tensor<f32>), Hyper(HcWeights) }

 struct HcWeights {
     norm: Tensor<f32>,                    // [S·H], 로드할 때 1 + w
     projections: Vec<ProjectionGroup>,    // [down | inject] 한 묶음 (exit는 [down])
     up: Weight,                           // [S·H, L]
 }
```

- `[down | inject]`는 같은 입력(n)을 읽는 BF16 두 행렬이다. 기존 `fuse_projections`가 한 묶음으로 이어 붙이고 GEMV tile 배수로 padding한다(324행 → padding).
- `Projection`에 `HcDown(HcSite)`, `HcInject(HcSite)`를 더한다. `HcSite = Mixer | Moe | Exit`다. 한 layer에 HC가 두 자리라 member 이름에 자리가 필요하다.
- `MixerWeights::Attention`의 indexer 가중치는 6.4에서 `Option<IndexerWeights>`로 더한다.

### op

`Op`는 커널 하나 = op 하나를 유지한다(E2.9 결정 2). 과제 문서는 `HcMix`를 op 하나로 적었지만, 그렇게 하면 op 안에서 커널 5개를 돌려 E2에서 검증한 칸과 op가 어긋나고 flow가 내부 버퍼를 못 본다. 그래서 `HcMix`는 op를 넣는 plan helper 이름으로 두고 op는 나눈다.

```
as-is (3.6 layer)
  Gemv [mixer proj] → … mixer … → Gemv out → AddNorm(post) → Gemv [router|shared_gate] → TopK
  → ExpertGateUp → ExpertSwiglu → ExpertDown → CombineAddNorm(next input | final)

to-be, Single: 그대로

to-be, Hyper (layer 하나)
  hc_mix(Mixer):  HcNorm{site} → Gemv{HcProjection(site)} → HcLowRank{site} → Gemv{HcUp(site)} → HcMix{site}
  Gemv [mixer proj] → … mixer … → Gemv out                          → Delta
  HcInject{site: Mixer}       Residual_a + g·Delta → Residual_b
  hc_mix(Moe)
  Gemv [router|shared_gate] → TopK → ExpertGateUp → ExpertSwiglu → ExpertDown
  Combine{layer}              ExpertOut → Delta                    (기존 moe::combine)
  HcInject{site: Moe}         Residual_b + g·Delta → Residual_a
exit
  hc_mix(Exit) → Gemv LmHead
```

| 새 op | 입력 → 출력 | 모양 (B = batch) | 커널 |
|---|---|---|---|
| `HcNorm { layer, site, input }` | Residual → HcNormed | `[B, S·H]`를 `[B·S, H]` view로 | 새 `group_rms_norm` (γ `[S, H]`, block (b, s)) |
| `Gemv { HcProjection(site) }` | HcNormed → Projection(i) | `[B, L + S + pad]` | 기존 GEMV |
| `HcLowRank { layer, site }` | Projection(i).down → HcLow | `[B, L]` | 새 원소별 `silu(x / S)` |
| `Gemv { HcUp(site) }` | HcLow → HcUp | `[B, S·H]` | 기존 GEMV (K = 320) |
| `HcMix { layer, site }` | HcUp, HcNormed → Normed | `[B, H]` | 새 `hc_mix`: `(1/S) Σ_s σ(m_s) ⊙ n_s` |
| `HcInject { layer, site, input, out }` | Residual, Delta, Projection(i).inject → Residual' | `[B, S·H]` | 새 `hc_inject`: `R_s + 2σ(i_s / S) · Δ` |
| `Combine { layer }` | ExpertOut → Delta | `[B, H]` | 기존 `moe::combine` |

- 주입 계수 g는 따로 slot을 두지 않는다. `HcInject`가 묶음의 inject 열(`[B, S]`)을 읽어 block 안에서 `2σ(·/S)`를 계산한다. block마다 scalar 하나라 비용이 없다.
- 1/S, 2 같은 상수는 HF 수식 그대로이고, S는 config에서 온다.
- `Op::layer()`, `Op::kind()`에 새 op를 더한다. flow는 `Ctx` 접근자를 지나므로 따로 할 일이 없다. 수평 합치기 리포트에 `[down|inject]` 묶음이 나와야 한다.

### slot

```
as-is   Residual0/1 [B, H] · Normed [B, H] · … · Projection(i)
to-be   Residual0/1 [B, S·H]            Single은 S = 1이라 지금과 같다
        HcNormed [B, S·H] · HcLow [B, L] · HcUp [B, S·H]     새 slot
```

- residual 폭은 `ModelDims::residual_width()`(= S·H)가 정한다.
- 지금 `DecodeStore::new`는 `Slot::ALL`을 모두 할당한다. 3.6에는 HC slot의 모양(S, L)이 없다. 그래서 op 목록이 실제로 쓰는 slot만 할당한다. 크기 때문이 아니다(B = 4에서 HC slot 합 약 0.3 MB).

### 세션 state

6.0~6.2에서는 바뀌지 않는다. 자리만 적는다.

```
 LayerState::Gdn       { conv, recurrent }                   그대로 (형상만 config에서)
 LayerState::Attention { k, v }  → 6.4: + indexer_k [max_seq, kv, D_idx]
 6.7: PLE 층에 { conv: [S·H, (kernel−1)·ngram], tokens: [ngram−1] }   (세션 recurrent state)
```

### QSA와 PLE 전의 동작

- **QSA 전(6.0~6.3):** 보이는 토큰 수가 `budget + compress_ratio − 1`(2051) 이하면 complete block 수가 `budget / compress_ratio` 이하라 모든 block이 선택된다. 이때 QSA는 dense attention과 같다. [확인: HF 726–753] 그래서 6.4 전에는 `Sparse` 모델의 `max_seq`를 이 값 이하로 제한하고 gated attention을 그대로 쓴다. 넘으면 로드 에러다.
- **PLE 전(6.0~6.6):** PLE 층(layer 1)을 포함하는 prefix는 로드 에러("PLE is not implemented")로 막는다. 조용히 건너뛰면 틀린 logits가 나온다. 6.2 엔진 테스트는 `layers: Some(1)`(layer 0만)로 한다.

## 5. 가중치 로드

### 이름

prefix는 3.6과 같다(`model.language_model.layers.{i}`). [확인: header]

| 무엇 | 이름 | 모양 (BF16) |
|---|---|---|
| HC (layer마다 2자리) | `{i}.{attn,mlp}_hyper_connection.hc_norm.weight` | `[10240]` |
| | `….input_mix_weight_down.weight` / `…up.weight` | `[320, 10240]` / `[10240, 320]` |
| | `….block_inject_weight.weight` | `[4, 10240]` |
| final mixer | `model.language_model.hyper_connection_mixer.{hc_norm, input_mix_weight_down, input_mix_weight_up}` | inject 없음 |
| GDN | `linear_attn.in_proj_{qkv,z,b,a}`, `conv1d`, `A_log`, `dt_bias`, `norm`, `out_proj` | 3.6과 같은 이름, 형상만 다름 |
| attention | `self_attn.{q,k,v,o}_proj`, `q_norm`, `k_norm` + `indexer.*`(6.4) | |
| MoE | HF BF16: `mlp.experts.gate_up_proj [512, 1280, 2560]`, `down_proj [512, 2560, 640]` / NVFP4: `mlp.experts.{e}.{gate,up,down}_proj.*` | 3.6 로더의 두 경로와 같다 |

- `hc_norm`은 `Qwen4ExpTextRMSNorm`이라 3.6 layer norm처럼 로드할 때 `1 + w`다. GDN gated norm은 3.6처럼 `w` 그대로다. [확인: HF 159–163, 172–188]
- 형상과 개수는 모두 `ModelDims`에서 계산한다.

### 로드하지 않는 것

`model.visual.*`, `mtp.*`, `layers.1.ple.ple_embedding.ngram_embedding.*`(6.6), PLE 나머지(6.7 전까지는 위 에러). `Checkpoint::open`은 없는 shard를 건너뛰므로 HF prefix-4 shard 14개로 그대로 열린다. [확인: `checkpoint.rs:215`]

### 두 체크포인트

| | HF BF16 prefix-4 (6.0~6.2 비교용) | NVIDIA NVFP4 (6.8~) |
|---|---|---|
| 위치 | GB10 `/work/qwen3.8-flash-next-prefix4` | 아직 안 받음 |
| routed expert | BF16 3D 묶음 | NVFP4, expert별 gate/up/down |
| shared expert | BF16 | **BF16** |
| projection·HC·router·lm_head | BF16 | BF16 |
| ModelOpt `quant_algo` | — | `NVFP4` (group 16, `input_scale` 있음), MTP expert `FP8_BLOCK_SCALES`, n-gram `FP8` |

NVFP4 쪽에서 지금 로더가 막히는 곳이 셋이다. [확인: config·header와 `config.rs`, `model.rs` 대조]

1. `ModelOptConfig::parse`는 `W4A16_NVFP4`와 `FP8`만 받는다. Flash-Next는 `NVFP4`(W4A4로 보정한 체크포인트)라 거부된다.
2. 같은 파일의 `quantized_layers`에 MTP expert(`FP8_BLOCK_SCALES`)와 n-gram table(`FP8`)이 있다. 로드하지 않을 module인데 parse 단계에서 거부된다.
3. `load_moe`는 shared expert를 "항상 선택되는 마지막 expert"로 routed expert와 한 행렬에 쌓는다. 그래서 두 형식이 같아야 한다. 3.6 NVFP4는 같았지만 Flash-Next는 routed NVFP4, shared BF16이다.

제안:

1. `NVFP4`는 weight-only로 읽는다(`input_scale` 무시, 활성값은 f32 그대로). W4A4보다 정밀도가 높거나 같고 3.6과 같은 커널을 쓴다.
2. 모르는 `quant_algo`는 parse에서 거부하지 않고 기록해 두었다가, 그 형식의 가중치를 실제로 로드할 때 에러를 낸다.
3. 형식이 다르면 shared expert를 따로 둔다(`MoeWeights { gate_up, down, shared: Option<SharedExpert> }`). MoE 단계는 이미 토큰마다 launch한다(E2.9 결정 5). 그래서 토큰 b의 `ExpertUp` 행 `b·(k+1)+k`는 연속된 한 행이고, 그 행만 dense GEMV로 채우면 된다. combine은 지금처럼 shared를 k+1번째 expert로 더한다. 형식이 같으면(3.6) 지금처럼 쌓는다.

1·2는 6.0, 3은 6.3이나 6.8에서 한다. 6.0~6.2 비교는 BF16이라 3이 없어도 된다.

## 6. 6.0 정답지와 Rust 테스트

### HF trace (bench pane, `tools/reference/trace_qwen38.py` 예정)

3.6 `trace_qwen36.py`와 같은 틀을 제안한다. 파일은 `refs/qwen38-prefix4.safetensors`, metadata `tokens`.

| key | 모양 | 6.x |
|---|---|---|
| `step{t}/residual{i}` (i = 0..4) | `[S·H]` | 6.0: residual0 = embedding을 S번 복사한 layer 0 입력, residual{i} = layer i−1 출력 (final mixer 전) |
| `step{t}/exit_mix`, `step{t}/logits` | `[H]`, `[vocab]` | 6.1: final mixer와 lm_head를 residual0에 적용 (0층 모델) |
| `step{t}/logits_after{i}` (i = 1..4) | `[vocab]` | 6.2·6.8: final mixer + lm_head를 residual{i}에 적용 (prefix i 모델) |
| `step{t}/layer{l}/hc/{attn,mlp}/{normed, mix, mixed, inject, block_out, out}` | 1절 기호 n, m, x, g, block(x), R' | 6.2 |

- `output_hidden_states`가 layer 입력 embedding을 첫 항목으로 넣는지 확인하지 못했다. [미확인] 그래서 residual은 hook(layer 0 pre-hook, layer마다 forward hook)으로 직접 남기기를 제안한다.
- prefix-4 HF forward에는 layer 1 PLE가 들어간다. n-gram 행은 range 요청으로 받은 행만 담은 lookup을 쓴다(e6-prerequisites 3절 A안). residual2..4와 `logits_after{2..4}`는 이 lookup에 기대고, 6.0~6.2 테스트는 residual0, residual1, `logits_after1`만 쓴다.

### Rust 테스트 (3.6 `tests/reference.rs`, `engine.rs` 방식)

- 정답지는 `SafetensorsFile::open(refs)`, `refs.tensor(key)`, `refs.metadata("tokens")`로 읽는다.
- 모델 경로는 3.6처럼 `~/Models` 고정이 아니라 환경 변수 `FIREPIT_QWEN38_MODEL`이다. 3.6의 `FIREPIT_NVFP4_MODEL` 선례를 따른다. GB10 pod 경로를 넘기기 위해서다. 없으면 테스트가 에러로 끝난다.
- 모두 `#[ignore]`이고 GB10에서 Sam 승인 후 돌린다.

| 덩이 | 테스트 | 비교 | 대조 실험 |
|---|---|---|---|
| 6.0 | `flash_next_prefix_loads` | `layers: Some(1)` 로드, layer 종류, HC·MoE 가중치 형상. `Some(2)`는 PLE 에러 | `qwen3_5_moe` 3.6 체크포인트가 Single로 로드 |
| 6.0 | `embedding_streams_match_hf_residual0` | 엔진 `Embed` 출력 = residual0 (비트 일치) | |
| 6.1 | `zero_layer_exit_matches_hf` (Flash-Next판) | op 단위: residual0 → exit HC op들 → exit_mix, logits. top-1 5개 | γ를 `1 + w` 대신 `w`, S 나누기 빼기 |
| 6.2 | `hc_layer_matches_hf` | op 단위: HF residual0을 넣고 layer 0의 HC 중간값과 residual1. 5 step | `2σ` 대신 `σ`, mean 대신 sum, stream 순서 뒤집기 |
| 6.2 | `prefix_one_logits_match_hf` | 엔진 `layers: Some(1)`, eager와 graph → `logits_after1`. top-1 5개 | |

판정은 기존 체계를 따른다. GEMV는 Higham–Mary 상한, 원소별 op는 상대오차다. 작은 무작위 모델 엔진 테스트(batch 동등성, 세션 격리, graph = eager)에 HC fixture(`small-qwen4.json`)를 더한다.

## 7. 커밋 순서와 줄 수 (추정, 보수적)

| 커밋 | 내용 | 줄 |
|---|---|---|
| 0 | 행 chunk 커널(2절): embedding, rms_norm, add_norm, add, combine, combine_add_norm, swiglu, `MoeDims` 조건. 3.6 회귀 | 커널 +150 / 수정 ~150, 호출부 수정 ~60, 단위 테스트 +120 |
| 6.0 | `Architecture` 입구, `HcDims`·`IndexerDims` parse, `ResidualWeights`/`ExitWeights`/`HcWeights` 로드, quant parse 1·2, PLE·QSA 가드, fixture `model_type`, 로드 테스트 | config +150, model +180, 테스트 +120 |
| 6.1 | `group_rms_norm`, `hc_lowrank`, `hc_mix` 커널과 oracle PBT. exit op(`HcNorm`…`HcMix`), op 단위 HF 비교 | 커널 +120, plan/execute +150, 테스트 +250 |
| 6.2 | `hc_inject`, `Combine` op, Hyper layer op 목록, slot 할당을 op 기준으로, 엔진 fixture 테스트, HF 비교 | 커널 +50, plan/execute/store +250, 테스트 +350 |

합: 약 +2,000 / 수정 ~210. unsafe 0, `vendor/cutile-rs` 수정 없음.

## 8. 위험과 검증

| 위험 | 검증 |
|---|---|
| 커밋 0이 3.6 결과를 바꿈 | 컨테이너 `scripts/dev.sh test --workspace`. GB10에서 engine_verify 정답지 3종, decode 속도, PPL을 커밋 전후로 (`spark-bench.sh B A`) |
| chunk norm이 GB10에서 느림 (H/C = 5 반복) | 3.6은 반복 1이라 영향 없음. Flash-Next 속도는 6.10에서 잰다 |
| HC GEMV(K = 320, 행 324+pad)가 SM을 못 채움 | 정확성과 무관. flow·bench로 6.10에서 본다 |
| `HcInject`의 g를 block마다 다시 계산 | stream당 scalar 하나. 문제면 HcLowRank가 g도 쓰게 바꾼다 |

## 9. 결정할 것

| # | 결정 | 추천 |
|---|---|---|
| 1 | 내부 타입 이름 | C. 구조 축(`Residual`, `AttentionKind`, `ple`). `model_type`은 입구 `match`에만 |
| 2 | `HcMix`를 op 하나로 할지, 커널 단위 op 5개로 나눌지 | 나눈다(E2.9 결정 2). `hc_mix(site)`는 plan helper 이름 |
| 3 | hidden 2560 대응 | 행 chunk(C = H를 나누는 가장 큰 2의 거듭제곱)로 기존 커널을 바꾸고, 3.6 회귀 후 6.1 앞에 커밋 |
| 4 | 6.4 전 QSA | `max_seq ≤ budget + compress_ratio − 1`로 제한하고 gated attention 사용 (이 범위에서 HF와 수식이 같음) |
| 5 | 6.7 전 PLE 층 | 로드 에러. 6.2 엔진 테스트는 prefix 1 |
| 6 | NVFP4 `NVFP4`(W4A4) 체크포인트 | weight-only로 사용(`input_scale` 무시) |
| 7 | shared expert BF16, routed NVFP4 | 형식이 다르면 shared를 따로 두고 토큰별 shared 행만 dense GEMV. combine은 그대로 |
| 8 | 로드하지 않는 module의 모르는 quant 형식 | parse에서 기록만 하고, 로드할 때 에러 |
| 9 | trace key 형식(6절) | bench pane과 이 표로 맞춘다. 모델 경로는 `FIREPIT_QWEN38_MODEL` |
| 10 | slot 할당 | op 목록이 쓰는 slot만 할당 |
