# Vision-Language Module 12 — VLM Serving

## 00 Why This Module Exists

A text chat request might carry a few hundred prompt tokens. Attach one full-HD screenshot to a native-resolution VLM and the same request can carry more than two thousand visual tokens, produced by a vision encoder that runs before the decoder sees anything.
- Those visual tokens are prefilled like text, hold KV cache for the whole request lifetime, and compete with other requests for batch slots.
- The encoder pass is a second, separate piece of work. It is not always small, and in current engines it is not chunked the way decoder prefill is.
- Caches that skip the encoder or the prefill are only correct if their key really identifies the image, the preprocessing and the model. Several real advisories show what happens when it does not.

A serving stack tuned for text therefore loses KV capacity, decode tail latency and sometimes correctness when images arrive, often without any error in the logs.

```mermaid
flowchart LR
    I["image bytes"] --> AD["admission: decode, pixel limits"] --> P["resize / tile"] --> E["vision encoder"] --> PJ["projector / merge"] --> V["visual embeddings"]
    EC["encoder cache (mm_hash)"] -. "hit skips E" .-> V
    T["text prompt"] --> TT["text tokens"]
    V --> PF["decoder prefill (chunked)"]
    TT --> PF
    PF --> KV["KV cache held until request ends"] --> D["decode steps"]
```
- Legend: KV: key/value cache; prefill: the forward pass over the whole prompt before the first output token; mm_hash: the multimodal item identifier the engine caches by.

*Notation note.*
- $N_v$ is visual tokens per request, $N_t$ text prompt tokens, $N_o$ generated tokens, $P = N_v + N_t$ the prompt length.
- $b$ is KV bytes per decoder position; $L$, $n_{kv}$, $d_h$, $s$ are decoder layers, KV heads, head dimension and bytes per element.
- $B$ is the per-iteration token budget (`max_num_batched_tokens` in vLLM) and $D$ the number of running decodes.
- $t_{\text{enc}}$ is the time of one encoder pass for one item; $t_{\text{dec}}$ the time of one decode iteration.
- TTFT: time to first token; ITL/TBT: inter-token latency (time between tokens); TPOT: time per output token.

Scope boundaries:
- Resize, crop, normalize and patchify contracts, and fixed-resolution token counts, belong to Vision-Language Module 01; tiling/AnyRes, native-resolution packing and encoder-side token merging as *model design* belong to Vision-Language Module 02. This module uses their token counts as serving inputs.
- Projector, Q-Former, resampler and cross-attention connectors as architecture belong to Vision-Language Module 05.
- Benchmark scoring and statistical comparison of reduced-token models belong to Vision-Language Module 11; this module requires per-slice measurement but does not re-teach it.
- General KV paging and prefix caching are core [Module 03](../../advanced-ai-engineering/03-kv-cache-engineering/README.md); continuous batching, chunked prefill and queueing are core [Module 04](../../advanced-ai-engineering/04-serving-scheduling-capacity/README.md); the multimodal stage ledger is core [Module 21](../../advanced-ai-engineering/21-multimodal-ai-systems/README.md). This module applies them to VLM serving decisions.

**Research cutoff:** 2026-12-22.
- Papers were checked by arXiv API or abstract page; ModServe, EPD, Rocks-Pebbles-Sand, FastV and Sarathi-Serve sections were read via PDF text extraction. All paper gains are author-reported.
- vLLM, SGLang, transformers, FastV and VisionZip were read statically at the commits in §05 on 2026-12-22; a verification pass on 2026-12-23 re-read FastV, vLLM's Qwen3-VL path, the cited issues and advisories, and the venue records. Nothing was executed against an engine. GitHub issue timings are reporter-measured and were not reproduced.
- No verification items are open. The Qwen3-VL factor-32 serving path (CLM-008) is confirmed by a static trace of vLLM's `qwen3_vl.py`, not by a run; venues are in CLM-018.
- The earlier revision's GPU throughput, iteration-time and TFLOP/s figures were illustrative; they are removed, not re-labelled as measurements.

**Module Orientation**

- **Engineering problem:** serve image-bearing requests next to conversational text traffic without collapsing KV capacity or decode tail latency, without serving wrong cached features, and with a measured account of what each visual token costs.
- **What you will do:**
  - compute visual tokens and KV bytes per request from configs and check them against engine counters;
  - decompose image TTFT into preprocessing, encoder and decoder prefill, and compare the measured encoder share with a FLOP estimate;
  - read an engine's encoder cache and hashing code and decide what a cache hit proves;
  - measure how image bursts stall decodes even with chunked prefill on;
  - price encode/prefill/decode disaggregation, including its transfer hop and the cases where it loses;
  - measure the quality-latency frontier of visual token reduction per slice;
  - set admission limits and failure isolation so one image cannot take down a shared engine.
- **Environment:** one GPU (a 24 GB card runs a ~7B VLM in bf16 with short contexts), vLLM or SGLang with VLM support, Python 3.10+, a request replayer, and a small evaluation set with document/OCR, localization and general-photo slices. The arithmetic check runs on CPU with the standard library.
- **Evidence rule:** separate source observations (**O**), derivations (**D**) and telemetry-dependent hypotheses (**H**). Paper and issue numbers are author- or reporter-reported and scoped to their model, hardware and baseline.
- **If You Only Have One Week**: Lessons 12.1, 12.3 and 12.4. They give the token/KV ledger, what an encoder-cache hit proves, and why image bursts stall decodes despite chunked prefill. TTFT decomposition, disaggregation, reduction and admission build on those three.

## 01 Baseline Assumptions

- Core [Module 03](../../advanced-ai-engineering/03-kv-cache-engineering/README.md): KV bytes per token, paged allocation, prefix caching and eviction.
- Core [Module 04](../../advanced-ai-engineering/04-serving-scheduling-capacity/README.md): TTFT/TPOT decomposition, continuous batching, chunked prefill (Lesson 4.3), admission control (Lesson 4.6).
- Core [Module 21](../../advanced-ai-engineering/21-multimodal-ai-systems/README.md): the multimodal stage ledger (Lesson 21.1) and multimodal batching and caching (Lesson 21.3).
- Vision-Language Modules 01, 02 and 05: patches, resize rules, tiling and projectors, used here as given token counts.
- Mathematical prerequisites: byte and FLOP arithmetic, ceiling division, ratios, and percentile latency.

## 02 Target Mastery

```yaml
depth_contract:
  conceptual: REQUIRED
  mechanistic: REQUIRED
  mathematical: REQUIRED
  quantitative: REQUIRED
  implementation: REQUIRED
  source_code: REQUIRED
  instrumentation: REQUIRED
  experimental: REQUIRED
  statistical: SELECTIVE
  production_reasoning: REQUIRED
  failure_analysis: REQUIRED
  falsification: REQUIRED
  security: REQUIRED
  economics: SELECTIVE
  architecture_tradeoff: REQUIRED
  research_connection: SELECTIVE

estimated_effort:
  instruction: 7h
  guided_practice: 3.5h
  labs: 16h
  assessment: 3h
  source_trace: 2h
  total: 31.5h
```

Lesson instruction totals 420m (seven lessons at 60m); guided practice totals 210m (seven at 30m). LABs A–E total 16h (3h + 3h + 3h + 4h + 3h). The 2h source-trace budget covers vLLM, SGLang, transformers, FastV and VisionZip together.

Security is REQUIRED here, not NOT_APPLICABLE: a shared VLM endpoint runs caches keyed by client-influenced identifiers and decodes untrusted media inside the serving process, and both have produced real advisories (CLM-017, CLM-032).

The learner must be able to predict a VLM request's visual tokens, KV footprint and prefill work from its images and the deployed configs; decompose and measure its TTFT; state what an encoder or prefix cache hit proves; explain and measure why image traffic hurts text tail latency even under chunked prefill; decide on disaggregation and token reduction from replayed traffic and per-slice quality; and keep one hostile or malformed image from corrupting or stopping a shared engine.

### LAYER 1: KNOWLEDGE / INSTRUCTIONAL LAYER

## 03 Knowledge Map

```mermaid
flowchart TD
    ADM["admission: pixels, items, decode limits"] --> IMG["image contract: resize, tiles, max_pixels"]
    IMG --> TOK["visual token count N_v"]
    TOK --> KV["KV ledger: N_v x b, held for request lifetime"]
    TOK --> ENC["encoder pass t_enc (atomic per item)"]
    TOK --> PF["decoder prefill (chunked by budget B)"]
    ENC --> CACHE["encoder cache: identity = content + processor + model"]
    CACHE --> PF
    ENC --> SCH["scheduler: encoder budget, token budget"]
    PF --> SCH
    KV --> SCH
    SCH --> DIS["topology: shared pool or E / PD / EPD"]
    RED["token reduction: pre-LLM or in-LLM"] --> TOK
    DIS --> OUT["TTFT, text ITL p99, capacity, energy"]
    RED --> Q["per-slice quality"]
```
- Legend: E / PD / EPD: encoder separated from prefill+decode, or all three separated.

Keep four loss boundaries separate:

1. **Token loss:** the image contract produces more visual tokens than the task needs (a `max_pixels` or tiling choice), so KV and prefill grow before any scheduling decision.
2. **Encoder loss:** the encoder pass is long, repeated or on the decoder's critical path, so TTFT and decode stalls grow even when decoder prefill is chunked.
3. **Scheduling/topology loss:** the token budget, encoder budget, admission policy or pool split lets one class of request starve another.
4. **Identity/correctness loss:** a cache hit, a pruning rule or a throughput flag returns features that are not the ones this request should see; the answer is wrong while every latency metric improves.

The learner should be able to name which boundary a given symptom crosses before changing any flag.

## 04 Lessons

### Lesson 12.1 — Visual Tokens and the KV Ledger

**Engineering Question:** How many decoder positions and KV bytes does one image cost on the deployed checkpoint, and how many image requests fit next to text traffic?

**Concepts & Definitions:**
- **Visual token count $N_v$:** the number of decoder positions an image occupies. It is set by the image contract (resize rule, tiles, merge factor, separator tokens), not by the image file.
- **LLaVA-1.5 contract:** CLIP ViT-L/336 with an MLP projector; the HF config sets image size 336, patch 14, `vision_feature_select_strategy` "default" at layer −2, and vLLM's `get_num_selected_vision_tokens` drops the CLS token, so 577 encoder positions become 576 visual tokens (**O**, CLM-002).
- **LLaVA-NeXT (AnyRes) contract:** `image_grid_pinpoints` default `[[336, 672], [672, 336], [672, 672], [1008, 336], [336, 1008]]`; vLLM counts base features + unpadded grid features + one newline token per grid row (**O**, CLM-005).
- **Native-resolution contract (Qwen2-VL family):** `smart_resize` rounds each side to a multiple of `factor` = patch × merge (14 × 2 = 28), then rescales into `[min_pixels, max_pixels]`; tokens are $(h/28)(w/28)$ (**O**, CLM-004). Qwen2-VL's "naive dynamic resolution" makes tokens grow with area, and the authors report no single fixed resolution is best on all benchmarks (**O**, CLM-006).
- **`max_pixels`:** the area cap. The shipped Qwen2-VL-7B-Instruct preprocessor sets 12,845,056; the library signature default is 1,003,520 (**O**, CLM-003, CLM-004).
- **KV bytes per position $b$:** $2 L n_{kv} d_h s$. Grouped-query attention (GQA) lowers $n_{kv}$ below the query head count. Qwen2-VL-7B has 28 layers and 4 KV heads with head dim 128 (**O**, CLM-003); LLaVA-1.5-7B's Llama decoder has 32 layers and 32 KV heads (**O**, CLM-002).
- **Paged KV:** allocation in blocks. Kwon et al. found profiled systems used only 20.4–38.2% of KV memory for token states before paging (**O**, CLM-001). Paging removes fragmentation; it does not shrink $N_v$.

**Mechanism Explanation:**
- Visual positions are ordinary positions to a decoder-only VLM. Each costs $b$ bytes in every layer for as long as the request lives.
- Unlike decode tokens, which arrive one per step, an image's $N_v$ positions all arrive at prefill. A request's KV peak is set at admission.
- The same image can cost very different $N_v$ on two deployments of the "same" model: the checkpoint's preprocessor config, the library default and per-request overrides are three different contracts. vLLM's Qwen2-VL path passes `max_pixels = size["longest_edge"]` from the loaded processor config (**O**, CLM-004).
- "Tiles × 576" is a simplification. The LLaVA-NeXT count adds newline tokens and drops padded rows (**O**, CLM-005).
- GQA changes absolute capacity, not the ratio of image to text requests: the ratio of their KV equals the ratio of their token counts (**D**, CLM-009).
- Frontier note: Qwen3-VL-8B's preprocessor uses patch 16 and merge 2, so its resize factor is 32, not 28, with `shortest_edge` 65,536 and `longest_edge` 16,777,216 (**O**, CLM-007). vLLM's `Qwen3VLProcessingInfo._get_vision_info` calls transformers' `smart_resize` with `factor = patch_size * merge_size` and `min_pixels`/`max_pixels` from `size["shortest_edge"]`/`size["longest_edge"]` (**O**, static trace, not run; CLM-008).

**Quantitative Model / Derivation:**

$$
b = 2\,L\,n_{kv}\,d_h\,s, \qquad M_{\text{req}} = (N_v + N_t + N_o)\,b, \qquad \frac{M_{\text{img}}}{M_{\text{txt}}} = \frac{N_v + N_t^{\text{img}}}{N_t^{\text{txt}} + N_o^{\text{txt}}}
$$

$$
N_v^{\text{Qwen2-VL}} = \frac{\hat h}{28}\cdot\frac{\hat w}{28}, \qquad \beta = \sqrt{\frac{h\,w}{\text{max\_pixels}}}, \qquad \hat h = 28\Big\lfloor \frac{h}{28\beta} \Big\rfloor \ \text{ if } \ 28^2\Big[\frac{h}{28}\Big]\Big[\frac{w}{28}\Big] > \text{max\_pixels}
$$

where:
- the factor 2 counts keys and values; $s = 2$ bytes for bf16;
- $M_{\text{req}}$ is the request's KV footprint at its end; $N_o$ grows during decode;
- $[\cdot]$ is rounding to the nearest integer; $\hat h, \hat w$ are the resized sides (symmetric for $\hat w$);
- if the rounded area is below `min_pixels`, the rule scales up with $\lceil\cdot\rceil$ instead.

Step by step:
1. Read $L$, $n_{kv}$, $d_h$ and dtype from the decoder config of the deployed revision.
2. Compute $b$.
3. Read the image contract from the deployed processor config (patch, merge, pixel limits or grid pinpoints).
4. Compute $N_v$ for the real input sizes, including base images, newline or separator tokens.
5. Multiply by $b$, and compare per-request KV to your free KV budget.

**Break cases:**
- Using the library default `max_pixels` in capacity planning while the server loads the checkpoint's 12,845,056: a full-HD screenshot costs 2.2× the plan, while images already under 1,003,520 pixels do not change (Guided Practice (a)) (**D**, CLM-009).
- Assuming 576 tokens per tile for an AnyRes model: off by the newline and unpadding terms.
- Planning a Qwen3-VL fleet with factor 28: wrong grid, wrong count.
- Counting visual KV but not the image request's own text tokens.

**Worked Example (two decoders, one screenshot):**
- LLaVA-1.5-7B: $b = 2 \cdot 32 \cdot 32 \cdot 128 \cdot 2 = 524{,}288$ B = 0.5 MiB; one 576-token image is 288 MiB (**D**, CLM-009).
- Qwen2-VL-7B: $b = 2 \cdot 28 \cdot 4 \cdot 128 \cdot 2 = 57{,}344$ B = 56 KiB, 9.1× smaller per position because of GQA and fewer layers.
- A 1080 × 1920 screenshot under the checkpoint's `max_pixels` 12,845,056: rounded to 1092 × 1932 (area under the cap), $39 \cdot 69 = 2{,}691$ tokens, 147.2 MiB.
- The same screenshot under `max_pixels` 1,003,520: $\beta = \sqrt{2{,}073{,}600 / 1{,}003{,}520}$, resized to 728 × 1316, $26 \cdot 47 = 1{,}222$ tokens, 66.8 MiB: a 2.2× change from one knob (**D**, CLM-009).
- LLaVA-NeXT 672 × 672: $576 + 48^2 + 48 = 2{,}928$ tokens, 1,464 MiB at 0.5 MiB, not $5 \times 576 = 2{,}880$ (**D**, CLM-009).
- Capacity in an illustrative 12 GiB of free KV: $\lfloor 12 \cdot 2^{30} / (2{,}691 \cdot 57{,}344) \rfloor = 83$ screenshots' visual KV, versus 449 text turns of 500 tokens. The ratio 2,691/500 = 5.38 is the same for any $b$ (**D**, CLM-009).
- Qwen3-VL-8B (factor 32, limits 65,536 / 16,777,216; static trace of vLLM, not run): the same screenshot becomes 1088 × 1920 and $34 \cdot 60 = 2{,}040$ placeholder tokens, excluding the vision start/end tokens (**O**, CLM-008). Its decoder config (36 layers, 8 KV heads, head dim 128, bf16) gives $b = 2 \cdot 36 \cdot 8 \cdot 128 \cdot 2 = 147{,}456$ B = 144 KiB, so the screenshot holds 286.9 MiB of KV: fewer tokens than Qwen2-VL-7B but about twice the bytes (**O**, CLM-008).

**Knowledge Check:** Why does GQA leave the image-to-text capacity ratio unchanged? A 1080 × 1920 screenshot costs 2,691 tokens on one Qwen2-VL server and 1,222 on another with the same weights. Name two places the difference can come from.

**Guided Practice:** (a) Compute $N_v$ and KV MiB on Qwen2-VL-7B for a 1280 × 720 screenshot under both `max_pixels` values. (b) For your serving model, send one image with an empty text prompt, read `prompt_tokens` from the usage field, and reconcile it with your hand count.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) Under 12,845,056: rounded 728 × 1288, $26 \cdot 46 = 1{,}196$ tokens, about 65.4 MiB. Under 1,003,520: the rounded area 937,664 is under the cap, so the same 1,196 tokens. Both caps give the same count here because the image is already small.
  - (b) A config extract with every field used, a hand count, and the engine count; any difference explained by a named term (template tokens, separators, newline rows).
- *Common Failure*: reading `max_pixels` from the library signature instead of the deployed processor config.
- *Diagnostic Hint*: subtract the text-only prompt count from the image prompt count; the remainder is $N_v$ plus image placeholder tokens.
- *Concept to Revisit*: Image contract; KV bytes per position.

**Learning Outcome:** Compute visual tokens and KV bytes per request from the deployed configs, and verify them against the engine's own token count.

*(Effort: 60m instruction, 30m practice)*

### Lesson 12.2 — Vision Prefill and TTFT: Where the First Token Waits

**Engineering Question:** Where does an image request's time to first token go, and is the vision encoder a small or a large share of it?

**Concepts & Definitions:**
- **Stage spans:** preprocessing (decode, resize), encoder pass, projector, decoder prefill, first decode step; plus queueing before any of them.
- **Encoder share of TTFT:** encoder span divided by TTFT on an otherwise idle engine.
- **Measured encoder shares (author-reported):** ModServe reports image encoding at 79% and 65% of TTFT for the cross-attention models Llama3.2-11B and 90B, and 25% and 54% for the decoder-only InternVL-26B and NVLM-D-72B, with preprocessing a minor share. These shares are stated in the Section 3.1 text and plotted in Figure 5, not tabulated; TTFT there is preprocessing + encoding + LLM prefill at the default tensor parallelism of ModServe's Table 1 (**O**, CLM-010).
- **Cross-attention VLM:** image features enter the decoder through cross-attention layers instead of as prompt positions, so decoder prefill sees few or no visual positions while the encoder still runs. Its encoder share is therefore not comparable one-to-one with decoder-only models (**O**, CLM-010).
- **First-order FLOP model:** $F \approx 2PN$ forward FLOPs for $P$ parameters and $N$ tokens. It predicts work, not time.

**Mechanism Explanation:**
- An image request runs two serial passes before the first token: the encoder over patches, then the decoder over $P = N_v + N_t$ positions.
- A FLOP count for a LLaVA-1.5-style model, with round assumptions of a 0.3B encoder and a 7B decoder, gives the encoder about 3.5% of the work (**D**, CLM-011). The earlier revision of this module stopped there and called the encoder "a small share".
- Measurements disagree with that conclusion for many models. Encoder share depends on encoder size (InternVL and NVLM use large vision towers), architecture (cross-attention), images or tiles per request, and achieved utilization: an encoder run per item at small batch can achieve far less of the GPU's peak than a long decoder prefill (**O**, CLM-010).
- Token counts also differ by an order of magnitude across contracts: ModServe's Table 1 lists LLaVA-OneVision at $10 \times 729 = 7{,}290$ image tokens for an 896 × 896 image (**O**, CLM-010).
- So the encoder share is WORKLOAD-DEPENDENT and must be measured on the deployed model before choosing between encoder caching, encoder disaggregation and decoder-side optimizations. The prediction to test is that measured share exceeds the FLOP share and grows with images per request (**H**, CLM-012).

**Quantitative Model / Derivation:**

$$
F_{\text{enc}} \approx 2\,P_{\text{enc}}\,N_{\text{patch}}, \qquad F_{\text{dec}} \approx 2\,P_{\text{dec}}\,(N_v + N_t), \qquad \phi_{\text{FLOP}} = \frac{F_{\text{enc}}}{F_{\text{enc}} + F_{\text{dec}}}, \qquad \phi_{\text{time}} = \frac{F_{\text{enc}}/\Theta_{\text{enc}}}{F_{\text{enc}}/\Theta_{\text{enc}} + F_{\text{dec}}/\Theta_{\text{dec}}}
$$

where:
- $P_{\text{enc}}, P_{\text{dec}}$ are encoder and decoder parameter counts; $N_{\text{patch}}$ the encoder positions (tiles × patches);
- $\Theta_{\text{enc}}, \Theta_{\text{dec}}$ are the FLOP/s each pass actually achieves;
- $\phi_{\text{FLOP}}$ is the share of work, $\phi_{\text{time}}$ the share of time.

Step by step:
1. Each weight does one multiply and one add per token: $2P$ FLOPs per token, $2PN$ per pass (attention's $N^2$ term is ignored, so this is a lower bound).
2. The work share uses FLOPs only.
3. The time share divides each pass by its achieved throughput. If $\Theta_{\text{enc}} \ll \Theta_{\text{dec}}$, $\phi_{\text{time}} \gg \phi_{\text{FLOP}}$.
4. $\Theta$ values cannot be derived from a spec sheet; they come from spans measured in LAB B.

**Break cases:**
- Measuring TTFT at the client and attributing all of it to the model, including image download, queueing and preprocessing.
- Estimating encoder share from one image and deploying for multi-image or video requests.
- Comparing encoder shares between a cross-attention and a decoder-only VLM as if they were the same pipeline.
- Optimizing decoder prefill (for example token pruning inside the LLM) when the encoder dominates TTFT.

**Worked Example (FLOP share versus measured share):**
- Assumed for arithmetic: 0.3B encoder parameters, 577 encoder positions, 7B decoder, 576 visual + 100 text tokens.
- $F_{\text{enc}} = 2 \cdot 0.3 \times 10^9 \cdot 577 = 3.46 \times 10^{11}$; $F_{\text{dec}} = 2 \cdot 7 \times 10^9 \cdot 676 = 9.46 \times 10^{12}$; $\phi_{\text{FLOP}} = 3.5\%$ (**D**, CLM-011).
- For the time share to reach 25% (InternVL-26B's reported share, a different model), the encoder would have to achieve about 9× lower FLOP/s than the decoder on this model, or the encoder would have to be far larger. Either is plausible; neither is derivable from the FLOP count.
- Decision: do not quote a FLOP share as a TTFT share. Measure spans on the deployed model.

**Knowledge Check:** Why can encoder caching by image hash cut GPU time per request a lot while TTFT barely moves, and in which models would the opposite hold? Why is a cross-attention VLM's encoder share large even when its decoder prefill is short?

**Guided Practice:** (a) With $\phi_{\text{FLOP}} = 3.5\%$, find the ratio $\Theta_{\text{dec}}/\Theta_{\text{enc}}$ that gives $\phi_{\text{time}} = 25\%$. (b) Instrument one request with spans for preprocessing, encoder, decoder prefill and first decode on one clock, on an idle engine, for 1, 2 and 4 images.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) $\phi_{\text{time}} = x/(x + F_{\text{dec}}/F_{\text{enc}})$ with $x = \Theta_{\text{dec}}/\Theta_{\text{enc}}$; $F_{\text{dec}}/F_{\text{enc}} = 27.3$, so $x = 0.25 \cdot 27.3 / 0.75 \approx 9.1$.
  - (b) A span table per image count with repeats and intervals, the measured encoder share, and the FLOP share for comparison.
- *Common Failure*: reporting client TTFT only, so queueing and download hide the encoder span.
- *Diagnostic Hint*: run one request alone first; queueing should be near zero, and the remaining gap from the FLOP prediction is utilization.
- *Concept to Revisit*: Stage spans; core [Lesson 21.1](../../advanced-ai-engineering/21-multimodal-ai-systems/README.md) stage ledger.

**Learning Outcome:** Decompose image TTFT into measured spans, and decide from measurement, not FLOP counts, whether the encoder is worth optimizing.

*(Effort: 60m instruction, 30m practice)*

### Lesson 12.3 — Encoder Caches and Multimodal Prefix Caches: What a Hit Proves

**Engineering Question:** When can a serving engine skip the encoder or the prefill for a repeated image, and what must the cache key contain for the skipped work to be the right work?

**Concepts & Definitions:**
- **Encoder cache:** stores encoder (projector) outputs per multimodal item. In vLLM, `EncoderCacheManager` counts capacity in encoder embeddings, reference-counts entries per request, keeps unreferenced entries in a `freeable` set and evicts the oldest first ("Older entries are evicted first."); entries are keyed by `mm_hash = request.mm_features[input_id].identifier` (**O**, CLM-013).
- **Default sizes:** vLLM sets the per-step encoder compute budget `max_num_encoder_input_tokens` and the cache `encoder_cache_size` both to `max_num_batched_tokens` (the cache raised to the largest single item if that would not fit); its docstring notes this caps cross-request reuse at `max_num_batched_tokens / tokens_per_item` items. The OpenAI API server defaults `max_num_batched_tokens` to 16384, 8192 or 2048 by device memory (**O**, CLM-014).
- **Content hash:** vLLM's `get_mm_hashes` hashes `model_id`, the item, `media_io_kwargs` and `mm_processor_kwargs`, tagged `content:`. `MultiModalHasher` serializes PIL images as mode + `np.asarray` data (shape included) + palette, with blake3 by default (**O**, CLM-016).
- **Client uuid:** if a client supplies a multimodal uuid and no such kwargs, vLLM uses `uuid:` + the uuid, with no binding to the content (**O**, CLM-016).
- **Multimodal prefix cache:** reuses decoder KV for a shared prefix. SGLang's `media_prefix_for_prompt` binds complete media identities into the prefix key ("Bind complete identities at their first token; isolate an uncertain suffix.") (**O**, CLM-017).
- **Position-independent and approximate reuse:** MPIC caches multimodal context independent of position because ordinary prefix caching misses when content before the image differs; VisMemo reuses visual KV approximately (**O**, CLM-019).

**Mechanism Explanation:**
- An encoder cache hit skips the encoder pass; a prefix cache hit skips decoder prefill for the shared prefix. They are different savings with different keys.
- A hit is a claim: "the features I return are what this model would compute for this input with this preprocessing". The key must cover everything that changes the features: pixels and shape, processor settings (`max_pixels`, tiling), and the model.
- Identity defects are not hypothetical:
  - CVE-2025-46722 (affected ≥ 0.7.0, patched 0.9.0): the hasher used only `obj.tobytes()`, so a 30 × 100 and a 100 × 30 image with equal bytes collided; fixed by hashing shape (**O**, CLM-017).
  - GHSA-p92p-rxj5-7p2x (affected < 0.31.0): API-process and engine caches evicted independently, so a reused client uuid resolved to a stale tensor. The advisory's headline impact is an unauthenticated crash of the whole engine when that tensor has a different row count; stale content is the milder case (**O**, CLM-017).
  - vLLM issue 55547 on client uuids as cache keys is still open, and the uuid path has no content binding at the pinned commit. The scheduler's `_reject_on_encoder_cache_embed_mismatch` exists because "A client-provided multimodal UUID may have been reused for different content." (**O**, CLM-016, CLM-017).
  - SGLang issue 44641: caller-declared `mm_hashes` controlled prefix-cache identity (closed); issue 53918 (open) reports occasional descriptions of another request's image, root cause not established (**O**, CLM-017).
- In a multi-tenant endpoint, a cache keyed by anything a client controls is a cross-tenant channel: one tenant can make another receive features for a different image.
- Whether `model_id` distinguishes checkpoint revisions of the same model name was not verified. For any cache shared across engines or deployments, add the checkpoint revision and processor version to the key yourself.
- Default sizes matter more for images than for text: a cache sized to the per-step batch budget holds only a few images, so reuse across requests is small unless the cache is sized on purpose (**D**, CLM-015).
- Beyond exact matches, MPIC reports up to 54% lower response time and VisMemo raises a production-trace hit rate from 27.78% to 61.45% with 48.3% lower prefill latency at 8K input tokens, but VisMemo notes naive reuse injects spurious visual information (author-reported) (**O**, CLM-019). Approximate reuse changes outputs by design and needs a quality gate.

**Quantitative Model / Derivation:**

$$
K_{\text{enc}} = H\big(\text{model rev},\ \text{processor cfg},\ \text{media kwargs},\ \text{mode},\ \text{shape},\ \text{pixels}\big), \qquad n_{\text{items}} = \Big\lfloor \frac{C_{\text{enc}}}{N_v} \Big\rfloor, \qquad C_{\text{enc}}^{\text{default}} = \max(B,\ N_v^{\max})
$$

where:
- $K_{\text{enc}}$ is a sufficient encoder-cache key: every field that changes the features;
- $H$ is a collision-resistant hash (blake3/sha256);
- $C_{\text{enc}}$ is cache capacity in embeddings; $n_{\text{items}}$ how many items of size $N_v$ it can hold at once;
- $B$ is `max_num_batched_tokens`; $N_v^{\max}$ the largest single item.

Step by step:
1. List every input that changes the encoder output; anything missing from $K$ is a correctness bug, not a tuning choice.
2. Replace any client-supplied identifier with a server-computed content hash, or bind the two and reject mismatches.
3. Size $C_{\text{enc}}$ from the reuse you want ($n_{\text{items}}$ × typical $N_v$), not from $B$.
4. For prefix caches, the key is the full token prefix including media identities, plus the decoder checkpoint.

**Break cases:**
- Equal bytes, different shape: collides under a bytes-only hash (CVE-2025-46722).
- Client uuid reused for different content: stale or wrong features, a silent wrong answer, or engine death (CLM-016, CLM-017).
- Encoder upgraded, cache shared across deployments and not invalidated: hits return the old encoder's features.
- Per-request `max_pixels` override with a key that omits processor kwargs: a hit returns features at the wrong resolution. (vLLM includes `mm_processor_kwargs` in the content hash, CLM-016; a hand-built shared cache may not.)

**Worked Example (default cache capacity):**
- Server on a < 70 GiB GPU: $B = 2048$, so $C_{\text{enc}} = 2048$ embeddings (**O**, CLM-014).
- LLaVA-1.5 images (576 each): $\lfloor 2048/576 \rfloor = 3$ items. One Qwen2-VL screenshot (2,691) does not fit; the raise-to-largest-item rule grows the cache to hold exactly one (**D**, CLM-015).
- At 8192: 14 and 3 items. At 16384: 28 and 6 (**D**, CLM-015).
- A support bot whose users re-send the same 20 product screenshots will see almost no cross-request encoder reuse at the default size; at 6 items per cache, the 20-image working set does not fit.

**Knowledge Check:** Which two fields must a shared encoder cache add that a single in-engine cache with one loaded model may not need? Why is a client-supplied uuid acceptable for a single trusted caller and unacceptable on a multi-tenant endpoint?

**Guided Practice:** (a) Size `encoder_cache_size` so a 20-screenshot working set of 2,691-token items fits. (b) In vLLM at the pinned commit, find where the `uuid:` tag is appended in `get_mm_hashes` and where `_reject_on_encoder_cache_embed_mismatch` is called, and state which attack each blocks or does not block.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) $20 \times 2{,}691 = 53{,}820$ embeddings, plus headroom for referenced entries that cannot be evicted.
  - (b) File, line and symbol for both, plus a two-row table: content-addressed path (binds content) versus uuid path (does not; mismatch check catches only what it can compare).
- *Common Failure*: treating a higher hit rate as success without checking that hits return the right features.
- *Diagnostic Hint*: send the same uuid with two different images from two tenants and compare outputs with the uuid removed.
- *Concept to Revisit*: Cache identity; multi-tenant cache.

**Learning Outcome:** Specify a sufficient cache key for encoder and multimodal prefix caches, size the encoder cache for real reuse, and reject identity schemes that a client can steer.

*(Effort: 60m instruction, 30m practice)*

### Lesson 12.4 — Scheduling Mixed Text and Vision Traffic: What Chunked Prefill Does Not Chunk

**Engineering Question:** Which scheduling settings keep conversational decode latency inside its SLO when image-heavy requests arrive, and which stalls can no budget setting remove?

**Concepts & Definitions:**
- **Token budget $B$:** the most tokens one engine iteration processes: one per running decode plus the prefill tokens scheduled in that iteration.
- **Chunked prefill:** split a long decoder prefill into chunks that fit the leftover budget so decodes run every iteration. SARATHI piggybacks decodes onto prefill chunks; Sarathi-Serve picks the budget as the largest batch that meets the TBT SLO, found by profiling, and reports that a 257-token chunk can cost about 32% more prefill time than a 256-token one from tile quantization (author-reported) (**O**, CLM-020). SARATHI is an arXiv preprint; Sarathi-Serve appeared at OSDI 2024 (**O**, CLM-018).
- **vLLM defaults:** chunked prefill is on by default (off for encoder-decoder models); the encoder compute budget per step equals $B$ (**O**, CLM-014).
- **Long-prefill cap and image-boundary rule:** vLLM's scheduler caps one long prefill per step with `long_prefill_token_threshold`, and with `disable_chunked_mm_input` rolls a chunk back to before an image instead of splitting the image's tokens (**O**, CLM-022).
- **Encoder stall:** the vision encoder runs atomically per item. vLLM issue 69844 (open RFC, 2026-11-25) reports that on an RTX 3090 with Qwen2.5-VL-7B, six 4K images push decode p99 ITL from 22.08 ms to 534.00 ms, and with video p99 ITL stays at 1,435 ms even at `max_num_batched_tokens` = 256 (reporter-measured). A commenter's H100 run of Qwen3-VL-8B on v0.33.0 saw a much smaller p99 effect (27 ms versus 24 ms for a same-length text control) but a large maximum (431 versus 123 ms), so how far the stall reaches p99 depends on encoder speed and image rate (commenter-measured) (**O**, CLM-022).

**Mechanism Explanation:**
- Without chunking, a 3,000-token image prompt runs as one long iteration and every running decode waits for it.
- With chunking, decoder prefill is spread over iterations bounded by $B$. A smaller $B$ favours text ITL; a larger $B$ favours image TTFT.
- The encoder pass is not part of that chunking. `long_prefill_token_threshold` and `disable_chunked_mm_input` decide how *decoder* tokens are scheduled; neither splits the encoder (**O**, CLM-022). The old revision of this module said chunked prefill protects decodes; for decoder prefill it does, for the encoder it does not.
- So in a shared pool, an iteration that runs an encoder pass lasts about $t_{\text{enc}}$ no matter how small $B$ is. Image-burst ITL spikes track encoder time, not chunk size (**H**, CLM-023).
- Because the encoder budget equals $B$ by default, lowering $B$ also lowers how many encoder tokens can be scheduled per step, which can delay image TTFT without removing the atomic stall of the item that does run.
- Remedies, in order of cost: cap pixels and items per request (Lesson 12.7); limit concurrent image admissions; route images to a separate pool; disaggregate the encoder (Lesson 12.5).

**Quantitative Model / Derivation:**

$$
n_{it} = \left\lceil \frac{N_v + N_t}{B - D} \right\rceil \ \ (D < B), \qquad \Delta_{\text{stall}} \approx \frac{t_{\text{enc}}}{t_{\text{dec}}}\ \text{decode steps per atomic encoder pass}
$$

where:
- $n_{it}$ is the number of iterations spent on this request's decoder prefill;
- $D$ is running decodes, each taking one budget slot per iteration;
- $\Delta_{\text{stall}}$ is how many normal decode steps' worth of time every running decode loses while one encoder pass runs.

Step by step:
1. Each iteration first serves the $D$ decodes, one token each.
2. The remaining $B - D$ slots go to prefill; the ceiling gives the iteration count.
3. At $D \ge B$ no prefill token is scheduled: the image request waits for decodes to finish or for a policy to reserve prefill slots, and the formula does not apply.
4. Separately, any iteration that contains an encoder pass is at least $t_{\text{enc}}$ long; divide by the normal step time to get the stall in steps.

**Break cases:**
- Tuning $B$ against average ITL: image-burst spikes vanish in the mean.
- Shrinking $B$ to fix image-burst ITL: decoder chunks shrink, the encoder stall does not (CLM-023).
- Chunk sizes one past a kernel tile boundary (257 vs 256): measurable extra prefill time (CLM-020).
- Inheriting server defaults across GPU types: the same flags give $B$ = 2048 on one fleet and 16384 on another (CLM-014).

**Worked Example (decoder chunks and an encoder stall):**
- LLaVA-NeXT 672 × 672 prompt: $P = 2{,}928 + 100 = 3{,}028$ tokens, $D = 64$ (**D**, CLM-021).
- $B = 512$: $\lceil 3{,}028 / 448 \rceil = 7$ iterations. $B = 2048$: $\lceil 3{,}028 / 1{,}984 \rceil = 2$ iterations.
- Encoder stall from the reporter's numbers in issue 69844: per-item encode times of 158.46 ms and 515.93 ms against a 20.34 ms decode step are $7.8$ and $25.4$ decode steps of delay for every running decode, whatever $B$ is (**D**, CLM-021).
- The reported p99 ITL rise 22.08 → 534.00 ms is 24.2×, close to the larger single-item stall: consistent with atomic encoder passes, not with decoder chunk size.

**Knowledge Check:** Why can a smaller $B$ fix text-prompt ITL spikes but not image-burst spikes? Under what traffic mix does a separate image pool waste more capacity than a shared pool with chunked prefill?

**Guided Practice:** (a) Tabulate $n_{it}$ for $B \in \{256, 512, 1024, 2048\}$ and $D \in \{16, 64, 128\}$ for $P = 3{,}028$, marking saturated cells. (b) Replay steady chat load plus image bursts, log per-iteration duration with an "encoder ran" flag, and plot ITL p99 for iterations with and without an encoder pass.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) For example $B = 256, D = 128$: $\lceil 3{,}028/128 \rceil = 24$; $B = 1024, D = 16$: $\lceil 3{,}028/1{,}008 \rceil = 4$. Every cell in this grid has $D < B$, so none is saturated; state that explicitly, and add a $B = 128$, $D = 128$ cell to show where the formula stops applying.
  - (b) Two ITL distributions, the encoder-tagged one with a tail near $t_{\text{enc}}$, and a same-length text-only control without that tail.
- *Common Failure*: attributing image-burst spikes to prefill length without a same-length text control.
- *Diagnostic Hint*: if a same-length text prompt does not reproduce the spike, the cost is in the encoder, not in decoder prefill.
- *Concept to Revisit*: Chunked prefill (core [Lesson 4.3](../../advanced-ai-engineering/04-serving-scheduling-capacity/README.md)); admission control (core [Lesson 4.6](../../advanced-ai-engineering/04-serving-scheduling-capacity/README.md)).

**Learning Outcome:** Choose a token budget and admission policy from measured iteration curves, and identify encoder stalls that no budget can remove.

*(Effort: 60m instruction, 30m practice)*

### Lesson 12.5 — Encode/Prefill/Decode Disaggregation: When Splitting Pays and When It Loses

**Engineering Question:** When should the vision encoder (and prefill) run on separate instances from decode, and what does the split cost?

**Concepts & Definitions:**
- **EPD disaggregation:** separate encode, prefill and decode workers. Encode workers need neither LLM weights nor KV cache (**O**, CLM-024).
- **E / PD split:** only the encoder is separated; vLLM documents such a deployment through an EC connector, stating independent scaling, lower TTFT and cross-process reuse as benefits (design statements, not measurements); SGLang has an encoder-disaggregation receiver (`EncoderBootstrapServer`, `MMReceiverBase`) (**O**, CLM-024).
- **Transfer hop:** the encoder's output must cross the network. ModServe measures visual-token transfer at P99 5 ms over InfiniBand versus P50 100 ms and P99 180 ms over TCP (**O**, CLM-025).
- **Modality-aware scheduling:** prioritising requests by modality and stage cost with aging, as an alternative or complement to splitting (**O**, CLM-026).

**Mechanism Explanation:**
- Splitting removes the encoder stall of Lesson 12.4 from decode iterations and lets each stage scale on its own. It also lets encoder outputs be reused across processes.
- Reported gains (author-reported, each against its own baseline):
  - EPD Disaggregation: TTFT up to 71.9% lower than DistServe on MiniCPM-V 2.6; for 64-frame video, mean TTFT 3.11 s under vLLM versus 1.00 s (**O**, CLM-024).
  - ModServe: 3.3–5.5× throughput on 128 GPUs over heavy-tailed, bursty production traces (**O**, CLM-025, CLM-010).
  - ElasticMM: a unified multimodal prefix cache with non-blocking encoding, up to 4.2× lower TTFT than vLLM (**O**, CLM-024).
- Counter-evidence (2026, author-reported): Rocks, Pebbles and Sand reports that at moderate scale disaggregation leaves about 60–70% of GPU capacity idle, and that LLaVA-72B does better monolithic (prefill dominates) while InternVL-38B does better disaggregated (encode dominates); A Matter of Stages reports EPD cuts GPU energy per successful request by 13.3–37.0% at nearly the same throughput but *raises* mean TTFT (**O**, CLM-026).
- Reading both together: splitting pays when the encoder is a large share of work (Lesson 12.2) and traffic is large enough to keep every stage busy; it loses when one stage dominates and the others idle, or when the transfer hop sits on a slow fabric.
- The E→P hop carries visual embeddings, which are much smaller than KV; the P→D hop of prefill/decode disaggregation carries KV (**D**, CLM-027).

**Quantitative Model / Derivation:**

$$
S_{\text{emb}} = N_v\,h\,s, \qquad S_{\text{KV}} = N_v\,b = N_v\,2 L n_{kv} d_h s, \qquad \frac{S_{\text{KV}}}{S_{\text{emb}}} = \frac{2 L n_{kv} d_h}{h}, \qquad u_{\text{stage}} = \frac{\lambda\,\bar t_{\text{stage}}}{G_{\text{stage}}}
$$

where:
- $h$ is the decoder hidden size, assumed to be the width of the projected embeddings sent from E to P;
- $S_{\text{emb}}$ and $S_{\text{KV}}$ are bytes per image for the E→P and P→D hops;
- $u_{\text{stage}}$ is the utilization of a stage with $G$ GPUs at request rate $\lambda$ and mean per-request stage time $\bar t$.

Step by step:
1. Size each hop's payload from $N_v$.
2. Divide by link bandwidth and add the measured per-transfer overhead; compare with the stall it removes.
3. For each stage, compute $u$ from your traffic: a stage far below 1 at peak is the idle capacity that the counter-evidence describes.
4. Disaggregate only if the removed stall and the scaling freedom are worth the idle capacity and the hop.

**Break cases:**
- Disaggregating a model whose prefill dominates: the encoder pool idles (CLM-026).
- Encoder pool on TCP between racks: P99 transfer on the order of the stall you were removing (CLM-025).
- Splitting stages without re-checking cache identity across processes (Lesson 12.3): a cross-process encoder cache inherits every key problem.
- Judging the split by energy alone: energy per request can fall while mean TTFT rises (CLM-026).

**Worked Example (hop payloads for one screenshot):**
- Qwen2-VL-7B screenshot, $N_v = 2{,}691$, $h = 3{,}584$, bf16: $S_{\text{emb}} = 2{,}691 \cdot 3{,}584 \cdot 2 = 19{,}289{,}088$ B = 18.4 MiB (**D**, CLM-027).
- Its prompt KV: 147.2 MiB (Lesson 12.1). Ratio $2 \cdot 28 \cdot 4 \cdot 128 / 3{,}584 = 8$: the E→P hop moves 8× less than a P→D hop for the same image.
- With ModServe's reported transfer latencies, the hop is cheap relative to a hundreds-of-milliseconds encoder stall on InfiniBand and comparable to it on TCP at P99 (**O**, CLM-025).
- Decision rule: measure encoder share (LAB B) and per-stage utilization from a replay (LAB D) before choosing shared, E / PD or EPD.

**Knowledge Check:** Why does the E→P hop carry less data than the P→D hop? Give one model and traffic pattern where disaggregation should win and one where it should lose, and name the measurement that would decide.

**Guided Practice:** (a) Compute $S_{\text{emb}}$ and $S_{\text{KV}}$ for the 1,222-token version of the screenshot. (b) Replay one hour of your traffic through a shared pool and an E / PD configuration on the same GPU count; report TTFT p50/p99, text ITL p99, per-stage utilization and GPU-hours per successful request.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) $1{,}222 \cdot 3{,}584 \cdot 2 = 8{,}759{,}296$ B (8.35 MiB) and 66.8 MiB; ratio still 8.
  - (b) A side-by-side table on the same replay with intervals, and a stated decision with the utilization of the least-used stage.
- *Common Failure*: comparing a disaggregated setup on more GPUs with a shared pool on fewer.
- *Diagnostic Hint*: if the encoder pool's utilization at peak is far below the decoder pool's, the split is buying isolation, not throughput.
- *Concept to Revisit*: Encoder share (Lesson 12.2); encoder stall (Lesson 12.4).

**Learning Outcome:** Decide between a shared pool, E / PD and EPD from measured encoder share, stage utilization and transfer cost, not from published speed-ups.

*(Effort: 60m instruction, 30m practice)*

### Lesson 12.6 — Inference-Time Visual Token Reduction: FLOPs, KV, Latency, and the Slice That Breaks

**Engineering Question:** How much prefill, KV and latency can visual token reduction remove at inference, and which tasks pay for it?

**Concepts & Definitions:**
- **Pooling / merging before the decoder:** fixed spatial reduction (for example 2 × 2) applied to every image.
- **In-LLM pruning after layer $K$:** run the first $K$ decoder layers on all visual tokens, rank them, drop a fraction $R$. FastV ranks image positions by the last token's head-averaged attention at layer $K$ (`topk(ATTENTION_RANK)`) and reports about 45% FLOPs reduction at $K = 2$, $R = 50\%$ (author-reported); at the pinned commit its in-place drop path in `modeling_llama.py` is marked "KV-Cache not supported", and a separate `modeling_llama_fastv_kvcache.py` prunes the KV cache (**O**, CLM-028).
- **Text-guided pruning:** SparseVLM reports 54% fewer FLOPs but only 37% lower CUDA latency at 97% of accuracy on LLaVA (author-reported) (**O**, CLM-030).
- **Pre-LLM selection:** choose tokens before the decoder. VisionZip keeps "dominant" tokens by CLS attention at encoder layer −2 and merges the rest by similarity into "contextual" tokens, reporting 8× faster prefill; VisPruner reports that text-visual attention shifts and is a weak importance signal and selects from visual cues instead (author-reported) (**O**, CLM-030).
- **Positional bias of pruning:** FEATHER finds early in-LLM pruning drops tokens toward the top of the image and fails localization while other benchmarks look fine, and adds uniform sampling as a fix (**O**, CLM-030).

**Mechanism Explanation:**
- Reduction lowers $N_v$ for some or all layers, which lowers prefill FLOPs and KV. Whether it lowers latency depends on what dominated latency (Lesson 12.2) and on implementation.
- FLOPs ≠ latency. FastV's README lists first-token latency 0.203 → 0.155 s at $R = 50\%$ and 0.124 s at $R = 75\%$ in one setup, and separately states that with KV cache enabled the latency gain is only about 8% for single images (up to 25% on video). These are different setups and must not be merged (**O**, CLM-028). SparseVLM's 54% FLOPs versus 37% latency shows the same gap (**O**, CLM-030).
- In-LLM attention-score pruning needs the attention weights at layer $K$, which fused attention kernels do not materialize. FastV ships two paths at the pinned commit: the in-place token drop in `modeling_llama.py`, marked "KV-Cache not supported", and `modeling_llama_fastv_kvcache.py`, which slices the cached keys and values to the kept image positions (`past_key_value[0][:,:,keep_indexs,:]`). Its README calls the latter static KV-cache pruning: every decode token attends to the same pruned image set, which differs from the paper's method, and reports lower memory with it (**O**, CLM-028). Pre-LLM selection leaves the decoder and its kernels unchanged.
- Pre-LLM methods also shrink what an E→P hop transfers (Lesson 12.5); in-LLM pruning does not.
- Every method discards spatial detail. Small text, dense tables, counting and localization fail first, and a position-biased score can fail them while average accuracy looks fine (**O**, CLM-030). The prediction to test: the strongest setting that keeps a photo slice within 2 points loses more than 2 points on a localization or small-text slice, and its TTFT gain is below its FLOPs gain (**H**, CLM-031).

**Quantitative Model / Derivation:**

$$
f(n) = 4nd^2 + 2n^2 d + 2ndm, \qquad \rho_{\text{FLOPs}} = 1 - \frac{K\,f(n) + (T-K)\,f\big((1-R)\,n\big)}{T\,f(n)}, \qquad S_{\text{KV}} = \frac{R\,N_v\,(L-K)}{(N_v + N_t)\,L}
$$

where:
- $f(n)$ is one decoder layer's FLOPs on $n$ tokens (FastV's Eq. 5 form): projections $4nd^2$, attention $2n^2 d$, FFN $2ndm$;
- $d$ is hidden size, $m$ FFN intermediate size, $T$ layers ($T = L$), $K$ the pruning layer, $R$ the dropped fraction;
- $\rho_{\text{FLOPs}}$ is the FLOPs reduction; $S_{\text{KV}}$ the fraction of prompt KV removed (pruned tokens still occupy KV in the first $K$ layers).

Step by step:
1. Layers $1..K$ process all $n$ tokens; layers $K+1..T$ process $(1-R)n$.
2. Sum and divide by the unpruned total.
3. For KV, count token-layers: saved $R N_v (L-K)$ out of $(N_v + N_t) L$.
4. Neither number is a latency; latency is measured.

**Break cases:**
- Enabling pruning on average accuracy alone: localization and small-text slices collapse (CLM-030).
- Assuming every FastV code path prunes the KV cache, or that none does: the in-place `modeling_llama.py` path is marked unsupported, while `modeling_llama_fastv_kvcache.py` prunes the cache statically (CLM-028). Name the path or engine port before attributing decode-memory savings to it.
- Pruning inside the LLM when the encoder dominates TTFT: FLOPs fall, TTFT barely moves.
- Quoting the paper's FLOPs reduction as a TTFT reduction.

**Worked Example (FastV setting on LLaVA-1.5-7B dimensions):**
- $n = 576$, $d = 4{,}096$, $m = 11{,}008$, $T = 32$, $K = 2$, $R = 0.5$: $\rho_{\text{FLOPs}} = 47.6\%$ on image-token work only; the paper's ≈45% counts all tokens (**D**, CLM-029).
- KV: $0.5 \cdot 576 \cdot 30 / (676 \cdot 32) = 8{,}640 / 21{,}632 = 39.9\%$ of prompt KV; 2 × 2 pooling before the decoder removes $432 / 676 = 63.9\%$ (**D**, CLM-029).
- FastV's README setup: $R = 50\%$ cuts first-token latency by $1 - 0.155/0.203 = 23.6\%$ and $R = 75\%$ by 38.9%, both well below the FLOPs reduction (**D**, CLM-029).
- Decision: pooling saves more and is blind; pruning saves less and is position-biased unless corrected; pre-LLM selection is kernel-friendly. Choose by per-slice quality at a declared floor, then measure TTFT.

**Knowledge Check:** Why might pruning cut KV by 40% but TTFT by much less? Why does a pre-LLM method help an E→P transfer and an in-LLM method not?

**Guided Practice:** (a) Compute $\rho_{\text{FLOPs}}$ and $S_{\text{KV}}$ for $K = 2$, $R = 0.75$ with the same dimensions. (b) Evaluate one in-LLM and one pre-LLM method at three ratios on photo-QA, OCR and localization slices; record accuracy with intervals, $N_v$, KV per request, TTFT and kept-token heatmaps.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) $\rho_{\text{FLOPs}} \approx 70.8\%$ and $S_{\text{KV}} = 0.75 \cdot 576 \cdot 30/21{,}632 = 59.9\%$.
  - (b) A per-slice table with intervals, a heatmap per method, and the setting chosen at a declared OCR/localization floor, or a justified decision not to reduce.
- *Common Failure*: one average accuracy that hides a localization collapse.
- *Diagnostic Hint*: overlay kept-token positions on three failed localization items; a top-of-image bias is FEATHER's failure.
- *Concept to Revisit*: FLOPs versus latency; per-slice measurement (Vision-Language Module 11).

**Learning Outcome:** Predict FLOPs and KV savings of a reduction setting, measure its real latency effect, and defend it with per-slice quality evidence.

*(Effort: 60m instruction, 30m practice)*

### Lesson 12.7 — Admission Limits and Failure Isolation for Shared VLM Endpoints

**Engineering Question:** How do you keep one image, one client or one serving flag from exhausting memory, killing the engine or silently corrupting other users' answers?

**Concepts & Definitions:**
- **Admission limits:** caps checked before work starts: decoded pixel count, `max_pixels` for the resize, images or frames per request, bytes per upload, and visual tokens per request.
- **Decompression bomb / limit bypass:** an input whose decoded size is far larger than its bytes, or a format path that skips the pixel check. GHSA-g284-v48f-44r4: a crafted ICNS file bypassed pixel limits and exhausted API-server memory (affected ≥ 0.25.0, < 0.35.0; patched 0.35.0) (**O**, CLM-032).
- **Failure isolation:** one bad request fails alone. GHSA-gq5q-89c7-vhvx (CVE-2026-115914): a valid half-black/half-white image to DeepSeek-OCR made `sum(pixel_values) == 0` trip an assertion that brought the whole engine down (reporter-verified on 0.30.0, patched 0.32.0); vLLM issue 55546 (open): one bad multimodal item kills the V1 engine instead of failing that request (**O**, CLM-032).
- **Flag quality gate:** every serving flag that touches the vision path needs an A/B quality check. vLLM issue 61681 (open, user-reported on v0.31.0): `--mm-encoder-tp-mode data` returned wrong image and video answers with no error (**O**, CLM-032).
- **Cache isolation:** cache keys a client cannot steer (Lesson 12.3; CLM-016, CLM-017).

**Mechanism Explanation:**
- A VLM endpoint decodes untrusted media inside the serving process. Image decoders, resize code and model-specific preprocessing all run on attacker-chosen bytes before the model sees anything.
- Pixel limits enforced only after decoding, or only for some formats, do not bound memory (CLM-032).
- In a shared engine, an assertion in preprocessing or the encoder is a denial of service for every tenant on that engine unless the request path catches it (CLM-032).
- `max_pixels` is both a cost knob (Lesson 12.1) and an admission control: it caps $N_v$, KV and encoder time per image (**O**, CLM-004, CLM-006). A per-request override is an attack surface if not capped server-side.
- Throughput flags change numerics or partitioning. Without a quality gate, a flag that speeds up the encoder can return wrong answers that no latency or error metric shows (CLM-032).

**Quantitative Model / Derivation:**

$$
N_v^{\text{req}} \le I_{\max} \cdot \frac{\text{max\_pixels}}{f^2}, \qquad M_{\text{KV}}^{\text{req}} \le \big(N_v^{\text{req}} + N_t^{\max} + N_o^{\max}\big)\,b, \qquad M_{\text{decode}} \approx W\,H\,c \le M_{\text{pre}}^{\max}
$$

where:
- $I_{\max}$ is images per request, $f$ the resize factor (28 for Qwen2-VL);
- $M_{\text{KV}}^{\text{req}}$ is the worst-case KV one request can claim;
- $M_{\text{decode}}$ is decoded image bytes ($W \times H$ pixels, $c$ bytes per pixel), which must be bounded *before* full decode from the header, not after.

Step by step:
1. From `max_pixels` and $f$, bound tokens per image; multiply by $I_{\max}$.
2. Bound worst-case KV per request; check it against the KV budget so one request cannot preempt the pool.
3. Bound decoded size from the header for every accepted format; reject formats you do not need.
4. Wrap preprocessing and encoder calls so an exception fails the request, not the engine; alert on engine restarts per hour.

**Break cases:**
- A format path that skips pixel checks (ICNS in CLM-032).
- A legal but degenerate image that trips a model-specific assertion (CLM-032).
- Per-request `max_pixels` override accepted without a server cap.
- A throughput flag rolled out on latency evidence only (CLM-032).

**Worked Example (worst-case request on Qwen2-VL-7B):**
- Server cap `max_pixels` = 1,003,520 and $I_{\max} = 4$: at most $\lfloor 1{,}003{,}520 / 784 \rfloor = 1{,}280$ tokens per image, 5,120 per request.
- Worst-case visual KV: $5{,}120 \cdot 57{,}344 = 293{,}601{,}280$ B = 280 MiB.
- With the checkpoint's 12,845,056 instead: 16,384 tokens per image, 65,536 per request, 3.5 GiB of visual KV, enough for one request to claim almost a third of a 12 GiB KV budget.
- Decision: set the server cap from the task's legibility need (Vision-Language Module 09 owns that question), not from the checkpoint default.

**Knowledge Check:** Why must the pixel check happen before full decode? Why is "the engine restarted and recovered" a security finding on a multi-tenant endpoint?

**Guided Practice:** (a) Compute worst-case visual KV per request for `max_pixels` = 2,000,000 and $I_{\max} = 2$ on Qwen2-VL-7B. (b) Build a hostile-input suite (oversized headers, degenerate images, unusual formats, reused client uuids with different content) and run it against a staging engine with health checks and output comparison.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) $\lfloor 2{,}000{,}000 / 784 \rfloor = 2{,}551$ tokens per image, 5,102 per request, $5{,}102 \cdot 57{,}344 = 292{,}569{,}088$ B ≈ 279 MiB (an upper bound; the resize floors each side).
  - (b) A table per input: rejected at admission, failed alone, or killed/corrupted the engine; plus the version of the engine tested.
- *Common Failure*: testing only well-formed images, or testing on a dedicated engine where a crash looks like a single failed request.
- *Diagnostic Hint*: run a background text-only canary during the suite; any canary error means isolation failed.
- *Concept to Revisit*: Admission control (core [Lesson 4.6](../../advanced-ai-engineering/04-serving-scheduling-capacity/README.md)); core [Module 18](../../advanced-ai-engineering/18-ai-security/README.md).

**Learning Outcome:** Set admission limits that bound memory and KV per request, isolate per-request failures, and gate vision-path flags on quality.

*(Effort: 60m instruction, 30m practice)*

## 05 Literature & Production Source Map

**REFERENCE / BASELINE**
- [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180) — Kwon et al., SOSP 2023. Reading pointer: Section 1 and Figure 2 (20.4–38.2% KV utilization before paging) (**O**, CLM-001).
- [SARATHI: Efficient LLM Inference by Piggybacking Decodes with Chunked Prefills](https://arxiv.org/abs/2308.16369) — Agrawal et al. (2023), arXiv preprint, Section 4.3; and [Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve](https://arxiv.org/abs/2403.02310) — Agrawal et al., OSDI 2024, Sections 4.1–4.3 (**O**, CLM-018, CLM-020).
- [Improved Baselines with Visual Instruction Tuning](https://arxiv.org/abs/2310.03744) — Liu et al., CVPR 2024: CLIP ViT-L/336 + MLP projector, 576 tokens (**O**, CLM-002).
- [An Image is Worth 1/2 Tokens After Layer 2](https://arxiv.org/abs/2403.06764) — Chen et al., ECCV 2024 Oral: Eq. 5, Table 1 (**O**, CLM-028).

**CURRENT DEFAULT** (the module's recommended baseline, derived from CLM-001, CLM-014, CLM-016, CLM-020 and CLM-032; not a survey of industry adoption):
- paged KV and chunked prefill, with $B$ chosen from a measured ITL curve on the deployed GPU rather than inherited from the server default;
- an explicit server-side `max_pixels`, image-count and byte cap, checked before full decode;
- an encoder cache sized for the intended reuse and keyed by server-computed content plus processor settings and checkpoint revision; client uuids accepted only from trusted callers or bound to content;
- per-request visual token, encoder span and cache-hit telemetry, with text and image traffic as separate SLI classes;
- an A/B quality gate for every vision-path flag.

**WORKLOAD-DEPENDENT:**
- [Qwen2-VL](https://arxiv.org/abs/2409.12191) native resolution: `max_pixels` trades legibility against tokens; no single resolution is best (**O**, CLM-006).
- Encoder share of TTFT: [ModServe](https://arxiv.org/abs/2502.00937), ACM SoCC 2025, Section 3.1 / Figure 5 (**O**, CLM-010).
- Disaggregation: [EPD Disaggregation](https://arxiv.org/abs/2501.05460), ICML 2025 (**O**, CLM-024); ModServe (**O**, CLM-025); [ElasticMM](https://arxiv.org/abs/2507.10069), NeurIPS 2025 Oral (**O**, CLM-024).
- Token reduction method and ratio, per slice: [SparseVLM](https://arxiv.org/abs/2410.04417), ICML 2025; [VisionZip](https://arxiv.org/abs/2412.04467), CVPR 2025; [Beyond Text-Visual Attention (VisPruner)](https://arxiv.org/abs/2412.01818), ICCV 2025; [Feather the Throttle](https://arxiv.org/abs/2412.13180), ICCV 2025 (**O**, CLM-018, CLM-030).

**FRONTIER / NEWER WORK** (author-reported; none replaces a measured baseline):
- [Rocks, Pebbles and Sand: Modality-aware Scheduling for Multimodal Large Language Model Inference](https://arxiv.org/abs/2603.26498) — Papaioannou et al. (2026), SIGOPS ATC 2026 per the PDF header: disaggregation can idle 60–70% of capacity; model-dependent winner (**O**, CLM-026).
- [A Matter of Stages: Energy-Latency Trade-offs in Multimodal LLM Serving](https://arxiv.org/abs/2611.21165) — Sun et al. (2026), preprint: EPD saves energy but raises mean TTFT (**O**, CLM-026).
- [Visual Cache Reuse for Efficient Multimodal Inference](https://arxiv.org/abs/2610.25136) — Gao et al. (2026), preprint: approximate visual KV reuse, with a correctness warning (**O**, CLM-019).
- [MPIC: Position-Independent Multimodal Context Caching System for Efficient MLLM Serving](https://arxiv.org/abs/2502.01960) — Zhao et al. (2025), preprint (**O**, CLM-019).
- Encoder stall under chunked prefill: [vLLM issue 69844](https://github.com/vllm-project/vllm/issues/69844), open RFC at the cutoff; no merged fix at the pinned commit; reporter- and commenter-measured on different GPUs and models (**O**, CLM-022).
- Not covered and not cited: EPD-Serve, UnifiedServe, HydraInfer, ADSC and the Qwen3-VL technical report were listed in the dossier but not read for any claim here.

**LEGACY / INSUFFICIENT:**
- "the encoder is a small share of TTFT" stated from a FLOP count;
- "chunked prefill protects decodes from images" without separating the encoder pass;
- sizing VLM serving from text-only benchmarks, or with one "tokens per image" constant across resolutions and checkpoints;
- encoder or prefix caches keyed by bytes only, by client-declared hashes, or without processor and checkpoint versions;
- enabling token reduction or a throughput flag on average accuracy or latency alone;
- quoting a paper's disaggregation or pruning speed-up as a production speed-up.

**PRODUCTION SOURCE TRACE**

| Repository @ commit | File | Symbol | What to observe |
|---|---|---|---|
| vllm-project/vllm @ `883b2b42e1b85723c4315f229fbeee4d090989f2` | `vllm/v1/core/encoder_cache_manager.py` | `EncoderCacheManager` (l.26), `check_and_update_cache` (l.204), `can_allocate` (l.241), `_evict` (l.304) | capacity in embeddings, refcounts, oldest-first eviction, `mm_hash` key (**O**, CLM-013) |
| vllm @ same | `vllm/config/scheduler.py` | `max_num_encoder_input_tokens`, `encoder_cache_size` (l.425–427), `enable_chunked_prefill` | encoder budget and cache default to the batch budget (**O**, CLM-014) |
| vllm @ same | `vllm/engine/arg_utils.py` | `get_batch_defaults` (l.3107) | server $B$ = 2048 / 8192 / 16384 by device memory (**O**, CLM-014) |
| vllm @ same | `vllm/v1/core/sched/scheduler.py` | encoder budget (l.855), long-prefill cap (l.880–926), `_reject_on_encoder_cache_embed_mismatch` (l.2312), `_try_schedule_encoder_inputs` (l.2415), `disable_chunked_mm_input` (l.2513) | what is chunked (decoder tokens) and what is not (encoder pass) (**O**, CLM-014, CLM-016, CLM-022) |
| vllm @ same | `vllm/multimodal/processing/inputs.py`; `vllm/multimodal/hasher.py` | `get_mm_hashes` (l.55); `MultiModalHasher` (l.85) | `content:` versus `uuid:` identity; shape in hash (**O**, CLM-016) |
| vllm @ same | `vllm/model_executor/models/llava_next.py`; `qwen2_vl.py`; `vision.py` | `get_num_image_tokens` (l.109); `_get_vision_info`; `get_num_selected_vision_tokens` (l.189) | visual token counts per contract (**O**, CLM-002, CLM-004, CLM-005) |
| vllm @ same | `vllm/model_executor/models/qwen3_vl.py` | `Qwen3VLProcessingInfo` (l.737), `_get_vision_info` (l.830), `smart_resize = image_smart_resize` (l.868) | Qwen3-VL resize factor `patch_size * merge_size` = 32 and limits from `size` (**O**, CLM-008) |
| vllm @ same | `docs/features/disagg_encoder.md` | E / PD via EC connector | documented encoder disaggregation (**O**, CLM-024) |
| sgl-project/sglang @ `9481bceea828b00a848a8ab9c3ef0e59f1af9463` | `python/sglang/srt/managers/mm_prefix_key.py`; `python/sglang/srt/disaggregation/encoder/receiver.py` | `media_prefix_for_prompt` (l.19); `EncoderBootstrapServer` (l.107), `MMReceiverBase` (l.2034) | media identity in prefix keys; encoder-disaggregation receive side (**O**, CLM-017, CLM-024) |
| huggingface/transformers @ `0012fdd57534259b2415c32ae0b7430bdf6bc4ea` | `src/transformers/models/qwen2_vl/image_processing_qwen2_vl.py`; `src/transformers/models/llava_next/configuration_llava_next.py` | `smart_resize` (l.63); `LlavaNextConfig` | resize rule and defaults; grid pinpoints (**O**, CLM-004, CLM-005) |
| huggingface/transformers @ `e5bbd1d6fe33295fa200d34dabfbc20579d249cf` | `src/transformers/models/llama/configuration_llama.py` | `LlamaConfig` defaults | 32 layers, 32 heads, hidden 4096 (read 2026-11-28) (**O**, CLM-002) |
| pkunlp-icler/FastV @ `d1659729b5bf1be225e99ee15783deeea80f63b1` | `src/transformers/src/transformers/models/llama/modeling_llama.py`; `modeling_llama_fastv_kvcache.py` (same directory); `README.md` | token drop block (~l.729); KV slice (l.757–806); "aokvqa results", "Support KV Cache" | attention top-k at layer K; in-place path "KV-Cache not supported"; static KV-cache pruning in the second file; latency table (**O**, CLM-028) |
| dvlab-research/VisionZip @ `8f86b55c6f000eb033e6912538af2dd7dcb30502` | `visionzip/clip_encoder.py` | `CLIPVisionTower_VisionZip.forward` (l.28) | dominant + contextual token selection before the LLM (**O**, CLM-030) |
| Hugging Face model configs | `llava-hf/llava-1.5-7b-hf` @ `b234b804…`; `Qwen/Qwen2-VL-7B-Instruct` @ `eed13092…`; `Qwen/Qwen2.5-VL-7B-Instruct` @ `cc594898…`; `Qwen/Qwen3-VL-8B-Instruct` @ `0c351dd0…` | `config.json`, `preprocessor_config.json` | decoder KV shape and pixel limits (**O**, CLM-002, CLM-003, CLM-007) |

Scope statement: all traces are static readings at the listed commits; nothing was executed. vLLM's scheduler and multimodal paths change often, so re-pin before relying on line numbers. Security advisories and issues are cited for what they record at the cutoff; check the current state before quoting a fix.

### LAYER 2: ENGINEERING PRACTICE LAYER

## 06 Engineering Labs

All labs follow `PREDICT → BUILD → MEASURE → EXPLAIN → BREAK → IMPROVE → FALSIFY`.

### LAB A — Visual Token and KV Ledger on a Real Engine

- **Objective:** build a per-request ledger (visual tokens, KV MiB, pixel contract) for two VLMs and match every hand count to the engine's own token count.
- **Pre-Registered Hypothesis:** hand counts from the deployed configs match engine `prompt_tokens` minus the text-only baseline exactly; changing only `max_pixels` changes a 1080 × 1920 screenshot's count by 2.2× on Qwen2-VL-7B (**D**, CLM-009).
- **Independent Variables:** model (a LLaVA-family and a Qwen2-VL-family checkpoint), image size and aspect, `max_pixels`, tiling grid.
- **Dependent Variables:** hand $N_v$, engine $N_v$, KV per request, KV usage reported by the engine, requests admitted at a fixed KV budget.
- **Break & Falsify:** load the processor with library defaults instead of the checkpoint config; send non-square AnyRes images; count Qwen3-VL with factor 28 and then 32 and compare with the engine (the static trace predicts 32, CLM-008).
- **Alignment:** Lesson 12.1.
- **Effort Estimate:** 3h.

### LAB B — TTFT Decomposition and Encoder Share

- **Objective:** measure preprocessing, encoder, decoder prefill and first-decode spans and compare the encoder's time share with its FLOP share.
- **Pre-Registered Hypothesis:** measured encoder share exceeds the FLOP-ratio prediction and grows with images per request (**H**, CLM-012).
- **Independent Variables:** images per request (1, 2, 4), resolution, model (decoder-only versus, if available, cross-attention), encoder cache on/off.
- **Dependent Variables:** span medians and intervals over 20 repeats, encoder share, TTFT, GPU time per request.
- **Break & Falsify:** measure at the client only and compare; run under load instead of idle; send the same image twice with the encoder cache on and record which span disappears.
- **Alignment:** Lesson 12.2.
- **Effort Estimate:** 3h.

### LAB C — Cache Identity and Hostile Inputs

- **Objective:** test what encoder- and prefix-cache hits prove on a staging engine, size the encoder cache for a real working set, and run a hostile-input suite with a text canary.
- **Pre-Registered Hypothesis:** at the default `encoder_cache_size`, cross-request encoder reuse on a 20-screenshot working set is near zero, and rises after sizing the cache for it (**D**, CLM-015); content-addressed requests never return another image's features, while the uuid path can unless bound or rejected (**O**, CLM-016).
- **Independent Variables:** `encoder_cache_size`, working-set size, identity mode (content hash versus client uuid), processor kwargs per request, engine version.
- **Dependent Variables:** encoder-cache hit rate, encoder GPU time, output agreement with a cache-off reference, canary error rate, engine restarts.
- **Break & Falsify:** reuse one uuid for two different images from two tenants; send equal-byte images of transposed shape; vary `max_pixels` per request with a hand-built shared cache that omits it; send degenerate and unusual-format images (CLM-032).
- **Alignment:** Lessons 12.3 and 12.7.
- **Effort Estimate:** 3h.

### LAB D — Mixed-Traffic Scheduling, Encoder Stalls, and Disaggregation Replay

- **Objective:** measure how image bursts change text ITL under chunked prefill, separate decoder-chunk interference from encoder stalls, and compare a shared pool with an E / PD configuration on the same replay.
- **Pre-Registered Hypothesis:** image-burst p99 ITL tracks per-item encoder time and does not fall with $B$ the way text-burst ITL does, with the effect strongest in the maximum and extreme tail when encoder passes are short (**H**, CLM-023); whether E / PD beats the shared pool depends on encoder share and per-stage utilization (**O**, CLM-026).
- **Independent Variables:** $B$ (256, 1024, 4096), image share and resolution, image admission cap, topology (shared, E / PD), interconnect.
- **Dependent Variables:** per-iteration duration tagged by encoder activity, text ITL p50/p99, image TTFT p50/p99, preemptions, per-stage utilization, GPU-hours per successful request.
- **Break & Falsify:** a same-length text-only control; disable chunked prefill; send a burst of 4K screenshots during steady chat; move the encoder pool to TCP.
- **Alignment:** Lessons 12.4 and 12.5; Incident 12.1.
- **Effort Estimate:** 4h.

### LAB E — Token Reduction Frontier per Slice

- **Objective:** measure quality, $N_v$, KV, FLOPs and TTFT across one in-LLM and one pre-LLM reduction method on photo-QA, OCR/small-text and localization slices.
- **Pre-Registered Hypothesis:** the strongest setting within 2 points on photo-QA loses more than 2 points on localization or small text, and TTFT falls less than FLOPs (**H**, CLM-031).
- **Independent Variables:** method, reduction ratio, pruning layer $K$, image resolution, KV cache on/off.
- **Dependent Variables:** per-slice accuracy with bootstrap intervals, $N_v$, KV per request, predicted FLOPs, measured TTFT, kept-token heatmaps.
- **Break & Falsify:** small text in a corner; counting and grounding questions; compare FastV's in-place path with its static KV-cache-pruning path, and report decode memory for each (CLM-028).
- **Alignment:** Lesson 12.6.
- **Effort Estimate:** 3h.

**Runnable arithmetic check (CPU, synthetic; not a quality experiment):**
```python
import math

MiB = 2 ** 20

def kv_bytes(L, n_kv, d_h, s=2):
    return 2 * L * n_kv * d_h * s

def smart_resize(h, w, f=28, lo=56 * 56, hi=14 * 14 * 4 * 1280):
    # transcribed from transformers image_processing_qwen2_vl.smart_resize
    hb, wb = round(h / f) * f, round(w / f) * f
    if hb * wb > hi:
        beta = math.sqrt(h * w / hi)
        hb, wb = max(f, math.floor(h / beta / f) * f), max(f, math.floor(w / beta / f) * f)
    elif hb * wb < lo:
        beta = math.sqrt(lo / (h * w))
        hb, wb = math.ceil(h * beta / f) * f, math.ceil(w * beta / f) * f
    return hb, wb

# Lesson 12.1: token and KV ledger
assert (336 // 14) ** 2 + 1 == 577 and (336 // 14) ** 2 == 576
b_llava, b_qwen = kv_bytes(32, 32, 128), kv_bytes(28, 4, 128)
assert b_llava == 524_288 and b_llava / MiB == 0.5 and 576 * b_llava / MiB == 288
assert b_qwen == 57_344 and b_qwen / 1024 == 56 and round(b_llava / b_qwen, 1) == 9.1
assert 14 * 14 * 4 * 1280 == 1_003_520
hb, wb = smart_resize(1080, 1920, hi=12_845_056)
assert (hb, wb) == (1092, 1932) and (hb // 28) * (wb // 28) == 2_691
assert round(2_691 * b_qwen / MiB, 1) == 147.2
hb, wb = smart_resize(1080, 1920)
assert (hb, wb) == (728, 1316) and (hb // 28) * (wb // 28) == 1_222
assert round(1_222 * b_qwen / MiB, 1) == 66.8 and round(2_691 / 1_222, 1) == 2.2
assert 576 + 48 * 48 + 48 == 2_928 and 2_928 * 0.5 == 1_464 and 5 * 576 == 2_880
assert 12 * 1024 ** 3 // (2_691 * b_qwen) == 83 and 12 * 1024 ** 3 // (500 * b_qwen) == 449
assert round(2_691 / 500, 2) == 5.38
hb, wb = smart_resize(1080, 1920, f=32, lo=65_536, hi=16_777_216)   # vLLM qwen3_vl path, static trace (CLM-008)
assert (hb, wb) == (1088, 1920) and (hb // 32) * (wb // 32) == 2_040
b_q3 = kv_bytes(36, 8, 128)
assert b_q3 == 147_456 and b_q3 / 1024 == 144 and 2_040 * b_q3 == 300_810_240
assert round(2_040 * b_q3 / MiB, 1) == 286.9
# Guided practice 12.1 (a)
for cap in (12_845_056, 1_003_520):
    hb, wb = smart_resize(720, 1280, hi=cap)
    assert (hb, wb) == (728, 1288) and (hb // 28) * (wb // 28) == 1_196
assert 728 * 1288 == 937_664 and round(1_196 * b_qwen / MiB, 1) == 65.4

# Lesson 12.2: FLOP share (assumed 0.3B encoder, 7B decoder)
f_enc, f_dec = 2 * 0.3e9 * 577, 2 * 7e9 * 676
assert math.isclose(f_enc, 3.462e11) and math.isclose(f_dec, 9.464e12)
assert round(f_enc / (f_enc + f_dec), 3) == 0.035
ratio = f_dec / f_enc
assert round(ratio, 1) == 27.3 and round(0.25 * ratio / 0.75, 1) == 9.1
assert 10 * 729 == 7_290

# Lesson 12.3: encoder cache capacity at defaults
assert 2048 // 576 == 3 and 2_691 > 2048
assert 8192 // 576 == 14 and 8192 // 2_691 == 3
assert 16384 // 576 == 28 and 16384 // 2_691 == 6
assert 20 * 2_691 == 53_820

# Lesson 12.4: decoder chunks and encoder stall
P = 2_928 + 100
assert P == 3_028
assert math.ceil(P / (512 - 64)) == 7 and math.ceil(P / (2048 - 64)) == 2
assert math.ceil(P / (256 - 128)) == 24 and math.ceil(P / (1024 - 16)) == 4
assert all(D < B for B in (256, 512, 1024, 2048) for D in (16, 64, 128))
assert round(158.46 / 20.34, 1) == 7.8 and round(515.93 / 20.34, 1) == 25.4
assert round(534.00 / 22.08, 1) == 24.2

# Lesson 12.5: hop payloads
s_emb = 2_691 * 3_584 * 2
assert s_emb == 19_289_088 and round(s_emb / MiB, 1) == 18.4
assert 2 * 28 * 4 * 128 / 3_584 == 8 and round((2_691 * b_qwen) / s_emb, 6) == 8
assert 1_222 * 3_584 * 2 == 8_759_296 and round(8_759_296 / MiB, 2) == 8.35
assert math.isclose(1 - 1.00 / 3.11, 0.678, abs_tol=1e-3)

# Lesson 12.6: FastV FLOPs, KV saving, pooling, README latency
def f_layer(n, d=4096, m=11008):
    return 4 * n * d * d + 2 * n * n * d + 2 * n * d * m
def rho(n, T, K, R):
    return 1 - (K * f_layer(n) + (T - K) * f_layer(round((1 - R) * n))) / (T * f_layer(n))
assert round(rho(576, 32, 2, 0.5), 3) == 0.476
assert round(rho(576, 32, 2, 0.75), 3) == 0.708
S = 0.5 * 576 * (32 - 2) / ((576 + 100) * 32)
assert 0.5 * 576 * 30 == 8_640 and 676 * 32 == 21_632 and round(S, 3) == 0.399
assert round(0.75 * 576 * 30 / 21_632, 3) == 0.599
assert (576 - 576 // 4) == 432 and round(432 / 676, 3) == 0.639
assert round(1 - 0.155 / 0.203, 3) == 0.236 and round(1 - 0.124 / 0.203, 3) == 0.389

# Lesson 12.7: worst-case admission
assert 28 * 28 == 784
per_img = 1_003_520 // 784
assert per_img == 1_280 and 4 * per_img == 5_120
assert 5_120 * b_qwen == 293_601_280 and 293_601_280 / MiB == 280
big = 12_845_056 // 784
assert big == 16_384 and 4 * big == 65_536 and round(65_536 * b_qwen / 2 ** 30, 1) == 3.5
assert 2_000_000 // 784 == 2_551 and 2 * 2_551 == 5_102
assert 5_102 * b_qwen == 292_569_088 and round(292_569_088 / MiB) == 279
```

## 07 Break / Incident Scenarios

### Incident 12.1 — Chat Latency Spikes, an Engine Restart, and One Customer Sees Another's Screenshot

**Incident Symptoms:**
A support assistant adds "attach a screenshot" to an existing chat product served from one shared VLM pool (Qwen2-VL-family, vLLM). Image requests are 6% of traffic. Within a week: mean text ITL is unchanged but text p99 ITL rises about 20× during business hours, with no rise in GPU utilization; the engine restarted twice and every in-flight request failed; the encoder-cache hit rate is a surprising 40%; and one enterprise customer reports an answer that described a screenshot they never sent. A separate change in the same release turned on an encoder tensor-parallel flag for throughput. Offline accuracy on the screenshot eval set fell 3 points, which the release notes attributed to noise.

**Diagnostic Protocol (Task):**
1. **Form Competing Hypotheses:** atomic encoder passes stalling decodes despite chunked prefill (CLM-022); decoder prefill chunks too large for the new mix; KV exhaustion from 2,691-token screenshots causing preemption (CLM-009); `max_pixels` loaded from the checkpoint rather than the planned cap; a client-supplied uuid reused across tenants as the cache key (CLM-016, CLM-017); a hash or eviction-coherence defect in an older engine version (CLM-017); a degenerate or crafted image killing the engine (CLM-032); the encoder TP flag corrupting outputs (CLM-032); an unrelated traffic increase.
2. **Identify Missing Evidence:** engine version and flags diff; processor config actually loaded; per-request $N_v$ and encoder spans; per-iteration duration tagged by encoder activity; KV usage and preemptions over time; which requests carried client uuids and from which tenants; the request(s) in flight at each restart; eval accuracy with and without the TP flag on the same build.
3. **Design Discriminating Measurements:** replay the business-hours trace with images replaced by same-length text (spikes persist → decoder prefill; vanish → encoder); sweep $B$ and check whether image-burst ITL moves (CLM-023); recompute $N_v$ from the loaded processor and compare with planned capacity; replay the cross-tenant request with uuids stripped and with the cache off; replay the restart-time requests against staging with a text canary; A/B the TP flag on the screenshot eval with intervals.
4. **Rank Explanations:** order by which measurement first diverges from the pre-release build; treat the cross-tenant answer as a security incident regardless of rank, and do not close it on a latency fix.
5. **Intervene:** stop accepting client uuids from untrusted callers or bind them to server-side content hashes; upgrade past fixed advisories; set a server `max_pixels` and image cap checked before decode; isolate preprocessing failures per request; size the encoder cache explicitly; limit concurrent image admissions or move the encoder to its own pool if replay shows encoder stalls dominate; roll back the TP flag until it passes the quality gate.
6. **Remeasure:** text ITL p99 per traffic class, image TTFT p99, preemptions, engine restarts per day, canary errors, cache hit rate *and* hit correctness (agreement with cache-off outputs), and screenshot eval accuracy with intervals on the same replay.

### LAYER 3: MASTERY / ASSESSMENT LAYER

## 08 Mastery Assessment

### Enterprise Transfer Problem — Multi-Tenant Screenshot and Document Assistant

Design serving for a multi-tenant assistant: 85% text chat, 12% requests with one or two full-HD screenshots, 3% multi-page document uploads. Text SLO: p99 ITL under 60 ms. Screenshot requests must read small UI text; document requests must localize fields. Tenants must never see each other's content, and one bad upload must not affect others. The GPU budget is fixed.

**Required Deliverables:**
1. a visual token and KV ledger for the chosen checkpoint at real input sizes, matched to engine counts, with the server `max_pixels` and image caps and their worst-case KV per request;
2. a measured TTFT decomposition with encoder share at 1, 2 and 4 images, compared with a FLOP estimate;
3. an encoder- and prefix-cache design: key fields, identity source (server hash or bound uuid), capacity from the working set, and a cross-tenant test;
4. a scheduling policy ($B$, encoder budget, image admission cap) with the measured ITL curve separating encoder-tagged iterations;
5. a topology decision (shared, E / PD or EPD) from a replay with per-stage utilization and transfer cost;
6. a token-reduction decision per slice (photo, small text, localization), including the decision not to reduce if justified;
7. a hostile-input suite result with failure isolation and the engine version tested;
8. a pinned source trace of the encoder cache, hashing, scheduler budgets and token-count paths;
9. the Incident 12.1 diagnosis separating token, encoder, scheduling and identity loss.

## 09 Required Evidence & Rubric

### Required Artifact: VLM Serving Ledger, Policy and Security Report

Submit the ledger with engine reconciliation, span measurements, cache design and identity tests, ITL curves, the topology replay, per-slice reduction results, the hostile-input suite, the source trace and the rollback plan.

### Rubric Dimensions

- **Mechanism:** *Insufficient* says "images are expensive." *Competent* derives $N_v$, KV and prefill per image. *Strong* links each to a capacity, latency or correctness effect and verifies it against engine counters.
- **Measurement:** *Insufficient* reports averages or client TTFT. *Competent* reports p50/p99 per traffic class with spans. *Strong* attributes tail spikes to encoder-tagged iterations and specific requests, with a same-length text control.
- **Caching and identity:** *Insufficient* reports hit rate. *Competent* states the key fields. *Strong* proves hit correctness across tenants and sizes the cache from the working set.
- **Trade-off:** *Insufficient* enables disaggregation or reduction because it is published. *Competent* measures one slice or one replay. *Strong* defends the setting against the slice and traffic pattern most likely to break it.
- **Security and operations:** *Insufficient* tests well-formed inputs only. *Competent* sets pixel caps. *Strong* bounds worst-case KV per request, isolates per-request failures, gates vision-path flags on quality and pins engine versions against advisories.

## 10 Capability Traceability Matrix

| Capability | Taught | Practiced | Assessed | Evidence (artifact reviewers open) |
|---|---|---|---|---|
| Visual token and KV accounting | 12.1 | 12.1 Guided Practice (a) hand count, (b) engine reconciliation; LAB A | Mastery deliverable 1; Incident 12.1 step 3 | LAB A ledger with hand counts matched to engine `prompt_tokens` |
| TTFT decomposition and encoder share | 12.2 | 12.2 Guided Practice (a) utilization ratio, (b) spans; LAB B | Mastery deliverable 2 | LAB B span table with encoder share vs FLOP share |
| Cache identity and sizing | 12.3 | 12.3 Guided Practice (a) sizing, (b) source trace; LAB C | Mastery deliverable 3; Incident 12.1 steps 3–5 | LAB C hit-rate and hit-correctness table, cross-tenant test |
| Mixed-traffic scheduling and encoder stalls | 12.4 | 12.4 Guided Practice (a) $n_{it}$ grid, (b) tagged ITL; LAB D | Mastery deliverable 4; Incident 12.1 step 3 | LAB D encoder-tagged ITL distributions and $B$ sweep |
| Disaggregation decision | 12.5 | 12.5 Guided Practice (a) payloads, (b) replay; LAB D | Mastery deliverable 5 | LAB D shared vs E / PD replay with per-stage utilization |
| Token reduction trade-off | 12.6 | 12.6 Guided Practice (a) savings, (b) per-slice eval; LAB E | Mastery deliverable 6 | LAB E per-slice accuracy with intervals vs KV, FLOPs, TTFT, heatmaps |
| Admission and failure isolation | 12.7 | 12.7 Guided Practice (a) worst case, (b) hostile suite; LAB C | Mastery deliverable 7; Incident 12.1 steps 1, 5 | LAB C hostile-input table with canary results |
| Pinned source trace | 12.1, 12.3, 12.4, 12.6; §05 Production Source Trace | LABs A, C, D source reading | Mastery deliverable 8 | Trace of `EncoderCacheManager`, `get_mm_hashes`, scheduler budgets, token-count paths and FastV drop path at pinned commits |

## 11 Exit Criteria & Module Wrap-Up

### Exit Criteria

A learner passes when they can compute visual tokens and KV per request from the deployed configs and match the engine; measure TTFT by stage and state the encoder share; specify and test a cache key that a client cannot steer; show, with an encoder-tagged ITL measurement, which stalls a token budget can and cannot remove; decide on disaggregation and token reduction from replayed traffic and per-slice quality; and bound and isolate what one request can do to a shared engine.

### Module Wrap-Up (Final Mental Model Reconstruction)

An image is a long prompt that arrives all at once, behind a second model that runs first. Count its tokens on the checkpoint you actually serve, price its KV for the whole request, measure its encoder pass instead of assuming it is small, remember that chunked prefill chunks only the decoder, make every cache hit prove its identity, and reduce or split only where measurement and the slice that needed the image both agree.

### Cost & Telemetry Hook

- [Lesson 22.1](../../advanced-ai-engineering/22-ai-economics/README.md): cost per successful task counts visual tokens, encoder GPU time and the KV-seconds an image holds, not only output tokens.
- [Lesson 22.4](../../advanced-ai-engineering/22-ai-economics/README.md): a cache hit counts as a saving only if its identity is complete (content, shape, processor settings, checkpoint); a wrong-identity hit is a defect.
- [Lesson 23.1](../../advanced-ai-engineering/23-observability-reliability/README.md) and [Lesson 23.6](../../advanced-ai-engineering/23-observability-reliability/README.md): emit per request $N_v$, images, resolution after resize, encoder span, encoder-cache hit and identity mode, preemptions and engine version; split TTFT/ITL SLIs by traffic class; alert on engine restarts and canary errors, not on latency alone.

## 12 Competency Targets

```yaml
competency:
  sfia: 5
  bloom: Evaluate -> Create
  solo: Relational -> Extended Abstract
  dreyfus: Competent
```
