# Vision-Language Module 05 — Connectors and Fusion

## 00 Why This Module Exists

A vision-language model (VLM) is a vision encoder, a connector, and a language model (LM), joined by a contract. The contract says how many visual tokens exist, where they enter the LM, what they may attend to, and which labels they carry.
- The connector is the smallest component by parameter count and the most frequent source of bugs. Typical ones: a placeholder count that is off by one, a truncation that removes every answer label, a cross-attention mask that lets text see an image it should not, a resampler that compresses away the small text the product needed.
- None of these show up as "the model is bad". They show up as a shape error on one processor version, a loss of exactly zero, a leak that only a mask printout reveals, or an OCR slice that regresses while the average improves.

```mermaid
flowchart LR
    I["image"] --> E["vision encoder (ViT)"]
    E --> P["MLP projector"]
    E --> R["resampler / Q-Former: M queries"]
    P --> S["prefix: splice into LM input"]
    R --> S
    R --> X["cross-attention K/V in inserted layers"]
    E --> X
    T["image tokenizer (VQ)"] --> V["early fusion: codes in LM vocabulary"]
    S --> LM["decoder LM"]
    X --> LM
    V --> LM
    LM --> O["text"]
```
- Legend: ViT: Vision Transformer; MLP: multi-layer perceptron; K/V: attention keys and values; VQ: vector quantization; M: number of learned queries.

*Notation note.*
- $N_v$ is the number of visual tokens per image reaching the LM; $N_t$ the number of text tokens; $L = N_v + N_t$.
- $d_v$ is encoder width, $d_t$ LM width, $M$ the number of learned queries (latents), $n_x$ the number of cross-attention layers.
- $s$ is bytes per element (2 for bf16). MiB is $2^{20}$ bytes.
- "Prefix" means visual tokens inside the LM's own sequence wherever the placeholder sits, not only at position 0.

Scope boundaries:
- Image preprocessing, patchify, ViT internals and encoder FLOPs belong to Vision-Language Module 01.
- Tiling/AnyRes, native-resolution packing, 2D/M-RoPE, pixel shuffle and feature-layer selection policy belong to Vision-Language Module 02. This module uses the token count they produce.
- Staged training (align, SFT, unfreeze), chat templates and where placeholders go in a chat template belong to Vision-Language Module 06. This module teaches the splice those placeholders feed.
- Serving, vision prefill, TTFT, encoder caching and scheduling belong to Vision-Language Module 12. This module produces the KV ledger they consume.

**Research cutoff:** 2026-12-22.
- Papers were checked by arXiv API metadata, and section pointers and table cells were read from PDF text extraction (dossier 05, verified 2026-12-22); Flamingo App. A.1.4, NVLM Table 3, CASA Table 1 (rendered PDF) and arXiv 2601.10710 were re-read on 2026-12-23. Every paper number is author-reported and scoped to its setup.
- Source files were read statically at pinned commits of huggingface/transformers, haotian-liu/LLaVA, mlfoundations/open_flamingo and TRI-ML/prismatic-vlms. open_flamingo is a community reimplementation: its resampler depth (6) and FFN multiplier (4) match Flamingo's published App. A.1.4 settings, its 8 heads do not (Flamingo uses 16).
- One item remains TODO_VERIFY (CLM-025): the unit of CASA's Table 1 memory column, which the paper does not print. Only ratios of those cells are used, so no worked number depends on it.

**Module Orientation**

- **Engineering problem:** choose, wire and debug the connector between a vision encoder and an LM so that token count, KV memory, masks, labels and task accuracy all meet a declared contract.
- **What you will do:**
  - size a linear, MLP and fused projector and show it is not the cost driver;
  - predict placeholder counts and label survival, and trace `masked_scatter` in pinned source;
  - build prefix attention masks and a visual KV ledger, including bidirectional image blocks;
  - compute resampler compression and work, and test whether a bottleneck loses dense text;
  - implement a zero-initialized tanh-gated cross-attention block and audit Mllama's mask;
  - decide the injection point from controlled evidence, not fashion;
  - bound the information in discrete image tokens and place early-fusion and encoder-free designs.
- **Environment:** Python 3.10+, PyTorch, `transformers` at the pinned commit or a release containing it, and small open checkpoints (a LLaVA-style model, BLIP-2 or Idefics2, and optionally a Mllama checkpoint). The arithmetic check runs on CPU with the standard library. LABs A, B and D run on CPU with tiny or random-weight models; LABs C and E need one GPU.
- **Evidence rule:** separate source observations (**O**), derivations (**D**) and telemetry-dependent hypotheses (**H**). Paper numbers are author-reported.
- **If You Only Have One Week**: Lessons 5.2, 5.3 and 5.5. They cover the splice, the prefix mask and ledger, and gated cross-attention, which explain most cost and correctness questions about shipped VLMs.

## 01 Baseline Assumptions

- Core [Module 01](../../advanced-ai-engineering/01-foundation-model-internals/README.md): decoder blocks, self- and cross-attention, causal masks, parameter counting.
- Core [Module 03](../../advanced-ai-engineering/03-kv-cache-engineering/README.md): per-token KV-cache size and grouped-query attention.
- Vision-Language Module 01: patch grids and ViT outputs, including the class (CLS) token.
- Vision-Language Module 02: how tiling and merging set the token count per image.
- Mathematical prerequisites: matrix shapes and products, softmax attention, cross-entropy with ignored labels, $\log_2$ of a codebook size.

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
  security: NOT_APPLICABLE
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

Lesson instruction totals 420m (seven lessons at 60m); guided practice totals 210m (seven at 30m). LABs A–E total 16h (3h + 2.5h + 4h + 3.5h + 3h). The 2h source-trace budget covers the Llava, BLIP-2, Idefics2, Mllama, Gemma 3 and Chameleon files in `transformers`, plus LLaVA, open_flamingo and Prismatic.

The learner must be able to draw any common VLM as encoder, connector and injection point; compute its token count, connector size, attention pairs and KV bytes; predict placeholder counts and label survival; build and audit its masks; and choose a connector for a workload with a measurement that could prove the choice wrong.

### LAYER 1: KNOWLEDGE / INSTRUCTIONAL LAYER

## 03 Knowledge Map

```mermaid
flowchart TD
    ENC["vision encoder: N_v x d_v"] --> SEL["layer select + CLS drop"]
    SEL --> MLP["linear / MLP projector: keeps N_v"]
    SEL --> LQ["learned queries: Q-Former or resampler, M tokens"]
    MLP --> SPL["splice: placeholders + masked_scatter + labels"]
    LQ --> SPL
    SPL --> PRE["prefix injection: causal or block-bidirectional mask"]
    SEL --> XA["gated cross-attention: K/V in n_x layers"]
    LQ --> XA
    VQ["VQ image tokenizer"] --> EF["discrete early fusion"]
    PAT["patch embedding only"] --> NF["encoder-free / in-fusion"]
    PRE --> LM["decoder LM"]
    XA --> LM
    EF --> LM
    NF --> LM
```
- Legend: CLS: class token; SPL: the splice step of Lesson 5.2.

Keep four decisions separate:

1. **Token budget:** how many visual positions or K/V entries one image costs ($N_v$, or $M$ after a learned-query bottleneck).
2. **Injection point:** inside self-attention as prefix tokens, or in separate cross-attention layers.
3. **Representation:** continuous features from a separate encoder, discrete codes in the LM vocabulary, or raw patches into the backbone.
4. **Contract plumbing:** placeholder count, label mask, truncation order and attention mask.

Token budget and injection point are independent. A resampler can feed a prefix (BLIP-2, Idefics2), and cross-attention can read raw encoder tokens without a resampler (Mllama, NVLM-X). Confusing the two is the most common reasoning error about these designs.

## 04 Lessons

### Lesson 5.1 — The Encoder–Projector–LM Blueprint and the MLP Projector

**Engineering Question:** Where do a VLM's parameters live, what does the projector actually do, and why is it never the cost driver?

**Concepts & Definitions:**
- **Encoder–projector–LM:** a pretrained vision encoder, a connector mapping $d_v \to d_t$, and a decoder LM that receives the projected tokens. LLaVA's connector is a single trainable matrix, $H_v = W \cdot Z_v$, and stage 1 trains only $W$ so that it becomes a "compatible visual tokenizer for the frozen LLM" (**O**, CLM-001).
- **MLP projector:** LLaVA-1.5 replaces the linear map with an MLP vision-language connector. Its Table 2 row 2 → row 3 moves MME 1323.8 → 1355.2 and MM-Vet 26.3 → 27.8 at 7B and 224 px (author-reported) (**O**, CLM-001).
- **Feature layer and CLS drop:** in `transformers`, `LlavaConfig` defaults to `vision_feature_layer=-2` (the penultimate encoder layer) and strategy `"default"`, which drops the CLS position with `selected_image_feature[:, 1:]` (**O**, CLM-002). Which layer to use is Vision-Language Module 02's subject; here it fixes the count.
- **Fused encoders:** Prismatic concatenates DINOv2 and SigLIP features channel-wise and projects them with an MLP "at negligible cost"; its `FusedMLPProjector` is three linear layers with a first hidden width of 4× the fused width (**O**, CLM-004).
- **Current open family:** InternVL3 calls its design "ViT-MLP-LLM" with a two-layer MLP and 256 tokens per 448×448 tile (**O**, CLM-004).

**Mechanism Explanation:**
- The encoder already produced language-aligned features (contrastive pretraining). The projector only has to change basis and width so the LM can read them as input embeddings.
- A linear map can only rotate and scale. The MLP adds one nonlinearity, which is enough to bend the feature manifold toward the LM's embedding space. That is the whole difference between LLaVA and LLaVA-1.5's connector, and the paper's gain from it is small (**O**, CLM-001).
- The projector acts per token. It does not mix tokens and does not change $N_v$. Sequence length, attention work and KV memory are set by $N_v$, so they do not depend on the projector's size at all.
- In code, `LlavaMultiModalProjector` is `linear_1` (input width `vision_config.hidden_size * num_feature_layers`) → `act` (GELU by default) → `linear_2`. Selecting several feature layers multiplies the input width, not the token count (**O**, CLM-002).
- The original LLaVA `build_vision_projector` defaults to `linear` when `mm_projector_type` is unset and parses `mlp{N}x_gelu` into one Linear plus $N-1$ GELU+Linear pairs (**O**, CLM-003). A checkpoint whose config lacks the field loads as linear: a silent architecture change if weights for an MLP are expected.

**Quantitative Model / Derivation:**

$$
N_v = \left(\frac{S}{p}\right)^2, \qquad P_{\text{lin}} = d_{\text{in}} d_t + d_t, \qquad P_{\text{MLP}} = P_{\text{lin}} + d_t^2 + d_t, \qquad P_{\text{fused}} = (d_f \cdot 4d_f + 4d_f) + (4d_f d_t + d_t) + (d_t^2 + d_t)
$$

where:
- $S$ is the encoder input side in pixels and $p$ the patch size; the CLS token is not counted (dropped);
- $d_{\text{in}} = d_v \cdot n_{\text{feat}}$ for $n_{\text{feat}}$ concatenated feature layers;
- $d_t$ is the LM width, and the MLP hidden width equals $d_t$ (as in both LLaVA codebases);
- $d_f$ is the fused channel width of a Prismatic-style projector.

Step by step:
1. Cut the image into $(S/p)^2$ patches; drop CLS.
2. Count the first layer's weights and biases: $d_{\text{in}} \times d_t + d_t$.
3. Add $d_t \times d_t + d_t$ for the second MLP layer.
4. Compare with the LM: the projector is a fraction of a percent.

**Break cases:**
- A config without `mm_projector_type` loads a linear projector while the checkpoint holds MLP weights: missing or unexpected keys, or a silent random init if warnings are ignored.
- Changing `vision_feature_layer` from an int to a list of layers changes `linear_1`'s input width; old projector weights no longer fit.
- Swapping the encoder (a new $d_v$ or a new feature distribution) with the old projector: shapes may match, semantics do not. The projector must be re-aligned (Vision-Language Module 06).

**Worked Example (LLaVA-1.5-7B shape: CLIP ViT-L/14-336, `mlp2x_gelu`, $d_t = 4{,}096$):**
- ViT-L/14 at 336 px: $336/14 = 24$, $N_v = 576$ (**D**, CLM-005). LLaVA's `scripts/v1_5/pretrain.sh` sets `--vision_tower openai/clip-vit-large-patch14-336`, `--mm_projector_type mlp2x_gelu` and `--mm_vision_select_layer -2` (**O**, CLM-032).
- Linear, $d_v = 1{,}024$, $d_t = 4{,}096$: $1{,}024 \times 4{,}096 + 4{,}096 = 4{,}198{,}400$ parameters.
- MLP: $4{,}198{,}400 + 4{,}096^2 + 4{,}096 = 20{,}979{,}712$, about 21M, 0.30% of 7B (**D**, CLM-005).
- Two feature layers concatenated: $d_{\text{in}} = 2{,}048$, first layer $2{,}048 \times 4{,}096 + 4{,}096 = 8{,}392{,}704$; MLP total $25{,}174{,}016$. Tokens are still 576.
- Fused projector with an illustrative $d_f = 2{,}048$: $16{,}785{,}408 + 33{,}558{,}528 + 16{,}781{,}312 = 67{,}125{,}248$ parameters (**D**, CLM-005).

**Knowledge Check:** If input side rises from 336 to 672 px at patch 14, by what factor does $N_v$ grow, and by what factor does the projector grow? Why does a three-layer fused projector change cost less than a 2× resolution increase?

**Guided Practice:** (a) Compute $N_v$ and $P_{\text{MLP}}$ for a SigLIP-style encoder at 384 px, patch 14 (integer division), $d_v = 1{,}152$, $d_t = 3{,}584$. (b) Load a LLaVA-style checkpoint and print parameter counts for vision tower, projector and LM, plus the projector's input and output shapes.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) $384 // 14 = 27$, $N_v = 729$; $P_{\text{MLP}} = 1{,}152 \cdot 3{,}584 + 3{,}584 + 3{,}584^2 + 3{,}584 = 16{,}980{,}992$. This is the hypothetical SigLIP-style projector of this exercise, not a released LLaVA checkpoint; LLaVA-1.5-7B's `mlp2x_gelu` projector ($1{,}024 \to 4{,}096$) is the worked example's $20{,}979{,}712$.
  - (b) A three-row table; the projector under 1% of the total; input width equal to encoder width times selected layers.
- *Common Failure*: Treating projector size as a proxy for image cost.
- *Diagnostic Hint*: Print `config.vision_feature_layer` and `projector.linear_1.in_features` together.
- *Concept to Revisit*: Token budget versus connector size.

**Learning Outcome:** Size a linear, MLP or fused projector from configuration, trace it in pinned source, and separate its size from the token budget.

*(Effort: 60m instruction, 30m practice)*

### Lesson 5.2 — Splicing Visual Tokens: Placeholders, `masked_scatter`, Labels and Truncation

**Engineering Question:** How do projected features physically get into the LM's input, and which counting rules make that splice fail?

**Concepts & Definitions:**
- **Placeholder expansion:** the processor replaces one image placeholder with $N$ copies of the image token id. `LlavaProcessor` computes `num_image_tokens = (height // patch_size) * (width // patch_size) + num_additional_image_tokens`, minus 1 under strategy `"default"` (**O**, CLM-006).
- **`masked_scatter` splice:** the model builds a boolean mask of image-token positions and writes the projected features into those embedding rows in order: `inputs_embeds.masked_scatter(special_image_mask, image_features)`. If the counts differ it raises `"Image features and image tokens do not match, tokens: {n_image_tokens}, features: {n_image_features}"` (**O**, CLM-006).
- **`IGNORE_INDEX` labels:** image positions get the ignored label so the loss never asks the LM to predict visual features (**O**, CLM-003).
- **Post-splice truncation:** in the original LLaVA code, embeddings and labels are cut to `tokenizer_model_max_length` after the image features are inserted (**O**, CLM-003). Text-only length checks before the splice undercount by $N_v - 1$ per image.

**Mechanism Explanation:**
- Two components count independently. The processor counts placeholders from image size and two config fields; the model counts features from the encoder output after CLS drop. The splice is correct only if both counts agree.
- `num_additional_image_tokens` says how many extra positions the encoder emits (1 for CLS); the `"default"` strategy then subtracts one because the model drops CLS. A processor config with `num_additional_image_tokens = 0` paired with a model that drops CLS undercounts by one.
- That is the shape of transformers issue #36002: `tokens: 575, features: 576` with `llava-hf/llava-1.5-7b-hf`, fixed by the commenter with the updated `processor_config.json` (**O**, CLM-007). The arithmetic $576 + 0 - 1 = 575$ reproduces it (**D**, CLM-008).
- `masked_scatter` fills positions in order and has no notion of which image a feature came from. With several images, a count error in image 1 shifts every later image's features. The guard catches only a total mismatch.
- Truncation after the splice is silent. Image tokens are long, answers come last, so the answer is what gets cut. A sample can keep its image and prompt and lose every supervised token.
- LLaVA issue #816 reports `loss=0.00` in LoRA fine-tuning that the reporter ties to `model_max_length` ("works all right when keep 2048"); there is no maintainer-confirmed cause (**O**, CLM-007). The dossier's reading of `llava_arch.py` suggests a cause, which this module treats as a hypothesis: image tokens push answer labels past the limit, so only `IGNORE_INDEX` remains (**H**, CLM-009).

*Code trace (`transformers@0012fdd5`, static reading; CLM-002, CLM-006):*

```mermaid
sequenceDiagram
    participant P as "LlavaProcessor"
    participant T as "tokenizer"
    participant M as "LlavaModel"
    P->>P: "replace_image_token: N = (H//p)*(W//p) + a - 1"
    P->>T: "text with N image tokens"
    T->>M: "input_ids (N ids = image_token_index)"
    M->>M: "get_image_features: layer -2, [:, 1:], projector"
    M->>M: "get_placeholder_mask: count ids, compare with features"
    M->>M: "inputs_embeds.masked_scatter(mask, features)"
```

```text
processing_llava.py  replace_image_token
  num_image_tokens = (height // self.patch_size) * (width // self.patch_size) + self.num_additional_image_tokens
  if self.vision_feature_select_strategy == "default": num_image_tokens -= 1
modeling_llava.py    get_image_features / forward
  selected_image_feature = selected_image_feature[:, 1:]          # strategy "default"
  inputs_embeds = inputs_embeds.masked_scatter(special_image_mask, image_features)
llava_arch.py        (haotian-liu/LLaVA@c121f043, CLM-003)
  new_input_embeds = [x[:tokenizer_model_max_length] for x in new_input_embeds]
  new_labels       = [x[:tokenizer_model_max_length] for x in new_labels]
```

**Quantitative Model / Derivation:**

$$
N_{\text{ph}} = \Big\lfloor \frac{H}{p} \Big\rfloor \Big\lfloor \frac{W}{p} \Big\rfloor + a - \mathbb{1}[\text{default}], \qquad P_{\text{prompt}} = n_{\text{text}} - k + \sum_{i=1}^{k} N_{\text{ph},i}, \qquad A_{\text{kept}} = \min\!\big(A, \max(0, L_{\max} - P_{\text{prompt}})\big)
$$

where:
- $a$ is `num_additional_image_tokens` and $\mathbb{1}[\text{default}]$ is 1 when the CLS-dropping strategy is used;
- $n_{\text{text}}$ is the tokenized prompt length counting each placeholder once, and $k$ the number of images;
- $A$ is the answer length in tokens and $L_{\max}$ the truncation limit applied after splicing.

Step by step:
1. Compute the processor's count and the model's feature count separately; they must be equal.
2. Replace each placeholder by its count to get the spliced prompt length.
3. Subtract from the limit to see how many answer tokens survive.
4. If $A_{\text{kept}} = 0$, the sample contributes no loss.

**Break cases:**
- $a = 0$ with a CLS-dropping model: 575 placeholders, 576 features, guard error (**D**, CLM-008).
- An image token id in the tokenizer that differs from `image_token_index` in the model config (32000 by default, **O**, CLM-002): zero placeholders found, guard error, or features written over a real text token.
- A user prompt that contains the literal placeholder string: one extra image slot and a mismatch on that request only.
- Post-splice truncation in a batch where long samples dominate: the loss drops toward zero while the model learns nothing.

**Worked Example (synthetic, 336 px, patch 14):**
- Processor count: $24 \cdot 24 + 1 - 1 = 576$; with $a = 0$: $575$ (**D**, CLM-008).
- Truncation at $L_{\max} = 2{,}048$, one image, 120-token answer:
  - prompt of 1,500 text tokens: $1{,}500 - 1 + 576 = 2{,}075 > 2{,}048$, so $A_{\text{kept}} = 0$;
  - prompt of 1,400 text tokens: $1{,}975$, so $A_{\text{kept}} = 73$ of 120 (**D**, CLM-008).
- Two images in a 1,400-token prompt: $1{,}400 - 2 + 1{,}152 = 2{,}550$; nothing of the answer survives.

**Knowledge Check:** Why does the mismatch guard not protect a two-image request where image 1 is short by one and image 2 is long by one? Why do text-only length filters before the splice let these samples through?

**Guided Practice:** (a) A 448×448 image at patch 14 with $a = 1$, strategy `"full"` (no CLS drop): how many placeholders and features? Then with strategy `"default"`? (b) Run a LLaVA-style processor and model on one image; print the number of image-token ids in `input_ids`, `image_features.shape`, and the number of labels $\ne$ `IGNORE_INDEX` after any truncation.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) `"full"`: $1{,}024 + 1 = 1{,}025$ placeholders and 1,025 features; `"default"`: 1,024 and 1,024.
  - (b) Equal counts, plus a per-sample label count; a sample with zero labels is flagged.
- *Common Failure*: Reading the feature count from the encoder output before the CLS drop.
- *Diagnostic Hint*: Log processor `num_additional_image_tokens`, model `vision_feature_select_strategy`, and both counts on the first batch of every run.
- *Concept to Revisit*: Placeholder expansion; post-splice truncation.

**Learning Outcome:** Predict placeholder counts and label survival, trace the splice in pinned source, and detect count and truncation failures before training.

*(Effort: 60m instruction, 30m practice)*

### Lesson 5.3 — Prefix Injection: Attention Masks and the Visual KV Ledger

**Engineering Question:** Once visual tokens sit in the LM's sequence, what can attend to what, and what does each image cost in KV memory?

**Concepts & Definitions:**
- **Prefix injection:** visual tokens are ordinary positions in the LM's self-attention. Every layer computes and caches their K/V like text.
- **Causal mask:** position $i$ attends to $j \le i$. Text after the image sees all of it; text before the image sees none; under a pure causal mask, patch $j$ sees only patches before it.
- **Bidirectional image block:** some models let image tokens attend to each other in both directions. Gemma 3's mask helper documents "The images cannot attend to future images, but can attend to all prev images and to itself bidirectionally", and Gemma 3's multimodal classes set `_supports_flash_attn = False` because "Flash Attention drops the bidirectional mask over image tokens" (**O**, CLM-011).
- **KV ledger:** bytes of K/V per token, times visual and text tokens. Visual tokens are the larger term for short prompts (**D**, CLM-010).

**Mechanism Explanation:**
- The encoder attended bidirectionally over patches, but the LM's mask is a separate decision. A causal LM re-reads the image left-to-right in raster order; a block-bidirectional mask lets every patch see the whole image in every LM layer.
- Neither choice is universal. Do not assume either; print the 4-D mask the first decoder layer receives.
- Kernel choice changes the mask: Gemma 3 disables Flash Attention for exactly this reason (**O**, CLM-011). Forcing a kernel that only supports causal masks gives a model that runs and is subtly wrong.
- Placement is semantic. A question placed before the image cannot attend to it during prefill; only tokens generated after the image can use it.
- KV cost is linear in $N_v$ and paid in every layer. Grouped-query attention shrinks both visual and text terms by the same factor, so the visual share does not change.

*Mask picture for `[text 3][image 4][text 3]` (1 = may attend; rows are queries). Causal everywhere, with the 6 cells that a block-bidirectional image adds marked `b`:*

```text
      t t t i i i i t t t
t0    1 . . . . . . . . .
t1    1 1 . . . . . . . .
t2    1 1 1 . . . . . . .
i3    1 1 1 1 b b b . . .
i4    1 1 1 1 1 b b . . .
i5    1 1 1 1 1 1 b . . .
i6    1 1 1 1 1 1 1 . . .
t7    1 1 1 1 1 1 1 1 . .
t8    1 1 1 1 1 1 1 1 1 .
t9    1 1 1 1 1 1 1 1 1 1
```
- Image→text cells (top-right of the image rows, text columns 7–9) stay 0 in both masks; text rows 0–2 never see the image.

**Quantitative Model / Derivation:**

$$
A_{\text{causal}} = \frac{L(L+1)}{2}, \qquad A_{\text{block}} = A_{\text{causal}} + \sum_{i=1}^{k} \frac{N_{v,i}(N_{v,i}-1)}{2}, \qquad B_{\text{tok}} = 2\, n_{\text{layers}}\, n_{\text{kv}}\, d_{\text{head}}\, s
$$

where:
- $L$ is the sequence length and $A$ the number of allowed (query, key) cells per head per layer;
- $A_{\text{block}}$ adds the upper triangle inside each of $k$ image blocks;
- $B_{\text{tok}}$ is KV bytes per token; the 2 counts keys and values;
- $n_{\text{kv}}$ is the number of KV heads and $d_{\text{head}}$ the head dimension.

Step by step:
1. Row $i$ of a causal mask has $i$ allowed cells (1-indexed); sum to $L(L+1)/2$.
2. A block-bidirectional image adds each above-diagonal pair inside the block once.
3. Per token, each layer stores one key and one value per KV head.
4. Multiply by $N_v$ for the image, by $N_t$ for the text.

**Break cases:**
- Question before image: identical token counts, worse answers on image-dependent questions.
- A block-bidirectional model served with a causal-only kernel: no error, changed outputs.
- Multiple images under a block mask whose block ids are computed per batch rather than per sample: image blocks merge across a padding boundary.

**Worked Example (illustrative 7B LM: 32 layers, 32 KV heads, head 128, bf16):**
- One image ($N_v = 576$) then a 50-token question: $L = 626$, $A = 626 \cdot 627 / 2 = 196{,}251$; text→image cells $50 \cdot 576 = 28{,}800$; image→text 0 (**D**, CLM-010).
- $B_{\text{tok}} = 2 \cdot 32 \cdot 32 \cdot 128 \cdot 2 = 524{,}288$ bytes = 0.5 MiB; image KV 288 MiB; text 25 MiB; image share $576/626 = 92.0\%$ (**D**, CLM-010).
- With 8 KV heads (GQA): 0.125 MiB per token, image 72 MiB; share still 92.0%.
- Mask for `[text 3][image 4][text 3]`: causal 55 cells; block-bidirectional image 61 (**D**, CLM-010).

**Knowledge Check:** Which cells change between the causal and block-bidirectional masks in the 10-token example, and which never change? Why does GQA not change the image's share of KV?

**Guided Practice:** (a) Two images of 576 tokens and 100 text tokens, block-bidirectional: compute $A_{\text{block}}$. (b) For a Gemma 3 and a LLaVA checkpoint, print the 4-D mask entering layer 0 for `[text][image][text]` and mark the image block.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) $L = 1{,}252$, $A_{\text{causal}} = 784{,}378$; plus $2 \cdot 165{,}600 = 331{,}200$; $A_{\text{block}} = 1{,}115{,}578$.
  - (b) LLaVA mask lower-triangular everywhere; Gemma 3 mask full inside the image block, with the kernel recorded.
- *Common Failure*: Inspecting the 2-D padding mask instead of the 4-D attention mask.
- *Diagnostic Hint*: Hook the first attention module and dump the mask and the attention implementation name.
- *Concept to Revisit*: Causal mask; bidirectional image block.

**Learning Outcome:** Build and audit the attention mask and KV ledger for a prefix VLM, including block-bidirectional variants and their kernel constraints.

*(Effort: 60m instruction, 30m practice)*

### Lesson 5.4 — Learned-Query Bottlenecks: Q-Former and Perceiver Resampler

**Engineering Question:** What does a fixed set of learned queries buy and lose, and how do you know whether your workload can afford the loss?

**Concepts & Definitions:**
- **Q-Former (BLIP-2):** 32 learned queries of width 768 in a BERT-base-initialized transformer of 188M parameters, cross-attending to the frozen image encoder every other block. Its 32×768 output is much smaller than the 257×1024 encoder features. `Blip2QFormerLayer` adds `crossattention` when `layer_idx % cross_attention_frequency == 0` (default 2), and `language_projection` maps the queries to LM width as prefix tokens (**O**, CLM-012).
- **Instruction-aware queries (InstructBLIP):** the instruction also enters the Q-Former, so extraction depends on the question; its ablations without instruction-aware features show drops (author-reported) (**O**, CLM-012).
- **Perceiver Resampler (Flamingo):** maps a variable number of features to 64 visual outputs. Keys and values come from the concatenation of features and latents (A.1.1) (**O**, CLM-013). The Perceiver idea is a "tight latent bottleneck" (**O**, CLM-013).
- **Flamingo's published resampler settings:** App. A.1.4 Table 4 lists a Perceiver Resampler of depth $L = 6$, width $D = 1{,}536$ and 16 heads for Flamingo-3B, 9B and 80B, with an FFN of width $4D$ (**O**, CLM-013).
- **open_flamingo defaults (reimplementation):** depth 6, dim_head 64, heads 8, 64 latents, ff_mult 4, and `kv_input = torch.cat((x, latents), dim=-2)` (**O**, CLM-014). Depth and FFN multiplier match the paper; 8 heads differs from Flamingo's 16, so do not read open_flamingo's head count as DeepMind's.
- **Idefics2 connector:** an MLP `modality_projection`, then a resampler with 64 latents, depth 3, 16 heads, head dim 96; its attention also concatenates context and latents (**O**, CLM-015).

**Mechanism Explanation:**
- A learned-query connector is cross-attention where the queries are parameters. Each output token is a learned weighted average over patches, so the output count is $M$ regardless of $N_v$.
- Concatenating latents into the keys lets latents attend to each other while reading the image: a cheap way to coordinate what each latent extracts.
- The bottleneck is the point and the risk. Averaging is fine for "what is in the picture" and poor for "what does the 9-pt text in the corner say", where the answer lives in a few patches and their spatial layout.
- The evidence is mixed and setup-specific (**O**, CLM-016):
  - Idefics2's authors report learned pooling raising performance by 8.5 points on average while cutting tokens from 729 to 64;
  - Honeybee reports the resampler performing poorly on spatial tasks "due to its lack of consideration for local context preservation";
  - NVLM reports a Flamingo-style model with a resampler stuck near loss 0.4 when overfitting 30K document-OCR samples while the model without it reaches 0, and builds NVLM-X to cross-attend directly to encoder tokens.
- Read these as "average benchmark gain at large compression" versus "dense, local information lost". Which matters depends on the workload slice, not the average.

*Code trace (open_flamingo@655f693f, reimplementation; CLM-014):*

```text
helpers.py  PerceiverAttention.forward
  kv_input = torch.cat((x, latents), dim=-2)      # keys/values = features + latents
  k, v = self.to_kv(kv_input).chunk(2, dim=-1)    # queries come from latents only
helpers.py  PerceiverResampler.__init__
  depth=6, dim_head=64, heads=8, num_latents=64, ff_mult=4
```

**Quantitative Model / Derivation:**

$$
W_{\text{res}} = D \cdot M \,(N_v + M), \qquad W_{\text{self}} = N_v^2, \qquad \rho = \frac{N_v}{M}
$$

where:
- $W$ counts query–key score products per head; $D$ is resampler depth;
- the $+M$ term appears when latents are concatenated into the keys (Flamingo, open_flamingo, Idefics2); a plain cross-attention has $M N_v$;
- $\rho$ is the token compression ratio seen by the LM.

Step by step:
1. Each of $M$ queries scores against $N_v$ features plus $M$ latents.
2. Multiply by depth.
3. Compare with one self-attention layer over the patches.
4. The LM now pays for $M$ tokens instead of $N_v$: divide the Lesson 5.3 ledger by $\rho$.

**Break cases:**
- Dense OCR, charts, screenshots: average scores fine, slice regresses (**O**, CLM-016).
- $M$ chosen for photos and reused for documents.
- Resampler and encoder resolution changed independently: $N_v$ grows, $M$ does not, so compression rises silently.

**Worked Example:**
- Compression: Idefics2 $729/64 = 11.4\times$; BLIP-2 $257/32 = 8.0\times$ (**D**, CLM-017).
- Score work over a 576-patch grid: plain $64 \cdot 576 = 36{,}864$; with latents in keys $64 \cdot 640 = 40{,}960$; depth 6 (Flamingo and open_flamingo): $245{,}760$; one patch self-attention layer $576^2 = 331{,}776$ (**D**, CLM-017).
- Values passed on: BLIP-2 output $32 \cdot 768 = 24{,}576$ versus input $257 \cdot 1{,}024 = 263{,}168$, $10.7\times$ fewer (**D**, CLM-017).
- LM-side KV with the 0.5 MiB/token LM of Lesson 5.3: 64 tokens cost 32 MiB instead of 288 MiB.

Hypothesis for LAB C: at fixed $M$, a resampler reaches a higher overfit loss than an MLP on a dense-text probe, and the gap shrinks as $M \to N_v$ (**H**, CLM-018).

**Knowledge Check:** Why does a resampler's output count not change when the input resolution doubles? What would you measure to show a resampler is safe for a form-reading product?

**Guided Practice:** (a) Idefics2-style resampler, $N_v = 729$, $M = 64$, depth 3: compute $W_{\text{res}}$ per head. (b) In `modeling_idefics2.py` and `helpers.py` at the pinned commits, find the line that concatenates context and latents and the latent parameter's shape.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) $3 \cdot 64 \cdot 793 = 152{,}256$.
  - (b) `torch.concat([context, latents], dim=-2)` and `torch.cat((x, latents), dim=-2)` with files and symbols; latents of shape `(num_latents, dim)`.
- *Common Failure*: Quoting the +8.5 points as evidence for a document workload.
- *Diagnostic Hint*: Always split evaluation into a dense-text slice and a coarse slice when a bottleneck is present.
- *Concept to Revisit*: Token compression; locality loss.

**Learning Outcome:** Compute a learned-query connector's compression and work, trace it in pinned source, and decide with a sliced measurement whether its bottleneck fits a workload.

*(Effort: 60m instruction, 30m practice)*

### Lesson 5.5 — Gated Cross-Attention: Flamingo and Llama 3.2 Vision (Mllama)

**Engineering Question:** How do you add vision to a frozen LM without changing it at step 0, and what do the masks and gates look like in a shipped model?

**Concepts & Definitions:**
- **Gated cross-attention dense layer:** new cross-attention and FFN sublayers inserted between LM layers, each output scaled by $\tanh(\alpha)$ with $\alpha = 0$ at init (**O**, CLM-013). open_flamingo implements `attn_gate` and `ff_gate` as `nn.Parameter(torch.tensor([0.0]))` used through `.tanh()` (**O**, CLM-014).
- **Per-image masking:** in Flamingo, a text token cross-attends only to the image that appeared just before it (**O**, CLM-013); open_flamingo's `MaskedCrossAttention` defaults `only_attend_immediate_media=True` (**O**, CLM-014).
- **Mllama (Llama 3.2 Vision in `transformers`):** `MllamaCrossAttentionDecoderLayer` holds `cross_attn_attn_gate` and `cross_attn_mlp_gate` as `torch.zeros(1)` and applies `residual + gate.tanh() * hidden_states`. Text config defaults: 40 layers with cross-attention at `[3, 8, 13, 18, 23, 28, 33, 38]`, 32 heads, 8 KV heads, hidden 4096. Vision defaults: 448 px, patch 14, up to 4 tiles, `num_patches = (image_size // patch_size)**2 + 1`, features from `intermediate_layers_indices [3, 7, 15, 23, 30]`, `vision_output_dim 7680` (**O**, CLM-019).
- **Full-row zeroing:** `_prepare_cross_attention_mask` inverts the mask and multiplies by `full_text_row_masked_out_mask`, so a text row with no visible image gets zero cross-attention output (**O**, CLM-019).
- **Llama 3 paper:** cross-attention "after every fourth self-attention layer", about 100B cross-attention parameters for the 405B model, image encoder not frozen (**O**, CLM-019).

**Mechanism Explanation:**
- With $\alpha = 0$, $\tanh(\alpha) = 0$, so each new block returns its residual input exactly: the model at step 0 is the text LM. Gradients still reach $\alpha$, so the gate opens as the new layers become useful. Flamingo reports that removing the gate costs 4.2% of the overall score with instabilities (author-reported) (**O**, CLM-013).
- Cross-attention frequency trades quality for cost: Flamingo reports that inserting every 4th layer "accelerates training by 66% while only decreasing the overall score by 1.9%" (3B ablation); its 9B and 80B models use every 4th and every 7th (author-reported) (**O**, CLM-013).
- Mllama's default list puts 4 self-attention layers between cross-attention layers (32 self + 8 cross = 40), which is how "every fourth self-attention layer" reads in this config (**D**, CLM-020).
- Visual K/V exist only in the $n_x$ cross-attention layers, are computed once per image, and do not grow with generated text. Text tokens are cached as usual.
- The mask is the main correctness risk. A text row that may see no image would, after a softmax over all-masked keys, produce garbage or NaN; Mllama zeroes such rows instead. Issue #34280 (closed, maintainer-confirmed) reported that the full-row multiply was once applied in a way that zeroed the mask and let text before the image attend to it (**O**, CLM-021).
- A second report, issue #48172, says `MllamaTextCrossAttention` never sets `is_causal`, so SDPA could default to causal when no `cross_attention_mask` is passed. It was closed as not_planned and was not reproduced here; at the pinned commit the only `is_causal = True` in `modeling_mllama.py` is in text self-attention (line 532) (**O**, CLM-021). Treat it as a reported issue and a reason to always pass an explicit mask.

*Code trace (`transformers@0012fdd5`, static reading; CLM-019):*

```text
modeling_mllama.py  MllamaCrossAttentionDecoderLayer
  self.cross_attn_attn_gate = torch.nn.Parameter(torch.zeros(1))
  hidden_states = residual + self.cross_attn_attn_gate.tanh() * hidden_states
  hidden_states = full_text_row_masked_out_mask[:, 0] * hidden_states   # MLP branch
  hidden_states = residual + self.cross_attn_mlp_gate.tanh() * hidden_states
modeling_mllama.py  _prepare_cross_attention_mask
  inverted = 1 - mask  ->  masked_fill(inverted, finfo.min)          # paraphrased
  full_text_row_masked_out_mask = (mask != finfo.min).any(dim=-1)[..., None]
  cross_attention_mask *= full_text_row_masked_out_mask
```

**Quantitative Model / Derivation:**

$$
h' = h + \tanh(\alpha_{\text{attn}})\,\mathrm{XAttn}(h, V), \qquad h'' = h' + \tanh(\alpha_{\text{ff}})\,\mathrm{FFN}(h'), \qquad B_{\text{xattn}} = 2\, n_x\, N_{\text{img}}\, n_{\text{kv}}\, d_{\text{head}}\, s
$$

where:
- $h$ is the text hidden state entering the block and $V$ the visual features;
- $\alpha_{\text{attn}}, \alpha_{\text{ff}}$ are scalar gates initialized to 0;
- $N_{\text{img}}$ is the number of visual K/V entries per image (tiles × tokens per tile, or $M$ after a resampler);
- $n_x$ is the number of cross-attention layers.

Step by step:
1. At init both gates are 0, so $h'' = h$.
2. Visual K/V are projected once per cross-attention layer per image.
3. Their bytes scale with $n_x$, not with the total layer count.
4. Compare with the prefix ledger of Lesson 5.3 for the same visual tokens.

**Break cases:**
- Gate initialized non-zero on a frozen LM: text-only quality drops at step 0.
- A mask that lets text attend to a later image, or to a non-immediate image when the design says immediate only.
- No explicit mask under SDPA: reported causal default (#48172, unconfirmed).
- Counting KV for 4 tile slots when only 1 tile is used: the configured cache still holds all slots (**D**, CLM-020).

**Worked Example (Mllama-shaped, bf16):**
- Tokens: $(448/14)^2 + 1 = 1{,}025$ per tile; 4 tiles = 4,100 (**D**, CLM-020).
- Cross-attention KV: $2 \cdot 8 \cdot 4{,}100 \cdot 8 \cdot 128 \cdot 2 = 134{,}348{,}800$ bytes = 128.125 MiB; the same tokens in all 32 self-attention layers would be 512.5 MiB (hypothetical) (**D**, CLM-020).
- Flamingo-style, 64 latents, 8 cross-attention layers of width 4,096: $2 \cdot 8 \cdot 64 \cdot 4{,}096 \cdot 2 = 8$ MiB, $36\times$ less than the 288 MiB prefix image (**D**, CLM-020).
- Gate: $\tanh(0) = 0$; after training to $\alpha = 0.5$, $\tanh(0.5) = 0.462$.

**Knowledge Check:** Why does a zero gate make the frozen LM's text-only behaviour identical at step 0, and why does a zero-initialized weight matrix not do the same job as well? Which tokens produce a zero row in Mllama's mask?

**Guided Practice:** (a) Mllama-shaped model with one tile used but 4 slots cached: KV of the used tile and of the cache. (b) For a 3-image interleaved sample `[t2][img][t3][img][t2]`, write the text×image visibility table under "immediate image only" and under "all previous images".

**Feedback Contract:**
- *Expected Evidence*:
  - (a) One tile: $2 \cdot 8 \cdot 1{,}025 \cdot 8 \cdot 128 \cdot 2$ B = 32.03 MiB; cache as configured 128.125 MiB.
  - (b) First 2 text tokens see no image (zero rows); next 3 see image 1; last 2 see image 2 only (immediate) or images 1 and 2 (all previous).
- *Common Failure*: Treating the zero rows as a bug and "fixing" them to attend uniformly.
- *Diagnostic Hint*: Print `cross_attention_mask` and `full_text_row_masked_out_mask` for one sample before any training.
- *Concept to Revisit*: Per-image masking; tanh gate.

**Learning Outcome:** Implement and trace a zero-initialized gated cross-attention block, audit its per-image mask in a shipped model, and size its KV.

*(Effort: 60m instruction, 30m practice)*

### Lesson 5.6 — Choosing the Injection Point: What the Controlled Comparisons Say

**Engineering Question:** Prefix or cross-attention: under which conditions does each win, and what is still only a hypothesis?

**Concepts & Definitions:**
- **Fully autoregressive (prefix) vs cross-attention:** Laurençon et al. report cross-attention better when the unimodal backbones stay frozen, and the fully autoregressive design better when backbones are trained, despite cross-attention having more parameters (Finding 2); unfreezing in the fully autoregressive design can diverge, and LoRA stabilizes it (Finding 3) (author-reported) (**O**, CLM-022).
- **NVLM-D / X / H:** decoder-only, cross-attention and hybrid variants. For 34B, 6+1 tiles on 128 H100s, Table 3 reports decoder lengths and training throughput: X 1,024 and 50.6 samples/s, D 2,816 and 28.8, H 1,280 and 36.2 (author-reported) (**O**, CLM-023).
- **CASA (2025-12):** cross-attention keeps image tokens out of the text KV cache and gives them no FFN updates; in matched training CA variants are within an average 1.5% of token insertion, with a significant gap on ChartQA and InfographicVQA; adapting Qwen2.5-VL to CA costs 6.8% on average; the most efficient CA variants "process over 6× more frames per second and use over 5× less memory at inference than token insertion" (author-reported) (**O**, CLM-024).
- **2026 work:** ViCA routes visual tokens past self-attention and FFN with sparse cross-attention and reports 98% of baseline accuracy with visual-side compute cut to 4%; a layer-wise study holds the connector fixed and ties the in-context (prefix) advantage on text-centric tasks to high-frequency visual content (author-reported) (**O**, CLM-026).

**Mechanism Explanation:**
- Cross-attention is cheaper per image in KV and decoder length, and it leaves a frozen LM's text path intact. That is why it wins when the backbone is frozen (**O**, CLM-022).
- Prefix tokens pass through every self-attention and FFN layer, so the LM can refine visual features at every depth. That costs tokens and helps where detail matters. CASA's remaining gap on charts and infographics and the layer-wise study's high-frequency finding point the same way (**O**, CLM-024, CLM-026).
- The cost side is large. NVLM-X trains $1.76\times$ faster than NVLM-D at these settings; CASA's Table 1 cells give $5.7\times$ (vanilla CA) to $6.4\times$ (shared-parameter variant) more streaming FPS than token insertion, with insertion using $5.2\times$ the memory of the efficient variants (**D**, CLM-020). CASA's Table 1 prints no unit for its memory column (header and caption checked on the rendered PDF), so only ratios are used here; the unit itself stays TODO_VERIFY (CLM-025).
- NVLM states the split itself: Table 3 gives NVLM-D's decoder length as $1{,}024 + 256 \times 7 = 2{,}816$ and NVLM-H's as $1{,}024 + 256 = 1{,}280$, and Sec. 4.3 names the $256 \times 7 = 1{,}792$ high-resolution tokens. So NVLM-D puts all 6+1 tiles (256 tokens each) in the decoder, NVLM-H only the thumbnail, and NVLM-X none (**O**, CLM-023).
- Why open VLMs converged on MLP-prefix is often explained by engineering convenience: a prefix model is just input embeddings to an unmodified LLM and inference engine. No controlled source supports this; it is a hypothesis with a stated test (**H**, CLM-027).
- Injection need not be one-to-one. Qwen3-VL's DeepStack (in `transformers`) takes features from vision layers 8, 16 and 24, passes each through its own merger, and adds them at visual positions in the first three LM layers (**O**, CLM-032). Cross-Layer Injection (Chen et al., 2026-01) goes many-to-many: it samples every 4th vision-encoder layer and injects at every 4th LM layer, each injection point seeing all sampled layers through a shared pretrained MLP plus per-layer LoRA (rank 128) and a sigmoid gate applied at visual-token positions only (Sec. 3.2, Eq. 4, Eq. 8). On LLaVA-OneVision-7B it reports LLaVA-W +6.5, MME +3.3 and OCRBench +4.7, but only +0.2 to +0.4 on AI2D, ChartQA and DocVQA; its runs add a ~1.4M-sample fine-tune from a Stage-1.5 checkpoint, so check baseline parity before quoting the gains (author-reported) (**O**, CLM-031).

**Quantitative Model / Derivation:**

$$
\text{speed-up}_{X/D} = \frac{\text{thr}_X}{\text{thr}_D}, \qquad \Delta L_{\text{dec}} = L_D - L_X, \qquad \frac{B_{\text{prefix}}}{B_{\text{xattn}}} = \frac{n_{\text{layers}}}{n_x} \cdot \frac{N_v}{N_{\text{img}}}
$$

where:
- thr is training throughput in samples/s at fixed hardware;
- $L$ is decoder sequence length; $\Delta L_{\text{dec}}$ is the visual positions the cross-attention variant removes from the decoder;
- the KV ratio holds for equal $n_{\text{kv}}$, $d_{\text{head}}$ and $s$.

Step by step:
1. Write down what will be trained (frozen LM, LoRA, full).
2. Write the slice that needs detail (charts, OCR) and its share of traffic.
3. Compute the cost ratio from the ledger.
4. Pick the design whose accuracy risk is measured on that slice and whose cost fits.

**Break cases:**
- Choosing cross-attention for a chart-heavy product because the average gap is 1.5%.
- Choosing prefix with full unfreezing without LoRA or a staged recipe: divergence (**O**, CLM-022).
- Comparing designs trained on different data and calling the difference architectural.

**Worked Example:**
- NVLM Table 3: $50.6/28.8 = 1.76$ (X over D), $36.2/28.8 = 1.26$ (H over D); decoder length ratio $2{,}816/1{,}024 = 2.75$ (**D**, CLM-020).
- CASA Table 1 cells: $6.8/1.2 = 5.67$, $7.7/1.2 = 6.42$, $7.6/1.2 = 6.33$; memory $29.5/5.7 = 5.18$ (**D**, CLM-020).
- Prefix vs Mllama-shaped xattn KV for 4,100 tokens: $512.5/128.125 = 4.0 = (32/8)\cdot(4{,}100/4{,}100)$.
- Prefix (576 tokens, 32 layers) vs Flamingo-style (64 latents, 8 layers): $(32/8)\cdot(576/64) = 36$.

**Knowledge Check:** Laurençon et al.'s Finding 2 flips with freezing. Which component's capacity explains the flip? Why does CASA's average-gap number not license a cross-attention design for an infographic product?

**Guided Practice:** (a) A 40-layer LM with cross-attention in 10 layers reading 2,304 visual tokens versus a prefix of 576 tokens through all 40: which stores more visual KV, and by what ratio? (b) Write the measurement that would falsify CLM-027 and list the data you would collect.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) Prefix $40 \cdot 576 = 23{,}040$ token-layers versus cross-attention $10 \cdot 2{,}304 = 23{,}040$: equal, ratio 1.0. Cross-attention is not automatically cheaper.
  - (b) Release dates versus first engine support for prefix and cross-attention VLMs, and stated design rationales; falsified if support arrives equally fast or nobody cites compatibility.
- *Common Failure*: Treating injection point and token count as one variable.
- *Diagnostic Hint*: Always write $(n_x, N_{\text{img}})$ and $(n_{\text{layers}}, N_v)$ side by side.
- *Concept to Revisit*: Cross-attention cost; backbone freezing.

**Learning Outcome:** Choose an injection point from what is trained, which slice needs detail and a computed cost ratio, and state which parts of the choice are hypotheses.

*(Effort: 60m instruction, 30m practice)*

### Lesson 5.7 — Native Fusion: Discrete Early Fusion and Encoder-Free Models

**Engineering Question:** What changes when there is no connector at all, either because images become vocabulary tokens or because raw patches go straight into the backbone?

**Concepts & Definitions:**
- **Discrete early fusion (Chameleon):** a VQ tokenizer turns a 512×512 image into 1,024 codes from an 8,192-entry codebook, and one transformer models a 65,536-entry vocabulary that includes the image codes. The authors state the tokenizer is "upper bounding the capability of our models, when it comes to heavy OCR-related tasks" (**O**, CLM-028).
- **Training stability:** Chameleon reports modalities competing by growing norms until bf16 range is exceeded, fixed with QK-Norm, dropout (7B) and norm re-ordering (34B). In `transformers`, `ChameleonAttention` applies `q_norm`/`k_norm` over (heads, head_dim), and `get_image_tokens` maps VQ indices to vocabulary ids (**O**, CLM-028).
- **Encoder-free / in-fusion:** continuous patches enter the backbone with no separate pretrained encoder. NEO uses a patch embedding, early "pre-Buffer" layers and Native-RoPE (**O**, CLM-030).
- **Scaling evidence:** Shukor et al. train 457 models from scratch and find "no inherent advantage to late-fusion" over early fusion; Brown et al. find a from-scratch encoder on par with a pretrained one at matched lifetime compute, encoder-free models trailing even with matched parameters, and vision-only modules in the earliest backbone layers comparable to an encoder with lower TTFT (author-reported) (**O**, CLM-030).

**Mechanism Explanation:**
- Discrete fusion makes understanding and generation one next-token problem. The price is the tokenizer: whatever its reconstruction loses, no LM can recover. 1,024 codes of 13 bits cannot carry the pixels of a page of small text (**D**, CLM-029).
- Mixed-modality training stresses attention logits: one modality's activations can grow to dominate. QK-Norm bounds the query and key norms so logits stay in range. It is a mechanism, not a tuning trick.
- Encoder-free is a different branch from discrete fusion: tokens stay continuous, and the question is whether vision needs dedicated capacity. The 2026 evidence says dedicated capacity matters, separate pretraining does not, and that capacity can live in the backbone's earliest layers (**O**, CLM-030).
- Scope: Shukor et al.'s result is about training from scratch. It does not say that discarding a strong pretrained encoder helps an existing VLM.

**Quantitative Model / Derivation:**

$$
I_{\max} = n_{\text{codes}} \log_2 K \ \text{bits}, \qquad R = \frac{8 \cdot H W C}{I_{\max}}
$$

where:
- $n_{\text{codes}}$ is codes per image and $K$ the codebook size;
- $H, W, C$ are image height, width and channels at 8 bits each;
- $R$ is the reduction factor versus raw pixels; it assumes uniform code use and no entropy coding (an upper bound on information, not a quality prediction).

Step by step:
1. $\log_2 8{,}192 = 13$ bits per code.
2. Multiply by 1,024 codes.
3. Compare with raw RGB bytes.

**Break cases:**
- OCR-heavy traffic on a discrete-token model: accuracy ceiling set by the tokenizer, not the LM (**O**, CLM-028).
- Early-fusion training without QK-Norm at scale: loss spikes, NaN in bf16 (**O**, CLM-028).
- Quantized inference of a QK-Norm model with norms folded incorrectly: NaNs (transformers #32174 reports NaNs with bitsandbytes-quantized Chameleon; not traced here).

**Worked Example:**
- Capacity: $1{,}024 \cdot 13 = 13{,}312$ bits = 1,664 bytes; raw $512 \cdot 512 \cdot 3 = 786{,}432$ bytes; $R = 472.6$ (**D**, CLM-029).
- Context cost: 1,024 positions per image, $1.78\times$ a 576-token LLaVA-1.5 image; with the 0.5 MiB/token LM of Lesson 5.3, 512 MiB of KV per image.

**Knowledge Check:** Why does a bigger LM not lift Chameleon's OCR ceiling? Which of Brown et al.'s takeaways contradicts "encoder-free is free"?

**Guided Practice:** (a) A tokenizer with 4,096 codes per 1024×1024 image and $K = 16{,}384$: $I_{\max}$ and $R$. (b) In `modeling_chameleon.py` at the pin, find where QK-Norm is applied and where VQ indices become vocabulary ids.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) $4{,}096 \cdot 14 = 57{,}344$ bits = 7,168 bytes; raw 3,145,728 bytes; $R = 438.9$.
  - (b) `self.q_norm(query_states)`, `self.k_norm(key_states)` in `ChameleonAttention`, and `get_image_tokens`.
- *Common Failure*: Reading the compression ratio as an accuracy prediction.
- *Diagnostic Hint*: Reconstruct a text-dense image through the tokenizer and look at it before evaluating the LM.
- *Concept to Revisit*: Image tokenizer; QK-Norm.

**Learning Outcome:** Bound the information in discrete image tokens, explain early-fusion stability measures, and place encoder-free designs against the 2025–2026 evidence.

*(Effort: 60m instruction, 30m practice)*

## 05 Literature & Production Source Map

**REFERENCE / BASELINE**
- [Visual Instruction Tuning](https://arxiv.org/abs/2304.08485) — Haotian Liu et al. (2023), NeurIPS 2023 Oral. Reading pointers: Sec. 4.1 Eq. 1, Sec. 4.2 (**O**, CLM-001).
- [Improved Baselines with Visual Instruction Tuning](https://arxiv.org/abs/2310.03744) — Haotian Liu et al. (2023), CVPR 2024. Sec. 3.3, Table 2 rows 2–3 (**O**, CLM-001).
- [Flamingo: a Visual Language Model for Few-Shot Learning](https://arxiv.org/abs/2204.14198) — Jean-Baptiste Alayrac et al. (2022), NeurIPS 2022. Sec. 2.1–2.3, Sec. 3.3, App. A.1.1, App. A.1.4 Table 4 (**O**, CLM-013).
- [Perceiver: General Perception with Iterative Attention](https://arxiv.org/abs/2103.03206) — Andrew Jaegle et al. (2021), ICML 2021. Abstract (**O**, CLM-013).
- [BLIP-2](https://arxiv.org/abs/2301.12597) — Junnan Li et al. (2023). Sec. 3.1 (**O**, CLM-012).
- [InstructBLIP](https://arxiv.org/abs/2305.06500) — Wenliang Dai et al. (2023). Sec. 2.3 (**O**, CLM-012).

**CURRENT DEFAULT** (the module's recommended baseline, derived from CLM-002, CLM-004, CLM-022 and CLM-024; not a survey of adoption): a pretrained ViT, layer select with CLS drop, a two-layer GELU MLP projector, and prefix injection into a decoder LM, with token count controlled upstream (Vision-Language Module 02). Load-time asserts on placeholder versus feature counts, label survival after splicing, and the attention mask. Cross-attention is the default only when the LM must stay frozen or visual KV dominates cost and the detail-heavy slice is measured acceptable. The 2025 CASA result changes the reasoning, not the default: it narrows the accuracy gap to an average 1.5% in matched training while leaving charts and infographics behind (**O**, CLM-024).

**WORKLOAD-DEPENDENT:**
- learned-query bottlenecks: [What matters when building vision-language models?](https://arxiv.org/abs/2405.02246) (Laurençon et al., 2024) reports +8.5 points at 729 → 64 tokens; [Honeybee](https://arxiv.org/abs/2312.06742) (Cha et al., CVPR 2024) and [NVLM](https://arxiv.org/abs/2409.11402) (Dai et al., 2024) report locality and OCR losses (**O**, CLM-016);
- injection point versus freezing (Laurençon et al. Findings 2–3) (**O**, CLM-022) and NVLM-D/X/H cost (**O**, CLM-023);
- fused encoders: [Prismatic VLMs](https://arxiv.org/abs/2402.07865) (Karamcheti et al., ICML 2024) (**O**, CLM-004);
- shipped gated cross-attention: [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783) (Grattafiori et al., 2024) Sec. 7.2 and Mllama in `transformers` (**O**, CLM-019);
- block-bidirectional image masks (Gemma 3 in `transformers`) (**O**, CLM-011).

**FRONTIER / NEWER WORK** (author-reported; none replaces a measured baseline):
- [InternVL3](https://arxiv.org/abs/2504.10479) — Jinguo Zhu et al. (2025-04): ViT-MLP-LLM, 256 tokens per tile, V2PE (**O**, CLM-004).
- [Scaling Laws for Native Multimodal Models](https://arxiv.org/abs/2504.07951) — Mustafa Shukor et al. (2025-04), ICCV 2025 Oral: 457 from-scratch models (**O**, CLM-030).
- [From Pixels to Words -- Towards Native Vision-Language Primitives at Scale](https://arxiv.org/abs/2510.14979) — Haiwen Diao et al. (2025-10), ICLR 2026: NEO (**O**, CLM-030).
- [CASA: Cross-Attention over Self-Attention for Efficient Vision-Language Fusion](https://arxiv.org/abs/2512.19535) — Moritz Böhle et al. (2025-12) (**O**, CLM-024); Table 1 prints no memory unit, which stays TODO_VERIFY (CLM-025).
- [From One-to-One to Many-to-Many: Dynamic Cross-Layer Injection for Deep Vision-Language Fusion](https://arxiv.org/abs/2601.10710) — Cheng Chen et al. (2026-01): many-to-many cross-layer injection with per-layer LoRA projections and gating (**O**, CLM-031).
- [ViCA: Efficient Multimodal LLMs with Vision-Only Cross-Attention](https://arxiv.org/abs/2602.07574) — Wenjie Liu et al. (2026-02) (**O**, CLM-026).
- [The Hidden Evolution of Disguised Visual Context inside the VLM](https://arxiv.org/abs/2606.20077) — Wish Suharitdamrong et al. (2026-06) (**O**, CLM-026).
- [Unbundling Multimodal Vision Encoding](https://arxiv.org/abs/2611.17334) — Ellis Brown et al. (2026-11) (**O**, CLM-030).
- Qwen-family mergers: the Qwen2-VL `PatchMerger` concatenates `spatial_merge_size**2` neighbouring patches, so its MLP input and hidden width are `context_dim * spatial_merge_size**2`, then projects to LM width; Qwen2.5-VL's vision config defaults to window size 112 with full attention at blocks (7, 15, 23, 31) of 32. Their token-count and resolution logic belongs to Vision-Language Module 02 (**O**, CLM-032).

**LEGACY / INSUFFICIENT:**
- [Chameleon](https://arxiv.org/abs/2405.09818) (Chameleon Team, 2024) as a template for understanding-only, OCR-heavy products: discrete tokens cap detail (**O**, CLM-028);
- a resampler chosen from average benchmark gains for a document workload;
- "cross-attention is cheaper" without $(n_x, N_{\text{img}})$;
- "within the image block the mask is causal" as a general rule;
- length filters computed before the splice;
- describing a VLM only by its LM size.

**PRODUCTION SOURCE TRACE**

| Repository @ commit | File | Symbol | What to observe |
|---|---|---|---|
| huggingface/transformers @ `0012fdd57534259b2415c32ae0b7430bdf6bc4ea` | `src/transformers/models/llava/modeling_llava.py` | `LlavaMultiModalProjector`, `get_image_features`, `get_placeholder_mask` | `linear_1 → act → linear_2`; `[:, 1:]` CLS drop; `masked_scatter` and count guard (**O**, CLM-002, CLM-006) |
| same | `src/transformers/models/llava/processing_llava.py` | `replace_image_token` | placeholder count formula with `num_additional_image_tokens` and `-1` (**O**, CLM-006) |
| same | `src/transformers/models/blip_2/modeling_blip_2.py` | `Blip2QFormerLayer`, `Blip2ForConditionalGeneration` | cross-attention every `cross_attention_frequency`; `language_projection` (**O**, CLM-012) |
| same | `src/transformers/models/idefics2/modeling_idefics2.py` | `Idefics2Connector`, `Idefics2PerceiverResampler` | MLP then resampler; context+latents in K/V (**O**, CLM-015) |
| same | `src/transformers/models/mllama/modeling_mllama.py` | `MllamaCrossAttentionDecoderLayer`, `_prepare_cross_attention_mask` | zero-init tanh gates; full-row zeroing; `is_causal` only in self-attention (L532) (**O**, CLM-019, CLM-021) |
| same | `src/transformers/models/gemma3/modeling_gemma3.py` | `get_block_sequence_ids_for_mask`, `Gemma3Model` | bidirectional image blocks; Flash Attention disabled (**O**, CLM-011) |
| same | `src/transformers/models/chameleon/modeling_chameleon.py` | `ChameleonAttention`, `ChameleonVQVAE`, `get_image_tokens` | QK-Norm; VQ indices → vocabulary ids (**O**, CLM-028) |
| haotian-liu/LLaVA @ `c121f0432da27facab705978f83c4ada465e46fd` | `llava/model/multimodal_projector/builder.py`; `llava/model/llava_arch.py` | `build_vision_projector`; `prepare_inputs_labels_for_multimodal` | `linear` default; `mlp{N}x_gelu`; `IGNORE_INDEX`; post-splice truncation (**O**, CLM-003) |
| same | `scripts/v1_5/pretrain.sh` | launch flags | `--mm_projector_type mlp2x_gelu`, CLIP ViT-L/14-336, `--mm_vision_select_layer -2`, `--tune_mm_mlp_adapter True` (**O**, CLM-032) |
| huggingface/transformers @ `0012fdd57534259b2415c32ae0b7430bdf6bc4ea` | `src/transformers/models/qwen2_vl/modeling_qwen2_vl.py`; `src/transformers/models/qwen3_vl/configuration_qwen3_vl.py`, `modeling_qwen3_vl.py` | `PatchMerger`; `Qwen3VLVisionConfig.deepstack_visual_indexes` | merger width `context_dim * spatial_merge_size**2`; DeepStack (8, 16, 24) into the first 3 LM layers (**O**, CLM-032) |
| mlfoundations/open_flamingo @ `655f693fbfa04cd6e9a987d960654624d48917cf` | `open_flamingo/src/helpers.py` | `PerceiverResampler`, `PerceiverAttention`, `MaskedCrossAttention`, `GatedCrossAttentionBlock` | reimplementation defaults; `kv_input` concat; gates 0.0 (**O**, CLM-014) |
| TRI-ML/prismatic-vlms @ `874c5bbff52b248294a3ab97006491a7faa698e6` | `prismatic/util/nn_utils.py` | `LinearProjector`, `MLPProjector`, `FusedMLPProjector` | 3-layer fused projector, 4× first hidden width (**O**, CLM-004) |

Scope statement: all traces are static readings at the listed commits; nothing was executed for this revision. Library config defaults are not checkpoint settings: read each checkpoint's `config.json` and `processor_config.json`. open_flamingo is not DeepMind code.

### LAYER 2: ENGINEERING PRACTICE LAYER

## 06 Engineering Labs

All labs follow `PREDICT → BUILD → MEASURE → EXPLAIN → BREAK → IMPROVE → FALSIFY`.

### LAB A — Projector and Splice Audit

- **Objective:** size the projector of a LLaVA-style checkpoint, predict placeholder and feature counts, and measure label survival after splicing on a real SFT manifest.
- **Pre-Registered Hypothesis:** measured projector parameters equal $P_{\text{MLP}}$; placeholder and feature counts are equal under a matched processor config and differ by one when `num_additional_image_tokens` is set to 0; samples whose spliced prompt exceeds the limit carry zero labels (**H**, CLM-009).
- **Independent Variables:** processor `num_additional_image_tokens`, feature select strategy, `tokenizer_model_max_length`, image count per sample.
- **Dependent Variables:** projector parameters, placeholder count, feature count, guard errors, labels $\ne$ `IGNORE_INDEX` per sample, logged loss over 50 steps.
- **Break & Falsify:** set `num_additional_image_tokens` to 0; remove `mm_projector_type` from a LLaVA config; put the literal placeholder string in a user turn; lower the limit to 1,024.
- **Alignment:** Lessons 5.1 and 5.2.
- **Effort Estimate:** 3h.

### LAB B — Mask and KV Ledger for Prefix Injection

- **Objective:** build the expected attention mask and KV ledger for interleaved inputs, then compare with the masks two real models use.
- **Pre-Registered Hypothesis:** LLaVA's layer-0 mask is causal everywhere; Gemma 3's is full inside image blocks; measured KV growth per image equals $N_v B_{\text{tok}}$ within allocator overhead.
- **Independent Variables:** model, image position, number of images, attention implementation.
- **Dependent Variables:** mask cells by type (text→image, image→image, image→text), KV bytes after prefill, output change when the kernel is forced.
- **Break & Falsify:** put the question before the image; force a causal-only kernel on a block-bidirectional model; pad a batch with images in different positions.
- **Alignment:** Lesson 5.3.
- **Effort Estimate:** 2.5h.

### LAB C — Resampler versus MLP Under a Dense-Text Probe

- **Objective:** with a frozen encoder and a small frozen LM, train an MLP projector and resamplers with $M \in \{16, 64, 256, N_v\}$ on a synthetic dense-text overfitting set and a coarse-content set.
- **Pre-Registered Hypothesis:** resampler overfit loss on dense text is higher than the MLP's at small $M$ and approaches it as $M \to N_v$; on coarse content the gap is small (**H**, CLM-018).
- **Independent Variables:** connector type, $M$, resampler depth, latents in keys or not.
- **Dependent Variables:** final training loss (three seeds), dense-slice and coarse-slice accuracy, LM-side tokens, step time.
- **Break & Falsify:** double encoder resolution with fixed $M$; remove latents from the keys; evaluate only on the pooled average.
- **Alignment:** Lesson 5.4.
- **Effort Estimate:** 4h.

### LAB D — Gated Cross-Attention From Scratch and the Mllama Mask Trace

- **Objective:** implement a gated cross-attention block, prove step-0 identity, and trace Mllama's mask preparation on interleaved samples.
- **Pre-Registered Hypothesis:** with gates at 0 the block's output equals its input exactly for every input; Mllama's prepared mask zeroes exactly the text rows with no visible image; omitting `cross_attention_mask` changes outputs relative to an explicit all-visible mask (tests the report in CLM-021; may be falsified).
- **Independent Variables:** gate init (0 vs 0.5), mask passed or omitted, attention implementation (eager vs SDPA), image positions.
- **Dependent Variables:** max absolute output difference at step 0, zero-row indices, output differences between mask settings, visual KV bytes.
- **Break & Falsify:** initialize gates to 1; apply the full-row multiply before inversion (the #34280 pattern); pass a mask that allows a later image.
- **Alignment:** Lesson 5.5.
- **Effort Estimate:** 3.5h.

### LAB E — Injection-Point and Early-Fusion Trade-off Study

- **Objective:** on one small LM and encoder, compare prefix and cross-attention injection with frozen and LoRA-trained backbones, and push a text-dense image through a discrete tokenizer.
- **Pre-Registered Hypothesis:** cross-attention is closer to prefix when the LM is frozen and further behind with LoRA (CLM-022 direction); the gap is largest on a chart or dense-text slice; text in a reconstructed tokenizer image becomes unreadable at small font sizes (**D**, CLM-029 bound).
- **Independent Variables:** injection point, $n_x$, freezing regime, slice, font size.
- **Dependent Variables:** slice accuracy with bootstrap intervals, visual KV bytes, step throughput, reconstruction legibility (OCR on reconstructions).
- **Break & Falsify:** train both designs on different data mixes; report only the average; unfreeze fully without LoRA and record whether training diverges.
- **Alignment:** Lessons 5.6 and 5.7.
- **Effort Estimate:** 3h.

**Runnable arithmetic check (CPU, synthetic; not a quality experiment):**
```python
import math

MiB = 2 ** 20

# Lesson 5.1: tokens and projector sizes
assert 336 // 14 == 24 and 24 * 24 == 576
lin = 1024 * 4096 + 4096
mlp = lin + 4096 * 4096 + 4096
assert lin == 4_198_400 and mlp == 20_979_712
assert round(100 * mlp / 7e9, 2) == 0.30
lin2 = 2048 * 4096 + 4096
assert lin2 == 8_392_704 and lin2 + 4096 * 4096 + 4096 == 25_174_016
df = 2048
f1, f2, f3 = df * 4 * df + 4 * df, 4 * df * 4096 + 4096, 4096 * 4096 + 4096
assert (f1, f2, f3) == (16_785_408, 33_558_528, 16_781_312)
assert f1 + f2 + f3 == 67_125_248
assert 384 // 14 == 27 and 27 * 27 == 729
siglip_style = 1152 * 3584 + 3584 + 3584 * 3584 + 3584  # Practice (a), not a LLaVA checkpoint
llava15_7b = 1024 * 4096 + 4096 + 4096 * 4096 + 4096    # LLaVA-1.5-7B mlp2x_gelu
assert siglip_style == 16_980_992 and llava15_7b == mlp == 20_979_712
assert ((672 // 14) ** 2) / 576 == 4.0

# Lesson 5.2: placeholder counts and label survival
def placeholders(h, w, p, a, default):
    return (h // p) * (w // p) + a - (1 if default else 0)
assert placeholders(336, 336, 14, 1, True) == 576
assert placeholders(336, 336, 14, 0, True) == 575
assert placeholders(448, 448, 14, 1, False) == 1025
assert placeholders(448, 448, 14, 1, True) == 1024
def kept(text, images, n_ph, answer, lmax):
    prompt = text - images + images * n_ph
    return prompt, min(answer, max(0, lmax - prompt))
assert kept(1500, 1, 576, 120, 2048) == (2075, 0)
assert kept(1400, 1, 576, 120, 2048) == (1975, 73)
assert kept(1400, 2, 576, 120, 2048) == (2550, 0)

# Lesson 5.3: masks and prefix KV ledger
def causal(L):
    return L * (L + 1) // 2
assert causal(626) == 196_251 and 50 * 576 == 28_800
B_tok = 2 * 32 * 32 * 128 * 2
assert B_tok == 524_288 and B_tok == MiB // 2
assert 576 * B_tok == 288 * MiB and 50 * B_tok == 25 * MiB
assert round(100 * 576 / 626, 1) == 92.0
assert 576 * (2 * 32 * 8 * 128 * 2) == 72 * MiB
seq = ["t"] * 3 + ["i"] * 4 + ["t"] * 3
mask = [[1 if j <= q or (seq[q] == seq[j] == "i") else 0 for j in range(10)] for q in range(10)]
assert causal(10) == 55 and sum(map(sum, mask)) == 61
assert causal(1252) == 784_378 and 2 * (576 * 575 // 2) == 331_200
assert causal(1252) + 331_200 == 1_115_578

# Lesson 5.4: resampler compression and work
assert round(729 / 64, 1) == 11.4 and round(257 / 32, 1) == 8.0
assert 64 * 576 == 36_864 and 64 * (576 + 64) == 40_960 and 576 ** 2 == 331_776
assert 6 * 40_960 == 245_760
assert 32 * 768 == 24_576 and 257 * 1024 == 263_168 and round(263_168 / 24_576, 1) == 10.7
assert 64 * B_tok == 32 * MiB
assert 3 * 64 * (729 + 64) == 152_256

# Lesson 5.5: gates and cross-attention KV
assert math.tanh(0.0) == 0.0 and round(math.tanh(0.5), 3) == 0.462
xlayers = [3, 8, 13, 18, 23, 28, 33, 38]
assert len(xlayers) == 8 and all(b - a - 1 == 4 for a, b in zip(xlayers, xlayers[1:]))
assert 40 - len(xlayers) == 32
tile = (448 // 14) ** 2 + 1
assert tile == 1025 and 4 * tile == 4100
xkv = 2 * 8 * 4100 * 8 * 128 * 2
assert xkv == 134_348_800 and xkv / MiB == 128.125
assert 2 * 32 * 4100 * 8 * 128 * 2 / MiB == 512.5
assert round(2 * 8 * 1025 * 8 * 128 * 2 / MiB, 2) == 32.03
flam = 2 * 8 * 64 * 4096 * 2
assert flam == 8 * MiB and 288 * MiB // flam == 36

# Lesson 5.6: paper ratios and KV ratios
assert round(50.6 / 28.8, 2) == 1.76 and round(36.2 / 28.8, 2) == 1.26
assert 2816 / 1024 == 2.75 and 1024 + 256 * 7 == 2816 and 256 * 7 == 1792 and 1024 + 256 == 1280  # NVLM Table 3
assert round(6.8 / 1.2, 2) == 5.67 and round(7.7 / 1.2, 2) == 6.42 and round(7.6 / 1.2, 2) == 6.33
assert round(29.5 / 5.7, 2) == 5.18
assert 512.5 / 128.125 == 4.0 == (32 / 8) * (4100 / 4100)
assert (32 / 8) * (576 / 64) == 36.0
assert 40 * 576 == 10 * 2304 == 23_040

# Lesson 5.7: discrete tokenizer capacity
assert math.log2(8192) == 13
bits = 1024 * 13
assert bits == 13_312 and bits // 8 == 1664
assert 512 * 512 * 3 == 786_432 and round(786_432 / 1664, 1) == 472.6
assert round(1024 / 576, 2) == 1.78 and 1024 * B_tok == 512 * MiB
assert math.log2(16384) == 14 and 4096 * 14 == 57_344 and 57_344 // 8 == 7168
assert 1024 * 1024 * 3 == 3_145_728 and round(3_145_728 / 7168, 1) == 438.9
```

## 07 Break / Incident Scenarios

### Incident 05.1 — Zero Loss, a 575-Token Error, and a Document Regression After a Connector Migration

**Incident Symptoms:**
A team migrates its document-QA assistant in one release: a `transformers` upgrade, a processor config copied from an older checkpoint, a cross-attention model for long multi-image chats, and a resampler (64 latents) on the prefix model to cut visual tokens for cost. Within a day: some fine-tuning runs log `loss=0.00` from step 1 on the long-form split; a fraction of inference requests fail with `Image features and image tokens do not match, tokens: 575, features: 576`; on the cross-attention model, answers to the first sentence of a prompt mention image content that appears only later; the average benchmark score rises while form-field extraction accuracy drops sharply.

**Diagnostic Protocol (Task):**
1. **Form Competing Hypotheses:** processor `num_additional_image_tokens` mismatched with the CLS-dropping model (575 vs 576); post-splice truncation removing all answer labels on long samples (**H**, CLM-009); a cross-attention mask applied wrongly (the #34280 pattern) or omitted under SDPA (reported in #48172, unconfirmed); per-image mask set to "all previous" where "immediate" was intended; resampler compression removing dense text (**O**, CLM-016); data or prompt-format shift; kernel change dropping a block-bidirectional mask.
2. **Identify Missing Evidence:** processor and model configs per deployment; `transformers` version and attention implementation; per-sample spliced length and label counts; the 4-D self-attention mask and the cross-attention mask for one failing request; dense-slice versus coarse-slice accuracy for MLP and resampler; whether the 575 error correlates with one client or one processor version.
3. **Design Discriminating Measurements:** recompute placeholders with both configs and match the failing population; count samples with zero non-ignored labels at the training limit, then raise the limit and watch the loss; dump `cross_attention_mask` and `full_text_row_masked_out_mask` and check rows before the first image; rerun the same requests with an explicit mask under eager and SDPA; evaluate MLP and resampler on the form slice with the same data and seeds.
4. **Rank Explanations:** order by which measurement first diverges from the previous release; do not attribute the form regression to "model quality" before the resampler is removed on the same data.
5. **Intervene:** ship the processor config with the checkpoint and assert counts at load; filter or re-truncate samples by spliced length so answers survive; pass explicit cross-attention masks and add a mask unit test; keep the MLP prefix path for document traffic or raise $M$ until the form slice recovers; record the attention implementation in the deployment manifest.
6. **Remeasure:** guard error rate, zero-label sample rate and loss curve, leak test (text before image must have zero cross-attention output), form-slice and coarse-slice accuracy with intervals, and visual KV per request.

### LAYER 3: MASTERY / ASSESSMENT LAYER

## 08 Mastery Assessment

### Enterprise Transfer Problem — Connector Design for Insurance Claims Intake

Design the vision-language connector for a claims-intake system. Inputs are phone photos of vehicle damage (coarse), scanned forms and invoices (dense small text), and multi-image chats of up to 8 images. The LM must keep its text-only quality on policy questions; per-request KV is capped; a pretrained encoder and LM are given.

**Required Deliverables:**
1. an encoder–connector–injection diagram for two candidates (MLP prefix; cross-attention with or without a resampler), with the token budget per image type;
2. a projector size and a full KV ledger per request type for each candidate, with the cost ratio formula from Lesson 5.6;
3. a placeholder-count and label-survival audit on the real SFT manifest (LAB A);
4. the attention mask (and cross-attention mask, if used) for an 8-image chat, verified in code (LABs B and D);
5. a sliced comparison (forms versus photos) of MLP and resampler at the chosen $M$, with seeds and intervals (LAB C);
6. the freezing regime and its consequence for the injection-point choice, citing the controlled evidence and its limits;
7. a pinned source trace of projector, splice, masks and gates for the chosen design;
8. an incident diagnosis that separates count, truncation, mask and compression failures.

## 09 Required Evidence & Rubric

### Required Artifact: Connector Contract and Audit Report

Submit the design diagrams, the KV ledgers (predicted versus measured), the placeholder and label audit, the mask printouts, the sliced connector comparison, the source trace and the rollback condition.

### Rubric Dimensions

- **Mechanism:** *Insufficient* says "the image is fed to the LLM". *Competent* names encoder, connector, injection point and mask. *Strong* separates token budget from injection point and predicts each design's failure modes.
- **Mathematics:** *Insufficient* quotes model sizes. *Competent* computes $N_v$, projector size, mask cells and KV. *Strong* derives the cost ratio and matches predictions to measurements.
- **Implementation:** *Insufficient* trusts library defaults. *Competent* traces the splice and masks at a pinned commit. *Strong* adds load-time asserts for counts, labels and masks.
- **Evidence:** *Insufficient* cites the newest paper. *Competent* cites controlled comparisons with their conditions. *Strong* labels hypotheses and states the measurement that would falsify them.
- **Workload fit:** *Insufficient* reports the average. *Competent* reports slices. *Strong* chooses $M$, $n_x$ and the freezing regime from the slice that carries the risk.

## 10 Capability Traceability Matrix

| Capability | Taught | Practiced | Assessed | Evidence (artifact reviewers open) |
|---|---|---|---|---|
| Projector sizing and blueprint | 5.1 | 5.1 Guided Practice (a) sizing, (b) parameter table; LAB A | Mastery deliverables 1–2 | LAB A parameter table and projector shapes |
| Splice, labels and truncation | 5.2 | 5.2 Guided Practice (a) counts, (b) label survival; LAB A | Mastery deliverable 3; Incident 05.1 steps 1–3 | LAB A placeholder/feature counts and zero-label sample list |
| Prefix mask and KV ledger | 5.3 | 5.3 Guided Practice; LAB B | Mastery deliverables 2, 4 | LAB B mask dumps and KV measurements |
| Learned-query bottlenecks | 5.4 | 5.4 Guided Practice; LAB C | Mastery deliverable 5; Incident 05.1 step 3 | LAB C loss-versus-$M$ curves by slice |
| Gated cross-attention and masks | 5.5 | 5.5 Guided Practice; LAB D | Mastery deliverable 4; Incident 05.1 step 3 | LAB D step-0 identity test and mask trace |
| Injection-point choice | 5.6 | 5.6 Guided Practice; LAB E | Mastery deliverables 2, 6 | LAB E frozen/LoRA comparison with slice intervals |
| Native fusion limits | 5.7 | 5.7 Guided Practice; LAB E | Mastery deliverable 1 | LAB E tokenizer reconstruction legibility table |
| Pinned source trace | 5.1–5.7; §05 Production Source Trace | LABs A, B, D source reading | Mastery deliverable 7 | Trace of Llava, LLaVA, BLIP-2, Idefics2, Mllama, Gemma 3, Chameleon, open_flamingo, Prismatic at pinned commits |

## 11 Exit Criteria & Module Wrap-Up

### Exit Criteria

A learner passes when they can size a connector and its token budget, predict and verify placeholder counts and label survival, build and audit prefix and cross-attention masks, compute and compare visual KV for both injection points, decide with sliced evidence whether a learned-query bottleneck fits, and choose an injection point or native-fusion design whose hypotheses are labelled and falsifiable.

### Module Wrap-Up (Final Mental Model Reconstruction)

A connector is a contract with four clauses: how many visual tokens, where they enter, what they may attend to, and which labels they carry. Write each clause down, assert it at load time, and measure the slice that the cheapest design would hurt before you choose it.

### Cost & Telemetry Hook

- [Lesson 22.1](../../advanced-ai-engineering/22-ai-economics/README.md): price requests by visual tokens or cross-attention K/V entries, not by "images"; a resampler or cross-attention design changes the unit.
- [Lesson 23.1](../../advanced-ai-engineering/23-observability-reliability/README.md): emit per request the processor and model config versions, placeholder and feature counts, spliced length, labels kept (training), attention implementation and visual KV bytes; alert on mismatch-guard errors and zero-label batches.

## 12 Competency Targets

```yaml
competency:
  sfia: 5
  bloom: Evaluate -> Create
  solo: Relational -> Extended Abstract
  dreyfus: Competent
```
