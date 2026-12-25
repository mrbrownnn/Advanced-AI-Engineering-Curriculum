# Vision-Language Module 02 — Dynamic Resolution and Visual Tokens

## 00 Why This Module Exists

Module 01 ended with one image at one fixed resolution and a fixed number of patch tokens. Real traffic is screenshots at 1080×1920, receipts at 1:4, icons at 40×40 and scans at 4K. Every current open vision-language model (VLM) handles that spread with a resolution policy. The policy turns the image into a variable number of visual tokens, gives them positions, and merges some before they reach the language model.
- That policy, not the encoder weights, decides the token count, which sets prefill cost, KV memory and how much small text the model can read.
- It is spread over three places that are versioned separately: a processor class with its defaults, a checkpoint config that overrides them, and model code that reshapes, merges and assigns positions.
- Most of its failures are silent. A different pixel cap, an extra tile from a tie-break, patches in the wrong order or a dropped CLS position all still produce fluent answers.

```mermaid
flowchart LR
    I["image H x W"] --> P{"resolution policy"}
    P -->|"tile"| T["grid search: pinpoints / aspect / slices"]
    P -->|"native"| R["resize to multiples of patch x merge, within pixel cap"]
    T --> E["encoder per tile (fixed size)"]
    R --> E2["encoder on packed native grid (2D-RoPE, windows)"]
    E --> M["unpad, newline / separators, thumbnail"]
    E2 --> G["2x2 merge or pixel shuffle"]
    M --> L["LLM positions: 1D, M-RoPE, V2PE"]
    G --> L
    L --> K["visual tokens in prefill + KV"]
```
- Legend: tile: encode crops at the encoder's pretraining size; native: encode the image at (close to) its own size and aspect; M-RoPE: multimodal rotary position embedding; V2PE: variable visual position encoding; KV: key-value cache.

*Notation note.*
- $H, W$ are image height and width in pixels. Code differs: transformers LLaVA-NeXT pinpoints are (height, width), the original LLaVA repo uses (width, height), InternVL grids are (columns, rows). Every worked example states its order.
- $P$ is the patch side, $m$ the merge side (2 for a 2×2 merge), $f = P\,m$ the resize factor (28 for Qwen2/2.5-VL, 32 for Qwen3-VL).
- $T_{\text{vis}}$ counts visual positions that enter the LLM. Chat-template boundary tokens are added only where stated.
- "Pairs" are query–key pairs per head per layer, a proxy for attention cost.

Scope boundaries:
- The fixed-resolution preprocessing contract, patchify, ViT blocks, absolute position-embedding basics and fixed-resolution FLOPs belong to [Vision-Language Module 01](../01-vision-transformer-encoders/README.md).
- MLP projectors, Q-Former, Perceiver resamplers and cross-attention belong to [Vision-Language Module 05](../05-vlm-connectors-fusion/README.md). Here a resampler appears only as a token count (LLaVA-UHD).
- Box and point coordinates after resizing belong to [Vision-Language Module 08](../08-visual-grounding/README.md). Legibility pixel budgets and OCR benchmarks belong to [Module 09](../09-document-understanding-ocr/README.md).
- Inference-time visual-token pruning, encoder caching and the KV ledger belong to [Vision-Language Module 12](../12-vlm-serving/README.md). This module covers token reduction designed into the encoder.

**Research cutoff:** 2026-12-22.
- PDF text was read for NaViT (2307.06304) §2, LLaVA-UHD (2403.11703) §3–4.1, InternVL 1.5 (2404.16821) §3, Qwen2-VL (2409.12191) §2.1 and §3.3, Qwen2.5-VL (2502.13923) §2.1, SigLIP 2 (2502.14786) §2.4.2, InternVL3 (2504.10479) §2.1, Qwen3-VL (2511.21631) §2 and DPT (2103.13413) §3. Other papers were read at abstract level. All results are author-reported.
- Source was read at pinned commits of huggingface/transformers (`0012fdd5…`), haotian-liu/LLaVA, OpenGVLab/InternVL, QwenLM/Qwen3-VL (qwen-vl-utils), thunlp/LLaVA-UHD, lucidrains/vit-pytorch and facebookresearch/ToMe. Hugging Face checkpoint configs were read at pinned revisions. Nothing was executed except the arithmetic in §06.
- Open verification items (CLM-032): LLaVA-UHD and DPT venues, the LLaVA-NeXT blog and the llava-v1.6 config revision, Qwen3-VL's released DeepStack layer indexes, and the typeset form of LLaVA-UHD Eq. 1.

**Module Orientation**

- **Engineering problem:** predict, control and verify how many visual tokens an image becomes, where they sit, and which encoder features they carry, for both tiled and native-resolution VLMs.
- **What you will do:**
  - compute LLaVA-NeXT AnyRes counts, including unpad and newline tokens, by hand and against the processor;
  - reproduce InternVL tile search and LLaVA-UHD slice scoring, including the tie-breaks that add tiles;
  - run Qwen's `smart_resize` and SigLIP 2 NaFlex by hand and find which pixel cap a loaded model really uses;
  - construct M-RoPE position ids and compare chunked, interleaved and V2PE position schemes;
  - count attention pairs for window attention and packed batches;
  - show that a 2×2 merger is correct only for merge-block patch order;
  - choose and audit the exported feature layer, including DeepStack.
- **Environment:** Python 3.10+, PyTorch, `transformers` at or near the pinned commit, Pillow, and optionally `qwen-vl-utils`. The arithmetic check runs on CPU with the standard library. LABs A–C run on CPU with processors and small tensors; LABs D–E need one GPU for a 2B–8B VLM.
- **Evidence rule:** separate source observations (**O**), derivations (**D**) and telemetry-dependent hypotheses (**H**). Paper numbers are author-reported and scoped to their model, data and settings.
- **If You Only Have One Week**: Lessons 2.1, 2.3 and 2.6. They cover tiled counting, native-resolution resize with the pixel-cap trap, and merge order. Positions, attention cost and feature layers build on those.

## 01 Baseline Assumptions

- Vision-Language Module 01: patchify, $N = HW/P^2$, CLS and register tokens, absolute position embeddings and their interpolation, and the preprocessing contract.
- Core [Module 03](../../advanced-ai-engineering/03-kv-cache-engineering/README.md): every visual position costs KV memory and prefill compute like a text token.
- Rotary position embedding (RoPE): pairs of channels rotated by angle $p\,\theta_i$ with $\theta_i = b^{-2i/d}$.
- Mathematical prerequisites: rounding and ceiling, logarithms, argmax over a finite set, and counting pairs in block-diagonal matrices.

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
  security: SELECTIVE
  economics: SELECTIVE
  architecture_tradeoff: REQUIRED
  research_connection: SELECTIVE

estimated_effort:
  instruction: 7h
  guided_practice: 3.5h
  labs: 17h
  assessment: 3h
  source_trace: 2h
  total: 32.5h
```

Lesson instruction totals 420m (seven lessons at 60m). Guided practice totals 210m (seven at 30m). LABs A–E total 17h (3h + 4h + 3h + 4h + 3h). The 2h source-trace budget covers transformers (LLaVA-NeXT, InternVL, Qwen2/2.5/3-VL, SigLIP 2), the InternVL and LLaVA-UHD repos and qwen-vl-utils.

The learner must be able to predict the exact visual-token count of any image under a named model and version. They must also find which config value governs that count, build the position ids the LLM sees, estimate encoder attention cost at native resolution, and verify merge order and feature-layer export in source.

### LAYER 1: KNOWLEDGE / INSTRUCTIONAL LAYER

## 03 Knowledge Map

```mermaid
flowchart TD
    FIX["Module 01: fixed resolution, N = HW / P^2"] --> TILE["tiling: AnyRes pinpoints (2.1)"]
    TILE --> SEARCH["aspect search and slices: InternVL, LLaVA-UHD (2.2)"]
    FIX --> NAT["native resolution: smart_resize, NaFlex, packing (2.3)"]
    NAT --> POS["positions: 2D-RoPE, interpolation, M-RoPE, V2PE (2.4)"]
    NAT --> ATT["encoder attention: windows, packed masks (2.5)"]
    SEARCH --> MERGE["encoder-side merge: 2x2 MLP, pixel shuffle, ToMe (2.6)"]
    NAT --> MERGE
    MERGE --> FEAT["feature layers: -2, -1, DPT, DeepStack (2.7)"]
    POS --> LLM["LLM sequence and KV (Module 12)"]
    FEAT --> LLM
```
- Legend: ToMe: Token Merging; DPT: Dense Prediction Transformer; DeepStack: multi-level visual features added into several LLM layers.

Keep four loss boundaries separate:

1. **Budget loss:** the pixel cap, tile cap or patch budget throws away detail the task needed, or spends tokens it did not need.
2. **Layout loss:** tiles, slices, unpadding, separators or patch order scramble or hide where content is in the image.
3. **Position loss:** the LLM or encoder cannot tell where a token came from, or runs out of position budget for long multi-image prompts.
4. **Feature loss:** the exported layer, CLS handling or merge drops information the task needed.

Before changing any knob, the learner should be able to say which boundary a symptom crosses.

## 04 Lessons

### Lesson 2.1 — AnyRes Tiling: Pinpoints, Unpadding and Newline Tokens

**Engineering Question:** When a fixed 336 px encoder must read a 1080×1920 screenshot, how does LLaVA-NeXT choose tiles, and how many visual positions does the LLM actually receive?

**Concepts & Definitions:**
- **AnyRes tiling:** resize and pad the image to one of a fixed list of resolutions ("pinpoints"), cut it into encoder-size tiles, encode each tile, and add a downscaled base view. The transformers `LlavaNextImageProcessor` defaults to pinpoints `[[336, 672], [672, 336], [672, 672], [1008, 336], [336, 1008]]` as (height, width) (**O**, CLM-005).
- **`select_best_resolution`:** pick the pinpoint with the largest *effective* resolution (the image downscaled to fit, never upscaled beyond its own area), breaking ties by least wasted area (**O**, CLM-005).
- **Base (global) view:** the first view is the whole image at encoder size. The original LLaVA repo builds it as a square resize and uses (width, height) sizes (**O**, CLM-005).
- **Unpad:** after the tile features are reassembled into one grid, `unpad_image` drops feature rows or columns that cover only padding (**O**, CLM-005).
- **`image_newline`:** one learned vector appended after every feature row of the grid, so the LLM sees row boundaries (**O**, CLM-005).
- **Feature-select strategy:** with `vision_feature_select_strategy="default"`, the CLS position is dropped (`selected_image_feature[:, 1:]`), leaving 576 patch features per 336 px view (**O**, CLM-005).

**Mechanism Explanation:**
- Tiling keeps the encoder at its pretraining resolution, so its weights and absolute position table are used as trained. The price is that tiles do not attend to each other in the encoder. Cross-tile context comes from the base view and the LLM.
- The pinpoint list fixes the possible grids: 1×2, 2×1, 2×2, 3×1, 1×3. A 16:9 image cannot get a 2×4 grid under these defaults, whatever its size.
- `pack_image_features` reshapes the tile features into a $(24 g_h) \times (24 g_w)$ grid, unpads it to the image's aspect, appends newlines, flattens, and puts the base view's 576 features first (**O**, CLM-005).
- So $(g_h g_w + 1) \times 576$ is only an upper bound. Unpadding removes rows (wide images) or columns (tall images), and newlines add one position per kept row.
- If the encoder has no CLS token but the strategy is `default`, the reshape no longer divides evenly. transformers logs a warning about a likely missing CLS rather than raising (**O**, CLM-005). Lesson 2.7 returns to this.

**Quantitative Model / Derivation:**

$$
(h^*, w^*) = \arg\max_{(h,w) \in \mathcal{P}} \Big[\, \min\big(\lfloor W s \rfloor \lfloor H s \rfloor,\; HW\big) \,\Big],\quad s = \min\Big(\frac{w}{W}, \frac{h}{H}\Big)
$$

$$
T_{\text{vis}} = n^2 + r_{\text{kept}}\, c_{\text{kept}} + r_{\text{kept}}, \qquad r_{\text{kept}} = n g_h - 2 \Big\lfloor \frac{n g_h - \text{round}(H\, n g_w / W)}{2} \Big\rfloor, \quad c_{\text{kept}} = n g_w \quad (\text{wide images})
$$

where:
- $\mathcal{P}$ is the pinpoint set and $(h, w)$ one pinpoint; $H, W$ the image size;
- $n = S/P = 336/14 = 24$ patches per side of one view; $g_h = h^*/S$, $g_w = w^*/S$ the grid;
- $r_{\text{kept}}, c_{\text{kept}}$ are the feature rows and columns kept after unpadding; ties in the argmax go to the least wasted area $hw - \text{effective}$.

Step by step (wide image, $W/H > g_w/g_h$):
1. Feature grid is $R = n g_h$ rows by $C = n g_w$ columns.
2. Rows the image covers: $r' = \text{round}(H \cdot C / W)$.
3. Padding per side: $\lfloor (R - r')/2 \rfloor$; kept rows $r_{\text{kept}} = R - 2\lfloor (R - r')/2 \rfloor$. Integer padding can keep one row more than $r'$.
4. $T_{\text{vis}} = n^2 + r_{\text{kept}} C + r_{\text{kept}}$. For tall images swap the roles of rows and columns; newlines still count kept rows.

**Break cases:**
- (height, width) versus (width, height): a helper written against the LLaVA repo convention gives transposed grids under the transformers convention (**O**, CLM-005).
- Counting $(g_h g_w + 1) \cdot 576$ for KV budgeting: overstates wide and tall images and understates nothing, so admission control is too conservative.
- A checkpoint with a different pinpoint list from the class default (the llava-v1.6 config revision is TODO_VERIFY, CLM-032): every grid changes.

**Worked Example (1080×1920, height × width, ViT-L/14 at 336):**
- Effective resolutions: 336×672 → 200,592; 672×336 → 63,504; 672×672 → scale 0.35 → 378×672 = 254,016; 1008×336 → 63,504; 336×1008 → 200,592. The best is 672×672, a 2×2 grid (**D**, CLM-006).
- Upper bound: $(4+1) \cdot 576 = 2{,}880$.
- Feature grid 48×48. Image rows $r' = \text{round}(1080 \cdot 48/1920) = 27$, padding $(48-27)//2 = 10$ per side, kept rows $48 - 20 = 28$ (one more than 27).
- $T_{\text{vis}} = 576 + 28 \cdot 48 + 28 = 1{,}948$, 32% fewer than the bound. A square 672×672 image keeps everything: $576 + 2{,}304 + 48 = 2{,}928$, *more* than the bound because of newlines (**D**, CLM-006).

**Knowledge Check:** Why can a square image cost more than $(g_h g_w + 1) \cdot 576$ positions? Which pinpoint would a 336×1344 (H×W) banner select, and how many tiles does that waste?

**Guided Practice:** (a) Compute $T_{\text{vis}}$ for a 1920×1080 (H×W, portrait) image. (b) Load `LlavaNextProcessor` for one checkpoint and print `image_grid_pinpoints`, the grid and the number of image placeholder tokens for five aspect ratios. Compare with your hand counts.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) 672×672 again (2×2); columns kept: $\text{round}(1080 \cdot 48/1920) = 27$ image columns, padding 10, kept 28; $T_{\text{vis}} = 576 + 48 \cdot 28 + 48 = 1{,}968$ (48 kept rows, one newline each).
  - (b) A table of image size, pinpoint, grid, predicted and emitted counts, all equal or with each difference explained by a config value.
- *Common Failure*: Counting newlines per tile instead of per feature row of the reassembled grid.
- *Diagnostic Hint*: Print the shape of each element returned by `pack_image_features`. It is the count.
- *Concept to Revisit*: Unpad; feature-select strategy.

**Learning Outcome:** Predict LLaVA-NeXT's tile choice and exact visual-position count, and name the config values it depends on.

*(Effort: 60m instruction, 30m practice)*

### Lesson 2.2 — Aspect Search and Variable Slices: InternVL and LLaVA-UHD

**Engineering Question:** How do grid-search tilers choose more flexible grids than a fixed pinpoint list, and where do their tie-breaks and caps change the bill?

**Concepts & Definitions:**
- **InternVL dynamic tiling:** 448×448 tiles, the grid chosen from all (columns, rows) with a tile count in $[\text{min\_num}, \text{max\_num}]$. InternVL 1.5 trains with 1–12 tiles, scales zero-shot to 40 at test time, and adds a thumbnail (**O**, CLM-010).
- **Repo defaults differ from the paper:** `dynamic_preprocess(..., min_num=1, max_num=6, image_size=448, use_thumbnail=False)`. The thumbnail is added only `if use_thumbnail and len(processed_images) != 1` (**O**, CLM-011).
- **Tie-break:** `find_closest_aspect_ratio` keeps the smallest aspect difference. On an exact tie it switches to the later, larger grid if `area > 0.5 * image_size * image_size * ratio[0] * ratio[1]` (**O**, CLM-011).
- **LLaVA-UHD variable slices:** ideal slice count $N = \lceil W_I H_I/(W_v H_v) \rceil$, partitions of $N-1$, $N$, $N+1$ scored by aspect deviation (Eq. 1–2). Slices keep their own aspect with 2D-interpolated position embeddings, plus a low-resolution overview (**O**, CLM-007).
- **Per-slice compression and separators:** a shared perceiver resampler takes each slice from 576 to 64 tokens, so the LLM sees $64(N+1)$. "," separates slices in a row and "\n" separates rows (**O**, CLM-007).

**Mechanism Explanation:**
- Pinpoint lists (Lesson 2.1) give five grids. Grid search over all factor pairs gives many more, so a 1:3 receipt gets a 1×3 or 2×6 grid instead of being padded into 1×3 of 336 px.
- The area tie-break expresses a preference: if the image has enough pixels to fill a larger grid of the same aspect, use it. It is the main source of surprising tile counts (worked example).
- The thumbnail rule means "tiling adds a global view" is not universal: a single-tile image gets no thumbnail, and the repo default adds none at all.
- LLaVA-UHD goes further: slices need not be squares, so a 3:2 image splits into slices whose shape is close to the encoder's. That costs one 2D position-embedding interpolation per slice shape.
- Paper and code differ: the LLaVA-UHD repo's `slice_image_minicpm` uses `multiple = min(math.ceil(ratio), max_slice_nums)` and `error = abs(log_ratio - math.log(grid[0] / grid[1]))`, a MiniCPM-style variant rather than Eq. 1 literally (**O**, CLM-009). Trace the code you deploy, not the equation.

**Quantitative Model / Derivation:**

$$
(c^*, r^*) = \arg\min_{(c,r):\, \text{min} \le cr \le \text{max}} \Big| \frac{W}{H} - \frac{c}{r} \Big| \quad \text{(ties} \to \text{larger } cr \text{ if } WH > \tfrac{1}{2} S^2 c r\text{)}, \qquad T_{\text{IVL}} = 256\,\big(c^* r^* + u\big)
$$

$$
N = \Big\lceil \frac{W_I H_I}{W_v H_v} \Big\rceil, \qquad S(m,n) = -\Big| \log \frac{W_I\, n}{H_I\, m} - \log \frac{W_v}{H_v} \Big|, \qquad (m^*, n^*) = \arg\max_{mn \in \{N-1, N, N+1\}} S(m,n), \qquad T_{\text{UHD}} = 64\,(N + 1)
$$

where:
- $c, r$ are InternVL columns and rows, $S = 448$, $u = 1$ if a thumbnail is added (and $cr \ne 1$), else 0;
- 256 tokens per 448 view after pixel shuffle (Lesson 2.6) (**O**, CLM-010);
- $W_I, H_I$ the image size, $W_v = H_v = 336$ the encoder size, $m$ columns and $n$ rows of slices, so a slice is $(W_I/m) \times (H_I/n)$ and $W_I n/(H_I m)$ is its aspect ratio;
- the LLaVA-UHD paper caps $N$ at 6 (**O**, CLM-007). The PDF text garbles Eq. 1's fraction, and this form follows the slice aspect. Checking the typeset equation is TODO_VERIFY (CLM-032).

Step by step (InternVL):
1. Enumerate all $(c, r)$ with $cr \le \text{max\_num}$ and sort by $cr$.
2. Walk the list and keep the smallest aspect difference; on an exact tie apply the area test.
3. Resize to $(448c) \times (448r)$, cut $cr$ tiles, add the thumbnail if enabled and $cr > 1$.

**Break cases:**
- The paper's 12-tile setting versus the function default of 6: the same code path yields different grids depending on the caller's `max_num` (**O**, CLM-011).
- The float-equality tie: a reimplementation that compares with a tolerance, or computes the aspect as $r/c$, picks different grids at exact ratios such as 16:9 and 1:3.
- LLaVA-UHD above the cap: a 1088×672 image needs 7 slices (**D**, CLM-008). The paper's main text says $N \le 6$ supports up to 672×1008, while its abstract claims 672×1088 (**O**, CLM-007). Which behaviour the code has above the cap was not traced.

**Worked Example:**
- InternVL, `max_num=12`, thumbnail on, 1920×1080 (W×H). Aspect 1.778. The grids (2,1) and (4,2) tie at difference 0.222. Since $2{,}073{,}600 > 0.5 \cdot 448^2 \cdot 8 = 802{,}816$, (4,2) wins: 8 tiles + thumbnail = 9 views, **2,304** tokens (**D**, CLM-012).
- InternVL, 800×2400. (1,3) and (2,6) tie at 0. Since $1{,}920{,}000 > 1{,}204{,}224$, (2,6) wins: 12 tiles + thumbnail = 13 views, **3,328** tokens, not the 4 views (1,024 tokens) of a 1×3 grid. With the repo default `max_num=6` it stays (1,3) (**D**, CLM-012).
- LLaVA-UHD, 1008×672 (W×H). $N = \lceil 677{,}376/112{,}896 \rceil = 6$. Among the partitions of 5, 6 and 7, (3,2) has slice aspect $1008 \cdot 2/(672 \cdot 3) = 1$ and score 0, the best possible. $T = 64 \cdot 7 = 448$ tokens. LLaVA-1.5-style uncompressed 336 tiles would need $6 \cdot 576 = 3{,}456$, the figure the paper quotes (**D**, CLM-008; **O**, CLM-007).

**Knowledge Check:** Why does a single-tile InternVL image get no thumbnail? Why does the area tie-break make cost jump between two images of the same aspect ratio but different sizes?

**Guided Practice:** (a) Compute the InternVL grid and tokens for 1000×3000 (W×H) with `max_num=12`. (b) Run `dynamic_preprocess` from the pinned repo on 20 images with `max_num` 6 and 12 and `use_thumbnail` on and off. Tabulate views and tokens.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) Aspect 1/3: (1,3) and (2,6) tie; $3{,}000{,}000 > 1{,}204{,}224$, so (2,6), 13 views, 3,328 tokens.
  - (b) A table showing grids changing with `max_num` and the thumbnail present only when tiles > 1.
- *Common Failure*: Assuming the paper's 1–12 tile range and thumbnail are what the inference script uses.
- *Diagnostic Hint*: Log `len(processed_images)` per image; it is the view count.
- *Concept to Revisit*: Tie-break; thumbnail rule; slice score.

**Learning Outcome:** Reproduce InternVL and LLaVA-UHD grid choices, including tie-breaks and caps, and predict their token counts.

*(Effort: 60m instruction, 30m practice)*

### Lesson 2.3 — Native Resolution: smart_resize, NaFlex, Packing and the Pixel Cap

**Engineering Question:** When the encoder takes the image at roughly its own size, what decides the token count, and why can the same Qwen2.5-VL checkpoint give 1,222 or 2,691 tokens for the same screenshot?

**Concepts & Definitions:**
- **NaViT packing:** patch sequences from several images of any resolution are packed into one sequence. Masked self-attention keeps each image separate, masked pooling gives one vector per image, and factorized position embeddings $\phi_x(x) + \phi_y(y)$ (optionally fractional) replace a fixed table. The authors state that typically less than 2% of tokens are padding (**O**, CLM-001).
- **Qwen2-VL naive dynamic resolution:** absolute position embeddings are removed in favour of 2D-RoPE, images are packed at inference with a capped packed length, and an MLP merges 2×2 neighbours. 224×224 becomes 66 tokens including `<|vision_start|>` and `<|vision_end|>` (**O**, CLM-014).
- **`smart_resize`:** round each side to the nearest multiple of $f = 28$. If the area exceeds `max_pixels`, rescale by $\beta = \sqrt{HW/\text{max\_pixels}}$ and floor; if it is below `min_pixels`, rescale up and ceil. An aspect ratio over 200 raises `ValueError` (**O**, CLM-015).
- **Pixel cap, by entry point:**
  - The processor class defaults to `{"shortest_edge": 56*56, "longest_edge": 28*28*1280}`, about 1,280 tokens (**O**, CLM-015).
  - The released Qwen2-VL-7B and Qwen2.5-VL-7B checkpoint configs set `min_pixels` 3136 and `max_pixels` 12,845,056 = 16384·28², 12.8× higher (**O**, CLM-016).
  - qwen-vl-utils uses `IMAGE_MAX_TOKEN_NUM = 16384` (**O**, CLM-016).
- **Qwen3-VL:** patch 16, merge 2, so $f = 32$. The checkpoint sets `longest_edge` 16,777,216 = 16384·32² (**O**, CLM-016).
- **NaFlex (SigLIP 2):** both sides are rounded to multiples of the patch so that the patch count stays at or under a target length. Aspect distortion is at most (patch − 1)/width, the 16×16 position grid is resized, and padding is masked. Training samples lengths from {128, 256, 576, 784, 1024} (**O**, CLM-002). In transformers this is a binary search with `math.ceil(scaled_size / patch_size) * patch_size`, default `max_num_patches = 256` (**O**, CLM-003).

**Mechanism Explanation:**
- With native resolution, the token count is a continuous function of image area up to a cap. The cap is therefore the main cost-and-quality control, and it lives in config, not in weights.
- Precedence decides the cap. `from_pretrained` reads the checkpoint's `preprocessor_config.json`, and constructing the class directly uses class defaults. Passing `max_pixels` as a kwarg has been reported as silently ignored on some fast-processor versions (transformers issue 41955, closed) (**O**, CLM-027). The only reliable check is the emitted grid (`image_grid_thw`).
- More pixels is not monotonically better. Qwen2-VL reports that fixed budgets of 64/576/1600/3136 tokens give OCRBench 572/828/824/786, and that dynamic resolution averaging 1,924 tokens gives 866. Raising `min_pixels` too far causes "a severe performance decline" on OCRBench, whose many tiny images become out-of-distribution when upscaled (author-reported) (**O**, CLM-018).
- Packing changes batch cost: attention is block-diagonal, so cost is $\sum_i n_i^2$, not $(\sum_i n_i)^2$. Wasted compute is only the padding at the end of each packed row.
- Resizing also moves the coordinate frame. A trainer that resized differently from `qwen_vl_utils` produced shifted grounding boxes (QwenLM/Qwen3-VL issue 1062, closed) (**O**, CLM-027). Coordinate handling is Vision-Language Module 08.

**Quantitative Model / Derivation:**

$$
\bar H = f\,\text{round}\!\Big(\frac{H}{f}\Big),\;\; \bar W = f\,\text{round}\!\Big(\frac{W}{f}\Big); \qquad \text{if } \bar H \bar W > A_{\max}:\;\; \beta = \sqrt{\frac{HW}{A_{\max}}},\;\; \bar H = f \Big\lfloor \frac{H}{\beta f} \Big\rfloor,\;\; \bar W = f \Big\lfloor \frac{W}{\beta f} \Big\rfloor
$$

$$
T_{\text{vis}} = \frac{\bar H}{f} \cdot \frac{\bar W}{f}, \qquad \text{patches} = \frac{\bar H}{P}\cdot\frac{\bar W}{P} = m^2\, T_{\text{vis}}, \qquad \text{pairs}_{\text{packed}} = \sum_i n_i^2
$$

where:
- $f = P m$ (28 = 14·2 for Qwen2/2.5, 32 = 16·2 for Qwen3); $A_{\max}$ is `max_pixels`;
- below `min_pixels` the same form applies with $\beta = \sqrt{A_{\min}/(HW)}$, multiplication and ceil;
- $n_i$ is the patch count of image $i$ in one packed sequence.

Step by step:
1. Round each side to a multiple of $f$.
2. Compare the area with the bounds; rescale both sides by one $\beta$ so aspect is kept, then floor (or ceil).
3. Divide by $f$ per side and multiply: merged LLM tokens. Multiply by $m^2$: encoder patches.
4. Add `vision_start`/`vision_end` if you are counting template tokens.

**Break cases:**
- Class default versus checkpoint config: 1,222 versus 2,691 tokens for one 1080p screenshot (worked example). Cost, latency and small-text accuracy all move, and nothing errors.
- A kwarg that the loading path ignores (issue 41955): logs say 1,280 tokens, the model gets 16,384.
- An icon upscaled by a high `min_pixels`: more tokens and worse answers (**O**, CLM-018).
- Aspect ratio > 200 (a long receipt strip): `ValueError` in Qwen processors; NaFlex keeps going with distortion at most (patch − 1)/width.

**Worked Example (all heights × widths):**
- 224×224 at $f=28$: unchanged, 256 patches, 64 merged tokens, 66 with the boundary tokens, matching the paper (**D**, CLM-017; **O**, CLM-014).
- 1080×1920 at the class cap 1,003,520: rounded 1092×1932 exceeds it; $\beta = 1.4375$; 728×1316; 4,888 patches; **1,222** tokens.
- The same image at the checkpoint cap 12,845,056: no downscale, 1092×1932, **2,691** tokens, 2.2× more (**D**, CLM-017).
- 2000×3000 at the class cap: 812×1204, 1,247 tokens. Qwen3-VL at $f=32$: 1080×1920 → 1088×1920, **2,040** tokens.
- 40×40 icon: `min_pixels` 3,136 gives 56×56 (4 tokens). The paper's ablation `min_pixels` 100·28² gives 280×280 (100 tokens, a 7× upscale).
- NaFlex, patch 16, 1080×1920: budget 256 → 192×336, 252 patches; budget 1024 → 384×672, 1,008 patches (**D**, CLM-004).
- Packing 252 + 1,008 + 576 patches into a 2,048 sequence: 212 padding tokens (10.4%); attention pairs 1,411,344 versus 3,370,896 unpacked-dense (41.9%) (**D**, CLM-004).

Hypothesis for LAB B: raising the cap from 1280·28² to 16384·28² improves small-text accuracy with diminishing returns while tokens grow with pixels; raising `min_pixels` hurts tiny images (**H**, CLM-030).

**Knowledge Check:** Why does `smart_resize` floor after downscaling but ceil after upscaling? Which single number in a deployed system tells you which pixel cap was used?

**Guided Practice:** (a) Compute tokens for a 1170×2532 phone screenshot at the class cap and the checkpoint cap. (b) Load a Qwen2.5-VL processor three ways (class default, `from_pretrained`, `from_pretrained` with `max_pixels` kwarg), feed one 1080p image, and record `image_grid_thw` for each.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) Class cap: rounded 1176×2520 is over the cap; $\beta = \sqrt{2{,}962{,}440/1{,}003{,}520} \approx 1.718$; 672×1456 → 24·52 = 1,248 tokens. Checkpoint cap: 1176×2520 → 42·90 = 3,780 tokens.
  - (b) Three grids with the loaded `size`/`max_pixels` printed next to each, and a note on which path honoured the kwarg in your version.
- *Common Failure*: Trusting the kwarg you passed instead of the emitted grid.
- *Diagnostic Hint*: `image_grid_thw.prod(-1) // 4` is the merged token count per image for Qwen2/2.5-VL.
- *Concept to Revisit*: Config precedence; `smart_resize`.

**Learning Outcome:** Predict native-resolution token counts under a stated cap, identify the cap a loaded model really uses, and explain packing cost.

*(Effort: 60m instruction, 30m practice)*

### Lesson 2.4 — Positions for Variable Grids: 2D-RoPE, Interpolation, M-RoPE and V2PE

**Engineering Question:** Once the number of visual tokens varies per image, how do the encoder and the LLM know where each token came from, and how much position budget does an image consume?

**Concepts & Definitions:**
- **2D-RoPE in the encoder:** rotary angles from each patch's (row, column) instead of a learned table. Qwen2-VL and Qwen2.5-VL use it in a native-resolution ViT (**O**, CLM-014, CLM-019).
- **Interpolated absolute embeddings:** keep a learned grid and resize it to the patch grid. SigLIP 2 NaFlex resizes a 16×16 grid with `mode="bilinear", align_corners=False, antialias=True` (**O**, CLM-003). Qwen3-VL combines interpolated absolute embeddings with 2D-RoPE, from a 2,304-entry (48×48) table by default (**O**, CLM-021, CLM-024).
- **M-RoPE:** the LLM's rotary dimensions are split into temporal, height and width parts.
  - Text uses identical ids in all three, so M-RoPE reduces to 1D-RoPE on text.
  - Image tokens keep one temporal id and take height and width ids from their position.
  - Each modality starts at the previous maximum id plus one (**O**, CLM-014).
- **`mrope_section`:** frequency allocation per axis. Qwen2-VL uses contiguous chunks `[16, 24, 24]`. Qwen3-VL interleaves them (`idx = slice(offset, length, 3)`) with `[24, 20, 20]`, motivated by "an imbalanced frequency spectrum" of chunking (**O**, CLM-021).
- **V2PE:** text advances position by 1 and visual tokens by $\delta < 1$, constant within an image, with $\delta$ drawn from $\{1, 1/2, \ldots, 1/256\}$ in InternVL3 training (**O**, CLM-023).

**Mechanism Explanation:**
- A fixed learned table assumes one grid. Interpolation stretches it, which works for moderate changes but is a distribution shift at extreme aspect ratios. 2D-RoPE has no table to stretch, which is why native-resolution encoders adopted it.
- In the LLM, 1D positions for visual tokens spend position budget at the token rate: a 2,691-token image uses 2,691 positions. M-RoPE spends $\max(g_h, g_w)$ positions per image, because the temporal id is constant and height/width ids run over the grid. V2PE spends $\delta\, T_{\text{vis}}$.
- Frequency allocation matters because RoPE dimensions differ in wavelength. With contiguous chunks, the width axis gets only the lowest frequencies and the temporal axis only the highest. Interleaving gives every axis the full range. A 2025 analysis turns this into guidelines (positional coherence, full frequency use, preserving text RoPE) (**O**, CLM-028).
- Coupling text and image indices in one rotary space can create cross-modal position bias. Circle-RoPE argues this (ICML 2026 per arXiv comment), and RIG-RoPE (preliminary) notes that cross-image displacement depends on the preprocessing chart (**O**, CLM-028).

**Quantitative Model / Derivation:**

$$
\text{img tokens: } (t, h, w) = (s,\; s + i,\; s + j), \quad 0 \le i < g_h,\; 0 \le j < g_w; \qquad s_{\text{next}} = s + \max(g_h, g_w)
$$

$$
\theta_k = b^{-2k/d}, \quad k = 0, \ldots, \tfrac{d}{2} - 1; \qquad \text{chunked: } k \mapsto \text{T} \;(k < 16),\; \text{H} \;(16 \le k < 40),\; \text{W} \;(k \ge 40); \qquad \text{V2PE: } p_i = p_{i-1} + \begin{cases} 1 & \text{text} \\ \delta & \text{visual} \end{cases}
$$

where:
- $s$ is the image's start id (previous maximum + 1), $g_h, g_w$ the merged grid;
- $d = 128$ is the head dimension, so 64 rotary frequency pairs, and $\sum$ `mrope_section` $= 64$;
- higher $k$ means lower frequency (longer wavelength);
- interleaved (Qwen3): H takes $k = 1, 4, \ldots, 58$, W takes $k = 2, 5, \ldots, 59$, T takes the rest.

Step by step:
1. Text before the image gets ids $0, 1, \ldots$ in all three axes.
2. The image starts at $s$ = previous maximum + 1; the temporal axis stays at $s$.
3. Height and width ids run $s .. s + g_h - 1$ and $s .. s + g_w - 1$.
4. The next token starts at the maximum id used plus one.

**Break cases:**
- Building position ids with 1D arange for a Qwen2-VL model (for example in a custom serving path): the model sees text-like positions for an image and quality drops without an error.
- Interpolating a 48×48 table to an 8,160-patch grid (Qwen3-VL at 1088×1920, 68×120 patches): a large stretch whose effect must be measured, not assumed.
- V2PE trained with a $\delta$ set and served with a $\delta$ outside it.

**Worked Example:**
- Three text tokens (ids 0–2), `vision_start` at 3, a 224×224 image (8×8 merged): temporal id 4, height and width ids 4..11, `vision_end` at 12, next text at 13. The 66-token block spans 10 position values; 1D would put the next text at 69 (**D**, CLM-022).
- A 26×47 grid (1,222 tokens) advances 47 positions. Under V2PE with $\delta = 1/4$ it advances 305.5; with $\delta = 1/16$, 76.375.
- Frequency allocation, $d=128$: chunked `[16, 24, 24]` gives width $k = 40..63$, only the 24 lowest frequencies. Interleaved `[24, 20, 20]` gives height 20 and width 20 indices spread over 1..59, and temporal 24 (**D**, CLM-022).

**Knowledge Check:** Why is M-RoPE "functionally equivalent to 1D-RoPE" on text-only input? Why does M-RoPE save context positions but not KV memory?

**Guided Practice:** (a) Write the position ids for text(2) + image 2×3 grid + text(1) under M-RoPE. (b) In the pinned transformers source, find where Qwen2-VL splits frequencies by `mrope_section` and where Qwen3-VL interleaves them, and write both lines with file names.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) Text (0,0,0),(1,1,1); `vision_start` (2,2,2); image t=3, h∈{3,4}, w∈{3,4,5}; `vision_end` (6,6,6); text (7,7,7).
  - (b) `freq.split(self.mrope_section, dim=-1)` in `modeling_qwen2_vl.py`, and `idx = slice(offset, length, 3)` in `modeling_qwen3_vl.py`.
- *Common Failure*: Confusing positions saved with tokens saved. The KV cache still holds every visual token.
- *Diagnostic Hint*: Print `position_ids` for a one-image prompt and check that the three axes differ only inside the image.
- *Concept to Revisit*: M-RoPE; interleaved frequency allocation.

**Learning Outcome:** Construct multimodal position ids, compute an image's position budget under 1D, M-RoPE and V2PE, and explain frequency allocation.

*(Effort: 60m instruction, 30m practice)*

### Lesson 2.5 — Encoder Attention at Native Resolution: Windows, Full Layers and Packed Masks

**Engineering Question:** A 1008×1008 image is 5,184 patches. How do native-resolution encoders keep attention affordable, and what do they give up?

**Concepts & Definitions:**
- **Window attention:** each patch attends only within a local window. Qwen2.5-VL uses windows of at most 112×112 pixels (8×8 = 64 patches), and regions smaller than 112×112 are processed without padding (**O**, CLM-019).
- **Full-attention layers:** in Qwen2.5-VL only four of 32 layers use full self-attention. The transformers config default is `fullatt_block_indexes = (7, 15, 23, 31)` (**O**, CLM-019).
- **Window permutation:** tokens are reordered into window order (`get_window_index`). Each layer picks windowed or full `cu_seqlens` with `if layer_num in self.fullatt_block_indexes:`, and `torch.argsort(window_index)` restores the original order (**O**, CLM-019).
- **Packed masks (`cu_seqlens`):** cumulative sequence lengths that make variable-length attention block-diagonal across packed images (NaViT-style) (**O**, CLM-001).
- **Config versus docstring:** the Qwen2.5-VL vision config field defaults `window_size` to 112 while its docstring says 11 (**O**, CLM-019).

**Mechanism Explanation:**
- Full attention scores $N^2$ pairs per layer. Windows score $N \cdot w$ for window size $w$. At native resolution $N$ grows with area, so the saving grows with resolution.
- Windows cannot carry information across the image. The few full layers provide global mixing, so their placement (every eighth layer) is a design choice that trades cost for global context.
- The permutation is a correctness risk. Everything inside the encoder runs in window order, and only the final `argsort` restores raster/merge order. A port that skips or misapplies the inverse permutation scrambles the spatial layout before the merger.
- Native-resolution encoders are numerically sensitive. One report found Qwen2.5-VL image logits differing strongly across attention backends while text logits agreed, which a maintainer attributed to precision sensitivity rather than a bug (transformers issue 39067, closed) (**O**, CLM-027). Fix the backend and dtype when comparing.
- Encoder token count also sets time-to-first-token. FastVLM decomposes TTFT into vision latency plus LLM prefill and reduces tokens inside a hybrid encoder (author-reported) (**O**, CLM-028). Serving-side accounting is Vision-Language Module 12.

**Quantitative Model / Derivation:**

$$
\text{pairs}_{\text{full}} = N^2, \qquad \text{pairs}_{\text{win}} = N\,w, \qquad \frac{\text{pairs}_{\text{full}}}{\text{pairs}_{\text{win}}} = \frac{N}{w}, \qquad \rho = \frac{k\,N^2 + (L-k)\,N w}{L\,N^2}
$$

where:
- $N$ is the patch count, $w = 64$ the window size in patches (8×8);
- $L$ is the number of encoder layers and $k$ the number of full-attention layers;
- $\rho$ is the fraction of all-global attention pairs actually computed;
- linear-in-$N$ terms (QKV projections, MLP) are excluded; they do not change with windows.

Step by step:
1. $N = (H/P)(W/P)$ after resize.
2. Windows cover the grid in 8×8 blocks, $N/64$ windows of $64^2$ pairs each.
3. Combine $k$ full layers and $L-k$ windowed layers.

**Break cases:**
- Grids not divisible into whole windows: edge windows are smaller (no padding, per the paper), so pair counts are slightly below $Nw$.
- Removing the inverse permutation in a port: no error, scrambled features.
- Comparing two attention backends without fixing dtype, then blaming the model for different answers.

**Worked Example (1008×1008, $P = 14$):**
- $N = 72^2 = 5{,}184$; full pairs $26{,}873{,}856$ per layer; windows $81 \times 64^2 = 331{,}776$; ratio **81×** (**D**, CLM-020).
- $L = 32$, $k = 4$: $\rho = (4 \cdot 5184 + 28 \cdot 64)/(32 \cdot 5184) = $ **13.6%** of all-global pairs.
- The four full layers account for $4N^2/(4N^2 + 28Nw) = 92\%$ of the remaining pairs. Global layers still dominate attention cost at this size.

**Knowledge Check:** Why does the full/window ratio grow with image area? Which component of the encoder, not attention, becomes the larger cost once windows are used?

**Guided Practice:** (a) Compute $N$, the full/window ratio and $\rho$ for 2016×2016. (b) Run a Qwen2.5-VL vision tower on one image with two attention backends at bf16 and fp32. Record the max absolute difference of the output features and the generated answer.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) $N = 144^2 = 20{,}736$; ratio 324×; $\rho = (4 \cdot 20{,}736 + 28 \cdot 64)/(32 \cdot 20{,}736) \approx 12.8\%$.
  - (b) A table of backend × dtype with feature differences and answers, and a statement of which you pin in production.
- *Common Failure*: Reporting attention savings as encoder wall-clock savings.
- *Diagnostic Hint*: Profile attention and MLP separately in the vision tower.
- *Concept to Revisit*: Window attention; packed masks.

**Learning Outcome:** Estimate native-resolution encoder attention cost with windows and full layers, and trace the window permutation in source.

*(Effort: 60m instruction, 30m practice)*

### Lesson 2.6 — Token Merging at the Encoder: 2×2 MLP, Pixel Shuffle, ToMe and Patch Order

**Engineering Question:** Native and tiled encoders both emit too many tokens for the LLM. How do encoder-side merges cut them by 4×, and what makes such a merge silently wrong?

**Concepts & Definitions:**
- **2×2 MLP merge (Qwen2-VL `PatchMerger`):** `hidden_size = context_dim * (spatial_merge_size**2)`, then `self.mlp(self.ln_q(x).view(-1, self.hidden_size))`. Four consecutive patch vectors are concatenated and projected (**O**, CLM-015).
- **Merge-block patch order:** the Qwen2-VL processor orders patches as `[batch, grid_h/merge, grid_w/merge, merge, merge, channel, patch, patch]`, so the four patches of each 2×2 block are consecutive. The `view` is a spatial merge only because of this order (**O**, CLM-015).
- **Pixel shuffle (InternVL):** a space-to-depth reshape that divides spatial positions by 4 and multiplies channels by 4. Channels become `int(channels / (scale_factor**2))` with `downsample_ratio` 0.5 (**O**, CLM-013).
- **InternVL token count:** `num_image_token = int((image_size // patch_size) ** 2 * (config.downsample_ratio ** 2))` = 256 for 448 px tiles at patch 14 (**O**, CLM-013, CLM-010).
- **ToMe:** content-dependent bipartite soft matching that merges similar tokens inside the ViT, at most `r = min(r, (t - protected) // 2)` per layer (**O**, CLM-026).
- **FlexiViT:** one model that supports several patch sizes, so patch size itself becomes a token-count knob (**O**, CLM-026).

**Mechanism Explanation:**
- A fixed 2×2 merge keeps the encoder's full spatial computation and shortens only what the LLM sees. Each LLM token then summarizes a 28×28 (or 32×32) pixel region.
- The MLP merge and pixel shuffle compute the same thing up to the projection: concatenate a 2×2 neighbourhood's channels. The difference is where the reshape is written. Qwen puts it in the processor's patch order, InternVL in a model-side reshape.
- Because the merge is a reshape, a wrong order raises no error. Raster-ordered patches viewed as groups of four become 1×4 strips (or wrap across rows), not 2×2 squares. Hypothesis for LAB C: this degrades spatial tasks (counting, grounding, OCR) more than captioning (**H**, CLM-031).
- ToMe merges by similarity, so its token count is fixed per layer but which tokens merge depends on content. That keeps detail in busy regions and merges flat ones, at the cost of an irregular layout that the LLM's 2D positions must still describe.
- The 2×2 merge is why the Qwen resize factor is 28 and not 14. Both sides must be multiples of patch × merge (**O**, CLM-015).

**Quantitative Model / Derivation:**

$$
X \in \mathbb{R}^{(g_h m)(g_w m) \times C} \;\xrightarrow{\text{merge-block order}}\; X' \in \mathbb{R}^{g_h g_w \times m^2 C} \;\xrightarrow{\text{MLP}}\; \mathbb{R}^{g_h g_w \times D_{\text{LLM}}}, \qquad T_{\text{LLM}} = \frac{N_{\text{patch}}}{m^2}
$$

$$
\text{block order index}(r, c) = \big((r \,\text{div}\, m)\, g_w + (c \,\text{div}\, m)\big)\, m^2 + (r \bmod m)\, m + (c \bmod m)
$$

where:
- $g_h, g_w$ are the merged grid sides and $m = 2$; $C$ the encoder width; $D_{\text{LLM}}$ the LLM width;
- $(r, c)$ is a patch's row and column; the index gives its position in merge-block order;
- in raster order the index is $r\,(g_w m) + c$, and the groups of $m^2$ consecutive indices are no longer squares.

Step by step:
1. Lay out patches so that each 2×2 block is consecutive (processor) or reshape the grid (pixel shuffle).
2. Concatenate the four $C$-vectors into one $4C$-vector.
3. LayerNorm and MLP to the LLM width.

**Break cases:**
- A custom preprocessor that emits raster order into a Qwen merger: no exception, wrong spatial groups (**H**, CLM-031).
- A grid side not divisible by the merge: Qwen processors avoid this by resizing to multiples of 28; a hand-rolled resize to multiples of 14 breaks the reshape or wraps rows.
- Merging after tiling counts: InternVL's 256 tokens per tile already include the shuffle, so do not divide by 4 again.

**Worked Example:**
- 4×4 patch grid labelled 0..15 in raster order. Merge-block order groups (0,1,4,5), (2,3,6,7), (8,9,12,13), (10,11,14,15), four squares. Raster order viewed in fours groups (0,1,2,3), …, four strips, with no error raised.
- InternVL 448 tile: $32^2 = 1{,}024$ patches → $1{,}024 \cdot 0.5^2 = 256$ tokens; channel width $C \to 4C$.
- Qwen2-VL 224×224: 256 patches → 64 tokens.
- ToMe on a 577-token ViT-L/14@336 sequence with CLS protected: at most $\lfloor 576/2 \rfloor = 288$ merges in one layer (**O**, CLM-026).

**Knowledge Check:** Why does a raster-order bug not raise a shape error? Why is the Qwen resize factor 28 rather than 14?

**Guided Practice:** (a) Write the merge-block order index for patch (row 3, column 2) of an 8×8 patch grid ($g_w = 4$). (b) With numpy, build a 6×8 labelled grid, apply the processor-style reorder and the raster order, and print the first three groups of four.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) $((3\,\text{div}\,2) \cdot 4 + (2\,\text{div}\,2)) \cdot 4 + (3 \bmod 2) \cdot 2 + (2 \bmod 2) = (4+1) \cdot 4 + 2 = 22$.
  - (b) Block order gives squares such as (0,1,8,9); raster gives strips (0,1,2,3).
- *Common Failure*: Testing the merger only with random tensors, which cannot reveal an order bug.
- *Diagnostic Hint*: Feed patch indices instead of pixels and inspect which indices land together.
- *Concept to Revisit*: Merge-block patch order.

**Learning Outcome:** Compute merged token counts, verify merge order in source and on index arrays, and choose between fixed and content-dependent merging.

*(Effort: 60m instruction, 30m practice)*

### Lesson 2.7 — Which Features Leave the Encoder: Layer Selection, CLS Handling and DeepStack

**Engineering Question:** Which encoder layer, and how many, should feed the LLM? How do you know the model you load exports what you think it does?

**Concepts & Definitions:**
- **Feature layer:** the hidden-state index exported to the projector. transformers `LlavaConfig` defaults `vision_feature_layer` to −2 (penultimate) and `InternVLConfig` to −1 (last) (**O**, CLM-025, CLM-013).
- **CLS handling:** LLaVA's `default` strategy drops CLS (`[:, 1:]`), and InternVL drops it with `vit_embeds[:, 1:, :]` (**O**, CLM-005, CLM-013). Encoders without CLS need the `full` strategy.
- **Multi-layer features:** DPT reassembles features from layers {5, 12, 18, 24} of ViT-L (or {3, 6, 9, 12} of ViT-B) for dense prediction (**O**, CLM-025). Perception Encoder reports that its best general features are intermediate, not at the output (author-reported) (**O**, CLM-025).
- **DeepStack:** visual tokens from several encoder levels are fed to several LLM layers. The paper reports +2.7 (7B) and +2.9 (13B) average over 9 benchmarks at equal context length (author-reported, NeurIPS 2024) (**O**, CLM-024).
- **Qwen3-VL DeepStack:** features from three ViT levels are "added directly to the corresponding hidden states of the first three LLM layers". In transformers, `_deepstack_process` computes `hidden_states[visual_pos_masks, :] + visual_embeds`. The class defaults are depth 27 and `deepstack_visual_indexes` [8, 16, 24] (**O**, CLM-024). Whether released checkpoints use other indexes is TODO_VERIFY (CLM-032).

**Mechanism Explanation:**
- A contrastively trained encoder's last layer is shaped for global image–text matching. Dense or text-reading tasks often do better with an earlier layer, which is why −2 became LLaVA's default. It is a tuned value, not a law, and InternVL uses −1.
- Multi-layer export gives the LLM both low-level (edges, glyphs) and high-level features. DPT concatenates them for a decoder. DeepStack instead *adds* them into the LLM's residual stream at existing visual positions.
- Because DeepStack adds rather than appends, the sequence length, positions and KV size are unchanged: a 2,040-token image is still 2,040 positions. The extra cost is projector compute per injected level. The old module's advice to count extra tokens per injected layer is corrected here.
- CLS and strategy mismatches are layout bugs. With the wrong strategy, LLaVA-NeXT's reassembly reshape fails or warns (transformers issues 32395 and 39839, closed). The related count mismatches between image placeholders and features, such as LLaVA-OneVision's "tokens: 1022, features: 1152" (issues 34625 and 35775, closed), show the same class of error at the boundary between processor and model (**O**, CLM-027).

**Quantitative Model / Derivation:**

$$
V = \text{Proj}\big(h^{(\ell)}_{[\,s:\,]}\big), \qquad h^{\text{LLM}}_{j}[\mathcal{V}] \leftarrow h^{\text{LLM}}_{j}[\mathcal{V}] + \text{Proj}_j\big(h^{(\ell_j)}\big), \quad j = 1, \ldots, J; \qquad T_{\text{seq}}^{\text{DeepStack}} = T_{\text{seq}}
$$

where:
- $h^{(\ell)}$ is encoder hidden state at layer $\ell$ (negative indices count from the end), $s = 1$ if CLS is dropped, 0 otherwise;
- $\mathcal{V}$ is the set of visual positions in the LLM sequence, $h^{\text{LLM}}_j$ the hidden state entering LLM layer $j$;
- $\ell_j$ are the DeepStack encoder levels ([8, 16, 24] by default) and $J = 3$;
- the last identity says sequence length is unchanged.

Step by step:
1. Read the loaded config: feature layer, select strategy, DeepStack indexes.
2. Check that the encoder has a CLS token iff the strategy drops one.
3. Count positions from the main visual path only; DeepStack adds compute, not positions.

**Break cases:**
- `vision_feature_select_strategy="full"` with a CLS encoder (or `default` without CLS): reshape failure or off-by-one patch features (**O**, CLM-027).
- Swapping encoders (CLIP → SigLIP) while keeping −2 because it was the LLaVA default.
- Budgeting KV for DeepStack as if each level added tokens: 3× overestimate.

**Worked Example:**
- LLaVA-1.5-style 336 px CLIP: 577 hidden states per view (576 + CLS); layer −2; drop CLS → 576 features per view (**O**, CLM-005, CLM-025).
- InternVL: last layer, drop CLS, pixel shuffle → 256 per tile (**O**, CLM-013).
- Qwen3-VL 1088×1920: 2,040 visual positions with or without DeepStack; three extra projected feature sets are added at those positions in LLM layers 1–3.
- Placeholder mismatch: 1,152 − 1,022 = 130 features with no placeholder, which is what an error like the one in issue 35775 means arithmetically.

**Knowledge Check:** Why does DeepStack not change KV memory? Why is −2 a property of a training recipe rather than of the encoder?

**Guided Practice:** (a) For LLaVA-NeXT with a SigLIP encoder that has no CLS token, which strategy is correct and how many features per view for a tower that emits an assumed 27×27 patch grid? (b) For two checkpoints, print `vision_feature_layer`, the select strategy and any DeepStack indexes from the loaded config, and verify them against the source path that uses them.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) `full` (nothing to drop); $27^2 = 729$ features per view.
  - (b) A table of checkpoint, revision, layer, strategy and DeepStack indexes with the source line that reads each.
- *Common Failure*: Reading defaults from the config class instead of the loaded checkpoint.
- *Diagnostic Hint*: Assert `image_features.shape[0]` equals the number of image placeholder tokens before the merge into embeddings.
- *Concept to Revisit*: Feature-select strategy; DeepStack add-not-append.

**Learning Outcome:** Choose and verify the exported feature layers and CLS handling, and account for multi-level injection correctly.

*(Effort: 60m instruction, 30m practice)*

## 05 Literature & Production Source Map

**REFERENCE / BASELINE**
- [Patch n' Pack: NaViT, a Vision Transformer for any Aspect Ratio and Resolution](https://arxiv.org/abs/2307.06304) — Dehghani et al., NeurIPS 2023. Reading pointers: §2.1 masked attention and pooling, factorized position embeddings; §2.2 packing (**O**, CLM-001).
- [Vision Transformers for Dense Prediction (DPT)](https://arxiv.org/abs/2103.13413) — Ranftl et al. (2021); venue TODO_VERIFY (CLM-032). Reading pointer: §3 reassemble layers (**O**, CLM-025).
- [Token Merging: Your ViT But Faster](https://arxiv.org/abs/2210.09461) — Bolya et al., ICLR 2023; [FlexiViT](https://arxiv.org/abs/2212.08013) — Beyer et al., CVPR 2023. Abstract level (**O**, CLM-026).

**CURRENT DEFAULT** (the module's recommended baseline, derived from CLM-010, CLM-014, CLM-016, CLM-019 and CLM-021, not a survey of adoption): a native-resolution encoder with 2D-RoPE (or interpolated absolute embeddings plus 2D-RoPE), windowed attention with a few full layers, a fixed 2×2 encoder-side merge, M-RoPE (interleaved where available) in the LLM, and a pixel cap pinned from the loaded checkpoint config and asserted on the emitted grid per request. Aspect-searched tiling remains the default for fixed-resolution encoders.

**WORKLOAD-DEPENDENT:**
- pixel cap and `min_pixels` per traffic class, measured as in Qwen2-VL Table 7 / Fig. 4 (author-reported) (**O**, CLM-018);
- tile cap and thumbnail for tilers ([InternVL 1.5](https://arxiv.org/abs/2404.16821), tech report; [InternVL3](https://arxiv.org/abs/2504.10479), tech report) (**O**, CLM-010);
- variable slices with per-slice compression ([LLaVA-UHD](https://arxiv.org/abs/2403.11703); venue TODO_VERIFY) (**O**, CLM-007);
- patch budget for NaFlex encoders ([SigLIP 2](https://arxiv.org/abs/2502.14786)) (**O**, CLM-002);
- exported layer and multi-level injection ([DeepStack](https://arxiv.org/abs/2406.04334), NeurIPS 2024; [Perception Encoder](https://arxiv.org/abs/2504.13181)) (**O**, CLM-024, CLM-025);
- V2PE for long multi-image contexts ([V2PE](https://arxiv.org/abs/2412.09616)) (**O**, CLM-023).

**FRONTIER / NEWER WORK** (author-reported; none replaces a measured baseline):
- [Qwen2.5-VL Technical Report](https://arxiv.org/abs/2502.13923) — Bai et al. (2025): window attention with four full layers in a native-resolution ViT (**O**, CLM-019).
- [Qwen3-VL Technical Report](https://arxiv.org/abs/2511.21631) — Bai et al. (2025): interleaved MRoPE, DeepStack, interpolated absolute plus 2D-RoPE (**O**, CLM-021, CLM-024).
- [FastVLM](https://arxiv.org/abs/2412.13303) — Vasu et al., CVPR 2025: TTFT = vision latency + prefill; fewer tokens from a hybrid encoder (**O**, CLM-028).
- [Native Visual Understanding (NativeRes-LLaVA, RC-Bench)](https://arxiv.org/abs/2506.12776) — Niu et al. (2025) (**O**, CLM-028).
- [Revisiting Multimodal Positional Encoding in Vision-Language Models](https://arxiv.org/abs/2510.23095) — Huang et al. (2025): three guidelines, MRoPE-Interleave, Multi-Head RoPE (**O**, CLM-028).
- [Circle-RoPE](https://arxiv.org/abs/2505.16416) — Wang et al. (ICML 2026 per arXiv comment); [From Pixels to Words (NEO)](https://arxiv.org/abs/2510.14979) — Diao et al. (ICLR 2026 per arXiv comment); [RIG-RoPE](https://arxiv.org/abs/2608.05154) — Li et al. (2026, preliminary) (**O**, CLM-028).

**LEGACY / INSUFFICIENT:**
- one fixed resize (224 or 336) for screenshots and documents;
- $(\text{tiles} + 1) \times N$ as the token count without unpad, newline and thumbnail rules;
- "tiling always adds a global view";
- a pixel cap read from docs or kwargs instead of the emitted grid;
- 1D positions for native-resolution visual tokens in custom serving code;
- counting DeepStack levels as extra sequence positions.

**PRODUCTION SOURCE TRACE**

| Repository @ commit | File | Symbol | What to observe |
|---|---|---|---|
| huggingface/transformers @ `0012fdd57534259b2415c32ae0b7430bdf6bc4ea` | `src/transformers/models/llava_next/modeling_llava_next.py` | `unpad_image`, `pack_image_features` | base first, reshape, unpad, `image_newline` per row; CLS drop (**O**, CLM-005) |
| same | `src/transformers/models/llava_next/image_processing_llava_next.py`; `src/transformers/image_utils.py` | `image_grid_pinpoints`; `select_best_resolution` | (height, width) pinpoints; effective-then-waste rule (**O**, CLM-005) |
| same | `src/transformers/models/qwen2_vl/image_processing_qwen2_vl.py` | `smart_resize`, `Qwen2VLImageProcessor.size` | factor 28, class cap 28·28·1280, aspect 200, merge-block patch order (**O**, CLM-015) |
| same | `src/transformers/models/qwen2_vl/modeling_qwen2_vl.py` | `PatchMerger`, `Qwen2VLRotaryEmbedding` | `view(-1, hidden_size)`; `mrope_section` [16, 24, 24] (**O**, CLM-015, CLM-021) |
| same | `src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py`, `configuration_qwen2_5_vl.py` | vision forward; config | `fullatt_block_indexes`, window index, `argsort`; 112 vs docstring 11 (**O**, CLM-019) |
| same | `src/transformers/models/qwen3_vl/modeling_qwen3_vl.py`, `configuration_qwen3_vl.py` | interleaved rotary; `_deepstack_process`; vision config | `slice(offset, length, 3)`; add at visual positions; [8, 16, 24], 2,304 table (**O**, CLM-021, CLM-024) |
| same | `src/transformers/models/internvl/modeling_internvl.py`, `configuration_internvl.py` | `pixel_shuffle`; config | channels / scale²; `downsample_ratio` 0.5; layer −1 (**O**, CLM-013) |
| same | `src/transformers/models/siglip2/image_processing_siglip2.py`, `modeling_siglip2.py` | `get_image_size_for_max_num_patches`; `resize_positional_embeddings` | ceil to patch multiples under a budget; bilinear antialiased resize (**O**, CLM-003) |
| same | `src/transformers/models/llava/configuration_llava.py` | `LlavaConfig` | `vision_feature_layer` −2 (**O**, CLM-025) |
| haotian-liu/LLaVA @ `c121f0432da27facab705978f83c4ada465e46fd` | `llava/mm_utils.py` | `process_anyres_image` | (width, height); square base view first (**O**, CLM-005) |
| OpenGVLab/InternVL @ `2410d1dbf208f0e799459aff9376e5747dbf41a2` | `internvl_chat/internvl/train/dataset.py`; `.../modeling_internvl_chat.py` | `dynamic_preprocess`, `find_closest_aspect_ratio`; `pixel_shuffle` | `max_num=6`, tie-break, thumbnail rule; `num_image_token` (**O**, CLM-011, CLM-013) |
| QwenLM/Qwen3-VL @ `96588727e44c78b25ba03ea03b8e12f7e64fd0da` | `qwen-vl-utils/src/qwen_vl_utils/vision_process.py` | `smart_resize`, constants | 16,384 max tokens, ratio 200, `patch_factor` (**O**, CLM-016) |
| thunlp/LLaVA-UHD @ `aa2dac531cd96b0102318884ccf4ef0f3206d5eb` | `llava/slice_process.py` | `slice_image_minicpm` | MiniCPM-style score, not Eq. 1 literally (**O**, CLM-009) |
| lucidrains/vit-pytorch @ `8b81f69e583023cf13010dcd3c1c3833f09505ef` | `vit_pytorch/na_vit.py` | `group_images_by_max_seq_len`, `NaViT` | packing and factorized positions (teaching code) (**O**, CLM-001) |
| facebookresearch/ToMe @ `af95e4b1befa172dadccd8c81e223b10090f9579` | `tome/merge.py` | `bipartite_soft_matching` | `r = min(r, (t - protected) // 2)` (**O**, CLM-026) |

Checkpoint configs at pinned revisions: Qwen/Qwen2-VL-7B-Instruct `eed13092…`, Qwen/Qwen2.5-VL-7B-Instruct `cc594898…` (`max_pixels` 12,845,056), Qwen/Qwen3-VL-8B-Instruct `0c351dd0…` (`longest_edge` 16,777,216) (**O**, CLM-016).

Scope statement: all traces are static readings at the listed commits. Processor defaults, checkpoint configs and helper libraries are versioned separately. Pin all three and assert the emitted grid; do not infer one from another.

### LAYER 2: ENGINEERING PRACTICE LAYER

## 06 Engineering Labs

All labs follow `PREDICT → BUILD → MEASURE → EXPLAIN → BREAK → IMPROVE → FALSIFY`.

### LAB A — Visual-Token Oracle Across Four Processors

- **Objective:** build a pure-Python predictor of visual-token counts for LLaVA-NeXT, InternVL, Qwen2.5-VL/Qwen3-VL and SigLIP 2 NaFlex, and validate it against the real processors.
- **Pre-Registered Hypothesis:** with the loaded config values as inputs, predicted counts equal emitted counts for every image; mismatches appear only when class defaults are used (**H**, CLM-029).
- **Independent Variables:** image size (32 px to 4K), aspect ratio (1:10 to 10:1), model family, config source (class default versus loaded checkpoint), `max_num`, thumbnail flag.
- **Dependent Variables:** predicted and emitted counts, grid, mismatch count, the config value that explains each mismatch.
- **Break & Falsify:** swap (height, width); set `max_num` to 6 versus 12; enable a thumbnail on a single-tile image; feed an aspect-201 strip to the Qwen processor.
- **Alignment:** Lessons 2.1, 2.2 and 2.3.
- **Effort Estimate:** 3h.

### LAB B — The Pixel Cap: Cost, Accuracy and Config Precedence

- **Objective:** measure how `max_pixels` and `min_pixels` change tokens, latency and accuracy for one Qwen2.5-VL checkpoint on screenshots and small images, and find which cap each loading path uses.
- **Pre-Registered Hypothesis:** accuracy on small-text questions rises with diminishing returns from the class cap to the checkpoint cap, while tokens grow with pixels; raising `min_pixels` hurts images under 100×100 px (**H**, CLM-030).
- **Independent Variables:** `max_pixels` ∈ {256, 1280, 4096, 16384}·28²; `min_pixels` ∈ {4, 100, 400}·28²; loading path (class, `from_pretrained`, kwarg, qwen-vl-utils).
- **Dependent Variables:** `image_grid_thw`, visual tokens, encoder and prefill time, accuracy with bootstrap intervals, binned by original image area.
- **Break & Falsify:** pass `max_pixels` as a kwarg and check whether it is honoured in your version (issue 41955); resize images yourself before the processor and observe double resizing.
- **Alignment:** Lesson 2.3.
- **Effort Estimate:** 4h.

### LAB C — Merge Order and Pixel Shuffle Correctness

- **Objective:** verify on index tensors that the Qwen2-VL processor order plus `PatchMerger` and InternVL `pixel_shuffle` group true 2×2 neighbourhoods, then measure the effect of a raster-order bug.
- **Pre-Registered Hypothesis:** raster order raises no error, produces 1×4 groups, and degrades grounding and OCR more than captioning (**H**, CLM-031).
- **Independent Variables:** patch order (block versus raster), grid shape (divisible by 4 or not), task type.
- **Dependent Variables:** merged index groups, exception or not, accuracy per task on a small set.
- **Break & Falsify:** resize to multiples of 14 instead of 28; apply pixel shuffle with the wrong `scale_factor`; compare ToMe (CLM-026) at matched token count.
- **Alignment:** Lesson 2.6.
- **Effort Estimate:** 3h.

### LAB D — Native-Resolution Encoder Cost and Numerical Parity

- **Objective:** measure vision-tower time, memory and attention share for Qwen2.5-VL at several resolutions, compare against the pair-count model, and check output parity across attention backends and dtypes.
- **Pre-Registered Hypothesis:** attention time follows the window/full pair model within kernel overhead, the four full layers dominate attention time at large $N$, and outputs differ across backends more for image features than for text (CLM-020, CLM-027).
- **Independent Variables:** resolution (448 to 2016 px), attention backend, dtype, packed batch composition.
- **Dependent Variables:** per-layer attention time, MLP time, peak memory, padding fraction, max absolute feature difference, answer changes.
- **Break & Falsify:** remove the inverse window permutation in a copy of the forward pass; pack images with and without `cu_seqlens` masks.
- **Alignment:** Lessons 2.3 and 2.5.
- **Effort Estimate:** 4h.

### LAB E — Positions and Feature Layers

- **Objective:** print and verify M-RoPE position ids for multi-image prompts, compare their position budget with 1D and V2PE counting, and ablate the exported feature layer on one tiled model.
- **Pre-Registered Hypothesis:** M-RoPE ids follow the start = max + 1 rule (CLM-022); the image block advances $\max(g_h, g_w)$ positions; layer −2 beats −1 on a text-reading slice for a CLIP-based LLaVA, with no change in sequence length (CLM-025).
- **Independent Variables:** number and size of images, position scheme, exported layer, select strategy.
- **Dependent Variables:** position ids, maximum position, accuracy per slice, feature count versus placeholder count.
- **Break & Falsify:** build 1D positions for a Qwen2-VL prompt; set `vision_feature_select_strategy="full"` on a CLS encoder; count DeepStack as extra tokens and compare with measured KV size.
- **Alignment:** Lessons 2.4 and 2.7.
- **Effort Estimate:** 3h.

**Runnable arithmetic check (CPU, synthetic; not a quality experiment):**
```python
import math

# Lesson 2.1: LLaVA-NeXT AnyRes (pinpoints are (height, width))
PINPOINTS = [(336, 672), (672, 336), (672, 672), (1008, 336), (336, 1008)]
def select_best_resolution(h, w, pins=PINPOINTS):
    best, best_eff, best_waste = None, -1, float("inf")
    for ph, pw in pins:
        s = min(pw / w, ph / h)
        eff = min(int(w * s) * int(h * s), w * h)
        waste = ph * pw - eff
        if eff > best_eff or (eff == best_eff and waste < best_waste):
            best, best_eff, best_waste = (ph, pw), eff, waste
    return best, best_eff
def llava_next_tokens(h, w, tile=336, per_side=24):
    (ph, pw), _ = select_best_resolution(h, w)
    gh, gw = ph // tile, pw // tile
    ch, cw = per_side * gh, per_side * gw
    if w / h > cw / ch:
        new_h = int(round(h * (cw / w), 7)); pad = (ch - new_h) // 2; ch = ch - 2 * pad
    else:
        new_w = int(round(w * (ch / h), 7)); pad = (cw - new_w) // 2; cw = cw - 2 * pad
    return per_side ** 2 + ch * cw + ch, (gh, gw), (ch, cw)
assert select_best_resolution(1080, 1920) == ((672, 672), 254_016)
tok, grid, kept = llava_next_tokens(1080, 1920)
assert grid == (2, 2) and kept == (28, 48) and tok == 1948
assert (2 * 2 + 1) * 576 == 2880
assert llava_next_tokens(672, 672)[0] == 576 + 48 * 48 + 48 == 2928
assert (48 - 27) // 2 == 10 and 48 - 2 * 10 == 28
assert llava_next_tokens(1920, 1080)[0] == 576 + 48 * 28 + 48 == 1968   # Guided Practice 2.1(a)

# Lesson 2.2: InternVL tiling (ratio = (cols, rows)) and LLaVA-UHD slicing
def internvl_grid(w, h, max_num=12, size=448):
    ar = w / h
    ratios = sorted({(i, j) for n in range(1, max_num + 1) for i in range(1, n + 1)
                     for j in range(1, n + 1) if 1 <= i * j <= max_num}, key=lambda r: r[0] * r[1])
    best_d, best = float("inf"), (1, 1)
    for r in ratios:
        d = abs(ar - r[0] / r[1])
        if d < best_d:
            best_d, best = d, r
        elif d == best_d and w * h > 0.5 * size * size * r[0] * r[1]:
            best = r
    return best
def internvl_tokens(w, h, max_num=12, thumb=True):
    c, r = internvl_grid(w, h, max_num)
    views = c * r + (1 if thumb and c * r != 1 else 0)
    return (c, r), views, views * 256
assert internvl_tokens(1920, 1080) == ((4, 2), 9, 2304)
assert internvl_tokens(800, 2400) == ((2, 6), 13, 3328)
assert internvl_tokens(1000, 3000) == ((2, 6), 13, 3328)        # Guided Practice 2.2(a)
assert internvl_tokens(448, 448) == ((1, 1), 1, 256)          # no thumbnail for one tile
assert internvl_grid(800, 2400, max_num=6) == (1, 3)           # repo default max_num=6
assert 0.5 * 448 * 448 * 8 == 802_816 and 0.5 * 448 * 448 * 12 == 1_204_224
def uhd(W, H, Wv=336, Hv=336):
    N = math.ceil(W * H / (Wv * Hv))
    cands = [(m, n) for k in (N - 1, N, N + 1) if k >= 1 for m in range(1, k + 1) for n in range(1, k + 1) if m * n == k]
    score = lambda m, n: -abs(math.log(W * n / (H * m)) - math.log(Wv / Hv))
    m, n = max(cands, key=lambda mn: score(*mn))
    return N, (m, n), score(m, n)
N, (m, n), s = uhd(1008, 672)
assert N == 6 and (m, n) == (3, 2) and s == 0.0
assert 64 * (N + 1) == 448 and 6 * 576 == 3456
assert math.ceil(1088 * 672 / 336 ** 2) == 7 and round(1088 * 672 / 336 ** 2, 2) == 6.48

# Lesson 2.3: smart_resize, pixel caps, NaFlex, packing
def smart_resize(h, w, factor=28, min_pixels=56 * 56, max_pixels=28 * 28 * 1280):
    assert max(h, w) / min(h, w) <= 200
    hb, wb = round(h / factor) * factor, round(w / factor) * factor
    if hb * wb > max_pixels:
        beta = math.sqrt(h * w / max_pixels)
        hb = max(factor, math.floor(h / beta / factor) * factor)
        wb = max(factor, math.floor(w / beta / factor) * factor)
    elif hb * wb < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        hb = math.ceil(h * beta / factor) * factor
        wb = math.ceil(w * beta / factor) * factor
    return hb, wb
CLASS_MAX, CKPT_MAX = 28 * 28 * 1280, 16384 * 28 * 28
assert CLASS_MAX == 14 * 14 * 4 * 1280 == 1_003_520 and CKPT_MAX == 12_845_056
assert round(CKPT_MAX / CLASS_MAX, 1) == 12.8
tokens = lambda hw, f=28: (hw[0] // f) * (hw[1] // f)
assert smart_resize(224, 224) == (224, 224) and (224 // 14) ** 2 == 256 and tokens((224, 224)) + 2 == 66
a = smart_resize(1080, 1920)
assert a == (728, 1316) and (728 // 14) * (1316 // 14) == 4888 and tokens(a) == 1222
assert round(math.sqrt(1080 * 1920 / CLASS_MAX), 4) == 1.4375
assert smart_resize(2000, 3000) == (812, 1204) and tokens((812, 1204)) == 1247
b = smart_resize(1080, 1920, max_pixels=CKPT_MAX)
assert b == (1092, 1932) and tokens(b) == 2691 and round(2691 / 1222, 1) == 2.2
q3 = smart_resize(1080, 1920, factor=32, min_pixels=65536, max_pixels=16384 * 32 * 32)
assert 16384 * 32 * 32 == 16_777_216 and q3 == (1088, 1920) and tokens(q3, 32) == 2040
assert smart_resize(40, 40, min_pixels=3136, max_pixels=CKPT_MAX) == (56, 56) and tokens((56, 56)) == 4
assert smart_resize(40, 40, min_pixels=100 * 28 * 28, max_pixels=CKPT_MAX) == (280, 280) and tokens((280, 280)) == 100
assert smart_resize(1170, 2532) == (672, 1456) and tokens((672, 1456)) == 1248     # Guided Practice 2.3(a)
assert smart_resize(1170, 2532, max_pixels=CKPT_MAX) == (1176, 2520) and tokens((1176, 2520)) == 3780
def naflex(h, w, p=16, max_patches=256, eps=1e-5):
    side = lambda s, x: max(p, int(math.ceil(x * s / p) * p))
    lo, hi = eps / 10, 100.0
    while hi - lo >= eps:
        mid = (lo + hi) / 2
        if (side(mid, h) // p) * (side(mid, w) // p) <= max_patches:
            lo = mid
        else:
            hi = mid
    return side(lo, h), side(lo, w)
assert naflex(1080, 1920, max_patches=256) == (192, 336) and 12 * 21 == 252
assert naflex(1080, 1920, max_patches=1024) == (384, 672) and 24 * 42 == 1008
lens = [252, 1008, 576]
assert sum(lens) == 1836 and 2048 - 1836 == 212 and round(212 / 2048 * 100, 1) == 10.4
pairs = sum(n * n for n in lens)
assert pairs == 1_411_344 and 1836 ** 2 == 3_370_896 and round(pairs / 1836 ** 2, 3) == 0.419

# Lesson 2.4: M-RoPE ids, frequency allocation, V2PE
def mrope_ids(n_text_before, gh, gw):
    ids = [(i, i, i) for i in range(n_text_before)]
    vs = n_text_before
    ids.append((vs, vs, vs))                        # vision_start
    st = vs + 1
    ids += [(st, st + i, st + j) for i in range(gh) for j in range(gw)]
    nxt = max(max(t) for t in ids) + 1
    ids.append((nxt, nxt, nxt))                     # vision_end
    return ids, nxt + 1
ids, next_text = mrope_ids(3, 8, 8)
assert len(ids) - 3 == 66 and next_text == 13
assert len({v for t in ids[3:] for v in t}) == 10 and 3 + 66 == 69
_, nt = mrope_ids(0, 26, 47)
assert nt == 1 + 47 + 1 and 26 * 47 == 1222   # start, 47 grid ids, end
gp, gp_next = mrope_ids(2, 2, 3)                # Guided Practice 2.4(a)
assert gp[2] == (2, 2, 2) and gp[3] == (3, 3, 3) and gp[-2] == (3, 4, 5) and gp[-1] == (6, 6, 6) and gp_next == 7
assert sum([16, 24, 24]) == sum([24, 20, 20]) == 64 == 128 // 2
chunk = {"T": list(range(0, 16)), "H": list(range(16, 40)), "W": list(range(40, 64))}
assert min(chunk["W"]) == 40 and len(chunk["W"]) == 24
inter = ["T"] * 64
for dim, offset in (("H", 1), ("W", 2)):
    length = [24, 20, 20][offset] * 3
    for i in range(offset, length, 3):
        inter[i] = dim
assert inter.count("H") == 20 and inter.count("W") == 20 and inter.count("T") == 24
assert [i for i, d in enumerate(inter) if d == "H"][:3] == [1, 4, 7] and max(i for i, d in enumerate(inter) if d == "W") == 59
assert 1222 * (1 / 4) == 305.5 and 1222 / 16 == 76.375
assert 2 ** 8 == 256  # V2PE delta set goes down to 1/256

# Lesson 2.5: window vs full attention
N = (1008 // 14) ** 2
assert N == 5184 and N * N == 26_873_856 and (72 // 8) ** 2 * 64 ** 2 == 331_776 == 64 * N
assert N * N / (64 * N) == 81.0
assert round((4 * N * N + 28 * 64 * N) / (32 * N * N), 3) == 0.136
assert round(4 * N * N / (4 * N * N + 28 * 64 * N), 2) == 0.92
assert 112 // 14 == 8 and 8 * 8 == 64
N2 = (2016 // 14) ** 2                           # Guided Practice 2.5(a)
assert N2 == 20_736 and N2 / 64 == 324 and round((4 * N2 * N2 + 28 * 64 * N2) / (32 * N2 * N2), 3) == 0.128

# Lesson 2.6: merge order, pixel shuffle, ToMe bound
G = 4
grid = [[r * G + c for c in range(G)] for r in range(G)]
raster = [grid[r][c] for r in range(G) for c in range(G)]
block = [grid[2 * bi + i][2 * bj + j] for bi in range(G // 2) for bj in range(G // 2) for i in range(2) for j in range(2)]
groups = lambda seq: [tuple(seq[k:k + 4]) for k in range(0, len(seq), 4)]
assert groups(block) == [(0, 1, 4, 5), (2, 3, 6, 7), (8, 9, 12, 13), (10, 11, 14, 15)]
assert groups(raster)[0] == (0, 1, 2, 3)         # a 1x4 strip, no error raised
def block_index(r, c, gw, m=2):
    return ((r // m) * gw + (c // m)) * m * m + (r % m) * m + (c % m)
assert block_index(3, 2, 4) == 22                # Guided Practice 2.6(a)
assert all(block[block_index(r, c, 2)] == grid[r][c] for r in range(4) for c in range(4))
assert (448 // 14) ** 2 == 1024 and int(1024 * 0.5 ** 2) == 256
C = 1024
assert int(C / 0.5 ** 2) == 4 * C
assert (224 // 14) ** 2 // 4 == 64
t, protected = 577, 1
assert min(300, (t - protected) // 2) == 288

# Lesson 2.7: DeepStack does not lengthen the sequence; count mismatch
seq_before, seq_after = 2040, 2040
assert seq_before == seq_after and len([8, 16, 24]) == 3
assert 1152 - 1022 == 130
assert (336 // 14) ** 2 + 1 == 577 and 27 * 27 == 729
assert 48 * 48 == 2304 and (1088 // 16) * (1920 // 16) == 8160
print("all module 02 arithmetic checks passed")
```

## 07 Break / Incident Scenarios

### Incident 02.1 — Cheaper Requests, Worse Screenshots and Shifted Boxes After a Processor Migration

**Incident Symptoms:**
A team moves a Qwen2.5-VL screenshot assistant from a qwen-vl-utils preprocessing script to the built-in transformers processor, constructed directly in a new microservice. A tall-document path that uses an InternVL model is upgraded in the same release, and its caller now passes `max_num=12` instead of 6.
- GPU cost per Qwen request drops by about half, and dashboards still show "max_pixels 16384·28²" because that value is passed as a kwarg.
- Answers about small UI text get worse. Grounding clicks on high-resolution screens land off target.
- On the InternVL path, cost per tall receipt roughly triples.
- A canary that compares fp16 and bf16 encoders reports different answers on a few images.

**Diagnostic Protocol (Task):**
1. **Form Competing Hypotheses:**
   - the class-default cap (1280·28²) replaced the checkpoint's 16384·28², or the kwarg is ignored (CLM-016, CLM-027);
   - resize differences moved the coordinate frame (QwenLM/Qwen3-VL issue 1062);
   - double resizing from an upstream thumbnailer;
   - wrong patch order in a custom fast path (CLM-031);
   - an InternVL tie-break at `max_num=12` producing 13 views instead of 4 (CLM-012);
   - the thumbnail flag;
   - attention-backend numerical sensitivity (issue 39067);
   - a genuine traffic shift toward higher-resolution screens.
2. **Identify Missing Evidence:** processor class and version, loaded `size`/`max_pixels`, checkpoint revision, per-request `image_grid_thw`, original image sizes, InternVL `max_num`/`use_thumbnail` and view counts, attention backend and dtype per pod, and the coordinate post-processing code.
3. **Design Discriminating Measurements:**
   - replay 200 logged images through the old and new paths and compare `image_grid_thw` image by image (cap change: about 2.2× fewer tokens on 1080p);
   - recompute InternVL grids with `max_num` 6 and 12 and count views per receipt;
   - map one known UI element through both resizes and compare coordinates;
   - feed index tensors through the fast path to test patch order;
   - run one backend at fp32 as a reference.
4. **Rank Explanations:** order by which measurement first separates old from new. Do not blame model quality before the emitted grids match.
5. **Intervene:** load with `from_pretrained` at the pinned revision or set `size` explicitly, and assert `image_grid_thw` against the oracle from LAB A. Map coordinates with the same resize parameters used for the image. Set `max_num` and the thumbnail per traffic class from measured cost and quality. Pin the attention backend and dtype.
6. **Remeasure:** tokens per request, cost, small-text and grounding accuracy with bootstrap intervals on the old and new paths, InternVL views per receipt, and backend parity on the canary.

### LAYER 3: MASTERY / ASSESSMENT LAYER

## 08 Mastery Assessment

### Enterprise Transfer Problem — One Visual-Token Policy for Photos, Screenshots and Long Documents

Design the resolution policy for an assistant that receives phone photos, 1080p–4K screenshots with small text, and multi-page receipts and forms up to 1:6 aspect. The service has a fixed GPU budget, a TTFT target, and a grounding feature that returns click coordinates.

**Required Deliverables:**
1. model family choice (tiled versus native) with a justification tied to the traffic mix;
2. a visual-token oracle for the chosen processor, validated on 50 real images with zero unexplained mismatches;
3. pixel, tile and patch caps per traffic class, with a cost–accuracy curve from LAB B;
4. hand computation of one tile or slice choice including its tie-break, and one `smart_resize` result;
5. position-id construction for a two-image prompt and its position budget under the chosen scheme;
6. encoder attention cost at the largest admitted resolution, with the window and full-layer split;
7. verification of merge order and feature-layer export in source at pinned commits;
8. a coordinate-mapping test showing the grounding path uses the same resize parameters;
9. an incident diagnosis that separates budget, layout, position and feature loss.

## 09 Required Evidence & Rubric

### Required Artifact: Visual-Token Policy Sheet

Submit the oracle and its validation table, the loaded config values with revisions, cap choices with curves, the hand computations, position ids, the encoder cost estimate against measurement, the source trace, the coordinate test and the rollback plan.

### Rubric Dimensions

- **Mechanism:** *Insufficient* says "the model supports any resolution". *Competent* explains tiling, native resize, merging and positions. *Strong* links each symptom to budget, layout, position or feature loss.
- **Mathematics:** *Insufficient* uses $(\text{tiles}+1) \cdot N$. *Competent* computes unpad, tie-breaks and `smart_resize`. *Strong* derives counts and costs and matches them to emitted grids exactly.
- **Configuration:** *Insufficient* reads defaults from docs. *Competent* reads the loaded config. *Strong* asserts the emitted grid per request and pins processor, checkpoint and helper versions.
- **Cost and quality:** *Insufficient* raises resolution until answers look good. *Competent* measures tokens and accuracy. *Strong* sets caps per traffic class from curves with uncertainty and names the upscaling risk.
- **Source:** *Insufficient* trusts equations. *Competent* traces the processor. *Strong* traces merge order, window permutation, position ids and feature export, and notes where paper and code differ.
- **Operations:** *Insufficient* has no telemetry. *Competent* logs tokens. *Strong* logs grid, config revision and backend, and has a rollback.

## 10 Capability Traceability Matrix

| Capability | Taught | Practiced | Assessed | Evidence (artifact reviewers open) |
|---|---|---|---|---|
| AnyRes counting with unpad and newlines | 2.1 | 2.1 Guided Practice (a) portrait count, (b) processor table; LAB A | Mastery deliverables 2, 4 | LAB A oracle table for LLaVA-NeXT |
| Aspect search and slices | 2.2 | 2.2 Guided Practice (a) 1:3 grid, (b) `max_num` sweep; LAB A | Mastery deliverable 4; Incident 02.1 step 3 | LAB A InternVL/UHD rows with tie-break cases |
| Native resize and pixel cap | 2.3 | 2.3 Guided Practice (a) phone screenshot, (b) three loading paths; LABs A–B | Mastery deliverables 2–3; Incident 02.1 steps 1–5 | LAB B cost–accuracy curves and loading-path table |
| Multimodal positions | 2.4 | 2.4 Guided Practice (a) ids, (b) source lines; LAB E | Mastery deliverable 5 | LAB E position-id dumps |
| Encoder attention cost | 2.5 | 2.5 Guided Practice (a) 2016 px, (b) backend parity; LAB D | Mastery deliverable 6; Incident 02.1 step 3 | LAB D per-layer timing and parity table |
| Merge order and pixel shuffle | 2.6 | 2.6 Guided Practice (a) index, (b) numpy groups; LAB C | Mastery deliverable 7; Incident 02.1 step 3 | LAB C index-group printout and task deltas |
| Feature-layer export and DeepStack | 2.7 | 2.7 Guided Practice (a) SigLIP count, (b) config table; LAB E | Mastery deliverable 7 | LAB E layer ablation and feature/placeholder check |
| Pinned source trace | 2.1–2.7; §05 Production Source Trace | LABs A, C, D, E source reading | Mastery deliverable 7 | Trace of processors, merger, window index, rotary and DeepStack at pinned commits |

## 11 Exit Criteria & Module Wrap-Up

### Exit Criteria

A learner passes when they can predict the exact visual-token count of an image for a named tiled or native-resolution model and version, and identify the config value that governs it. They must also build its position ids, estimate encoder attention cost at the admitted resolution, verify merge order and feature export in pinned source, and set caps from measured cost and quality.

### Module Wrap-Up (Final Mental Model Reconstruction)

A VLM's view of an image is a resolution policy: a grid choice or resize under a cap, an encoder attention pattern, a merge, a position scheme and an exported layer. Each is a few lines of code and config that are versioned separately from the weights. Count the tokens yourself, compare with the emitted grid, and only then argue about model quality.

### Cost & Telemetry Hook

- [Lesson 22.1](../../advanced-ai-engineering/22-ai-economics/README.md): cost per image counts emitted visual tokens and encoder time at the admitted resolution, not image count.
- [Lesson 22.4](../../advanced-ai-engineering/22-ai-economics/README.md): a cap reduction counts as a saving only if accuracy per traffic class is re-measured.
- [Lesson 23.1](../../advanced-ai-engineering/23-observability-reliability/README.md) and [Lesson 23.6](../../advanced-ai-engineering/23-observability-reliability/README.md): emit per request the original size, resized size, grid (`image_grid_thw` or tile count), visual tokens, processor version, checkpoint revision, cap values and attention backend; alert on token-count distribution shifts after any deploy.

## 12 Competency Targets

```yaml
competency:
  sfia: 5
  bloom: Evaluate -> Create
  solo: Relational -> Extended Abstract
  dreyfus: Competent
```
