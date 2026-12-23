# Vision-Language Module 08 — Visual Grounding

## 00 Why This Module Exists

A grounding VLM answers "where?" with text. It writes a box or a point as a short run of tokens, and the caller turns those tokens back into pixels on the image the user sent.
- Every step of that round trip is a convention: which axis comes first, what range the numbers use, which image frame they refer to, how a continuous position became a token and how the token becomes a position again.
- When one convention is wrong, nothing fails loudly. The box is drawn, it is fluent, and it is in the wrong place: shrunk toward the top-left, transposed, or a quarter of a page to the right.
- Evaluation has its own conventions: an IoU threshold, a strict or non-strict comparison, a parser that turns unreadable output into a zero box, and AP, which needs scores most VLMs do not produce.

This module teaches one knowledge type in depth: **coordinates as tokens and how they are measured**. It goes from the token format, through quantization error and the inverse transform, to REC accuracy, IoU, COCO AP and why text boxes are fragile.

```mermaid
flowchart LR
    I["user image W x H"] --> P["processor: squash / letterbox / smart_resize"]
    P --> M["model frame W' x H'"]
    M --> V["VLM decoder"]
    V --> T["coordinate tokens: order, range, bins"]
    T --> D["parser + decoder rule"]
    D --> X["inverse transform"]
    X --> B["box in page pixels"]
    B --> E["evaluation: IoU, REC hit, AP or F1"]
```
- Legend: squash: resize to a fixed square without keeping aspect; letterbox: keep aspect and pad; smart_resize: Qwen's rule that rounds each side to a multiple of the patch-merge factor; REC: referring expression comprehension; AP: average precision.

*Notation note.*
- $W, H$ are the width and height of the user's image; $W', H'$ of the image the model actually saw.
- $u \in [0,1]$ is a normalized coordinate; $q$ is the integer the model emits; $B$ is the number of distinct coordinate values (bins).
- $s$ is a resize scale (model pixels per page pixel) and $p_x, p_y$ are padding offsets in model pixels.
- Boxes are $[x_1, y_1, x_2, y_2]$ (corners) unless a source says otherwise. COCO stores $[x, y, w, h]$; PaliGemma emits $y$ first.

Scope boundaries:
- The image preprocessing contract, patchify and fixed-resolution token counts belong to Vision-Language Module 01; tiling, AnyRes, native-resolution packing and 2D/M-RoPE belong to Vision-Language Module 02. This module uses their output frame as a given.
- Pixel budgets, legibility of small text, OCR pipelines, document layout and the Qwen processors' default pixel cap belong to Vision-Language Module 09.
- Object hallucination, CHAIR and POPE belong to Vision-Language Module 10; this module only covers the grounding-specific case of a box emitted for an absent target.
- Benchmark scoring contracts in general, confidence intervals and contamination belong to Vision-Language Module 11; chat templates and loss masks that carry coordinate text in training belong to Vision-Language Module 06.

**Research cutoff:** 2026-12-22.
- Papers were read in arXiv HTML; first-version months were checked through the arXiv export API on 2026-12-22. Venues are stated only where the arXiv comment or proceedings page confirms them.
- Source files were read at pinned commits of cocoapi, big_vision, transformers, Qwen3-VL, Rex-Omni and lmms-eval on 2026-12-22, and of pix2seq, unilm (Kosmos-2) and llama.cpp on 2026-12-23. Static reading only; nothing was executed.
- Items resolved on 2026-12-23 (CLM-032): the released Kosmos-2 grid is $P = 32$; COCO appeared at ECCV 2014; the original ReferItGame record (EMNLP 2014); the root cause and fix of llama.cpp issue #13694.

**Module Orientation**

- **Engineering problem:** make a grounding model's boxes land on the right pixels and report their quality with a metric whose rules are stated.
- **What you will do:**
  - read a model's coordinate contract from its paper and code, not from a blog post;
  - compute the error of each encoder/decoder rule and see why truncation biases boxes;
  - invert squash, letterbox and smart_resize frames exactly, per axis;
  - score REC with a declared hit rule and parser, and read RefCOCO scores against label noise;
  - compute IoU and GIoU and predict which boxes fail a threshold;
  - compute COCO AP by hand, see why it needs scores, and use P/R/F1 when there are none;
  - explain why coordinate text is fragile and what grounding tokens and regression heads change.
- **Environment:** Python 3.10+, NumPy, Pillow, `pycocotools`, and one open grounding VLM (for example a Qwen-VL, PaliGemma or Rex-Omni checkpoint) on one GPU, or recorded outputs for CPU-only work. The arithmetic check runs on CPU with the standard library. A REC split (RefCOCO family) and 50–100 of your own images with boxes.
- **Evidence rule:** separate source observations (**O**), derivations (**D**) and hypotheses that need measurement (**H**). Paper numbers are author-reported and scoped to their models and benchmarks.
- **If You Only Have One Week**: Lessons 8.1, 8.3 and 8.6. They cover the coordinate contract, the inverse transform and the score requirement behind AP; most production grounding failures are in one of those three.

## 01 Baseline Assumptions

- Vision-Language Module 01: resize, crop and normalize; patch size and token grid.
- Vision-Language Module 02: dynamic resolution and why the model frame differs from the user image.
- Core [Module 00](../../advanced-ai-engineering/00-scientific-ai-engineering/README.md): paired comparisons and the observation/derivation/hypothesis split.
- Core [Module 15](../../advanced-ai-engineering/15-evaluation-engineering/README.md): evaluation harness discipline and slicing.
- Mathematical prerequisites: affine maps (scale and translate), floor, round and truncation, rectangle areas, precision and recall, and sorting with ties.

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
  labs: 12h
  assessment: 3h
  source_trace: 2h
  total: 27.5h
```

Lesson instruction totals 420m (seven lessons at 60m); guided practice totals 210m (seven at 30m). LABs A–D total 12h (3h each). The 2h source-trace budget covers pix2seq, big_vision, transformers (PaliGemma and Kosmos-2 processors), qwen-vl-utils, Rex-Omni, lmms-eval and pycocotools together.

The learner must be able to write down and test a model's full coordinate contract, bound and explain its quantization error, invert every preprocessing frame exactly, score REC and detection outputs with declared rules, predict threshold fragility from box shape, and decide whether AP is meaningful for a model that emits no scores.

### LAYER 1: KNOWLEDGE / INSTRUCTIONAL LAYER

## 03 Knowledge Map

```mermaid
flowchart TD
    C["coordinate contract: order, range, frame, token form"] --> Q["quantization: encoder rule + decoder rule"]
    C --> F["frame: squash / letterbox / smart_resize"]
    Q --> INV["inverse transform to page pixels"]
    F --> INV
    INV --> IOU["IoU / GIoU per box"]
    IOU --> REC["REC: one box per expression, hit rule"]
    IOU --> AP["detection: score sort, greedy match, AP"]
    AP --> NOS["no scores: P / R / F1 over IoU thresholds"]
    C --> FR["fragility: per-token decoding, parser, absent target"]
    FR --> REC
    FR --> NOS
```
- Legend: GIoU: generalized IoU; P/R/F1: precision, recall and their harmonic mean.

Keep four loss boundaries separate:

1. **Contract loss:** the parser reads the wrong order, range or frame. The model may be right; every box is moved by the same rule.
2. **Representation loss:** quantization and rounding limit how close any emitted box can be. It is bounded and small, but biased for some rules.
3. **Localization loss:** the model points at the wrong place or the right object with a loose box. This is what the benchmark is meant to measure.
4. **Scoring loss:** the hit rule, threshold, parser fallback, label errors or a missing score change the number without any change in the boxes.

Name the boundary a symptom crosses before changing a model, a prompt or a threshold.

## 04 Lessons

### Lesson 8.1 — The Coordinate Contract: Order, Range, Frame and Token Form

**Engineering Question:** When a model writes a box, what exactly do its tokens mean, and how many different meanings are in common use?

**Concepts & Definitions:**
- **Coordinate contract:** four facts that must all be known to read a box: (1) order ($x$ first or $y$ first; corners or centre-size); (2) range (0–1, 0–100, 0–1000, 0–1023, pixels); (3) frame (original image, resized model input, padded input); (4) token form (dedicated location tokens or numerals written as text).
- **Location tokens:** vocabulary entries that each stand for one coordinate value. Pix2Seq introduced boxes as discretized coordinate tokens plus a class token (**O**, CLM-001). PaliGemma adds 1024 tokens `<loc0000>`–`<loc1023>` and orders a box `ymin, xmin, ymax, xmax` (**O**, CLM-005). Rex-Omni repurposes the last 1,000 vocabulary tokens of Qwen2.5-VL-3B as values 0–999 (**O**, CLM-012). Ferret and Florence-2 use 1,000 bins (**O**, CLM-004).
- **Corner-cell tokens:** Kosmos-2 divides the image into a $P \times P$ grid and uses one token per corner cell, so a box is `<box><loc1><loc2></box>`, two tokens instead of four (**O**, CLM-002). Released checkpoints use $P = 32$: 1,024 tokens `<patch_index_0000>`–`<patch_index_1023>`, index $= \text{row} \cdot 32 + \text{col}$, so a cell is 7 px at the 224 px input (**O**, CLM-032).
- **Numeric text coordinates:** numbers written with the ordinary tokenizer. Shikra writes $[x_{\min}, y_{\min}, x_{\max}, y_{\max}]$ normalized to $[0,1]$ with 3 decimals (**O**, CLM-003). Qwen2-VL writes `(x1,y1),(x2,y2)` between box markers, normalized within $[0, 1000)$ (**O**, CLM-007).
- **Point grounding:** a single $(x, y)$. Molmo writes `<point x= y=>` on a 0–100 scale; Molmo2 writes `<points coords=...>` on 0–1000 (**O**, CLM-011).

**Mechanism Explanation:**
- A model only learns the contract of its training data. There is no universal convention, and conventions change inside one model family:
  - Qwen2-VL: relative, $[0, 1000)$, $x$ first (**O**, CLM-007).
  - Qwen2.5-VL: absolute pixels of the **resized** input image (**O**, CLM-008).
  - Qwen3-VL: "Different from Qwen2.5-VL, we adopt a normalized coordinate system scaled to the range [0,1000]"; the cookbook outputs JSON keys `bbox_2d` and `point_2d`, $x$ first (**O**, CLM-009).
  - Molmo 0–100 to Molmo2 0–1000 (**O**, CLM-011).
- A checkpoint upgrade can therefore change the meaning of the same digits. The open issue QwenLM/Qwen3-VL#1623 asks whether Qwen2.5-VL training labels must be rescaled for Qwen3-VL (**O**, CLM-008). The answer depends on the contract, not on the model name.
- Token form is a design choice with evidence on both sides. Shikra's toy 7B comparison found numerals at least as good as added vocabulary tokens (RefCOCOg val 75.69 vs 72.81, author-reported) (**O**, CLM-003), and Molmo found 1000 special point tokens "substantially worse" than plain text (**O**, CLM-011). PaliGemma, Florence-2 and Rex-Omni nonetheless use special tokens. Treat it as workload-dependent (§05).
- Token count per box differs by format: two location tokens for Kosmos-2, four for PaliGemma and Rex-Omni, and about 9 tokens for a text box according to ChatRex (**O**, CLM-024). That count matters for decoding cost and error compounding (Lesson 8.7).

**Quantitative Model / Derivation:**

$$
x_{\text{page}} = g_x\!\left(\text{dec}(q_x)\right), \qquad \text{dec}: \{0,\dots,B-1\} \to [0,1] \text{ or pixels}, \qquad g_x: \text{model frame} \to \text{page frame}
$$

where:
- $q_x$ is the emitted integer (location token index, or the parsed numeral);
- $\text{dec}$ is the model's decoder rule (Lesson 8.2);
- $g_x$ is the inverse of the processor's geometric transform (Lesson 8.3);
- the same holds for $y$ with its own decoder slot and $g_y$.

Step by step:
1. Parse: find the box markers and extract the integers in the order the model writes them.
2. Reorder to your internal convention (for PaliGemma, swap $y$-first to $x$-first).
3. Decode each integer to a normalized or model-frame value with the model's own rule.
4. Map to page pixels with the per-axis inverse transform.
5. Validate: $x_2 > x_1$, $y_2 > y_1$, inside the image; count failures separately.

**Break cases:**
- PaliGemma output read as $x$-first: every box transposed; on square crops of square objects this hides.
- A Qwen3-VL parser kept for a Qwen2.5-VL checkpoint (or the reverse): every box scaled by $W'/1000$ on one model and by $1000/W'$ on the other.
- Molmo 0–100 points read with a Molmo2 0–1000 parser: every point collapses into the top-left tenth of the image.
- A fine-tune whose labels use one family's contract on a checkpoint trained with another.

**Worked Example (one object, five contracts):** a 1000 × 1000 image with a box from $(400, 300)$ to $(600, 400)$ in page pixels.
- Shikra-style text: `[0.400, 0.300, 0.600, 0.400]`.
- Qwen2-VL / Qwen3-VL style: `(400,300),(600,400)` on 0–1000 (identical numbers only because $W = H = 1000$).
- PaliGemma: `<loc0307><loc0409><loc0409><loc0614>`, $y$ first, values $\text{round}(u \cdot 1023)$ (0.3 → 307, 0.4 → 409, 0.6 → 614).
- Rex-Omni: `<399><299><599><399>`, $x$ first, values $\lfloor u \cdot 999 \rfloor$.
- Same box, four strings, and only two of them share any digits. A parser that "looks for four integers" accepts all of them and is right for at most one.

**Knowledge Check:** Which of the four contract facts changed between Qwen2-VL and Qwen2.5-VL, and which changed back in Qwen3-VL? Why can a PaliGemma order bug go unnoticed on a test set of centred square objects?

**Guided Practice:** (a) Write the PaliGemma and Rex-Omni strings for the box $(100, 50)$–$(900, 950)$ on a 1000 × 1000 image. (b) For three checkpoints you might deploy, fill in a four-row contract table (order, range, frame, token form) with a source link per row; mark any row you could not confirm in code or paper.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) PaliGemma $y$ first: $0.05 \cdot 1023 = 51.15 \to 51$, $0.1 \cdot 1023 = 102.3 \to 102$, $0.95 \cdot 1023 = 971.85 \to 972$, $0.9 \cdot 1023 = 920.7 \to 921$: `<loc0051><loc0102><loc0972><loc0921>`. Rex-Omni $x$ first: $\lfloor 99.9 \rfloor = 99$, $\lfloor 49.95 \rfloor = 49$, $\lfloor 899.1 \rfloor = 899$, $\lfloor 949.05 \rfloor = 949$: `<99><49><899><949>`.
  - (b) A table with a primary source per cell and explicit unknowns.
- *Common Failure*: Copying the contract from a different checkpoint of the same family.
- *Diagnostic Hint*: Render the parsed box on a non-square image with an asymmetric object; transposition and scale errors become obvious.
- *Concept to Revisit*: Coordinate contract; coordinate frame.

**Learning Outcome:** State a checkpoint's coordinate contract from primary sources and parse its output into page pixels.

*(Effort: 60m instruction, 30m practice)*

### Lesson 8.2 — Quantization: Encoder Rule, Decoder Rule and Their Error

**Engineering Question:** How much error does turning a coordinate into one of $B$ integers add, and why do two models with the same bin count have different errors?

**Concepts & Definitions:**
- **Endpoint rounding:** encode $q = \text{round}(u (B-1))$, decode $\hat u = q/(B-1)$. The end tokens map exactly onto 0 and 1. The PaliGemma data pipeline encodes `tf.round(bbox * 1023)` clipped to [0, 1023], and the evaluator decodes `tokens[:, :4] / 1023` (**O**, CLM-006). Pix2Seq's released code does the same with `tf.round(coordinates * (bins - 1))` and `/ (bins - 1)` (**O**, CLM-001).
- **Truncation:** encode $q = \lfloor u (B-1) \rfloor$, decode $\hat u = q/(B-1)$. Rex-Omni's fine-tuning code uses `int(x0_norm * 999)` and its parser `(x0_bin / 999.0) * w` (**O**, CLM-012). The Pix2Seq paper's pseudocode (Appendix A, Algorithms 1–2) also writes `int(x * (bins - 1))`, but the official repository rounds instead (**O**, CLM-001). The paper and the code disagree, and only the code made the training labels.
- **Bin-centre decoding:** encode $q = \min(B-1, \lfloor uB \rfloor)$, decode $\hat u = (q + 0.5)/B$. The Kosmos-2 paper decodes a location token to the centre of its cell. Its released code (unilm and transformers) encodes the top-left cell as $\lfloor uP \rfloor$ and the bottom-right as $\lceil uP - 1 \rceil$. It decodes to cell centres only when the two corner cells differ in both row and column. If they share a row or a column, it returns the outer cell edges instead, from the top-left of the first cell to the bottom-right of the second (**O**, CLM-002).
- **Bias:** the mean signed error. Truncation never decodes above the true value, so its errors all point toward the origin (top-left in image coordinates).

**Mechanism Explanation:**
- Bin count sets the grid spacing; the encoder/decoder pair sets where on that grid each value lands.
- Endpoint rounding and bin-centre decoding both have symmetric error of half a step. Truncation has one-sided error of up to a full step, with mean half a step toward zero.
- For a box, truncation moves both corners toward the top-left by the same expected amount: on average the box shifts, its size does not.
- The old version of this module taught a single "floor plus bin centre" rule. Real stacks differ: PaliGemma and the released Pix2Seq code round at both ends, Rex-Omni truncates (as does the Pix2Seq paper's pseudocode), and Kosmos-2 decodes to centres except when the corner cells share a row or column, where it uses outer cell edges. Read the encoder that made the training labels and the decoder in the parser; a "decoder-only" comparison misses half the error.
- How many bins are enough depends on the image size the model sees. Pix2Seq found about 500 bins sufficient at a 640 px longest side, about 1.3 px per bin, and used 2000 bins for from-scratch COCO and 1000 for Objects365 pretraining (**O**, CLM-001).

**Quantitative Model / Derivation:**

$$
\text{round: } |u - \hat u| \le \frac{1}{2(B-1)}, \qquad \text{trunc: } 0 \le u - \hat u < \frac{1}{B-1}, \;\; \mathbb{E}[u - \hat u] \approx \frac{1}{2(B-1)}, \qquad \text{centre: } |u - \hat u| \le \frac{1}{2B}
$$

$$
e_{\text{px}} = S \cdot |u - \hat u|
$$

where:
- $u \in [0, 1]$ is the true normalized coordinate and $\hat u$ the decoded one;
- $B$ is the number of distinct integer values ($B-1$ steps between 0 and 1 for the endpoint rules);
- $S$ is the axis length in pixels of the frame in which $u$ was normalized;
- the expectation assumes $u$ is spread uniformly within each step.

Step by step:
1. Endpoint rounding: the decoded grid is $\{0, \frac{1}{B-1}, \dots, 1\}$; rounding picks the nearest grid point, at most half a step away.
2. Truncation: same grid, but always the grid point at or below $u$; the gap is in $[0, \text{step})$, mean half a step.
3. Bin centre: $B$ cells of width $1/B$; the centre is at most half a cell from any point in the cell.
4. Multiply by $S$ to get pixels (**D**, CLM-013).

**Break cases:**
- Decoding Rex-Omni tokens with $/1000$ instead of $/999$: token 999 becomes 0.999 instead of 1.0, 3.0 px short on a 3000 px axis, and a slight shrink of every box.
- Decoding PaliGemma tokens with a bin-centre rule: at most 1.46 px difference on 3000 px. Small, but it is a contract violation that hides a larger one if the code is copied to a truncating model.
- Using a truncating decoder for measurement and blaming the model for a top-left bias.
- Training labels quantized by one rule and outputs decoded by another during evaluation of a fine-tune.

**Worked Example (3000 px axis, brute force over 100,001 values):**

| rule | encoder | decoder | worst error | closed form |
|---|---|---|---|---|
| Rex-Omni (and Pix2Seq paper pseudocode), $B=1000$ | $\lfloor u \cdot 999 \rfloor$ | $q/999$ | 3.003 px | $W/999$ |
| PaliGemma, $B=1024$ | $\text{round}(u \cdot 1023)$ | $q/1023$ | 1.466 px | $W/2046$ |
| bin centre, $B=1024$ | $\lfloor u \cdot 1024 \rfloor$ | $(q+0.5)/1024$ | 1.465 px | $W/2048$ |

- The truncating rule's mean signed error is −1.50 px: every corner is on average 1.5 px up and left (**D**, CLM-013).
- The image centre $u = 0.5$: PaliGemma emits `<loc0512>` ($511.5$ rounds half-to-even to 512), decoded 0.50049; Rex-Omni emits 499, decoded 0.4995.
- Pix2Seq's 640 px / 500 bins = 1.28 px per step; 1000 bins at 640 px gives 0.64 px (**D**, CLM-013). Its released code rounds, so its worst error is half a step (0.32 px at 1000 bins), not the full step the paper's pseudocode would give.
- Kosmos-2, $P = 32$ at 224 px (7 px cells): a box $(40, 60)$–$(100, 130)$ gets corner cells $(5, 8)$ and $(14, 18)$. Row and column both differ, so it decodes to centres, $(38.5, 59.5)$–$(101.5, 129.5)$. A thin box $(40, 58)$–$(100, 62)$ has both corners in row 8. A centre decode would give zero height, so the code returns edges, $(35, 56)$–$(105, 63)$: a 7 px tall box around a 4 px line (**D**, CLM-013).
- Result: quantization is a few pixels at most. Contract and frame errors (Lesson 8.3) are tens to hundreds of pixels.

**Knowledge Check:** Two models both use about 1000 integer values. Why does one have twice the worst-case error of the other? In which direction does a truncating model's box drift, and does its size change on average?

**Guided Practice:** (a) Compute the worst-case and mean error of each rule on a 1176 px axis. (b) Take 1,000 random boxes on a 1000 × 1500 image, encode and decode them with each rule, and plot the signed error of $x_1$ and $x_2$.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) Truncation $1176/999 \approx 1.18$ px worst, mean −0.59 px; rounding $1176/2046 \approx 0.57$ px; centre $1176/2048 \approx 0.57$ px.
  - (b) Rounding and centre errors symmetric about 0; truncation errors all ≤ 0 with mean near minus half a step.
- *Common Failure*: Reporting the bin width as the error and ignoring the decoder's offset.
- *Diagnostic Hint*: A histogram of signed corner errors that is not centred at 0 means a one-sided encoder or decoder.
- *Concept to Revisit*: Endpoint rounding; truncation.

**Learning Outcome:** Derive and measure the quantization error and bias of a model's encoder/decoder pair from its code.

*(Effort: 60m instruction, 30m practice)*

### Lesson 8.3 — The Inverse Transform: Squash, Letterbox and smart_resize Frames

**Engineering Question:** In which image frame do the model's coordinates live, and what exact map takes them back to the user's pixels?

**Concepts & Definitions:**
- **Model frame:** the pixel grid the vision encoder saw, $W' \times H'$, after the processor's resize, pad or crop.
- **Square squash:** resize to a fixed square ignoring aspect ratio, with no padding. PaliGemma always resizes to 224, 448 or 896 square (**O**, CLM-005). Normalized outputs then map straight to the page: $x = u_x W$, $y = u_y H$.
- **Letterbox:** scale the long side to the target and pad the short side. The inverse must subtract the pad before dividing by the scale.
- **smart_resize frame:** qwen-vl-utils rounds each side to a multiple of `factor` (28 by default, $14 \times 2$) and, over `max_pixels`, divides both sides by $\beta = \sqrt{HW/\text{max\_pixels}}$ and floors to the factor; Python `round` is ties-to-even (**O**, CLM-010). The two axes generally get different scales.
- **Per-axis inverse:** $x_{\text{page}} = x' \cdot W/W'$ and $y_{\text{page}} = y' \cdot H/H'$, never one scale for both unless the processor guarantees it.

**Mechanism Explanation:**
- A normalized contract (0–1, 0–1000) is invariant to scaling: $u$ is the same fraction of the page as of the model frame, so $x = u W$ is exact under squash and smart_resize. It is not invariant to padding.
- An absolute-pixel contract (Qwen2.5-VL) is tied to $W' \times H'$. Issue QwenLM/Qwen3-VL#866 confirms Qwen2.5-VL uses absolute coordinates in the resized image (**O**, CLM-008). Reading them as page pixels shrinks every box toward the top-left by $W'/W$ and $H'/H$.
- That is exactly what a user report describes: with `max_pixels = 1003520`, boxes were "silently shrunk toward the top-left by the resize ratio", with no exception (**O**, CLM-028).
- Runtime ports reimplement the model, and not every box error there is a frame error. In llama.cpp#13694, Qwen2.5-VL boxes were reported "extremely inaccurate", and a commenter saw $x$ distortion jumping in about 28 px steps (**O**, CLM-028). The cause that was fixed was in the decoder: the KV-cache causal mask was built from a single position, but M-RoPE $(t, x, y)$ positions do not strictly increase after an image. PR #16825 stored the M-RoPE positions in the KV cells (merged as `e3af5563`), and that closed the issue (**O**, CLM-032). That fix is not shown to explain the 28 px steps. Image sizing was handled in separate follow-up work (issue #16842). So #13694 is not evidence of a smart_resize port error. In lablup/mlxcel#3463, Rust's ties-away `round` against Python's ties-to-even produced a grid one row or column larger (**O**, CLM-028).
- The cookbook's own plotting code converts Qwen3-VL output with `int(bbox_2d[0] / 1000 * width)` (**O**, CLM-009). `int` truncates; for measurement, keep floats.

**Quantitative Model / Derivation:**

$$
\text{squash: } x = u_x W, \;\; y = u_y H \qquad
\text{letterbox: } s = \min\!\Big(\frac{S}{W}, \frac{S}{H}\Big), \;\; p_x = \Big\lfloor \frac{S - \text{round}(W s)}{2} \Big\rfloor, \;\; x = \frac{x' - p_x}{s}
$$

$$
\text{smart\_resize (absolute): } x = x' \frac{W}{W'}, \;\; y = y' \frac{H}{H'} \qquad
\text{normalized 0--1000: } x = \frac{x_{1000}}{1000} W, \;\; y = \frac{y_{1000}}{1000} H
$$

where:
- $S$ is the square side of a letterboxing model's input;
- $x'$ is a coordinate in the padded or resized model frame;
- $W', H'$ come from re-running the processor's own rule on $W, H$ (log them per request);
- the $y$ letterbox case is the same with $p_y$ and $H$.

Step by step:
1. Re-derive $W', H'$ (and $s, p_x, p_y$ if letterboxed) from the processor code at the pinned commit.
2. Decode tokens to model-frame values (Lesson 8.2).
3. Subtract padding, then divide by the per-axis scale.
4. Clip to $[0, W] \times [0, H]$ and log any clipping.
5. Round-trip a synthetic box through forward and inverse before trusting the code.

**Break cases:**
- Padding forgotten in a letterbox inverse: a constant offset on the padded axis plus a scale error.
- Absolute coordinates read in the original frame: shrink toward the top-left proportional to $W'/W$.
- One scale used for both axes after smart_resize: a small vertical stretch error that grows with position.
- A port that rounds sides differently from the reference processor: errors that jump in factor-sized steps.
- EXIF orientation applied in one place and not another: boxes rotated by 90°.

**Worked Example (letterbox):** a portrait page 1000 × 1500 letterboxed into 1024 × 1024; the model returns $x' = 512$.
- $s = 1024/1500 = 0.68267$; resized width $\text{round}(682.67) = 683$; $p_x = \lfloor 341/2 \rfloor = 170$.
- Correct: $(512 - 170)/0.68267 = 500.98$ px. Pad forgotten: $512/0.68267 = 750.0$ px, a 249 px error (**D**, CLM-014).
- For PaliGemma the same page is squashed, so a decoded $u_x = 0.25$ is simply $250$ px and $u_y = 0.25$ is $375$ px (**D**, CLM-014).

**Worked Example (smart_resize frame):** a 1654 × 2339 (W × H) page, factor 28, `max_pixels` $= 1280 \cdot 28^2 = 1{,}003{,}520$ (the value in the issue above, used here as an example).
- Rounded sides 2352 × 1652 exceed the cap; $\beta = \sqrt{2339 \cdot 1654 / 1{,}003{,}520} = 1.9635$.
- $H' = \lfloor 2339/1.9635/28 \rfloor \cdot 28 = 1176$, $W' = \lfloor 1654/1.9635/28 \rfloor \cdot 28 = 840$; the grid is $42 \times 30$ merged cells.
- A Qwen2.5-style $x' = 600$ is page $x = 600 \cdot 1654/840 = 1181.4$. Using 600 directly is off by 581 px; reading it with a Qwen3-style 0–1000 parser gives $992.4$, 189 px off.
- Per-axis scales differ: $y' = 1000$ is page $1988.9$, but with the $x$ scale it would be $1969.0$, a 19.9 px error (**D**, CLM-015).

**Knowledge Check:** Why is a 0–1000 normalized contract immune to the smart_resize scale but not to letterbox padding? A runtime shows box errors that are zero near the left edge and grow to the right in steps of about 28 px; which part of the frame computation do you inspect first?

**Guided Practice:** (a) For a 4032 × 3024 phone photo under the same smart_resize settings, compute $W', H'$ and the page position of an absolute $x' = 500$. (b) Write `forward(box_page) -> tokens` and `inverse(tokens) -> box_page` for squash, letterbox and smart_resize; round-trip 1,000 random boxes on portrait, landscape and square images and report the worst error per axis.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) $\beta = \sqrt{4032 \cdot 3024 / 1{,}003{,}520} \approx 3.486$; $W' = \lfloor 4032/3.486/28 \rfloor \cdot 28 = 41 \cdot 28 = 1148$, $H' = \lfloor 3024/3.486/28 \rfloor \cdot 28 = 30 \cdot 28 = 840$; $x = 500 \cdot 4032/1148 \approx 1756$ px. Recompute $\beta$ and both floors in code; do not trust hand rounding.
  - (b) Worst round-trip error within the Lesson 8.2 bound scaled by $W/W'$, on all three aspect ratios.
- *Common Failure*: Testing only square images, where padding is zero and per-axis scales are equal.
- *Diagnostic Hint*: Plot error against true position: constant offset means padding, error proportional to position means wrong scale, steps mean a different rounding or grid.
- *Concept to Revisit*: Model frame; per-axis inverse.

**Learning Outcome:** Implement and test an exact per-axis inverse transform for the frame a given processor produces.

*(Effort: 60m instruction, 30m practice)*

### Lesson 8.4 — Referring Expression Comprehension: Task, Hit Rule and the Benchmarks

**Engineering Question:** What does a RefCOCO accuracy number actually count, and which choices outside the model move it?

**Concepts & Definitions:**
- **Referring expression comprehension (REC):** given an image and an expression that names one object ("the man on the left in a red shirt"), return its box. One prediction per expression.
- **Hit rule:** Mao et al. count a hit when IoU with the ground-truth box **exceeds** 0.5 and average over expressions ("precision@1"), and introduce Google Refexp (RefCOCOg); Yu et al. count a true positive when "IOU is larger than 0.5" (**O**, CLM-016).
- **RefCOCO / RefCOCO+ splits:** testA contains images with multiple people, testB other objects; same-type distractors are what make an expression necessary (**O**, CLM-016). RefCOCO and RefCOCO+ were collected with ReferItGame (Kazemzadeh et al., EMNLP 2014, pp. 787–798; bibliographic record only, **O**, CLM-032).
- **Harness rule:** lmms-eval's `compute_accuracy` returns `iou >= threshold` (default 0.5) and reports IoU, ACC@0.1/0.3/0.5/0.7/0.9 and Center_ACC; it builds the ground truth as $[x/W, y/H, (x+w)/W, (y+h)/H]$ from COCO $[x, y, w, h]$ and prompts for floats between 0 and 1 (**O**, CLM-017).
- **Label noise:** Chen et al. manually checked val+test and report label error rates of 14% (RefCOCO), 24% (RefCOCO+) and 5% (RefCOCOg); cleaning raises accuracy by 1.57–3.08 points (author-reported) (**O**, CLM-018).

**Mechanism Explanation:**
- REC scores agreement with one annotated box at one threshold. The number depends on: threshold, strict or non-strict comparison, the frame and range of the ground truth, the parser, and label quality.
- `>` versus `>=` matters only for boxes at exactly 0.5, which are rare in continuous space but not in quantized, synthetic or integer-pixel boxes.
- The harness normalizes ground truth to 0–1 and parses one bracketed float list. A model that answers in its native 0–1000 or pixel contract parses, then scores IoU ≈ 0 against 0–1 boxes; an unparsed answer becomes `[0, 0, 0, 0]` (**O**, CLM-017). Lesson 8.7 covers this as a fragility.
- High scores are near saturation: Chen et al. cite CogVLM at 92.44 on RefCOCO (**O**, CLM-018). Newer benchmarks probe what RefCOCO misses: Ref-Adv argues classic expressions are short, have few distractors and are shortcut-solvable; GroundingME (1,005 samples) reports a best model at 45.1% and most models at 0% on its Rejection dimension, where the named object is absent (author-reported) (**O**, CLM-019).

**Quantitative Model / Derivation:**

$$
\text{Acc}_{\tau} = \frac{1}{N} \sum_{i=1}^{N} \mathbb{1}\big[\text{IoU}(\hat b_i, b_i) \;\triangleright\; \tau\big], \qquad \triangleright \in \{>, \ge\}
$$

where:
- $N$ is the number of expressions (not images);
- $\hat b_i$ is the parsed, decoded, inverse-transformed prediction and $b_i$ the labelled box, in the same frame and range;
- $\tau$ is the threshold (0.5 by convention) and $\triangleright$ the comparison the paper or harness uses;
- an invalid or unparsed $\hat b_i$ contributes 0 unless reported separately.

Step by step:
1. Convert both boxes to the same frame and range.
2. Compute IoU (Lesson 8.5).
3. Apply the comparison at $\tau$; record which comparison.
4. Average over expressions; report per split (testA, testB) and with invalid outputs counted separately.

**Break cases:**
- A paper number computed with `>` compared with a harness number using `>=`.
- Ground truth in 0–1 and predictions in 0–1000 or pixels: accuracy near 0 with every box drawn correctly.
- Reporting the mean of val, testA and testB instead of each split.
- Treating a 1–3 point gain on RefCOCO as meaningful when label error is 14–24% and cleaning alone moves scores 1.57–3.08 points.
- No absent-target cases: the benchmark cannot see a model that always draws a box.

**Worked Example (hit rule and frame):**
- Ground truth $(0, 0, 100, 100)$, prediction $(0, 0, 100, 50)$: IoU $= 5000/10000 = 0.5$ exactly. Under Mao/Yu (`> 0.5`) a miss; under lmms-eval (`>= 0.5`) a hit (**D**, CLM-021).
- A COCO box $[400, 300, 200, 100]$ on a 1000 × 1000 image becomes ground truth $[0.4, 0.3, 0.6, 0.4]$. A model that answers `[400, 300, 600, 400]` (its native 0–1000) parses, but the boxes do not overlap at all: IoU 0.

**Knowledge Check:** A model scores above 92% on RefCOCO, whose val+test labels are reported 14% wrong. What does that combination tell you about what the score measures? Why do testA and testB need separate numbers?

**Guided Practice:** (a) A 500-expression split has 6 predictions at IoU exactly 0.5 and 410 above it. Compute accuracy under `>` and `>=`. (b) Run one model through the lmms-eval RefCOCO bbox task at the pinned commit, log every raw output string, and count how many hit the `[0, 0, 0, 0]` fallback.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) `>`: $410/500 = 0.820$; `>=`: $416/500 = 0.832$.
  - (b) A table: raw outputs, parse status, IoU; fallback count reported next to accuracy.
- *Common Failure*: Comparing your harness number with a paper's table without matching comparison, threshold and split.
- *Diagnostic Hint*: Plot the IoU histogram. A spike at exactly 0 that matches the parse-failure count is a harness problem, not a model problem.
- *Concept to Revisit*: Hit rule; label noise.

**Learning Outcome:** Compute REC accuracy with a declared hit rule, frame and parser, and interpret RefCOCO-family scores against label noise and saturation.

*(Effort: 60m instruction, 30m practice)*

### Lesson 8.5 — IoU, GIoU and Why Thin Boxes Are Fragile

**Engineering Question:** For the same pixel error, why do some boxes pass the threshold and others fail, and what does IoU fail to tell you?

**Concepts & Definitions:**
- **Intersection over union:** $\text{IoU}(A, B) = |A \cap B| / |A \cup B|$ for axis-aligned boxes in one frame. COCO's `bbIou` takes $[x, y, w, h]$ and leaves IoU at 0 for any non-overlap (**O**, CLM-022).
- **Shift sensitivity:** for equal boxes of height $h$ shifted by $\delta$ vertically, IoU $= (h-\delta)/(h+\delta)$ (**D**, CLM-021).
- **GIoU:** $\text{GIoU} = \text{IoU} - |C \setminus (A \cup B)|/|C|$, with $C$ the smallest enclosing box. IoU is 0 for every disjoint pair and "does not reflect" how far apart they are; GIoU does, and $1 - \text{GIoU}$ is used as a loss (**O**, CLM-020).
- **Thin box:** a box whose short side is small compared with typical pixel error: text lines, UI elements, distant objects.

**Mechanism Explanation:**
- IoU is scale-free in the box, not in the error. A 10 px error is a large fraction of a 20 px line and a small fraction of a 600 px object.
- The 0.5 threshold breaks at $\delta > h/3$. A grounding model with a constant pixel error therefore looks much worse on documents and UI than on natural-image objects, with no change in skill.
- Aggregate REC accuracy hides this. A benchmark dominated by large objects can rise while accuracy on short boxes falls.
- IoU is a step function at 0 for misses. Two predictions 10 px and 300 px away score the same, so IoU cannot separate "almost" from "wrong object". GIoU, centre distance or a centre-in-box check (`Center_ACC` in lmms-eval, **O**, CLM-017) adds that signal.

**Quantitative Model / Derivation:**

$$
\text{IoU}(A,B) = \frac{|A \cap B|}{|A| + |B| - |A \cap B|}, \qquad |A \cap B| = \big[\min(x_2^A, x_2^B) - \max(x_1^A, x_1^B)\big]_+ \cdot \big[\min(y_2^A, y_2^B) - \max(y_1^A, y_1^B)\big]_+
$$

$$
\text{IoU}_{\text{shift}}(\delta) = \frac{h - \delta}{h + \delta} \;\; (0 \le \delta \le h), \qquad \text{IoU}_{\text{shift}} > 0.5 \iff \delta < \frac{h}{3}
$$

where:
- $[z]_+ = \max(0, z)$;
- $h$ is the box height (the axis of the shift) and $\delta$ the shift;
- both boxes have the same width, so width cancels.

Step by step:
1. Overlap height $h - \delta$; union height $h + \delta$ (equal widths cancel).
2. Set $(h-\delta)/(h+\delta) = 0.5$ and solve: $\delta = h/3$.
3. For a 2-D shift $(\delta_x, \delta_y)$ of a $w \times h$ box, overlap is $(w-\delta_x)(h-\delta_y)$ and union is $2wh$ minus that.

**Break cases:**
- IoU computed with one box in model frame and the other in page frame.
- Degenerate predictions ($x_2 \le x_1$): with clipped overlap they score 0, with an unclipped area formula they can score nonsense. Validate first.
- A single threshold for a mixed set of tall and thin boxes, reported as one number.
- Using IoU as a training signal for disjoint boxes: zero gradient.

**Worked Example (same 10 px error, three heights):** boxes 200 px wide, shifted down 10 px.

| height $h$ | IoU | passes 0.5? |
|---|---|---|
| 20 px | 0.333 | no |
| 60 px | 0.714 | yes |
| 600 px | 0.967 | yes |

- A 60 px text line shifted 40 px: $(60-40)/(60+40) = 0.20$; at $\delta = 20 = h/3$ it is exactly 0.5 (**D**, CLM-021).
- GIoU: 10 px squares $(0,0,10,10)$ and $(20,0,30,10)$ have IoU 0 and GIoU $0 - 100/300 = -0.333$; moving the second to $(40,0,50,10)$ keeps IoU 0 and gives GIoU $-300/500 = -0.6$ (**D**, CLM-021).

Hypothesis for LAB C: on a fixed REC set with a correct inverse transform, accuracy at IoU 0.5 falls with box height while median pixel error varies much less (**H**, CLM-029).

**Knowledge Check:** Why can a model's aggregate REC accuracy rise while its accuracy on short boxes falls? Two wrong predictions both have IoU 0 with the target; how would you tell which is the near miss?

**Guided Practice:** (a) For a 40 px tall, 300 px wide box, find the largest vertical shift that still passes 0.5 and 0.75. (b) Inject 5, 10 and 20 px shifts into ground-truth boxes from your data set and report accuracy by height slice (<50, 50–200, >200 px).

**Feedback Contract:**
- *Expected Evidence*:
  - (a) 0.5: $\delta < 40/3 = 13.3$ px; 0.75: $(40-\delta)/(40+\delta) > 0.75 \Rightarrow \delta < 40/7 = 5.7$ px.
  - (b) A table where the short slice loses far more accuracy than the tall slice at the same shift, matching the formula.
- *Common Failure*: Reporting one aggregate number per model.
- *Diagnostic Hint*: Plot IoU against box height at fixed injected error; a curve that follows $(h-\delta)/(h+\delta)$ confirms geometry, departures point at the model.
- *Concept to Revisit*: IoU; thin box.

**Learning Outcome:** Compute IoU and GIoU, predict threshold fragility from box shape, and report grounding accuracy by size slice.

*(Effort: 60m instruction, 30m practice)*

### Lesson 8.6 — Detection-Style Evaluation: COCO AP, Scores and the P/R/F1 Substitute

**Engineering Question:** When a VLM returns many boxes for "find every forklift", how do you score it, and why is AP not always available?

**Concepts & Definitions:**
- **COCO AP:** at pycocotools commit `8c9bcc3`, `setDetParams` sets IoU thresholds `np.linspace(.5, 0.95, 10)`, 101 recall thresholds from 0 to 1, `maxDets = [1, 10, 100]` and area cuts at $32^2$ and $96^2$ (**O**, CLM-022).
- **Score ordering:** `evaluateImg` sorts detections with `np.argsort([-d['score'] for d in dt], kind='mergesort')` and matches greedily, one detection per ground truth unless crowd (**O**, CLM-022). Mergesort is stable: with equal scores, input order decides.
- **Crowd IoU:** `bbIou` uses `u = crowd ? da : da+ga-i`, so for a crowd region IoU is intersection over the detection's own area (**O**, CLM-022).
- **Score-free outputs:** Rex-Omni states that multimodal models "often lack reliable confidence estimation, rendering AP unsuitable" and reports recall, precision and F1 averaged over IoU 0.5:0.95 (**O**, CLM-012). ChatRex also notes AP is hard to compute without per-box confidence (**O**, CLM-024).
- **Grounding confidence:** Shalam et al. report token log-probabilities "nearly uninformative" about grounding, 58–68% of emitted regions hallucinated on their four benchmarks, and an attention-based score raising an 8B model's COCO AP from 20.4 to 37.0 (author-reported) (**O**, CLM-027).

**Mechanism Explanation:**
- AP rewards ranking: correct boxes should come before wrong ones. It integrates precision over recall after sorting by score.
- A text-generating VLM writes boxes without scores. If you give them all the same score, the stable sort keeps emission order, so AP measures the order in which the model happened to list objects.
- P/R/F1 at a fixed IoU threshold, averaged over thresholds, do not depend on order. They need no score, but they also cannot trade precision for recall: one operating point per model.
- Recall is often the weak side for generative detection: ChatRex reports Qwen2-VL-7B at 43.9 recall at IoU 0.5 on COCO (author-reported) (**O**, CLM-024).

```mermaid
sequenceDiagram
    participant D as "detections (box, score)"
    participant S as "stable sort by -score"
    participant M as "greedy matcher per IoU threshold"
    participant A as "accumulate: precision envelope, 101 recall points"
    D->>S: "ties keep input order"
    S->>M: "highest score first"
    M->>A: "TP / FP flags, matched GT once"
    A-->>D: "AP per threshold, mean over 10"
```

**Quantitative Model / Derivation:**

$$
P_k = \frac{\text{TP}_k}{k}, \quad R_k = \frac{\text{TP}_k}{G}, \quad \tilde P(r) = \max_{k:\,R_k \ge r} P_k, \quad \text{AP}_\tau = \frac{1}{101}\sum_{r \in \{0, 0.01, \dots, 1\}} \tilde P(r), \quad \text{AP} = \frac{1}{10}\sum_{\tau} \text{AP}_\tau
$$

$$
F1_\tau = \frac{2 P_\tau R_\tau}{P_\tau + R_\tau}
$$

where:
- $k$ indexes detections in score order and $\text{TP}_k$ counts true positives among the first $k$ at threshold $\tau$;
- $G$ is the number of (non-crowd) ground truths;
- $\tilde P(r)$ is the precision envelope (0 if recall $r$ is never reached);
- $\tau \in \{0.50, 0.55, \dots, 0.95\}$;
- $P_\tau, R_\tau$ in F1 are computed over the full, unranked detection set.

Step by step:
1. Sort detections by score (stable).
2. For each threshold, match greedily: each detection takes the best unmatched ground truth with IoU at least $\tau$.
3. Compute cumulative precision and recall; make precision non-increasing from the right.
4. Read the envelope at 101 recall points and average; then average over thresholds.
5. Without scores, report $P_\tau$, $R_\tau$, $F1_\tau$ per threshold and their means instead.

**Break cases:**
- Constant scores fed to pycocotools: AP depends on output order; shuffle the list and AP changes.
- Log-probabilities used as scores without checking that they rank correct boxes higher.
- Area slices (small/medium/large) silently empty for a VLM test set of large objects.
- Crowd regions in the ground truth: a small detection inside a crowd box gets IoU 1.0 against it.
- Comparing a VLM's F1 with a detector's AP.

**Worked Example (3 ground truths, 4 detections: 3 correct, 1 false, IoU 0.5 only):**

| order | precision sequence | envelope | AP@0.5 |
|---|---|---|---|
| TP, FP, TP, TP | 1, 0.5, 0.667, 0.75 | 1, 0.75, 0.75, 0.75 | $(34 + 67 \cdot 0.75)/101 = 0.834$ |
| FP, TP, TP, TP | 0, 0.5, 0.667, 0.75 | 0.75 everywhere | 0.750 |
| TP, TP, TP, FP | 1, 1, 1, 0.75 | 1, 1, 1, 0.75 | 1.000 |

- Same boxes, AP from 0.75 to 1.0. Precision 0.75, recall 1.0 and F1 0.857 are identical in every row (**D**, CLM-023).
- A ground truth $(0,0,100,100)$ and a prediction shifted by $(5, 5)$: IoU 0.822, which passes thresholds 0.50–0.80, 7 of 10 (**D**, CLM-021). A box that is "correct at 0.5" earns only 70% of the threshold credit in AP@[.5:.95].
- Crowd: a $50 \times 50$ detection inside a $100 \times 100$ crowd region has ordinary IoU 0.25 and crowd IoU 1.0 (**D**, CLM-023).

Hypothesis for LAB D: ranking a VLM's boxes by mean coordinate-token log-probability gives AP close to random ordering, while a verifier or attention score raises it; F1 is unchanged by any ordering (**H**, CLM-030).

**Knowledge Check:** Why does a stable sort make AP depend on emission order when all scores are equal? What does F1 give up compared with AP, and when is that acceptable?

**Guided Practice:** (a) For 4 ground truths and detections in order TP, TP, FP, FP, TP, compute AP@0.5 with the 101-point rule and F1. (b) Run pycocotools on one VLM's boxes with constant scores, then with 20 random permutations of the list, and report the AP spread.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) Precision 1, 1, 0.667, 0.5, 0.6; recall 0.25, 0.5, 0.5, 0.5, 0.75; envelope 1, 1, 0.667, 0.6, 0.6; AP@0.5 $= (51 \cdot 1 + 25 \cdot 0.6)/101 = 0.653$ (recall points above 0.75 get 0); $P = 0.6$, $R = 0.75$, F1 $= 0.667$.
  - (b) An AP range across permutations; F1 constant.
- *Common Failure*: Reporting AP for a score-free model without saying where the scores came from.
- *Diagnostic Hint*: If AP changes when you shuffle detections with equal scores, the scores carry no information.
- *Concept to Revisit*: Score ordering; precision envelope.

**Learning Outcome:** Compute COCO AP and P/R/F1 by hand and with pycocotools, and decide which is meaningful for a given model's outputs.

*(Effort: 60m instruction, 30m practice)*

### Lesson 8.7 — Why Text Boxes Are Fragile: Decoding, Parsing, Absent Targets and Alternatives

**Engineering Question:** Beyond geometry, what makes boxes written as text break, and what do newer designs change?

**Concepts & Definitions:**
- **Per-coordinate decoding:** each coordinate is produced at its own decoding step. Across 15 models, Zeng et al. find each coordinate fixed while it is written (a median 93% of an edge's movement happens only during its own steps) and retrieved from vision-encoder position information rather than LM position ids (author-reported) (**O**, CLM-025).
- **Cascading errors:** ChatRex describes a text box as about 9 tokens whose errors cascade (**O**, CLM-024).
- **Parser contract:** the grammar a parser accepts and what it does otherwise. lmms-eval's `parse_float_sequence_within` matches only `[a, b, c, d]` and otherwise returns `[0, 0, 0, 0]`; `compute_iou` does not check $x_2 > x_1$ (**O**, CLM-017). big_vision treats a PaliGemma box as valid only if $y_2 > y_1$ and $x_2 > x_1$ (**O**, CLM-006).
- **Invalid-output rate:** the fraction of answers that fail to parse or are degenerate. Report it separately from IoU.
- **Absent target / rejection:** an expression whose object is not in the image. GroundingME reports most models at 0% on this dimension (author-reported) (**O**, CLM-019).
- **Grounding tokens and regression heads:** MolmoPoint replaces coordinate text with `<PATCH>/<SUBPATCH>/<LOCATION>` tokens that select visual tokens, so there is no coordinate system to learn and fewer output tokens; Jag predicts a continuous box with a regression head in one forward pass (author-reported) (**O**, CLM-026).

**Mechanism Explanation:**
- A text box is a short program the parser must execute. Every token is a chance to break it: a wrong digit, a missing bracket, a reversed corner, a different range.
- Errors are local in time: if each coordinate is looked up at its own step (CLM-025), an early wrong digit does not "pull" later coordinates back; the corner is just wrong.
- Multi-object answers multiply this: tens of objects mean hundreds of coordinate tokens, and a single bad token ends or corrupts a box.
- The parser converts format errors into scored errors. A fallback zero box adds a miss; a rescaled range adds a miss; neither shows up as "invalid" unless logged.
- The model always has an answer. Without rejection training and a rejection slice, an absent target still gets a confident-looking box, and nothing in the token stream marks it (CLM-027 reports log-probs carry little grounding information).
- Grounding tokens remove the numeric contract: the output names a visual token, so frame and range errors in the text disappear, but the caller must still map a patch back to pixels through the same frame (Lesson 8.3).

**Quantitative Model / Derivation:**

$$
\text{Acc}_{\text{reported}} = (1 - \iota)\,\text{Acc}_{\text{valid}}, \qquad P(\text{box intact}) = p^{\,n} \;\; \text{(toy, independent tokens)}
$$

where:
- $\iota$ is the invalid-output rate, counted as misses;
- $\text{Acc}_{\text{valid}}$ is accuracy on outputs that parsed into valid boxes;
- $p$ is the per-token probability of a correct token and $n$ the number of coordinate tokens per box;
- the independence assumption is a toy; cascading errors make the real rate worse.

Step by step:
1. Split outputs into valid and invalid with explicit categories (no match, wrong range, degenerate box).
2. Report $\iota$ and $\text{Acc}_{\text{valid}}$ next to $\text{Acc}_{\text{reported}}$.
3. Compare models on both; a ranking that flips means format compliance, not localization, decides it.
4. For multi-object outputs, multiply $n$ by the object count to see why long answers degrade.

**Break cases:**
- A model that answers in its native contract evaluated with a prompt that asks for 0–1 floats: format drift scored as localization error.
- A prompt change that moves invalid rate by a few points, read as a model improvement.
- Reversed corners passed to an IoU function that does not validate.
- A REC test set with no absent-target items deployed to a product where users often name things that are not there.
- Long multi-object answers truncated by a generation limit: the last boxes are cut mid-number and silently dropped.

**Worked Example (invalid rate and token count, synthetic):**
- Model A: $\text{Acc}_{\text{valid}} = 0.90$, $\iota = 8\%$ → reported $0.828$. Model B: $\text{Acc}_{\text{valid}} = 0.86$, $\iota = 1\%$ → reported $0.851$. B "wins" on reported accuracy; A localizes better (**D**, CLM-023).
- Toy token model, $p = 0.99$: a 9-token text box is intact with probability $0.914$, a 4-token location-token box $0.961$, a 2-token corner-cell box $0.980$. A 20-object answer of 180 coordinate tokens contains at least one wrong token with probability $0.836$ (**D**, CLM-023).

Hypothesis for LAB B: invalid-output rates differ by several points across models in one harness and reorder models when counted as misses (**H**, CLM-031).

**Knowledge Check:** Why does reporting the invalid-output rate separately change model selection? What do grounding tokens remove from the contract, and what do they still require from the caller?

**Guided Practice:** (a) With $\iota_A = 5\%$, find the $\text{Acc}_{\text{valid}}$ model A needs to tie model B above. (b) Write a strict parser for one model's grammar that labels every failure category; run it on 500 outputs and report the category counts.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) $0.95\,a = 0.8514 \Rightarrow a = 0.8962$.
  - (b) A category table that sums to the total; examples of each failure kept for review.
- *Common Failure*: A permissive regex that "fixes" outputs (for example by rescaling) and hides contract drift.
- *Diagnostic Hint*: Diff raw outputs between a passing and failing run before reading any metric.
- *Concept to Revisit*: Parser contract; per-coordinate decoding.

**Learning Outcome:** Separate format, contract and localization failures in grounding output, and evaluate alternatives to coordinate text on that basis.

*(Effort: 60m instruction, 30m practice)*

## 05 Literature & Production Source Map

**REFERENCE / BASELINE**
- [Pix2seq: A Language Modeling Framework for Object Detection](https://arxiv.org/abs/2109.10852) — Chen et al., ICLR 2022. Reading pointers: §2.1, §3.3 Fig. 7a, Appendix A Algorithms 1–2, Appendix B; compare Algorithm 1 with `utils.py:quantize` in the code (**O**, CLM-001).
- [ReferItGame: Referring to Objects in Photographs of Natural Scenes](https://aclanthology.org/D14-1086/) — Kazemzadeh et al., EMNLP 2014, pp. 787–798 (bibliographic record only) (**O**, CLM-032).
- [Generation and Comprehension of Unambiguous Object Descriptions](https://arxiv.org/abs/1511.02283) — Mao et al., CVPR 2016, §8.1; [Modeling Context in Referring Expressions](https://arxiv.org/abs/1608.00272) — Yu et al., ECCV 2016, §5 (**O**, CLM-016).
- [Generalized Intersection over Union](https://arxiv.org/abs/1902.09630) — Rezatofighi et al., CVPR 2019, §3 (**O**, CLM-020).
- [Microsoft COCO: Common Objects in Context](https://arxiv.org/abs/1405.0312) — Lin et al., ECCV 2014, LNCS pp. 740–755 (**O**, CLM-032). The evaluation rules taught here are from pycocotools code (**O**, CLM-022).
- [Kosmos-2](https://arxiv.org/abs/2306.14824) — Peng et al. (2023), §3.1 (**O**, CLM-002); [Shikra](https://arxiv.org/abs/2306.15195) — Chen et al. (2023), §5.2, Table 2 (**O**, CLM-003); [Ferret](https://arxiv.org/abs/2310.07704) — You et al. (2023), §3.1; [Florence-2](https://arxiv.org/abs/2311.06242) — Xiao et al. (2023), §3 (**O**, CLM-004).

**CURRENT DEFAULT** (the module's recommended baseline, derived from CLM-006, CLM-009, CLM-010, CLM-017 and CLM-022; not a survey of industry adoption): a written coordinate contract per pinned checkpoint (order, range, frame, token form, encoder and decoder rule) with a round-trip test on non-square images; per-request logging of $W, H, W', H'$ and padding; a strict parser with an invalid-output rate reported separately; REC accuracy with a declared comparison and threshold per split, plus box-size slices and an absent-target slice; for multi-object outputs, P/R/F1 averaged over IoU 0.5:0.95 unless a validated score source makes COCO AP meaningful.
- Qwen family default since Qwen3-VL: relative 0–1000, $x$ first, JSON `bbox_2d` (**O**, CLM-009). Qwen2.5-VL absolute pixels in the smart_resize frame are now legacy within the family (**O**, CLM-008).

**WORKLOAD-DEPENDENT:**
- Special location tokens (PaliGemma, Florence-2, Rex-Omni) versus numerals (Shikra, Qwen, Molmo): evidence points both ways and is author-reported (**O**, CLM-003, CLM-011).
- Bin count against the model frame size (Pix2Seq's ~500 bins at 640 px) (**O**, CLM-001).
- [PaliGemma](https://arxiv.org/abs/2407.07726) — Beyer et al. (2024): square squash, 1024 location tokens, $y$ first (**O**, CLM-005, CLM-006).
- [Qwen2-VL](https://arxiv.org/abs/2409.12191), [Qwen2.5-VL](https://arxiv.org/abs/2502.13923), [Qwen3-VL](https://arxiv.org/abs/2511.21631) — Wang et al. (2024), Bai et al. (2025): three contracts in two years (**O**, CLM-007, CLM-008, CLM-009).
- [Molmo](https://arxiv.org/abs/2409.17146) (2024) and [Molmo2](https://arxiv.org/abs/2601.10611) (2026): points 0–100 then 0–1000 (**O**, CLM-011).
- AP versus P/R/F1: AP when scores are validated (LAB D), F1 otherwise.

**FRONTIER / NEWER WORK** (author-reported; none replaces a measured baseline):
- [Detect Anything via Next Point Prediction (Rex-Omni)](https://arxiv.org/abs/2510.12798) — Jiang et al., CVPR 2026: 1,000 coordinate tokens on Qwen2.5-VL-3B, truncating encoder, F1-based evaluation (**O**, CLM-012).
- [ChatRex](https://arxiv.org/abs/2411.18363) — Jiang et al. (2024): recall gap and cascading text-box errors (**O**, CLM-024).
- [Revisiting Referring Expression Comprehension Evaluation in the Era of Large Multimodal Models](https://arxiv.org/abs/2406.16866) — Chen et al. (2024): label error rates and cleaned splits (**O**, CLM-018).
- [GroundingME](https://arxiv.org/abs/2512.17495) — Li et al. (2025) and [Ref-Adv](https://arxiv.org/abs/2602.23898) — Dong et al., ICLR 2026: harder REC with rejection and distractors (**O**, CLM-019).
- [MolmoPoint](https://arxiv.org/abs/2603.28069) — Clark et al. (2026); [Jag](https://arxiv.org/abs/2610.13239) — Zhu et al. (2026); [IoU-PD](https://arxiv.org/abs/2607.15732) (2026, title/abstract level only) (**O**, CLM-026).
- [Propose and Attend](https://arxiv.org/abs/2607.05978) — Shalam et al. (2026): attention-based grounding confidence (**O**, CLM-027).
- [Looked Up, Not Reconstructed](https://arxiv.org/abs/2612.03683) — Zeng et al. (December 2026): per-step coordinate retrieval (**O**, CLM-025).

**LEGACY / INSUFFICIENT:**
- one "floor plus bin centre" rule assumed for every model;
- parsing by "find four integers" with no grammar, order or range check;
- testing grounding only on square images;
- absolute coordinates read in the original image frame;
- COCO AP reported for score-free outputs without stating the score source;
- a single REC number with no split, comparison, threshold or invalid rate;
- RefCOCO gains of 1–3 points read as progress without label-noise context.

**PRODUCTION SOURCE TRACE**

| Repository @ commit | File | Symbol | What to observe |
|---|---|---|---|
| google-research/pix2seq @ `eabd4e98f65f7627a0e727d11a4b9cbba916283d` | `utils.py` | `quantize`, `dequantize` | `tf.round(coordinates * (bins - 1))`, clip, `/ (bins - 1)`: rounds, unlike the paper's `int(...)` (**O**, CLM-001) |
| huggingface/transformers @ `0012fdd57534259b2415c32ae0b7430bdf6bc4ea` | `src/transformers/models/kosmos2/processing_kosmos2.py` | `coordinate_to_patch_index`, `patch_index_to_coordinate` | $\lfloor uP \rfloor$ / $\lceil uP - 1 \rceil$; centres only if rows and columns differ, else outer edges; 1024 patch-index tokens (**O**, CLM-002, CLM-032) |
| google-research/big_vision @ `7f662cea36eedf97ec34719202edfe3f1953de5b` | `big_vision/pp/proj/paligemma/segmentation.py` | `get_refcoco_mask2str` | `tf.round(bbox * 1023)`, clip [0, 1023], order y1, x1, y2, x2 (**O**, CLM-006) |
| google-research/big_vision @ same | `big_vision/evaluators/proj/paligemma/transfers/segmentation.py` | box decode | `tokens[:, :4] / 1023`; validity `t[2] > t[0] and t[3] > t[1]` (**O**, CLM-006) |
| huggingface/transformers @ `0012fdd57534259b2415c32ae0b7430bdf6bc4ea` | `src/transformers/models/paligemma/processing_paligemma.py` | `EXTRA_TOKENS` | 1024 `<loc>` and 128 `<seg>` tokens (**O**, CLM-005) |
| QwenLM/Qwen3-VL @ `96588727e44c78b25ba03ea03b8e12f7e64fd0da` | `qwen-vl-utils/src/qwen_vl_utils/vision_process.py` | `smart_resize`, `fetch_image` | round to factor, $\beta$ rescale with floor, factor 28 (**O**, CLM-010) |
| QwenLM/Qwen3-VL @ same | `cookbooks/2d_grounding.ipynb` | cell 0; `plot_bounding_boxes` | relative 0–1000, `bbox_2d`, `/ 1000 * width` (**O**, CLM-009) |
| IDEA-Research/Rex-Omni @ `6508981c1e0c3fbb2dbe7b962a4bb745005f3e2e` | `finetuning/dataset/task_fns/grounding_task.py` | `convert_boxes_from_absolute_to_normalized_bins` | `int(x0_norm * 999)` truncation (**O**, CLM-012) |
| IDEA-Research/Rex-Omni @ same | `rex_omni/parser.py` | `parse_standard_prediction` | `(x0_bin / 999.0) * w` (**O**, CLM-012) |
| EvolvingLMMs-Lab/lmms-eval @ `b328f2b282eca509fe9f78a15b29748cf48a404a` | `lmms_eval/tasks/refcoco/utils_rec.py` | `compute_accuracy`, `parse_float_sequence_within`, `compute_iou` | `>=`; `[0, 0, 0, 0]` fallback; no degenerate-box check (**O**, CLM-017) |
| cocodataset/cocoapi @ `8c9bcc3cf640524c4c20a9c40e89cb6a2f2fa0e9` | `PythonAPI/pycocotools/cocoeval.py` | `Params.setDetParams`, `evaluateImg`, `accumulate` | thresholds, 101 recall points, mergesort by score (**O**, CLM-022) |
| cocodataset/cocoapi @ same | `common/maskApi.c` | `bbIou` | $[x, y, w, h]$; crowd IoU over detection area (**O**, CLM-022) |

Scope statement: all traces are static readings at the listed commits. These are reference implementations of each model's or benchmark's contract, not a universal convention; re-read them when you change checkpoint, runtime or harness version.

### LAYER 2: ENGINEERING PRACTICE LAYER

## 06 Engineering Labs

All labs follow `PREDICT → BUILD → MEASURE → EXPLAIN → BREAK → IMPROVE → FALSIFY`.

### LAB A — Coordinate Contract Round-Trip Across Model Families

- **Objective:** implement encoders, decoders and inverse transforms for three contracts (PaliGemma squash, Qwen2.5-VL absolute in the smart_resize frame, Qwen3-VL or Rex-Omni relative), prove the round trip, then run one real model on non-square images.
- **Pre-Registered Hypothesis:** with correct code, worst round-trip error stays within the Lesson 8.2 bound scaled to page pixels on every aspect ratio; each injected bug (order swap, wrong frame, one-scale-for-both-axes, pad forgotten, ties-away rounding) shows its own error signature (offset, proportional shrink, stretch, steps).
- **Independent Variables:** contract, aspect ratio, image size relative to `max_pixels`, rounding mode, injected bug.
- **Dependent Variables:** per-axis signed error versus position, worst and mean error, number of boxes outside the image.
- **Break & Falsify:** read Qwen2.5-VL output with a 0–1000 parser; decode Rex-Omni with `/1000`; port smart_resize with ties-away rounding and find the first image size where the grid changes.
- **Alignment:** Lessons 8.1, 8.2 and 8.3; Incident 08.1.
- **Effort Estimate:** 3h.

### LAB B — REC Harness Audit

- **Objective:** run two or three models through one REC harness at a pinned commit, log raw outputs, and separate parse failures, contract mismatches and localization errors.
- **Pre-Registered Hypothesis:** invalid-output rates differ by several points across models and reorder them when counted as misses (**H**, CLM-031); `>` versus `>=` changes accuracy by at most a fraction of a point on continuous outputs.
- **Independent Variables:** model, prompt (0–1 floats versus native contract), parser strictness, comparison operator, split (testA, testB, RefCOCOg), cleaned versus original labels if available.
- **Dependent Variables:** invalid-output rate by category, accuracy on valid outputs, reported accuracy, IoU histogram, per-split accuracy.
- **Break & Falsify:** prompt a model in its native range while the harness expects 0–1; truncate generation length; add 50 absent-target expressions and count boxes emitted.
- **Alignment:** Lessons 8.4 and 8.7.
- **Effort Estimate:** 3h.

### LAB C — IoU Fragility by Box Size

- **Objective:** measure how REC accuracy depends on box height for one model with a verified inverse transform, and compare with injected-shift predictions.
- **Pre-Registered Hypothesis:** accuracy at IoU 0.5 rises with box height while median pixel error varies far less (**H**, CLM-029).
- **Independent Variables:** box height slice, IoU threshold, injected shift (synthetic arm).
- **Dependent Variables:** per-slice accuracy with bootstrap intervals, median corner error in pixels, GIoU for misses, centre-in-box rate.
- **Break & Falsify:** compute IoU with one box in model frame; evaluate on square images only; merge slices and report one number.
- **Alignment:** Lesson 8.5.
- **Effort Estimate:** 3h.

### LAB D — AP Versus P/R/F1 Without Native Scores

- **Objective:** score one VLM's multi-object detections with pycocotools under different score sources and with P/R/F1 over IoU 0.5:0.95.
- **Pre-Registered Hypothesis:** AP under log-probability ordering lies within the spread of random orderings, an external or attention-based score lifts it above that spread, and F1 is unchanged by ordering (**H**, CLM-030).
- **Independent Variables:** score source (constant, emission order, 20 random permutations, mean coordinate-token log-prob, external verifier), IoU threshold, crowd handling.
- **Dependent Variables:** AP@[.5:.95], AP@0.5, per-threshold P/R/F1, recall at IoU 0.5, count of emitted boxes per image.
- **Break & Falsify:** feed constant scores and shuffle; drop crowd flags; cap generation length so late objects are cut.
- **Alignment:** Lessons 8.6 and 8.7.
- **Effort Estimate:** 3h.

**Runnable arithmetic check (CPU, synthetic; not a quality experiment):**
```python
import math
from bisect import bisect_left

# Lesson 8.1: one box in two token contracts (1000 x 1000 image, box (400,300)-(600,400))
pg = lambda u: min(1023, max(0, round(u * 1023)))
rx = lambda u: min(999, max(0, int(u * 999)))
assert [pg(v) for v in (0.3, 0.4, 0.6, 0.4)][:4] == [307, 409, 614, 409]
assert [pg(v) for v in (0.3, 0.4, 0.4, 0.6)] == [307, 409, 409, 614]          # y1, x1, y2, x2
assert [rx(v) for v in (0.4, 0.3, 0.6, 0.4)] == [399, 299, 599, 399]          # x1, y1, x2, y2
assert [pg(v) for v in (0.05, 0.1, 0.95, 0.9)] == [51, 102, 972, 921]         # practice (a)
assert [rx(v) for v in (0.1, 0.05, 0.9, 0.95)] == [99, 49, 899, 949]

# Lesson 8.2: encode/decode error by rule on a 3000 px axis
W = 3000
grid = [i / 100000 for i in range(100001)]
def worst(enc, dec):
    return max(abs(dec(enc(u)) - u) for u in grid) * W
ctr = lambda u: min(1023, math.floor(u * 1024))
assert round(worst(rx, lambda q: q / 999), 3) == 3.003
assert round(worst(pg, lambda q: q / 1023), 3) == 1.466
assert round(worst(ctr, lambda q: (q + 0.5) / 1024), 3) == 1.465
assert round(W / 999, 3) == 3.003 and round(W / 2046, 3) == 1.466 and round(W / 2048, 3) == 1.465
bias = sum(rx(u) / 999 - u for u in grid) / len(grid) * W
assert all(rx(u) / 999 <= u + 1e-12 for u in grid) and round(bias, 2) == -1.50
assert pg(0.5) == 512 and round(512 / 1023, 5) == 0.50049 and rx(0.5) == 499 and round(499 / 999, 4) == 0.4995
assert round(640 / 500, 2) == 1.28 and round(640 / 999, 2) == 0.64
p2s_code = lambda u, bins=1000: min(bins - 1, max(0, round(u * (bins - 1))))   # tf.round: ties-to-even
p2s_paper = lambda u, bins=1000: int(u * (bins - 1))                           # Appendix A pseudocode
assert p2s_code(0.3337) == 333 and p2s_paper(0.3337) == 333 and p2s_code(0.3339) == 334 and p2s_paper(0.3339) == 333
assert round(worst(p2s_code, lambda q: q / 999), 3) == round(W / 1998, 3) and round(640 / 999 / 2, 2) == 0.32
# Kosmos-2 released codec: P = 32 at 224 px, 1024 patch-index tokens
P, S = 32, 224
def k2_enc(b):
    x1, y1, x2, y2 = (v / S for v in b)
    ul = (math.floor(x1 * P), math.floor(y1 * P)); lr = (math.ceil(x2 * P - 1), math.ceil(y2 * P - 1))
    return ul[1] * P + ul[0], lr[1] * P + lr[0]
def k2_dec(ul, lr):
    c = S / P; ux, uy, lx, ly = ul % P, ul // P, lr % P, lr // P
    if ux == lx or uy == ly:
        return (ux * c, uy * c, lx * c + c, ly * c + c)
    return ((ux + .5) * c, (uy + .5) * c, (lx + .5) * c, (ly + .5) * c)
assert P * P == 1024 and S / P == 7
assert k2_enc((40, 60, 100, 130)) == (8 * 32 + 5, 18 * 32 + 14)
assert k2_dec(*k2_enc((40, 60, 100, 130))) == (38.5, 59.5, 101.5, 129.5)
assert k2_enc((40, 58, 100, 62)) == (8 * 32 + 5, 8 * 32 + 14)              # same row
assert k2_dec(*k2_enc((40, 58, 100, 62))) == (35, 56, 105, 63)
assert round(W * (1 - 999 / 1000), 1) == 3.0                    # Rex token 999 read with /1000
assert round(W * (1023 / 1023 - 1023.5 / 1024), 2) == 1.46       # PaliGemma token read as bin centre
assert round(1176 / 999, 2) == 1.18 and round(1176 / 1998, 2) == 0.59 and round(1176 / 2046, 2) == 0.57
assert round(1176 / 2048, 2) == 0.57

# Lesson 8.3: letterbox, square squash, smart_resize frame
s = 1024 / 1500
px = (1024 - round(1000 * s)) // 2
assert round(s, 5) == 0.68267 and round(1000 * s) == 683 and px == 170
assert round((512 - px) / s, 2) == 500.98 and round(512 / s, 1) == 750.0
assert round(512 / s - (512 - px) / s) == 249
assert 0.25 * 1000 == 250 and 0.25 * 1500 == 375
def round_by(x, f): return round(x / f) * f
def floor_by(x, f): return math.floor(x / f) * f
def ceil_by(x, f): return math.ceil(x / f) * f
def smart_resize(h, w, factor=28, min_pixels=4 * 28 * 28, max_pixels=1280 * 28 * 28):
    hb, wb = max(factor, round_by(h, factor)), max(factor, round_by(w, factor))
    if hb * wb > max_pixels:
        beta = math.sqrt(h * w / max_pixels)
        hb, wb = floor_by(h / beta, factor), floor_by(w / beta, factor)
    elif hb * wb < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        hb, wb = ceil_by(h * beta, factor), ceil_by(w * beta, factor)
    return hb, wb
assert 1280 * 28 * 28 == 1003520 and (round_by(2339, 28), round_by(1654, 28)) == (2352, 1652)
assert round(math.sqrt(2339 * 1654 / 1003520), 4) == 1.9635
H2, W2 = smart_resize(2339, 1654)
assert (H2, W2) == (1176, 840) and (H2 // 28, W2 // 28) == (42, 30)
assert round(600 * 1654 / W2, 1) == 1181.4 and round(600 * 1654 / W2 - 600) == 581
assert round(600 / 1000 * 1654, 1) == 992.4 and round(1181.4 - 992.4) == 189
assert round(1000 * 2339 / H2, 1) == 1988.9 and round(1000 * 1654 / W2, 1) == 1969.0
assert round(1000 * 2339 / H2 - 1000 * 1654 / W2, 1) == 19.9
H3, W3 = smart_resize(3024, 4032)                                  # practice (a)
assert round(math.sqrt(4032 * 3024 / 1003520), 3) == 3.486
assert (H3, W3) == (840, 1148) and round(500 * 4032 / W3) == 1756
assert round(2.5) == 2 and round(3.5) == 4 and math.floor(2.5 + 0.5) == 3   # ties-to-even vs ties-away

# Lessons 8.4-8.5: IoU, hit rules, GIoU, harness frame trap
def area(b): return max(0, b[2] - b[0]) * max(0, b[3] - b[1])
def inter(a, b): return area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))
def iou(a, b):
    i = inter(a, b)
    return i / (area(a) + area(b) - i)
def giou(a, b):
    i = inter(a, b); u = area(a) + area(b) - i
    c = area((min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])))
    return i / u - (c - u) / c
for h, want in [(20, 0.333), (60, 0.714), (600, 0.967)]:
    v = iou((100, 200, 300, 200 + h), (100, 210, 300, 210 + h))
    assert round(v, 3) == want and math.isclose(v, (h - 10) / (h + 10))
assert math.isclose(iou((100, 200, 300, 260), (100, 240, 300, 300)), 0.2)
assert iou((0, 0, 100, 60), (0, 20, 100, 80)) == 0.5                # delta = h/3
assert round(40 / 3, 1) == 13.3 and round(40 / 7, 1) == 5.7
assert math.isclose((40 - 40 / 7) / (40 + 40 / 7), 0.75)
t = iou((0, 0, 100, 100), (0, 0, 100, 50))
assert t == 0.5 and not (t > 0.5) and t >= 0.5
assert 410 / 500 == 0.82 and 416 / 500 == 0.832
A, B, C = (0, 0, 10, 10), (20, 0, 30, 10), (40, 0, 50, 10)
assert iou(A, B) == 0 and iou(A, C) == 0 and giou(A, A) == 1.0
assert round(giou(A, B), 3) == -0.333 and round(giou(A, C), 3) == -0.6
gx, gy, gw, gh = 400, 300, 200, 100
gt = (gx / 1000, gy / 1000, (gx + gw) / 1000, (gy + gh) / 1000)
assert gt == (0.4, 0.3, 0.6, 0.4) and iou((400, 300, 600, 400), gt) == 0
assert inter((0, 0, 0, 0), gt) == 0                                 # parse fallback box

# Lesson 8.6: COCO-style AP, thresholds, crowd IoU, F1
def coco_ap(flags, n_gt):
    tp = fp = 0; pr, rc = [], []
    for f in flags:
        tp += f; fp += 1 - f
        pr.append(tp / (tp + fp)); rc.append(tp / n_gt)
    for i in range(len(pr) - 1, 0, -1):
        pr[i - 1] = max(pr[i - 1], pr[i])
    q = []
    for r in [k / 100 for k in range(101)]:
        j = bisect_left(rc, r)
        q.append(pr[j] if j < len(pr) else 0.0)
    return sum(q) / 101
assert round(coco_ap([1, 0, 1, 1], 3), 3) == 0.834
assert math.isclose(coco_ap([1, 0, 1, 1], 3), (34 + 67 * 0.75) / 101)
assert math.isclose(coco_ap([0, 1, 1, 1], 3), 0.75) and math.isclose(coco_ap([1, 1, 1, 0], 3), 1.0)
assert round(2 * 0.75 * 1.0 / 1.75, 3) == 0.857
assert round(coco_ap([1, 1, 0, 0, 1], 4), 3) == 0.653                 # practice (a)
assert math.isclose(coco_ap([1, 1, 0, 0, 1], 4), (51 + 25 * 0.6) / 101)
assert round(2 * 0.6 * 0.75 / 1.35, 3) == 0.667
v = iou((0, 0, 100, 100), (5, 5, 105, 105))
assert inter((0, 0, 100, 100), (5, 5, 105, 105)) == 9025 and round(v, 3) == 0.822
assert sum(v >= 0.5 + 0.05 * k - 1e-9 for k in range(10)) == 7
def bb_iou_xywh(d, g, crowd):
    i = inter((d[0], d[1], d[0] + d[2], d[1] + d[3]), (g[0], g[1], g[0] + g[2], g[1] + g[3]))
    da, ga = d[2] * d[3], g[2] * g[3]
    return i / (da if crowd else da + ga - i)
assert bb_iou_xywh((0, 0, 50, 50), (0, 0, 100, 100), False) == 0.25
assert bb_iou_xywh((0, 0, 50, 50), (0, 0, 100, 100), True) == 1.0
assert round(0.5 + 0.05 * 9, 2) == 0.95 and 32 ** 2 == 1024 and 96 ** 2 == 9216

# Lesson 8.7: invalid outputs and token counts (toy)
assert round(0.92 * 0.90, 3) == 0.828 and round(0.99 * 0.86, 4) == 0.8514
assert round(0.8514 / 0.95, 4) == 0.8962
assert round(0.99 ** 9, 3) == 0.914 and round(0.99 ** 4, 3) == 0.961 and round(0.99 ** 2, 3) == 0.980
assert 20 * 9 == 180 and round(1 - 0.99 ** 180, 3) == 0.836
```

## 07 Break / Incident Scenarios

### Incident 08.1 — Boxes Shrink Toward the Top-Left After a Grounding Upgrade

**Incident Symptoms:**
A warehouse app highlights the item a user names ("the blue bin on the second shelf") in phone photos. A release moves from a Qwen2.5-VL checkpoint to a Qwen3-VL checkpoint and, at the same time, from the reference Python stack to a ported on-device runtime. On large photos the highlights sit up and left of the item and are too small; on small images they look right. The offline REC dashboard for the new model drops from about 80% to under 5%, while a manual check of 30 images finds most boxes on the right object. Separately, a few highlights on the old model jump sideways by a fixed amount on some image sizes. No errors are logged.

**Diagnostic Protocol (Task):**
1. **Form Competing Hypotheses:** frame mismatch (absolute coordinates read in the original frame, CLM-008, CLM-028); contract change between checkpoints with a parser left behind (CLM-009); ported preprocessing with different rounding or grid (CLM-028); a ported decoder bug unrelated to the frame, such as the M-RoPE causal-mask fix in llama.cpp (CLM-032); one scale for both axes; harness expecting 0–1 floats while the new model answers 0–1000 (CLM-017); EXIF orientation handling changed; a real localization regression.
2. **Identify Missing Evidence:** per-request $W, H$, the processor's $W', H'$, `max_pixels`, runtime version, raw output strings, parser version and its range assumption, the harness prompt, and orientation tags.
3. **Design Discriminating Measurements:** re-run 50 photos through both processors and diff $W', H'$; plot box error against position (proportional shrink means frame, steps of the factor size mean grid, constant offset means padding); parse new-model outputs with both 0–1000 and pixel rules and compare with the manual check; log the harness IoU histogram and parse-failure count.
4. **Rank Explanations:** order by which measurement first diverges from the old release. Do not attribute the dashboard drop to the model before the IoU histogram and parse log are read; do not attribute large-photo drift to the model before $W'/W$ is checked.
5. **Intervene:** one shared contract module per checkpoint (order, range, frame, decoder) with a round-trip test; per-axis inverse from the processor's own $W', H'$; a parity test for the ported resize against the reference on a grid of image sizes; harness prompt and parser matched to the model's native contract, with invalid outputs reported separately.
6. **Remeasure:** round-trip error by aspect ratio and image size, REC accuracy per split with invalid rate, accuracy by box-height slice, and highlight error on the same 50 photos for old and new stacks.

### LAYER 3: MASTERY / ASSESSMENT LAYER

## 08 Mastery Assessment

### Enterprise Transfer Problem — Shelf-Compliance Grounding for Retail Field Teams

Field staff photograph store shelves with their phones. A VLM must locate named products ("the 500 ml green bottle, top shelf"), mark every facing of a given product for counting, and say when a product is missing. Photos range from 1 to 12 megapixels in both orientations; price labels are thin boxes; the business metric is a per-store compliance score that drives audits.

**Required Deliverables:**
1. a coordinate contract for the chosen checkpoint (order, range, frame, token form, encoder and decoder rule) with primary-source links;
2. LAB A round-trip evidence on portrait, landscape and square photos at sizes above and below the processor's pixel cap;
3. a quantization error bound in page pixels for the largest photo, with its bias direction;
4. REC evaluation on a labelled sample: declared hit rule, per-slice accuracy (products versus price labels), invalid-output rate and an absent-product slice;
5. multi-object evaluation of facing counts with P/R/F1 over IoU 0.5:0.95, and AP only with a validated score source;
6. a parser that rejects degenerate and out-of-range boxes and logs failure categories;
7. a pinned source trace for the processor, parser and evaluator;
8. a diagnosis of Incident 08.1 separating contract, representation, localization and scoring loss.

## 09 Required Evidence & Rubric

### Required Artifact: Grounding Contract and Evaluation Report

Submit the contract sheet, round-trip tables, quantization bound, REC and multi-object results with invalid rates and slices, the score-source decision for AP, the source trace and the incident diagnosis.

### Rubric Dimensions

- **Contract:** *Insufficient* parses "four numbers". *Competent* states order, range and frame from sources. *Strong* adds encoder and decoder rules, tests them, and pins them per checkpoint.
- **Geometry:** *Insufficient* checks boxes by eye on square images. *Competent* implements the inverse transform. *Strong* proves it per axis on non-square images and both sides of the pixel cap, with error signatures for each bug.
- **Evaluation:** *Insufficient* reports one accuracy. *Competent* states hit rule, threshold and split. *Strong* adds invalid rate, size slices, rejection and label-noise context.
- **Detection scoring:** *Insufficient* runs AP on constant scores. *Competent* reports P/R/F1. *Strong* tests whether a score source carries information before using AP.
- **Operations:** *Insufficient* ships parser changes with model changes untested. *Competent* logs frame parameters. *Strong* has parity tests for ported processors and alerts on invalid-output rate.

## 10 Capability Traceability Matrix

| Capability | Taught | Practiced | Assessed | Evidence (artifact reviewers open) |
|---|---|---|---|---|
| Coordinate contract | 8.1 | 8.1 Guided Practice (a) token strings, (b) contract table; LAB A | Mastery deliverable 1; Incident 08.1 steps 1–2 | Contract sheet with a source per cell |
| Quantization error and bias | 8.2 | 8.2 Guided Practice (a) 1176 px bounds, (b) signed-error plot; LAB A | Mastery deliverable 3 | Signed corner-error histogram per rule |
| Inverse transform | 8.3 | 8.3 Guided Practice (a) phone photo frame, (b) round-trip; LAB A | Mastery deliverable 2; Incident 08.1 steps 3–5 | Round-trip error by aspect ratio and size |
| REC hit rule and benchmarks | 8.4 | 8.4 Guided Practice (a) `>` vs `>=`, (b) harness log; LAB B | Mastery deliverable 4; Incident 08.1 step 3 | Raw-output log with parse status and per-split accuracy |
| IoU fragility | 8.5 | 8.5 Guided Practice (a) shift bounds, (b) slices; LAB C | Mastery deliverable 4 | Accuracy by box-height slice with intervals |
| Detection AP versus F1 | 8.6 | 8.6 Guided Practice (a) hand AP, (b) permutation spread; LAB D | Mastery deliverable 5 | AP under score sources and F1 per threshold |
| Text-box fragility and parsers | 8.7 | 8.7 Guided Practice (a) tie point, (b) strict parser; LAB B | Mastery deliverable 6; Incident 08.1 step 5 | Failure-category table and invalid rate |
| Pinned source trace | 8.1–8.7; §05 Production Source Trace | LABs A, B, D source reading | Mastery deliverable 7 | Trace of pix2seq, big_vision, transformers, qwen-vl-utils, Rex-Omni, lmms-eval and pycocotools at pinned commits |

## 11 Exit Criteria & Module Wrap-Up

### Exit Criteria

A learner passes when they can state and test a checkpoint's full coordinate contract, bound its quantization error and bias from code, invert squash, letterbox and smart_resize frames per axis, score REC with a declared rule and parser, predict IoU fragility from box shape, and choose between AP and P/R/F1 with evidence about the score source.

### Module Wrap-Up (Final Mental Model Reconstruction)

A grounding answer is four contracts stacked: the token format, the quantization rule, the image frame and the metric. Each one can move a box or a score without changing what the model saw. Write each down per checkpoint, test it on non-square images, log the frame per request, and report how many answers failed to parse before reporting how many were right.

### Cost & Telemetry Hook

- [Lesson 22.1](../../advanced-ai-engineering/22-ai-economics/README.md): cost per correctly grounded item, counting output tokens per box (2, 4 or about 9 by format) and per multi-object answer.
- [Lesson 23.1](../../advanced-ai-engineering/23-observability-reliability/README.md): emit checkpoint and contract version, $W, H, W', H'$, padding, parser version, invalid-output category, box count per answer and absent-target rate, so Incident 08.1 is visible in telemetry.

## 12 Competency Targets

```yaml
competency:
  sfia: 5
  bloom: Evaluate -> Create
  solo: Relational -> Extended Abstract
  dreyfus: Competent
```
