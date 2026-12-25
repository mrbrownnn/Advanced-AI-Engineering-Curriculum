# Vision-Language Module 09 — Document Understanding and OCR

## 00 Why This Module Exists

A document system is a reader whose eyes are set by a preprocessing config. The page is rendered at some DPI, resized by a processor under a pixel cap, cut into tiles or patches, and spent as visual tokens. Only then does a model, or an OCR engine followed by a model, produce text, structure or an answer. A score is then computed by a metric whose leniency is a code choice.
- Most document failures are budget or contract failures, not model failures: glyphs that were a few pixels tall when the encoder saw them, a processor that silently capped a "native-resolution" page, a token count that differs between the paper and the code, a benchmark whose page count changed between versions, or a metric that marks a wrong year correct.
- Generative OCR adds failure modes that character error rate hides: repetition loops, text invented on a blank page, and fluent "corrections" of what is actually written.
- This module teaches one knowledge type deeply: **how pixels become document text and structure, and how that text is scored**. Every number is either read at a pinned source, derived and checked in §06, or labelled author-reported.

```mermaid
flowchart LR
    P["PDF or scan"] --> R["render: DPI, longest edge"]
    R --> PR["processor: min/max pixels, smart_resize"]
    PR --> TB["token budget: tiles, global view, crops"]
    TB --> M1["OCR engine + layout + LM"]
    TB --> M2["OCR-free VLM"]
    M1 --> O["text, Markdown, tables, answers"]
    M2 --> O
    O --> G["decode guardrails: retries, repeat check"]
    G --> S["scoring contract: ANLS, relaxed acc., containment, unit tests"]
```
- Legend: VLM: vision-language model; OCR: optical character recognition; LM: language model; ANLS: average normalized Levenshtein similarity.

*Notation note.*
- $L$ is the rendered longest edge in pixels; $H, W$ are image height and width after the processor; $p$ is the patch size and $m$ the per-side merge factor, so one language-model token covers $(p\,m)^2$ pixels.
- $\text{NL}$ is normalized Levenshtein distance, $\tau$ the ANLS threshold, $\delta$ the relaxed-accuracy tolerance.
- "x-height" is the height of lowercase letters in input pixels; in this module it is estimated from point size with an explicit typography assumption (x-height ≈ half the point size), never measured from a font.

Scope boundaries:
- Patch size, tiling/AnyRes mechanics, NaViT packing and pixel-shuffle merging belong to Vision-Language Module 02; this module only does the *page-level* budget accounting.
- Late-interaction document retrieval (ColPali) belongs to Vision-Language Module 04.
- Coordinates as tokens, box normalization, the inverse transform and IoU belong to Vision-Language Module 08. Document grounding (pointing at the field you read) reuses that contract.
- General hallucination measurement (CHAIR, POPE) belongs to Vision-Language Module 10; this module covers only transcription faithfulness.
- MMMU/MMBench scoring, circular evaluation, confidence intervals and contamination belong to Vision-Language Module 11; this module covers the document-specific scoring functions.
- Prefill cost of visual tokens, encoder caching and KV ledgers belong to Vision-Language Module 12.

**Research cutoff:** 2026-12-22.
- Papers were read from PDF text on 2026-12-22; page numbers are PDF pages. The registry records the section or table for each claim.
- Source files were read statically at pinned commits of lmms-eval, transformers, Qwen3-VL (qwen-vl-utils), DeepSeek-OCR, olmocr, OmniDocBench and tessdoc on 2026-12-22. Nothing from those repositories was executed; the one OmniDocBench regex in §06 is re-run on toy strings.
- No `TODO_VERIFY` remains. Two limits are stated where they apply: the only published x-height guidance found is Tesseract's own (no VLM constant is sourced, so LAB A measures it), and classic OCR accuracy figures are dated and corpus-specific.

**Module Orientation**

- **Engineering problem:** design, budget, run and score a document-reading system (OCR pipeline or OCR-free VLM) so that field accuracy, structure quality, faithfulness and token cost meet a declared contract, and so that every reported score names its benchmark version and scoring code.
- **What you will do:**
  - compute render DPI, x-height in input pixels and visual tokens for a page, including the processor's pixel cap;
  - count the tokens a tiling scheme emits from its code and reconcile them with the paper's shorthand;
  - compare an OCR pipeline with an OCR-free model on field extraction with on-page provenance;
  - score layout, tables, formulas and reading order with structure metrics and unit tests;
  - implement ANLS, relaxed accuracy and containment scoring, and find inputs each one marks wrongly;
  - pin benchmark versions and measure the drop from clean renders to real captures;
  - detect repetition loops, blank-page hallucination and silent normalization, and add decode guardrails.
- **Environment:** Python 3.10+, PyMuPDF or pdf2image for rendering, `transformers` with a Qwen2-VL/Qwen2.5-VL-class checkpoint or another open document VLM, one OCR engine (Tesseract, PaddleOCR or similar), and `lmms-eval` for benchmark scoring. The arithmetic check runs on CPU with the standard library. LABs A, D and E fit on CPU or a small GPU; LABs B and C need one GPU for VLM inference.
- **Evidence rule:** separate source observations (**O**), derivations (**D**) and telemetry-dependent hypotheses (**H**). Paper numbers are author-reported and scoped to their model, data and benchmark version. GitHub issue reports are cited as anecdotes, never as rates.
- **If You Only Have One Week**: Lessons 9.1, 9.5 and 9.7. They cover what the encoder actually saw, how lenient the score is, and the generative failures CER does not show. Token budgets, pipelines, structure metrics and benchmark versions build on those three.

## 01 Baseline Assumptions

- Core Module 00: experimental units, paired comparisons, uncertainty and causal diagnosis.
- Core Module 15: evaluation contracts, held-out splits and metric definitions.
- Vision-Language Module 01: image preprocessing contract (resize, crop, normalize) and patchify.
- Vision-Language Module 02: tiling, native-resolution processing and token merging at the encoder.
- Vision-Language Module 08: coordinate conventions and the inverse transform, for any field you must locate on the page.
- Mathematical prerequisites: unit conversion (mm, inch, point, pixel), Levenshtein distance, ratios and relative error, independence products, and tree/sequence edit distance at the definition level.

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
  labs: 16h
  assessment: 3h
  source_trace: 2h
  total: 31.5h
```

Lesson instruction totals 420m (seven lessons at 60m); guided practice totals 210m (seven at 30m). LABs A–E total 16h (3h + 3h + 4h + 3h + 3h). The 2h source-trace budget covers lmms-eval, the Qwen processors, DeepSeek-OCR, olmocr and the OmniDocBench text scorer together.

The learner must be able to predict what the encoder sees for a given page and config, budget visual tokens from code rather than from paper shorthand, choose between OCR pipelines and OCR-free models with field-level provenance evidence, score structure and answers with metrics whose leniency they can state, pin benchmark versions, and detect generative OCR failures before they reach a downstream system.

### LAYER 1: KNOWLEDGE / INSTRUCTIONAL LAYER

## 03 Knowledge Map

```mermaid
flowchart TD
    REN["render DPI / longest edge"] --> XH["x-height in input pixels"]
    REN --> CAP["processor pixel cap"]
    CAP --> XH
    CAP --> TOK["visual tokens per page"]
    TIL["tiles + global view + separators"] --> TOK
    C2F["coarse-to-fine: layout thumbnail, native crops"] --> TOK
    XH --> READ["recognition: OCR engine or OCR-free VLM"]
    TOK --> READ
    READ --> STRUCT["layout, reading order, tables, charts, formulas"]
    READ --> QA["document QA answers"]
    STRUCT --> SM["edit distance, TEDS, CDM, unit tests"]
    QA --> QS["ANLS, relaxed accuracy, containment"]
    READ --> FAIL["repetition, blank-page text, silent correction"]
    FAIL --> GUARD["retries, repeat detector, page-fallback rate"]
    SM --> VER["benchmark version + capture condition"]
    QS --> VER
```
- Legend: TEDS: the table metric named in OmniDocBench; CDM: its formula metric; both are used here as named scores, not re-derived.

Keep four loss boundaries separate:

1. **Pixel loss:** the glyphs were too small or were cut away before the encoder (render DPI, processor cap, global-view downscale). No model recovers them.
2. **Recognition loss:** the glyphs were present, but the OCR engine or VLM misread, skipped, reordered or invented text.
3. **Structure loss:** characters are right, but reading order, table cells, chart values or formula structure are wrong.
4. **Scoring loss:** the system output is judged by a metric whose normalization, threshold or containment rule does not match the business contract, or by a benchmark version different from the one being compared.

The learner should be able to name which boundary a symptom crosses before changing the model.

## 04 Lessons

### Lesson 9.1 — Pixel Budgets and Legibility: What the Processor Actually Feeds the Encoder

**Engineering Question:** For a given page, render setting and processor config, how many pixels tall is body text when the encoder sees it, and how many visual tokens does that cost?

**Concepts & Definitions:**
- **Render resolution:** a PDF has no pixels until it is rendered. Systems state either a DPI (Nougat renders at 96 DPI and feeds $(H, W) = (896, 672)$ (**O**, CLM-011)) or a longest edge (olmOCR 2 raised the rendered longest edge from 1024 to 1288 px, and `--target_longest_image_dim` defaults to 1288 in the pinned pipeline (**O**, CLM-017, CLM-018)).
- **Processor pixel cap:** a "native resolution" VLM still has bounds. The pinned `transformers` Qwen2-VL image processor defaults to `size = {"shortest_edge": 56 * 56, "longest_edge": 28 * 28 * 1280}`, i.e. at most 1,003,520 px or 1,280 tokens of $28 \times 28$ px; passing `min_pixels`/`max_pixels` is deprecated there, "will be removed in v5.23" (**O**, CLM-008).
- **Package-dependent defaults:** the pinned `qwen-vl-utils` sets `IMAGE_MAX_TOKEN_NUM = 16384` and `max_pixels = IMAGE_MAX_TOKEN_NUM * factor ** 2`, with `factor = image_patch_size * SPATIAL_MERGE_SIZE` (**O**, CLM-009). With a 28 px factor that is 12,845,056 px, 12.8 times the `transformers` cap (**D**, CLM-025).
- **`smart_resize`:** rounds each side to a multiple of the factor (28) and rescales into $[\text{min}, \text{max}]$ pixels; aspect ratios above 200 raise an error (**O**, CLM-008).
- **OCR-free resolution sensitivity:** Donut's authors show the score growing with input size and report that at constrained resolution the model misses tiny text (**O**, CLM-010). The `transformers` Donut processor's class default is 2560 × 1920 (H × W), and its `thumbnail` step only shrinks images (**O**, CLM-010).
- **x-height in input pixels:** the quantity that decides legibility. It is estimated here as half the point size, a typography assumption (**D**, CLM-025). Tesseract's documentation gives engine-specific guidance: about 20 px at 10 pt × 300 dpi, "very little chance of accurate results" below 10 px, most text "noise removed" below about 8 px, and with the LSTM engine an apparent upper limit "somewhere around 30 px" (**O**, CLM-030). No source gives a minimum legible x-height for VLMs; VLM studies measure text, cap or answer height, which are not x-heights, so the knee is measured per model in LAB A (**H**, CLM-029).

**Mechanism Explanation:**
- Legibility depends on glyph height in the pixels the encoder receives, not on the scan DPI printed in the file metadata. Two resizes stand between them: the render (or scan) and the processor.
- A processor cap is applied silently. A 200-dpi A4 scan passed to the default `transformers` Qwen2-VL processor is shrunk to about half its linear size before the model sees it, while the same checkpoint fed through `qwen-vl-utils` keeps the full page (**D**, CLM-025). Users regularly ask whether "native resolution" downscales large inputs ([Qwen3-VL issue #931](https://github.com/QwenLM/Qwen3-VL/issues/931), closed; anecdotal).
- Tokens grow with area, glyph height grows with the linear scale. Doubling the long edge quadruples tokens and doubles x-height.
- Models trained at one render size learn that size's glyph statistics. Changing render DPI at inference without changing training is a distribution shift, not a free upgrade (see olmOCR 2's deliberate move from 1024 to 1288 px (**O**, CLM-017)).

**Quantitative Model / Derivation:**

$$
\text{dpi} = \frac{L}{\ell_{\text{in}}}, \qquad x_h = \frac{s_{\text{pt}}/2}{72}\,\text{dpi}, \qquad N_{\text{tok}} = \frac{H'}{p\,m}\cdot\frac{W'}{p\,m}, \qquad \sigma = \frac{H'}{H} \;\Rightarrow\; x_h' = \sigma\,x_h
$$

where:
- $L$ is the rendered longest edge in pixels and $\ell_{\text{in}}$ the page's long side in inches (A4: $297/25.4 = 11.69$ in);
- $s_{\text{pt}}$ is the font size in points (72 pt per inch); $s_{\text{pt}}/2$ is the assumed x-height in points;
- $H', W'$ are the processor's output sides, multiples of $p\,m$ ($p\,m = 28$ for Qwen2-VL-class processors);
- $\sigma$ is the processor's linear scale factor.

Step by step:
1. Convert the render setting into DPI: longest edge over the page's long side in inches.
2. Convert font size into x-height pixels at that DPI.
3. Run `smart_resize` on the rendered size with the processor's actual bounds; read $H', W'$.
4. Multiply x-height by $\sigma = H'/H$ and count tokens as $(H'/28)(W'/28)$.

**Break cases:**
- Reporting the scan's DPI while the processor cap halved it: the stated resolution is not the seen resolution.
- Upgrading `transformers` and passing `max_pixels` to a processor where the kwarg is deprecated: check that the budget you set is the budget used (**O**, CLM-008).
- Very long receipts or panoramas: aspect ratio above 200 raises in `smart_resize` (**O**, CLM-008); slice the image instead.
- Carrying Tesseract's 10 px guidance over to a VLM: it is one engine's FAQ, not a VLM constant (**O**, CLM-030). The cross-check is consistent with this module's typography assumption ($5/72 \times 300 = 20.8$ px against the FAQ's "about 20"), but a VLM's knee must be measured.
- Upscaling everything for an OCR engine: Tesseract's LSTM engine appears to degrade again above about 30 px x-height (**O**, CLM-030), so "more pixels" is not monotone for every reader.

**Worked Example (A4 page, 1654 × 2339 px at 200 dpi, 10 pt body, 6 pt footnotes):**

Render sizes on the A4 long side (**D**, CLM-025):

| longest edge $L$ | dpi | x-height, 10 pt | x-height, 6 pt |
|---|---|---|---|
| 1024 (olmOCR v1) | 87.6 | 6.1 px | 3.6 px |
| 1288 (olmOCR 2) | 110.2 | 7.6 px | 4.6 px |
| 2048 | 175.1 | 12.2 px | 7.3 px |

Processor on the 200-dpi scan (x-height of 10 pt text $= 5/72 \times 200 = 13.9$ px) (**D**, CLM-025):
- `qwen-vl-utils` budget (12,845,056 px): `smart_resize` gives $2352 \times 1652$ px, $84 \times 59 = 4{,}956$ tokens; x-height stays about 13.9 px.
- `transformers` default (1,003,520 px): $1176 \times 840$ px, $42 \times 30 = 1{,}260$ tokens; scale $1176/2339 = 0.503$, x-height 7.0 px.
- A ten-page contract at the uncapped setting is 49,560 visual tokens before any text.

Same checkpoint, same scan, two packages: footnotes at 6 pt go from about 8.3 px to about 4.2 px x-height, and 10 pt body text from 13.9 px to 7.0 px. For scale only, both footnote sizes and the capped body text are below the 10 px under which Tesseract's FAQ gives "very little chance", and 4.2 px is below its ~8 px noise floor (**O**, CLM-030). Whether they are legible for this VLM is the LAB A measurement, not a lookup (**H**, CLM-029).

**Knowledge Check:** A form's legally binding footnote is 6 pt. Which knob do you change first: the processor's pixel cap, the PDF render DPI, or the model? Justify with an x-height and a token count. Why does doubling DPI cost four times the tokens?

**Guided Practice:** (a) Compute dpi, 10 pt x-height and Qwen tokens (`transformers` default cap) for a US Letter page (11 in long side) rendered at a 1288 px longest edge with width $1288 \times 8.5/11$. (b) For one real PDF page, save the exact pixel tensor your processor produced, convert it back to an image, and record its size next to the render size.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) dpi $= 1288/11 = 117.1$; x-height $5/72 \times 117.1 = 8.1$ px; the page ($1288 \times 995 = 1{,}281{,}560$ px) is already above the 1,003,520 px cap, so rounding to $1288 \times 1008$ px ($46 \times 36 = 1{,}656$ tokens) is not the answer: `smart_resize` rescales by $\beta = \sqrt{1{,}281{,}560 / 1{,}003{,}520} = 1.130$ and floors to $1120 \times 868$, $40 \times 31 = 1{,}240$ tokens; x-height scales by $1120/1288 = 0.87$ to 7.1 px.
  - (b) A table with render size, processor output size, $\sigma$, and a viewable image of what the model received.
- *Common Failure*: Counting tokens from the rounded render size without checking it against the cap (rounding *up* can also push a page that was just under the cap over it).
- *Diagnostic Hint*: Print `image_grid_thw` (or the equivalent) from the processor output; tokens are its product divided by the merge area.
- *Concept to Revisit*: Processor pixel cap; `smart_resize`.

**Learning Outcome:** Predict x-height in input pixels and visual tokens for a page under any render setting and processor cap, and show the image the model actually received.

*(Effort: 60m instruction, 30m practice)*

### Lesson 9.2 — Visual-Token Budgets for Pages: Tiles, Global Views, and Coarse-to-Fine Parsing

**Engineering Question:** How many visual tokens does a document-specialized model really spend on a page, and where should those tokens go?

**Concepts & Definitions:**
- **Tiled budget with a global view:** DeepSeek-OCR's paper lists native modes of 512 (64 tokens), 640 (100), 1024 (256) and 1280 (400) px, and a "Gundam" mode of $n$ 640-px tiles plus one 1024-px global view, written $n \times 100 + 256$ tokens (**O**, CLM-012).
- **Code-level token emission:** in the pinned DeepSeek-OCR vLLM code, `BASE_SIZE = 1024`, `IMAGE_SIZE = 640`, `CROP_MODE = True`, `MIN_CROPS = 2`, `MAX_CROPS = 6 # max:9`; `tokenize_with_images` uses `patch_size = 16`, `downsample_ratio = 4`, and emits `([tok] * num_queries_base + [tok]) * num_queries_base`, one more `[tok]`, then `([tok] * (num_queries * num_width_tiles) + [tok]) * (num_queries * num_height_tiles)`. Images at most 640 × 640 are not cropped; the grid is picked by closest aspect ratio (**O**, CLM-013).
- **Optical compression ratio:** text tokens decoded per vision token. DeepSeek-OCR's authors report about 97% precision below 10× and about 60% at 20× on the Fox benchmark (author-reported) (**O**, CLM-012). It is a property of one trained encoder–decoder pair on one benchmark, not a legibility law.
- **Variable global-plus-local budget:** DeepSeek-OCR 2 uses one 256-token global view plus 0–6 local crops of 144 tokens, 256–1120 tokens per image (**O**, CLM-014).
- **Coarse-to-fine (decoupled) parsing:** MinerU2.5 runs layout analysis on a 1036 × 1036 thumbnail, then recognizes native-resolution crops of detected regions, each capped at $2048 \times 28 \times 28$ px (**O**, CLM-015). A CVPR 2026 paper treats blank regions as redundant tokens and selects valid regions before recognition (**O**, CLM-024).

**Mechanism Explanation:**
- A page is mostly margin and whitespace. Uniform tiling spends tokens on empty areas in proportion to area; coarse-to-fine spends high-resolution tokens only where layout found content.
- Every tiling scheme has bookkeeping tokens: row-end markers ("newline" tokens per row of the token grid) and separators between views. Papers usually omit them in shorthand. Your KV cache and prefill time do not.
- Version pinning matters twice: the default `MAX_CROPS` is 6 in the pinned config while the comment says 9 is allowed, and DeepSeek-OCR 2's table compares against "DeepSeek-OCR (9-crops)" at 1,156 tokens, the shorthand $9 \times 100 + 256$ (**O**, CLM-014).
- Token-reduction frontier: "Carry the Fine Print" reports 95.42 OmniDocBench Overall at 50% of visual tokens versus 96.09 uncompressed on Ovis, and argues visual salience is a poor proxy for which tokens matter for transcription (author-reported) (**O**, CLM-024). Generic token pruning from Vision-Language Module 12 should be re-validated on small print before use on documents.

**Quantitative Model / Derivation:**

$$
q = \frac{S}{p\,r}, \qquad N_{\text{global}} = (q_b + 1)\,q_b + 1, \qquad N_{\text{local}} = (q\,w + 1)\,(q\,h), \qquad N_{\text{paper}} = w\,h\,q^2 + q_b^2
$$

where:
- $S$ is the view size in pixels (640 for tiles, 1024 for the global view), $p = 16$ the patch size and $r = 4$ the downsample ratio, so $q = 10$ per tile and $q_b = 16$ for the global view;
- $w \times h$ is the tile grid (width × height) chosen by `count_tiles`, with $2 \le w h \le 6$ by default;
- the "+1" terms are row-end markers and the separator that the code emits;
- $N_{\text{paper}}$ is the paper's $n \times 100 + 256$ with $n = w h$.

Step by step:
1. Choose the grid: among $(w, h)$ with $2 \le wh \le 6$, take the aspect ratio closest to the page's.
2. Count the global view: $q_b$ rows of $q_b$ tokens, each followed by a row-end token, then one separator.
3. Count local tiles: $q h$ rows of $q w$ tokens, each followed by a row-end token.
4. Compare with the paper shorthand; the difference is bookkeeping.

**Break cases:**
- Budgeting KV memory from the shorthand: under-counts by 47 tokens on an A4 page here, more on larger grids.
- Changing `MAX_CROPS` to 9 to match a paper table: the code count for a 3 × 3 grid is 1,203, not 1,156 (**D**, CLM-026).
- Compressing tokens with a salience-based pruner: small print and footnotes are low-salience by construction (**O**, CLM-024).
- Reading the 97%/60% compression figures as "a page needs at most 100 tokens": they are Fox-benchmark results for one model (**O**, CLM-012).

**Worked Example (1654 × 2339 page, default config):**
- Aspect $1654/2339 = 0.707$; the closest allowed grid is $w \times h = 2 \times 3$ (ratio 0.667).
- Global: $(16 + 1) \times 16 + 1 = 273$; local: $(10 \cdot 2 + 1) \times (10 \cdot 3) = 630$; total **903** tokens (**D**, CLM-026).
- Paper shorthand: $6 \times 100 + 256 = 856$; the 47 extra tokens are 16 + 30 row-end tokens and 1 separator.
- DeepSeek-OCR 2 on the same page: between 256 and $256 + 6 \times 144 = 1{,}120$ tokens depending on how many local crops it uses (**D**, CLM-026).
- MinerU2.5 crop cap $2048 \times 28 \times 28 = 1{,}605{,}632$ px; if one token covers $28 \times 28$ px, that is 2,048 tokens per crop (assumption stated in CLM-026).
- Compare the Qwen-class page of Lesson 9.1: 1,260 tokens capped, 4,956 uncapped.

**Knowledge Check:** Why does the code count exceed the paper count, and by how much for a $w \times h$ grid in general? When would coarse-to-fine parsing spend *more* tokens than uniform tiling?

**Guided Practice:** (a) Derive the general excess $N_{\text{global}} + N_{\text{local}} - N_{\text{paper}}$ in terms of $q_b$, $q$ and $h$. (b) Run the pinned DeepSeek-OCR (or another tiled document model) preprocessing on five pages of different aspect ratios and log grid and token count per page.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) Excess $= q_b + 1 + q h$: 17 + 30 = 47 for the A4 page; for a 3 × 3 grid 17 + 30 = 47 as well, with total 1,203.
  - (b) A table of page size, chosen grid, emitted tokens (from the tokenizer output, not the formula) and the shorthand.
- *Common Failure*: Counting tokens from the paper's mode table instead of from the emitted sequence.
- *Diagnostic Hint*: Count image-placeholder tokens in the tokenized prompt; that is the number the KV cache sees.
- *Concept to Revisit*: Tile grid selection; bookkeeping tokens.

**Learning Outcome:** Count the visual tokens a document model emits from its pinned code, reconcile them with paper shorthand, and choose uniform tiling or coarse-to-fine allocation for a page type.

*(Effort: 60m instruction, 30m practice)*

### Lesson 9.3 — OCR Pipelines Versus OCR-Free Models

**Engineering Question:** When should a document system read text with an OCR engine first, and when should a VLM read the pixels directly?

**Concepts & Definitions:**
- **OCR pipeline:** OCR engine (text plus word boxes) → optional layout model → language model over the text. Every extracted string traces to a box.
- **OCR-free model:** an image encoder and text decoder trained to emit the target text or structure directly. Donut is the classic example; its authors argue OCR errors bound OCR-based baselines (**O**, CLM-010). Pix2Struct uses variable-resolution, aspect-preserving patch input (**O**, CLM-010). Nougat converts academic PDFs to markup (**O**, CLM-011).
- **OCR-substring upper bound:** in DocVQA's baseline table, the share of answers that appear as a substring of the OCR output is 85.64% (val) / 87.00% (test); it caps any extractive model that can only copy OCR tokens from that engine. Human performance is ANLS 0.981 (**O**, CLM-003).
- **Field accuracy:** the probability an entire field is exactly right. For independent per-character errors it is a product (**D**, CLM-028).
- **Anchored prompting:** olmOCR's authors report that prompting with the image alone makes the model invent text, and add text and layout from the PDF as an anchor (**O**, CLM-016).
- **Transcription faithfulness:** whether the output is what is written, including typos and variant spellings. General VLMs "correct" perturbed words more than OCR-specialized VLMs and traditional OCR (**O**, CLM-023).

**Mechanism Explanation:**
- The two designs fail differently. A pipeline compounds errors visibly: a misread character stays wrong downstream, but it has a box and a confidence. An OCR-free model can emit a fluent string that is not on the page, with nothing to check it against.
- Pipelines lose information before the language model: reading order across columns, table structure, checkboxes, handwriting and charts are partly or wholly lost by plain text extraction. OCR-free models keep the pixels, at the cost of a pixel budget (Lesson 9.1) and generative failure modes (Lesson 9.7).
- Hybrids are now common: olmOCR anchors the VLM with PDF-layer text when present (**O**, CLM-016); MinerU2.5 separates layout from recognition (**O**, CLM-015).
- Classic OCR engine accuracy is dated and corpus-specific. Tesseract 2.0 on the UNLV 1995 300 dpi binary test sets had 1.61–2.22% character error (about 98% character accuracy) and 2.62–4.95% non-stopword word error, and its author already called it "behind the leading commercial engines" (ICDAR 2007) (**O**, CLM-031). On the OmniDocBench v1.0 OCR subset, text edit distance for EN / ZH / Mixed is 0.071 / 0.055 / 0.118 for PaddleOCR and 0.179 / 0.553 / 0.553 for Tesseract OCR 5, rising to 0.979 / 0.982 on pages rotated 90° / 270° (author-reported; language-pack setup not checked) (**O**, CLM-031). Edit distance after OmniDocBench's normalization (Lesson 9.4) is not character accuracy; measure your engine on your corpus in LAB C.
- Faithfulness is a separate axis from accuracy. On English text with perturbed words, general VLMs lose up to 6.9 WER points, OCR VLMs 0.1–3.4 and traditional OCR under 0.8 (author-reported) (**O**, CLM-023). For legal, medical and archival text, "corrected" output is wrong output.

**Quantitative Model / Derivation:**

$$
P(\text{field exact}) = (1 - e)^{k}, \qquad \text{EM} = \mathbb{1}[\,\text{norm}(o) = \text{norm}(a)\,], \qquad \text{prov}(o) = \mathbb{1}[\,o \subseteq \text{OCR}(\text{page}) \;\lor\; o \subseteq \text{OCR}(\text{crop})\,]
$$

where:
- $e$ is a per-character error rate and $k$ the field length, under an independence assumption;
- $\text{norm}$ is a declared normalization (case, whitespace, thousands separators) written down before scoring;
- $\text{prov}$ checks that the VLM's answer occurs on the page (via an OCR pass) or inside the crop of the box it returned (Module 08 contract).

Step by step:
1. Fix the field list and a normalization per field type (IDs exact, amounts numeric, names case-folded).
2. Score each system by exact match per field.
3. For every VLM answer, run the provenance check; count answers with no on-page support.
4. Report field accuracy, provenance failures and token cost per page together.

**Break cases:**
- Per-character accuracy quoted as field accuracy: a 2% character error rate loses almost one 10-character field in five.
- OCR-free model on a degraded scan with tiny text: misses small text at constrained resolution (**O**, CLM-010).
- Pipeline on a two-column page with a table spanning columns: reading order interleaves the columns.
- VLM asked to transcribe a historical document: modern spellings substituted, invisible to CER (**O**, CLM-023).

**Worked Example (field exactness):**
- 2% per-character error, 10-character invoice number, independent errors: $0.98^{10} = 0.817$, so 18.3% of fields are wrong (**D**, CLM-028).
- DocVQA OCR-substring ceiling: an extractive pipeline built on that OCR cannot exceed 87.00% on the test split, whereas humans reach ANLS 0.981 (**O**, CLM-003). The gap is OCR loss, not language-model loss.
- Tesseract 2.0's best UNLV character error (1.61%, news) under the same assumption gives $0.9839^{10} = 0.850$ field exactness for a 10-character ID: a 1995 test set, an old engine, an illustration of scale only (**D**, CLM-028).
- Real errors cluster (smudges, fonts), which concentrates them in fewer fields; at a fixed character error rate the independence product therefore tends to understate field exactness. It is an intuition, not a prediction; measure field accuracy.

**Knowledge Check:** Name one document type where you expect an OCR-free VLM to beat a pipeline and one where you expect the reverse; state the mechanism. Why is a provenance failure more dangerous than a misread character?

**Guided Practice:** (a) Find the per-character error rate that gives 95% exactness for a 10-character field. (b) On 20 invoices, extract invoice number, date and total with an OCR pipeline and with a VLM; for each VLM answer run the provenance check.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) $e = 1 - 0.95^{1/10} = 0.0051$, about 0.5%.
  - (b) Per-field exact match for both systems, provenance-failure count for the VLM, tokens per page, and a list of disagreements sorted by field type.
- *Common Failure*: Scoring the VLM with ANLS and the pipeline with exact match, then comparing.
- *Diagnostic Hint*: Numbers and IDs expose the difference first; sort disagreements by field type.
- *Concept to Revisit*: Field accuracy; transcription faithfulness.

**Learning Outcome:** Choose and defend a pipeline, OCR-free or hybrid design using field-level, provenance-checked and faithfulness-checked evidence.

*(Effort: 60m instruction, 30m practice)*

### Lesson 9.4 — Layout, Reading Order, Tables, Charts and Formulas: Structure Metrics

**Engineering Question:** When the characters are right, how do you measure whether the document's structure is right, and which metric hides which error?

**Concepts & Definitions:**
- **Page-parsing composite:** OmniDocBench reports $\text{Overall} = ((1 - \text{Text Edit Distance}) \times 100 + \text{Table TEDS} + \text{Formula CDM}) / 3$, per its README at the pinned commit (**O**, CLM-020); `src/runtime/eval_report.py` computes it from the text-block page average, CDM and TEDS (**O**, CLM-032). `src/core/metrics.py` and `src/core/pipeline_eval.py` only aggregate and orchestrate.
- **OmniDocBench text normalization:** in `src/core/preprocess/data_preprocess.py`, `clean_string` replaces circled digits, removes tabs and newlines, then applies `re.sub(r'[^\w\u4e00-\u9fff]', '', ...)`: every space, punctuation mark and symbol is deleted (underscore kept), with no lowercasing and no NFKC. `12.50`, `1.250` and `-1,250` all become `1250`. `call_Edit_dist` in `src/metrics/cal_metric.py` scores each sample as Levenshtein / max length, each page as $\sum \text{edits} / \sum \text{max len}$, and averages pages unweighted (**O**, CLM-032).
- **OmniDocBench text categories:** text scoring excludes figure and table captions and footnotes, headers, footers, page footnotes, page numbers, equation captions and code blocks (`src/dataset/end2end_dataset.py` L2260) (**O**, CLM-032).
- **Unit-test scoring:** olmOCR-Bench is 7,010 binary tests over 1,403 PDFs (**O**, CLM-016). The pinned `olmocr/bench/tests.py` defines `normalize_text` (NFC, Markdown markers, quotes/dashes), `TextPresenceTest` with fuzzy threshold $1 - \text{max\_diffs}/\text{len}$, `TextOrderTest`, `TableTest` (cell plus neighbour/heading relations) and `BaselineTest` (`max_repeats: int = 30`, blank-page `max_length`) (**O**, CLM-019).
- **Unit tests as rewards:** olmOCR 2 trains with those binary unit tests as RL rewards (**O**, CLM-017).
- **Chart QA:** ChartQA has 20,882 charts with 9,608 human-written and 23,111 machine-generated questions; CharXiv has 2,323 real arXiv charts, where its authors report GPT-4o at 47.1% versus humans at 80.5% on reasoning questions (2024 models; dated, author-reported) (**O**, CLM-004).

**Mechanism Explanation:**
- A single edit distance over the whole page treats a swapped column order as many edits, but a dropped table row as few. With OmniDocBench's normalization it cannot see a sign flip, a moved decimal point or a dropped thousands separator at all, because those characters are deleted before the distance is computed (**O**, CLM-032).
- What a benchmark does not score, it cannot reward or penalize: OmniDocBench's text score contains no footnotes, captions, headers or page numbers (**O**, CLM-032). A model that misreads every 6 pt footnote (Lesson 9.1) loses nothing on it.
- Table metrics compare structure (rows, columns, spans) as well as cell text. A table that is right cell-by-cell but has one merged header shifted can score well on text and badly on structure, or the reverse.
- Unit tests ask narrow questions ("this cell is to the right of that heading", "this sentence comes before that one", "no line repeats more than 30 times"). They are interpretable per failure and can be used as rewards, but they only cover what someone wrote a test for.
- Composite scores average incomparable things. A one-point Overall change can be a formula improvement hiding a table regression; always read the components.
- Chart answers need value extraction plus reasoning; synthetic chart sets (ChartQA-M) and real paper charts (CharXiv) differ enough that a score on one says little about the other (**O**, CLM-004).

**Quantitative Model / Derivation:**

$$
\text{Overall} = \frac{(1 - d_{\text{text}})\cdot 100 + \text{TEDS} + \text{CDM}}{3}, \qquad \text{pass}_{\text{presence}} \iff \text{sim}(o, a) \ge 1 - \frac{\text{max\_diffs}}{|a|}
$$

where:
- $d_{\text{text}}$ is the normalized text edit distance in $[0, 1]$; TEDS and CDM are on a 0–100 scale;
- $\text{sim}$ is the fuzzy similarity used by `TextPresenceTest`, $|a|$ the length of the expected string, `max_diffs` the allowed edits.

Step by step:
1. Compute each component separately on the same page set and benchmark version.
2. Average to Overall only for the headline; keep the components in the report.
3. For unit tests, report pass rate per test type, not only overall.

**Break cases:**
- A model improves CDM by 6 points and loses 6 TEDS points: Overall is unchanged, but invoice tables regressed.
- A unit-test suite with no `TableTest` cases on spanning headers: the suite cannot see that failure.
- Comparing Overall across OmniDocBench versions (Lesson 9.6).
- Reading OmniDocBench text edit distance as evidence for amounts or legal footnotes: `-1,250.00` read as `1250.00` costs 0 edits, and footnotes are not scored (**O**, CLM-032).

**Worked Example (component masking):**
- Model A: text edit distance 0.10, TEDS 80, CDM 70 → $(90 + 80 + 70)/3 = 80.0$.
- Model B: 0.10, 74, 76 → $(90 + 74 + 76)/3 = 80.0$. Same Overall, table score 6 points worse (**D**, CLM-027).
- `TextPresenceTest` with `max_diffs` 2 on a 20-character string: threshold $1 - 2/20 = 0.90$ (**D**, CLM-027).
- OmniDocBench normalization on an amount: gold `Total: -1,250.00`, prediction `Total 1250.00`. Both normalize to `Total125000`, distance 0, a perfect text score for a sign error. Gold `12.50` against prediction `1.250` also scores 0 edits (**O**, CLM-032; run in §06).

**Knowledge Check:** Why can reading-order errors be cheap under page-level edit distance yet catastrophic for a downstream RAG chunker? Which olmOCR-Bench test type would catch a repetition loop? Name two invoice errors that OmniDocBench's text score cannot see.

**Guided Practice:** (a) Model C has text edit distance 0.05, TEDS 70, CDM 75; is its Overall above A's? (b) Write five unit tests for one of your own documents (presence, order, table relation, baseline) and run them against two systems.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) $(95 + 70 + 75)/3 = 80.0$, equal again; three different profiles tie.
  - (b) A per-test pass table and one failure that the page-level edit distance did not reveal.
- *Common Failure*: Reporting only Overall.
- *Diagnostic Hint*: Diff the Markdown of two systems on the page with the largest TEDS gap before trusting any aggregate.
- *Concept to Revisit*: Composite metric; unit-test scoring.

**Learning Outcome:** Measure text, table, formula, chart and reading-order quality separately, and design unit tests for the structures a business process depends on.

*(Effort: 60m instruction, 30m practice)*

### Lesson 9.5 — Document QA Scoring Contracts: ANLS, Relaxed Accuracy, and Containment

**Engineering Question:** When a benchmark says a model scores 90 on document QA, what exactly counted as correct, and which wrong answers did it accept?

**Concepts & Definitions:**
- **ANLS:** for each question take the best similarity over accepted answers, where similarity is $1 - \text{NL}$ if $\text{NL} < \tau$ and 0 otherwise, with $\tau = 0.5$; average over questions. The definition and "We define a threshold τ = 0.5" are from the ST-VQA paper (**O**, CLM-001). DocVQA adopts ANLS as its primary metric (**O**, CLM-003). The paper writes the cases as $\text{NL} < \tau$ and $\text{NL} > \tau$, so $\text{NL} = \tau$ is unspecified there (**O**, CLM-001).
- **lmms-eval ANLS:** at the pinned commit, `anls` computes the distance on lowercased, whitespace-collapsed strings, normalizes by `max(len(answer.upper()), len(pred.upper()))`, sets `question_result = 1 - min(values)` and zeroes it only if `question_result < thresh_hold`, so $\text{NL} = 0.5$ keeps 0.5 (**O**, CLM-002).
- **Relaxed accuracy (ChartQA):** a numeric answer is correct "if it is within 5% of the gold"; non-numeric answers need exact match (**O**, CLM-004). The lmms-eval `relaxed_correctness` uses `max_relative_change = 0.05`, takes the numeric branch only `if prediction_float is not None and target_float:` and otherwise compares lowercased strings; `_to_float` divides `%` strings by 100 (**O**, CLM-005).
- **Containment (OCRBench):** lmms-eval `ocrbench_process_results` scores 1 `if answer in predict` after fullwidth folding and lowercasing (HME100k strips all spaces), and `ocrbench_aggregate_accuracy` returns `Final_score / 1000` (**O**, CLM-006).
- **Test-server splits:** lmms-eval's DocVQA test path only writes a submission file because labels are not local (**O**, CLM-002).

**Mechanism Explanation:**
- Each metric encodes a contract. ANLS gives partial credit for near-misses (good for OCR noise in free text, bad for amounts and IDs). Relaxed accuracy forgives numeric approximation (good for values read off a bar, bad for years and codes). Containment forgives verbosity (good for chatty models, bad when the gold is a substring of a wrong answer).
- The relative tolerance scales with the gold value: 5% of 2021 is 101.05, so any year from 1920 to 2122 passes (1919 and 2123 fail). For gold 0, `target_float` is falsy and the code falls back to string comparison (**O**, CLM-005).
- `%` handling: "45%" parses to 0.45, so it matches gold "0.45" and fails gold "45" (**D**, CLM-027).
- Containment with a one-digit gold: "5" is contained in "15", "50" and "2025" (**D**, CLM-027).
- Implementations differ. The ST-VQA boundary, lmms-eval's raw-length denominator and its whitespace collapsing are each a small difference; a score without the name and commit of its scorer is not reproducible.

**Quantitative Model / Derivation:**

$$
\text{ANLS} = \frac{1}{Q}\sum_{i=1}^{Q}\max_j s(a_{ij}, o_i), \quad s = \begin{cases} 1 - \text{NL}(a_{ij}, o_i) & \text{NL} < \tau \\ 0 & \text{NL} > \tau \end{cases}, \quad \text{NL}(a, o) = \frac{\text{lev}(a, o)}{\max(|a|, |o|)}
$$

$$
\text{relaxed}(o, a) = \mathbb{1}\!\left[\frac{|o - a|}{|a|} \le \delta\right] \;(a \ne 0,\ \delta = 0.05), \qquad \text{contain}(o, a) = \mathbb{1}[\,a \subseteq o\,]
$$

where:
- $Q$ is the number of questions, $a_{ij}$ the $j$-th accepted answer and $o_i$ the output;
- $\text{lev}$ is Levenshtein distance; $\tau = 0.5$;
- $\delta$ is the relative tolerance; $a \subseteq o$ means substring after the scorer's normalization.

Step by step:
1. Normalize both strings exactly as the scorer does (case, whitespace, fullwidth).
2. Compute the distance, the relative change or the substring test.
3. Apply the threshold and its boundary rule.
4. Aggregate (mean, or sum / 1000 for OCRBench).

**Break cases:**
- Relaxed accuracy on years, IDs or codes: wrong years pass.
- Containment on short golds: superstrings pass, and a model that lists many candidates scores well.
- ANLS on amounts: one wrong digit keeps most of the credit.
- Running DocVQA "test" locally and reading the submission-file step as a score.

**Worked Example (lenient passes, all computed in §06) (**D**, CLM-027):**

| metric | gold | prediction | score | correct? |
|---|---|---|---|---|
| relaxed | 2021 | 2019 | 0.099% change → 1 | no |
| relaxed | 50 | 52 | 4% → 1 | approx. |
| relaxed | 50 | 52.6 | 5.2% → 0 | approx. |
| relaxed | 0 | 0.001 | string compare → 0 | — |
| ANLS | 1,250.00 | 1,280.00 | 0.875 | no |
| ANLS | 15 | 5 | 0.5 (kept by lmms-eval) | no |
| ANLS | INV-20481 | the number is inv-20481 | 0 | yes |
| containment | INV-20481 | the number is inv-20481 | 1 | yes |
| containment | 5 | 15 | 1 | no |

Invoice IDs (from the old module): `INV-2048I` scores ANLS 0.889 and `20481` 0.556, mean 0.72, while exact match is 0 for both (**D**, CLM-028).

**Knowledge Check:** For a gold value of 2021, what range of numeric predictions does relaxed accuracy accept? Which metric would you use for invoice totals, and what normalization would you declare?

**Guided Practice:** (a) Compute the ANLS of `1,25O.00` (letter O) against `1,250.00`. (b) Re-score 200 ChartQA predictions from one model with relaxed accuracy and with exact match restricted to questions whose gold is a year, and report the disagreement count.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) One substitution in 8 characters: $1 - 1/8 = 0.875$, the same score as the wrong amount `1,280.00`.
  - (b) A count of year questions where relaxed accuracy marks a wrong year correct, with three examples.
- *Common Failure*: Reporting "ANLS" without saying which implementation and commit computed it.
- *Diagnostic Hint*: Sort scored items by "metric says correct, exact match says wrong"; that list is the metric's leniency.
- *Concept to Revisit*: Threshold boundary; relative tolerance; containment.

**Learning Outcome:** Implement and audit ANLS, relaxed accuracy and containment, state each one's leniency with counterexamples, and choose a field-appropriate metric.

*(Effort: 60m instruction, 30m practice)*

### Lesson 9.6 — Benchmark Versions and Capture Conditions

**Engineering Question:** Is a document score from one paper comparable to a score from another, and does it predict accuracy on your phone photos?

**Concepts & Definitions:**
- **DocVQA:** 50,000 questions on 12,767 images, split 80-10-10: train 39,463 / 10,194, val 5,349 / 1,286, test 5,188 / 1,287 (questions / images) (**O**, CLM-003).
- **ChartQA splits:** human test 625 charts / 1,250 questions; machine test 987 / 1,250 (**O**, CLM-004).
- **OCRBench:** 1,000 QA pairs in five components: text recognition 300, scene-text VQA 200, document VQA 200, key information extraction 200, handwritten math expression recognition 100 (**O**, CLM-006). **OCRBench v2:** 31 scenarios, 23 tasks, 10,000 QA plus 1,500 private images; its authors report most LMMs below 50/100 (**O**, CLM-007).
- **Benchmark version drift:** OmniDocBench's paper describes 981 pages of 9 types; DeepSeek-OCR 2 evaluates on v1.5 with 1,355 pages; the repository README at the pinned commit describes 1,651 pages of 10 types (v1.6 merged 2026-04-10, v1.7 news 2026-04-30). Scores across versions are not comparable (**O**, CLM-020).
- **Capture-condition shift:** PureDocBench evaluates 58 models on clean, digital-degraded and real-world tracks; the best three-track average is 79.69/100, and the mean drop from clean is 3.34 points (digital) and 11.61 points (real) (author-reported) (**O**, CLM-022).

**Mechanism Explanation:**
- Benchmarks are software. Pages are added, annotations corrected and categories split; the name stays the same. A leaderboard mixing v1.0 and v1.5 numbers compares different exams.
- Most benchmark pages are clean renders or good scans. Production input is phone photos with perspective, shadows, blur and compression. The capture gap is larger than most model-to-model gaps on the clean track (**O**, CLM-022).
- Private or server-held test sets (DocVQA test, OCRBench v2's private images) reduce contamination but make local scoring impossible; know which split a number came from.
- A component-weighted benchmark (OCRBench's 300/200/200/200/100) changes meaning if a model is strong on one component: report the components.

**Quantitative Model / Derivation:**

$$
\Delta_{\text{capture}} = \bar{S}_{\text{clean}} - \bar{S}_{\text{real}}, \qquad \text{comparable}(S_1, S_2) \iff (\text{benchmark}, \text{version}, \text{split}, \text{scorer@commit}, \text{prompt})_1 = (\cdot)_2
$$

where:
- $\bar{S}$ is the mean score over models on a track;
- the comparability tuple is the minimum provenance a reported score needs.

Step by step:
1. Record benchmark name, version or commit, split, scorer and commit, prompt and preprocessing config.
2. Refuse to rank scores whose tuples differ.
3. Build a capture slice from your own traffic; report the clean-to-real drop for your top candidates.

**Break cases:**
- Copying an OmniDocBench number from a 2025 paper into a 2026 comparison table.
- Citing DocVQA "test" ANLS produced on val.
- Choosing a model on clean-render scores for a mobile-capture product.

**Worked Example:**
- DocVQA split sums: $39{,}463 + 5{,}349 + 5{,}188 = 50{,}000$ questions and $10{,}194 + 1{,}286 + 1{,}287 = 12{,}767$ images (**O**, CLM-003).
- OCRBench: $300 + 200 + 200 + 200 + 100 = 1{,}000$; a model with all recognition items right and nothing else scores 0.300 (**O**, CLM-006).
- OmniDocBench pages: $981 \to 1{,}355 \to 1{,}651$, a 68% growth from the paper to the pinned README (**D**, CLM-027).
- PureDocBench: the real-capture mean drop (11.61) is about 3.5 times the digital-degradation drop (3.34) (**D**, CLM-027).

**Knowledge Check:** Two papers report OmniDocBench Overall 89 and 91. What five things must you check before saying one model is better? Why can a private test set and a public leaderboard disagree?

**Guided Practice:** (a) What share of the OmniDocBench pages at the pinned README did not exist in the paper version? (b) Build a 50-page real-capture slice (phone photos of documents you also have as PDFs) and score two systems on the clean and captured versions.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) $(1651 - 981)/1651 = 40.6\%$.
  - (b) Paired clean-vs-capture scores per system with the drop and its uncertainty.
- *Common Failure*: A results table whose rows came from different benchmark versions.
- *Diagnostic Hint*: Put the version and scorer commit in the table header; mismatches become visible.
- *Concept to Revisit*: Version drift; capture shift.

**Learning Outcome:** Report document benchmark scores with full provenance, refuse invalid comparisons, and measure the clean-to-capture gap on your own traffic.

*(Effort: 60m instruction, 30m practice)*

### Lesson 9.7 — Generative OCR Failure Modes and Decode Guardrails

**Engineering Question:** Which failures does a VLM-based OCR system have that a classic engine does not, and how do you detect and bound them in production?

**Concepts & Definitions:**
- **Repetition loop:** the decoder repeats a sentence or table row until the token limit. Nougat's authors observed it on 1.5% of test pages, more out of domain (**O**, CLM-011). olmOCR names degeneration into repetition as the most common failure (**O**, CLM-016). DeepSeek-OCR 2 reports production repetition rates falling from 6.25% to 4.17% (online image logs) and from 3.69% to 2.88% (PDF pretrain data) relative to DeepSeek-OCR (author-reported) (**O**, CLM-014).
- **Blank-page hallucination:** text produced for an empty page. A user reported olmOCR returning a passage of "The Art of War" for a blank scan, and the maintainer traced it to blank pages being skipped in training ([olmocr issue #292](https://github.com/allenai/olmocr/issues/292), closed; anecdotal).
- **Silent normalization:** orthographic normalization, spurious text and semantic substitution that CER/WER barely register; named entities suffer most in a historical-document study (**O**, CLM-023).
- **Decode guardrails:** the pinned olmocr pipeline retries a page with `TEMPERATURE_BY_ATTEMPT = [0.1, 0.1, 0.2, 0.3, 0.5, 0.8, 0.9, 1.0]`, `--max_page_retries` 8, and discards a document when the share of fallback pages exceeds `--max_page_error_rate` 0.004; `build_page_query` accepts rotations 0/90/180/270 (**O**, CLM-018).
- **Repeat test:** `BaselineTest` in olmOCR-Bench fails output with more than `max_repeats` (30) repeats, and checks blank pages against a `max_length` (**O**, CLM-019).

**Mechanism Explanation:**
- An autoregressive decoder conditions on its own output. Once a line repeats, repeating again is likely; without a stopping rule it runs to the token limit. Dense, repetitive layouts (tables, forms, lists) are where loops start.
- A model trained only on pages with text has never been rewarded for emitting nothing. Given a blank page, it emits a likely document.
- A language-model decoder has a prior over spelling and names. Where the pixels are ambiguous, the prior wins and the output is a normalized version of the page.
- Dense tables add sign flips and dropped tables; a maintainer noted dense data remains an issue ([olmocr issue #41](https://github.com/allenai/olmocr/issues/41), closed; anecdotal).
- A user reported 9.2% catastrophic loop/duplication failures on 600 historical newspaper images with DeepSeek-OCR ([DeepSeek-OCR issue #151](https://github.com/deepseek-ai/DeepSeek-OCR/issues/151), open, revision unpinned, not reproduced). Treat this as a reason to measure, not as a rate. A further open free-OCR hallucination report is [issue #191](https://github.com/deepseek-ai/DeepSeek-OCR/issues/191) (anecdotal).
- Hypothesis for LAB E: on out-of-domain pages, repetition and blank-page hallucination rates exceed the in-domain rates papers report, and a retry ladder plus repeat detector lowers them at a measurable token cost (**H**, CLM-021).

**Quantitative Model / Derivation:**

$$
\text{rep}(o) = \max_{\ell}\ \#\{\text{consecutive copies of line } \ell\}, \qquad \text{flag} = \mathbb{1}[\text{rep}(o) > R], \qquad \text{discard}(D) = \mathbb{1}\!\left[\frac{f_D}{n_D} > \epsilon\right]
$$

where:
- $R$ is the repeat threshold (30 in `BaselineTest`);
- $f_D$ is the number of pages in document $D$ that exhausted retries and fell back, $n_D$ its page count, $\epsilon = 0.004$ the pinned olmocr default;
- each retry uses the next temperature in the ladder.

Step by step:
1. Decode at low temperature.
2. Check the output: repeat count, length versus page ink, and (for anchored pipelines) overlap with the PDF text layer.
3. On failure, retry at the next temperature; after the last attempt, mark the page as fallback.
4. Discard or route to human review any document whose fallback share exceeds $\epsilon$.
5. Log every retry; retries are tokens you pay for.

**Break cases:**
- Raising `max_new_tokens` to "fix" truncated tables: loops now cost more tokens before failing.
- Blank-page check missing: blank separator pages in scanned batches get invented text.
- A CER-only regression test: silent correction passes.
- Retrying at high temperature without a check: a different hallucination replaces the first.

**Worked Example:**
- The retry ladder has 8 temperatures, matching `--max_page_retries` 8 (**O**, CLM-018).
- A 500-page filing tolerates $500 \times 0.004 = 2$ fallback pages; a third discards the document, assuming the pipeline's strict ">" (**D**, CLM-027).
- DeepSeek-OCR 2's online-log repetition rate falls by $(6.25 - 4.17)/6.25 = 33.3\%$ relative (**D**, CLM-027), still about one page in 24.
- A detector line: a 31st consecutive copy of `| 0.00 | 0.00 |` trips `rep > 30`.

**Knowledge Check:** Why does a decoder trained only on non-empty pages hallucinate on blank pages? Why is a retry at higher temperature safe only with a check after it?

**Guided Practice:** (a) For a 120-page document and $\epsilon = 0.004$, how many fallback pages are tolerated? (b) Feed 30 blank pages, 30 pages with repeated table rows and 30 pages with deliberately misspelled names into one VLM OCR system; record repetition, invented text and silent corrections.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) $120 \times 0.004 = 0.48$, so zero: any fallback discards a 120-page document.
  - (b) A table of failure counts by page type, with three example outputs per failure.
- *Common Failure*: Measuring only CER on clean pages and declaring the system safe.
- *Diagnostic Hint*: Always include blank pages and known-misspelled text in the regression set.
- *Concept to Revisit*: Repetition loop; silent normalization; retry ladder.

**Learning Outcome:** Detect repetition loops, blank-page hallucination and silent normalization, and deploy retries, repeat detection and page-fallback limits with logged cost.

*(Effort: 60m instruction, 30m practice)*

## 05 Literature & Production Source Map

**REFERENCE / BASELINE**
- [Scene Text Visual Question Answering](https://arxiv.org/abs/1905.13648) — Biten et al., ICCV 2019. Reading pointer: p.5, the ANLS definition and "We define a threshold τ = 0.5" (**O**, CLM-001).
- [DocVQA: A Dataset for VQA on Document Images](https://arxiv.org/abs/2007.00398) — Mathew et al., WACV 2021. Reading pointers: §3.2 splits; §5.1 ANLS as primary metric; the baseline table with human ANLS 0.981 and the OCR-substring upper bound (**O**, CLM-003).
- [ChartQA](https://arxiv.org/abs/2203.10244) — Masry et al., Findings of ACL 2022. Reading pointers: Table 2 splits; p.7 relaxed accuracy (**O**, CLM-004).
- [OCRBench: On the Hidden Mystery of OCR in Large Multimodal Models](https://arxiv.org/abs/2305.07895) — Liu et al. (2023). Reading pointer: p.5, five components (**O**, CLM-006).
- [OCR-free Document Understanding Transformer (Donut)](https://arxiv.org/abs/2111.15664) — Kim et al., ECCV 2022. Reading pointers: §3.4 and Fig. 7(c), resolution; p.11 limitations (**O**, CLM-010).
- [Pix2Struct](https://arxiv.org/abs/2210.03347) — Lee et al., ICML 2023. Reading pointer: §2, variable-resolution input (**O**, CLM-010).
- [Nougat](https://arxiv.org/abs/2308.13418) — Blecher et al. (2023). Reading pointers: §3.1 input size; §5.4 repetition (**O**, CLM-011).
- [An Overview of the Tesseract OCR Engine](https://research.google.com/pubs/archive/33418.pdf) — Smith, ICDAR 2007. Reading pointer: §8, Table 1, UNLV character and word error (dated baseline) (**O**, CLM-031). Size guidance: tessdoc `tess3/FAQ-Old.md`, "Is there a Minimum / Maximum Text Size?" (**O**, CLM-030).

**CURRENT DEFAULT** (the module's recommended baseline, derived from CLM-008, CLM-016, CLM-018, CLM-019 and CLM-020; not a survey of industry adoption): render at a stated longest edge and verify the processor output size and x-height on the pixels the model received; budget tokens from emitted sequences; use a document-specialized VLM or a decoupled layout-then-recognition parser with PDF-text anchoring where a text layer exists; keep a classic OCR pipeline as a measured baseline and as a provenance checker; score business fields by exact match after declared normalization, structure by component metrics and unit tests; decode with a retry ladder, repeat detector, blank-page check and page-fallback limit; report every score with benchmark version, split and scorer commit.

**WORKLOAD-DEPENDENT:**
- render size and pixel cap against font sizes and token cost (Lesson 9.1);
- uniform tiling versus coarse-to-fine allocation (Lesson 9.2); MinerU2.5 ([arXiv 2509.22186](https://arxiv.org/abs/2509.22186)) is one decoupled design (**O**, CLM-015);
- pipeline, OCR-free or hybrid, by document type and faithfulness need (Lesson 9.3);
- metric choice per field: ANLS for free text, exact match for IDs and amounts, relaxed accuracy only for approximate chart values (Lesson 9.5);
- OCRBench v2 ([arXiv 2501.00321](https://arxiv.org/abs/2501.00321)) and CharXiv ([arXiv 2406.18521](https://arxiv.org/abs/2406.18521)) as harder probes than their predecessors (**O**, CLM-007, CLM-004).

**FRONTIER / NEWER WORK** (author-reported; none replaces a measured baseline on your documents):
- [olmOCR: Unlocking Trillions of Tokens in PDFs with Vision Language Models](https://arxiv.org/abs/2502.18443) — Poznanski et al. (2025): anchored prompting, olmOCR-Bench (**O**, CLM-016).
- [olmOCR 2: Unit Test Rewards for Document OCR](https://arxiv.org/abs/2510.19817) — Poznanski et al. (2025): binary unit tests as RL rewards; longest edge 1024 → 1288 px (**O**, CLM-017).
- [MinerU2.5: A Decoupled Vision-Language Model for Efficient High-Resolution Document Parsing](https://arxiv.org/abs/2509.22186) — Niu et al. (2025) (**O**, CLM-015).
- [DeepSeek-OCR: Contexts Optical Compression](https://arxiv.org/abs/2510.18234) — Wei et al. (2025): token modes and compression ratios (**O**, CLM-012).
- [DeepSeek-OCR 2: Visual Causal Flow](https://arxiv.org/abs/2601.20552) — Wei et al. (2026): 256–1120 tokens; OmniDocBench v1.5 Overall 91.09; production repetition rates (**O**, CLM-014).
- [OmniDocBench](https://arxiv.org/abs/2412.07626) — Ouyang et al., CVPR 2025; the benchmark has moved on since the paper (**O**, CLM-020).
- [Boosting Document Parsing Efficiency and Performance with Coarse-to-Fine Visual Processing](https://arxiv.org/abs/2603.24326) — Cui et al., CVPR 2026, and [Carry the Fine Print: Budget-Aware Visual Token Compression for Document OCR](https://arxiv.org/abs/2611.25506) — Huang et al. (2026) (**O**, CLM-024).
- [PureDocBench](https://arxiv.org/abs/2605.07492) — Li et al. (2026): clean, degraded and real-world tracks (**O**, CLM-022).
- [Do VLMs Read or Rewrite? On Transcription Faithfulness in Vision-Language Models](https://arxiv.org/abs/2607.21617) — Lee et al. (2026), and [When Low CER is Not Enough](https://arxiv.org/abs/2607.24077) — Gardella et al., ADAPDA workshop at ICDAR 2026 (**O**, CLM-023).
- Checked by id and abstract only and not used for any claim: the 2026 OCR survey (arXiv 2611.04874), Real5-OmniDocBench (2603.04205), PaddleOCR-VL-1.8 (2612.04209) and MonkeyOCRv2 (2607.11562).

**LEGACY / INSUFFICIENT:**
- downscaling full pages to a small square and blaming the model for misreads;
- stating "native resolution" without the processor's pixel cap;
- budgeting tokens from paper shorthand;
- ANLS or relaxed accuracy as the only metric for IDs, years and amounts;
- a single composite score without components;
- scores from different benchmark versions in one table;
- CER-only regression tests for generative OCR;
- VLM text with no provenance check.

**SECURITY NOTE:** text on a scanned page reaches the language model as instruction-like content. Treat extracted text as untrusted input; see core [Module 18](../../advanced-ai-engineering/18-ai-security/README.md).

**PRODUCTION SOURCE TRACE**

| Repository @ commit | File | Symbol | What to observe |
|---|---|---|---|
| EvolvingLMMs-Lab/lmms-eval @ `b328f2b282eca509fe9f78a15b29748cf48a404a` | `lmms_eval/api/metrics.py` | `anls` (L299) | raw-length denominator; lowercase/whitespace-collapse; `< thresh_hold` boundary (**O**, CLM-002) |
| lmms-eval @ same | `lmms_eval/tasks/chartqa/utils.py` | `relaxed_correctness` (L25) | 0.05 tolerance; gold-0 string fallback; `%` divided by 100 (**O**, CLM-005) |
| lmms-eval @ same | `lmms_eval/tasks/ocrbench/utils.py` | `ocrbench_process_results` (L47), `ocrbench_aggregate_accuracy` | substring containment; `Final_score / 1000` (**O**, CLM-006) |
| lmms-eval @ same | `lmms_eval/tasks/docvqa/utils.py` | `docvqa_test_process_results` (L19) | test split writes a submission file only (**O**, CLM-002) |
| huggingface/transformers @ `0012fdd57534259b2415c32ae0b7430bdf6bc4ea` | `src/transformers/models/qwen2_vl/image_processing_qwen2_vl.py` | `smart_resize` (L63); default `size` (L96); deprecation (L130) | 1,280-token cap; aspect > 200 raises (**O**, CLM-008) |
| transformers @ same | `src/transformers/models/donut/image_processing_donut.py` | default `size` (L54), `thumbnail` (L126) | 2560 × 1920; downsize-only (**O**, CLM-010) |
| QwenLM/Qwen3-VL @ `96588727e44c78b25ba03ea03b8e12f7e64fd0da` | `qwen-vl-utils/src/qwen_vl_utils/vision_process.py` | `IMAGE_MAX_TOKEN_NUM` (L27), `max_pixels` (L64), `fetch_image` | 16,384-token budget (**O**, CLM-009) |
| deepseek-ai/DeepSeek-OCR @ `09eaf526153e7a01ed16c9dea8c96282aaea29c0` | `DeepSeek-OCR-master/DeepSeek-OCR-vllm/config.py`; `process/image_process.py` | crop constants; `count_tiles` (L28), `dynamic_preprocess` (L45), `tokenize_with_images` | grid choice; row-end and separator tokens (**O**, CLM-013) |
| allenai/olmocr @ `f7cfe4c22098b154c76b6ec950d1c0a464eecf8d` | `olmocr/pipeline.py` | `TEMPERATURE_BY_ATTEMPT` (L85); CLI defaults (L1221-1229); `build_page_query` | retry ladder; 0.004 fallback rate; 1288 px (**O**, CLM-018) |
| allenai/olmocr @ same | `olmocr/bench/tests.py` | `normalize_text` (L47), `TextPresenceTest` (L129), `TableTest` (L342), `BaselineTest` (L484) | unit-test semantics (**O**, CLM-019) |
| opendatalab/OmniDocBench @ `66489b1cba746369d3312e8238248143e086d130` | `README.md` (L84-89, L117, L532-534) | version notes; Overall formula | 1,651 pages / 10 types; composite (**O**, CLM-020) |
| OmniDocBench @ same | `src/core/preprocess/data_preprocess.py` | `textblock2unicode` (L129), `normalized_text` (L640), `clean_string` (L776) | all non-word characters deleted; no case folding (**O**, CLM-032) |
| OmniDocBench @ same | `src/metrics/cal_metric.py`; `src/dataset/end2end_dataset.py`; `src/runtime/eval_report.py` | `call_Edit_dist` (L360); text ignore list (L2260); Overall (L96-131) | per-page edit ratio, unweighted page mean; footnotes/captions/headers excluded; composite (**O**, CLM-032) |
| tesseract-ocr/tessdoc @ `ae096492de72820d6204b9310e45124ded9c8cd4` | `tess3/FAQ-Old.md` (L324-328); `ImproveQuality.md` (L34) | minimum / maximum text size | 10 px / ~8 px / ~30 px x-height guidance, Tesseract only (**O**, CLM-030) |

Scope statement: all traces are static readings at the listed commits. Processor defaults are class defaults; a checkpoint's `preprocessor_config.json` may override them, so read the config of the checkpoint you deploy.

### LAYER 2: ENGINEERING PRACTICE LAYER

## 06 Engineering Labs

All labs follow `PREDICT → BUILD → MEASURE → EXPLAIN → BREAK → IMPROVE → FALSIFY`.

### LAB A — Legibility Sweep: CER Versus Input x-Height

- **Objective:** measure character error rate as a function of x-height in the pixels the model actually receives, for one VLM and one OCR engine.
- **Pre-Registered Hypothesis:** CER is flat above some model-specific x-height and rises steeply below it; the knee differs between the VLM and the OCR engine, and the processor's pixel cap moves pages across it (**H**, CLM-029).
- **Independent Variables:** render longest edge (768–2560 px), processor cap (`transformers` default vs `qwen-vl-utils` budget), font size of synthetic pages (6–12 pt), system.
- **Dependent Variables:** processor output size, x-height in input pixels, visual tokens, CER and field exact match against the PDF text layer.
- **Reference line:** for the OCR-engine arm, Tesseract's FAQ predicts poor accuracy below a 10 px x-height and possible LSTM degradation above about 30 px (**O**, CLM-030); the sweep tests that guidance on your fonts. There is no sourced VLM line; the VLM knee is the measurement.
- **Break & Falsify:** pass `max_pixels` as a deprecated kwarg and check whether it took effect; add JPEG compression at quality 30; extend the sweep above 30 px x-height (the 6–12 pt grid tops out at 18.2 px at 2560 px on A4; add 20 pt text, about 30.4 px at 2560 px) to check the upper range for the OCR engine; if CER shows no knee in the measured range, widen the range before concluding.
- **Alignment:** Lesson 9.1.
- **Effort Estimate:** 3h.

### LAB B — Token Accounting From Code

- **Objective:** count visual tokens per page from emitted sequences for a Qwen-class processor and a tiled document model, and compare with paper formulas.
- **Pre-Registered Hypothesis:** emitted counts match the code-derived formula exactly and exceed the paper shorthand by the row-end and separator tokens (47 for an A4 page in DeepSeek-OCR's default config) (**D**, CLM-026).
- **Independent Variables:** page size and aspect ratio, `MAX_CROPS`, processor cap, model.
- **Dependent Variables:** chosen grid, emitted image tokens, prefill time and peak memory per page.
- **Break & Falsify:** set `MAX_CROPS` to 9; feed a page at most 640 × 640 px; feed a 1:250 receipt strip to `smart_resize`.
- **Alignment:** Lesson 9.2.
- **Effort Estimate:** 3h.

### LAB C — Pipeline Versus OCR-Free Field Extraction With Provenance

- **Objective:** compare an OCR pipeline, an OCR-free VLM and an anchored hybrid on field extraction and structure, with provenance and faithfulness checks.
- **Pre-Registered Hypothesis:** the VLM matches or beats the pipeline on layout-heavy fields at an adequate pixel budget, falls below it at a low budget, and has a non-zero rate of answers with no on-page support; anchoring lowers that rate.
- **Independent Variables:** system, pixel budget, document type (forms, invoices, two-column reports, tables), anchoring on/off.
- **Dependent Variables:** per-field exact match, ANLS, provenance-failure rate, component structure scores (text edit distance, table score), unit-test pass rate, tokens and wall time per page.
- **Break & Falsify:** blurred phone photos, rotated scans (90°/180°), a table spanning two pages, a page containing an instruction-like sentence, and names with deliberate misspellings.
- **Alignment:** Lessons 9.3 and 9.4.
- **Effort Estimate:** 4h.

### LAB D — Scoring-Contract Audit and Version Pinning

- **Objective:** re-implement ANLS, relaxed accuracy and containment, match the pinned lmms-eval scorers, and build a leniency report for one model's predictions.
- **Pre-Registered Hypothesis:** the re-implementation matches lmms-eval on every item; on year-valued ChartQA questions and one-character OCRBench golds, the lenient scorer marks some wrong answers correct (**D**, CLM-027).
- **Independent Variables:** scorer (lmms-eval, re-implementation, exact match), threshold boundary rule, normalization, benchmark version.
- **Dependent Variables:** per-item disagreement, aggregate score per scorer, list of lenient passes.
- **Break & Falsify:** set $\tau$ boundary to strict ($\text{NL} \ge 0.5 \Rightarrow 0$); score a model that prints many candidate answers; mix two OmniDocBench versions in one table and show the ranking change; score sign-flipped, decimal-shifted and footnote-only edits with OmniDocBench's `clean_string` plus edit distance and show they cost nothing.
- **Alignment:** Lessons 9.5 and 9.6.
- **Effort Estimate:** 3h.

### LAB E — Generative OCR Failure Injection and Guardrails

- **Objective:** measure repetition, blank-page hallucination and silent correction, then add guardrails and measure their effect and cost.
- **Pre-Registered Hypothesis:** out-of-domain repetition and blank-page hallucination rates exceed paper in-domain rates; a retry ladder plus repeat detector and blank-page check lowers them at a measurable token cost (**H**, CLM-021).
- **Independent Variables:** page type (blank, dense repeated table, misspelled names, historical print), decoding (greedy, retry ladder), guardrails on/off, `max_new_tokens`.
- **Dependent Variables:** repetition rate, invented-text rate on blank pages, silent-correction rate on perturbed words, CER, retries per page, tokens per page, fallback-page share.
- **Break & Falsify:** raise `max_new_tokens` 4x; retry without a check; if guardrails do not reduce the rates beyond their uncertainty, the hypothesis fails.
- **Alignment:** Lesson 9.7.
- **Effort Estimate:** 3h.

**Runnable arithmetic check (CPU, synthetic; not a quality experiment):**
```python
import math

# Lesson 9.1: render DPI, x-height, processor caps
A4_IN = 297 / 25.4
def dpi(L, long_in=A4_IN):
    return L / long_in
def xh(pt, d):
    return (pt / 2) / 72 * d
for L, d, x10, x6 in [(1024, 87.6, 6.1, 3.6), (1288, 110.2, 7.6, 4.6), (2048, 175.1, 12.2, 7.3)]:
    assert round(dpi(L), 1) == d and round(xh(10, dpi(L)), 1) == x10 and round(xh(6, dpi(L)), 1) == x6
assert round(xh(10, 200), 1) == 13.9
assert round(xh(10, 300), 1) == 20.8                                  # Tesseract FAQ: "about 20 pixels"
assert round(xh(12, dpi(2560)), 1) == 18.2 and round(xh(20, dpi(2560)), 1) == 30.4

def smart_resize(h, w, factor=28, min_pixels=56 * 56, max_pixels=28 * 28 * 1280):
    assert max(h, w) / min(h, w) <= 200
    hb, wb = max(factor, round(h / factor) * factor), max(factor, round(w / factor) * factor)
    if hb * wb > max_pixels:
        beta = math.sqrt(h * w / max_pixels)
        hb, wb = math.floor(h / beta / factor) * factor, math.floor(w / beta / factor) * factor
    elif hb * wb < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        hb, wb = math.ceil(h * beta / factor) * factor, math.ceil(w * beta / factor) * factor
    return hb, wb

TF_CAP, QVU_CAP = 28 * 28 * 1280, 16384 * 28 ** 2
assert TF_CAP == 1_003_520 and QVU_CAP == 12_845_056 and QVU_CAP / TF_CAP == 12.8
assert smart_resize(2339, 1654, max_pixels=QVU_CAP) == (2352, 1652)
assert (2352 // 28) * (1652 // 28) == 84 * 59 == 4956
assert smart_resize(2339, 1654) == (1176, 840) and 42 * 30 == 1260
assert round(1176 / 2339, 3) == 0.503 and round(xh(10, 200) * 1176 / 2339, 1) == 7.0
assert round(xh(6, 200), 1) == 8.3 and round(xh(6, 200) * 1176 / 2339, 1) == 4.2
assert 10 * 4956 == 49_560
# Guided practice 9.1 (US Letter at 1288 px longest edge)
assert round(dpi(1288, 11), 1) == 117.1 and round(xh(10, dpi(1288, 11)), 1) == 8.1
w_letter = round(1288 * 8.5 / 11)
assert w_letter == 995 and round(1288 / 28) * 28 == 1288 and round(995 / 28) * 28 == 1008
assert 46 * 36 == 1656 > 1280 and 1288 * 995 == 1_281_560 > TF_CAP
assert round(math.sqrt(1288 * 995 / TF_CAP), 3) == 1.130
assert smart_resize(1288, w_letter) == (1120, 868) and (1120 // 28) * (868 // 28) == 40 * 31 == 1240
assert round(1120 / 1288, 2) == 0.87 and round(xh(10, dpi(1288, 11)) * 1120 / 1288, 1) == 7.1

# Lesson 9.2: DeepSeek-OCR token count from the code formula
def best_grid(w, h, mn=2, mx=6, s=640):
    ratios = sorted({(i, j) for n in range(mn, mx + 1) for i in range(1, n + 1)
                     for j in range(1, n + 1) if mn <= i * j <= mx}, key=lambda x: x[0] * x[1])
    best, diff = (1, 1), 1e9
    for a in ratios:
        x = abs(w / h - a[0] / a[1])
        if x < diff:
            diff, best = x, a
        elif x == diff and w * h > 0.5 * s * s * a[0] * a[1]:
            best = a
    return best
def ds_tokens(gw, gh, base=1024, tile=640, patch=16, down=4):
    qb, q = base // patch // down, tile // patch // down
    return (qb + 1) * qb + 1, (q * gw + 1) * (q * gh), gw * gh * q * q + qb * qb
assert best_grid(1654, 2339) == (2, 3)
g, l, paper = ds_tokens(2, 3)
assert (g, l, g + l, paper) == (273, 630, 903, 856) and (g + l) - paper == 47 == 16 + 30 + 1
g9, l9, p9 = ds_tokens(3, 3)
assert g9 + l9 == 1203 and p9 == 1156 == 9 * 100 + 256
assert 256 + 0 * 144 == 256 and 256 + 6 * 144 == 1120
assert 2048 * 28 * 28 == 1_605_632 and 1_605_632 // (28 * 28) == 2048
assert round(1654 / 2339, 3) == 0.707 and round(2 / 3, 3) == 0.667

# Lesson 9.3: field exactness
assert round(0.98 ** 10, 3) == 0.817 and round(1 - 0.98 ** 10, 3) == 0.183
assert round(1 - 0.95 ** (1 / 10), 4) == 0.0051
assert round((1 - 0.0161) ** 10, 3) == 0.850                         # Tesseract 2.0, UNLV news

# Lesson 9.4: composite masking, presence threshold
def overall(d, teds, cdm):
    return ((1 - d) * 100 + teds + cdm) / 3
assert math.isclose(overall(0.10, 80, 70), 80.0) and math.isclose(overall(0.10, 74, 76), 80.0)
assert math.isclose(overall(0.05, 70, 75), 80.0)
assert math.isclose(1 - 2 / 20, 0.90)

# Lesson 9.5: ANLS, relaxed accuracy, containment
def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]
def anls_lmms(ans, pred, thr=0.5):
    a, p = " ".join(ans.lower().split()), " ".join(pred.lower().split())
    s = 1 - lev(a, p) / max(len(ans.upper()), len(pred.upper()))
    return 0.0 if s < thr else s
assert math.isclose(anls_lmms("1,250.00", "1,280.00"), 0.875)
assert math.isclose(anls_lmms("1,250.00", "1,25O.00"), 0.875)
assert math.isclose(anls_lmms("15", "5"), 0.5)                       # kept at the boundary
assert anls_lmms("INV-20481", "the number is inv-20481") == 0.0
assert math.isclose(anls_lmms("INV-20481", "INV-2048I"), 8 / 9)
assert math.isclose(anls_lmms("INV-20481", "20481"), 5 / 9)
assert round((8 / 9 + 5 / 9) / 2, 2) == 0.72

def to_float(s):
    s = str(s).strip()
    try:
        return float(s[:-1]) / 100 if s.endswith("%") else float(s)
    except ValueError:
        return None
def relaxed(pred, target, tol=0.05):
    p, t = to_float(pred), to_float(target)
    if p is not None and t:
        return abs(p - t) / abs(t) <= tol
    return str(pred).lower() == str(target).lower()
assert relaxed("2019", "2021") and round(abs(2019 - 2021) / 2021 * 100, 3) == 0.099
assert relaxed("52", "50") and not relaxed("52.6", "50")
assert math.isclose(abs(52.6 - 50) / 50, 0.052)
assert not relaxed("0.001", "0")                                    # gold 0 -> string compare
assert relaxed("45%", "0.45") and not relaxed("45%", "45")
assert relaxed("1920", "2021") and relaxed("2122", "2021")
assert not relaxed("1919", "2021") and not relaxed("2123", "2021")
def contain(pred, ans):
    return ans.lower() in pred.lower()
assert contain("the number is inv-20481", "INV-20481") and contain("15", "5")
assert contain("50", "5") and contain("2025", "5")

# Lesson 9.4 (cont.): OmniDocBench clean_string (data_preprocess.py L776-781, pinned)
import re
def odb_clean(t):
    t = t.replace('\\t', '').replace('\\n', '').replace('\t', '').replace('\n', '').replace('/t', '').replace('/n', '')
    return re.sub(r'[^\w\u4e00-\u9fff]', '', t)
assert odb_clean("12.50") == odb_clean("1.250") == odb_clean("-1,250") == "1250"
assert odb_clean("Total: -1,250.00") == odb_clean("Total 1250.00") == "Total125000"
assert lev(odb_clean("Total: -1,250.00"), odb_clean("Total 1250.00")) == 0
assert lev(odb_clean("INV-20481"), odb_clean("inv 20481")) == 3        # case is not folded

# Lesson 9.6: benchmark sizes and drift
assert 39_463 + 5_349 + 5_188 == 50_000 and 10_194 + 1_286 + 1_287 == 12_767
assert 300 + 200 + 200 + 200 + 100 == 1000 and 300 / 1000 == 0.300
assert 9_608 + 23_111 == 32_719
assert round((1651 - 981) / 981 * 100) == 68 and round((1651 - 981) / 1651 * 100, 1) == 40.6
assert round(11.61 / 3.34, 1) == 3.5

# Lesson 9.7: guardrails
ladder = [0.1, 0.1, 0.2, 0.3, 0.5, 0.8, 0.9, 1.0]
assert len(ladder) == 8
def discard(fallback, pages, eps=0.004):
    return fallback / pages > eps
assert math.isclose(500 * 0.004, 2.0) and not discard(2, 500) and discard(3, 500)
assert math.isclose(120 * 0.004, 0.48) and discard(1, 120)
assert round((6.25 - 4.17) / 6.25 * 100, 1) == 33.3 and round(100 / 4.17) == 24
def max_run(lines):
    best = run = 1
    for a, b in zip(lines, lines[1:]):
        run = run + 1 if a == b else 1
        best = max(best, run)
    return best
assert max_run(["| 0.00 | 0.00 |"] * 31) == 31 > 30 and max_run(["a", "b", "a"]) == 1
assert round(96.09 - 95.42, 2) == 0.67
print("OK")
```

## 07 Break / Incident Scenarios

### Incident 09.1 — Better Leaderboard Score, Wrong Totals, and Invented Pages

**Incident Symptoms:**
An accounts-payable team replaces its OCR-plus-LLM pipeline with a document VLM because the vendor's OmniDocBench and ChartQA numbers are higher than the old system's published scores. The offline evaluation, run with lmms-eval-style scorers, also improves. In production, invoice totals are wrong more often (several off by one digit), footnoted payment terms are misread on phone photos, a batch of scanned filings contains paragraphs that do not exist in the originals (all on blank separator pages), some long statements end in hundreds of repeated table rows, and vendor names with unusual spellings are "corrected". GPU cost per page doubled after a `transformers` upgrade, while a second service using `qwen-vl-utils` saw no change.

**Diagnostic Protocol (Task):**
1. **Form Competing Hypotheses:** scoring leniency (ANLS partial credit on amounts, relaxed accuracy on years, containment on short answers); scoring blind spots (OmniDocBench text edit distance deletes signs, decimal points and separators before scoring and excludes footnotes, so the vendor's number could not see either production failure); benchmark version mismatch between vendor and old scores; pixel cap differences between packages and versions (deprecated `max_pixels` ignored or honoured); render DPI change; capture-condition shift (photos vs clean renders); blank pages absent from training; repetition loops on dense tables with a large `max_new_tokens`; silent normalization of names; tiling token counts underestimated in the cost model; traffic mix change.
2. **Identify Missing Evidence:** benchmark names, versions, splits and scorer commits for every number compared; processor config and output sizes per service; render settings; per-field exact match on production samples; blank-page count per batch; repetition counts; output tokens per page; retries per page; faithfulness sample with known spellings.
3. **Design Discriminating Measurements:** re-score the offline set with exact match per field type; recompute old and new scores on one pinned benchmark version; dump processor output sizes for the same page in both services; run the LAB A sweep on photos versus PDFs; feed blank and repeated-row pages; count emitted image tokens per page against the cost model; run perturbed-name pages.
4. **Rank Explanations:** order by which measurement first separates old from new behaviour. Exclude scoring and version artefacts before attributing anything to the model, then exclude pixel loss before recognition loss.
5. **Intervene:** switch business fields to exact match after declared normalization with provenance checks; pin benchmark version and scorer commit in the evaluation harness; set the pixel budget explicitly through `size={"longest_edge": ...}` and assert the output size; add blank-page detection, repeat detector, retry ladder and page-fallback limit; route names and amounts with low agreement between VLM and OCR to review.
6. **Remeasure:** field exact match with uncertainty on production samples, provenance-failure rate, x-height distribution of received images, repetition and blank-page rates, silent-correction rate, tokens and cost per page, and the clean-to-capture gap.

### LAYER 3: MASTERY / ASSESSMENT LAYER

## 08 Mastery Assessment

### Enterprise Transfer Problem — Claims Intake for Mixed Scans, PDFs and Phone Photos

Design document understanding for an insurance claims intake: digital PDFs, office scans and customer phone photos; fields include policy number, dates, amounts, names and a table of line items; some forms carry 6 pt legal text; a chart of repair estimates appears in some reports. Throughput must handle a daily backlog on a fixed GPU budget, and every extracted value must point to where it was read.

**Required Deliverables:**
1. render and processor settings with x-height in received pixels for 10 pt and 6 pt text, from a LAB A sweep on your own documents;
2. a token budget per page type counted from emitted sequences, with the cost model it feeds;
3. architecture choice (pipeline, OCR-free, hybrid, coarse-to-fine) with field-level, provenance-checked comparison;
4. structure evaluation: component metrics and at least 20 unit tests for line-item tables and reading order;
5. a scoring contract per field type (exact match, ANLS, numeric tolerance) with leniency counterexamples;
6. a benchmark table with version, split and scorer commit for every row, and a clean-to-capture gap on your own traffic;
7. decode guardrails (retry ladder, repeat detector, blank-page check, fallback limit) with measured rates and token cost;
8. a faithfulness test set (names, misspellings) with silent-correction rate;
9. pinned source trace for the processor, tiling code and scorers you depend on;
10. an incident diagnosis separating pixel, recognition, structure and scoring loss.

## 09 Required Evidence & Rubric

### Required Artifact: Document Reading Contract and Release Report

Submit the render/processor manifest, received-image samples, token counts, field and structure scores with scorer commits, benchmark provenance table, failure-injection results, guardrail logs, source trace and the rollback decision.

### Rubric Dimensions

- **Pixels:** *Insufficient* states the scan DPI. *Competent* computes x-height after the processor. *Strong* shows the received image and a measured CER knee for the deployed model.
- **Tokens:** *Insufficient* quotes paper token modes. *Competent* counts tokens from code. *Strong* reconciles code, paper and emitted counts and allocates tokens by layout.
- **Architecture:** *Insufficient* picks the highest leaderboard model. *Competent* compares pipeline and VLM on fields. *Strong* adds provenance, faithfulness and cost per page, and keeps a baseline.
- **Scoring:** *Insufficient* reports one ANLS. *Competent* uses field-appropriate metrics. *Strong* lists each metric's lenient passes and pins scorer commits and benchmark versions.
- **Failure handling:** *Insufficient* measures CER only. *Competent* tests blank and repetitive pages. *Strong* deploys guardrails with measured rates and token cost, and alerts on fallback share.
- **Operations:** *Insufficient* relies on library defaults. *Competent* pins versions. *Strong* asserts processor output size and token count at runtime and has a rollback.

## 10 Capability Traceability Matrix

| Capability | Taught | Practiced | Assessed | Evidence (artifact reviewers open) |
|---|---|---|---|---|
| Pixel budget and legibility | 9.1 | 9.1 Guided Practice (a) Letter page, (b) tensor dump; LAB A | Mastery deliverable 1; Incident 09.1 step 3 (processor sizes) | LAB A CER-vs-x-height curve with received-image samples |
| Token accounting from code | 9.2 | 9.2 Guided Practice (a) excess formula, (b) emitted counts; LAB B | Mastery deliverable 2; Incident 09.1 step 3 (token count vs cost model) | LAB B grid/token table with code, paper and emitted counts |
| Pipeline vs OCR-free choice | 9.3 | 9.3 Guided Practice; LAB C | Mastery deliverables 3 and 8 | LAB C field table with provenance-failure and faithfulness rates |
| Structure metrics | 9.4 | 9.4 Guided Practice (a) composite, (b) unit tests; LAB C | Mastery deliverable 4 | LAB C component scores and unit-test pass table |
| Scoring contracts | 9.5 | 9.5 Guided Practice (a) ANLS, (b) year audit; LAB D | Mastery deliverable 5; Incident 09.1 steps 1 and 3 | LAB D scorer-match log and leniency list |
| Benchmark provenance and capture shift | 9.6 | 9.6 Guided Practice; LAB D | Mastery deliverable 6; Incident 09.1 step 3 (version re-score) | LAB D version table; clean-vs-capture paired scores |
| Generative failure guardrails | 9.7 | 9.7 Guided Practice; LAB E | Mastery deliverable 7; Incident 09.1 steps 3–6 | LAB E failure-rate table with guardrail on/off and token cost |
| Pinned source trace | 9.1, 9.2, 9.5, 9.7; §05 Production Source Trace | LABs B, D, E source reading | Mastery deliverable 9 | Trace of `smart_resize`, `tokenize_with_images`, `anls`, `relaxed_correctness`, `ocrbench_process_results`, OmniDocBench `clean_string`/`call_Edit_dist`, olmocr retries and `BaselineTest` at pinned commits |

## 11 Exit Criteria & Module Wrap-Up

### Exit Criteria

A learner passes when they can compute the x-height and token cost of a page after the processor, count tiled tokens from code, defend a pipeline or OCR-free design with provenance and faithfulness evidence, measure structure with component metrics and unit tests, state the leniency of ANLS, relaxed accuracy and containment with counterexamples, refuse cross-version comparisons, and deploy measured guardrails against repetition, blank-page hallucination and silent correction.

### Module Wrap-Up (Final Mental Model Reconstruction)

Document understanding is a chain of budgets and contracts: a render sets glyph size, a processor caps it, a tiler spends tokens, a reader (OCR or VLM) turns pixels into text and structure, a decoder can loop or invent, and a scorer decides what counts as right. Measure each link on the pixels and code you actually deploy, and name the benchmark version and scorer behind every number.

### Cost & Telemetry Hook

- [Lesson 22.1](../../advanced-ai-engineering/22-ai-economics/README.md): cost per correctly extracted field, with visual tokens, output tokens and retries separated.
- [Lesson 22.4](../../advanced-ai-engineering/22-ai-economics/README.md): a cached page encoding is reusable only if render size, processor config and model match.
- [Lesson 23.1](../../advanced-ai-engineering/23-observability-reliability/README.md) and [Lesson 23.4](../../advanced-ai-engineering/23-observability-reliability/README.md): emit render size, processor output size, image tokens per page, retries per page, repetition flags, blank-page flags, fallback share and scorer version; alert on fallback share and tokens per page, not on CER alone.

## 12 Competency Targets

```yaml
competency:
  sfia: 5
  bloom: Evaluate -> Create
  solo: Relational -> Extended Abstract
  dreyfus: Competent
```
