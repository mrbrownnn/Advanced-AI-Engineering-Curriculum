# Vision-Language Module 01 — Vision Transformer Encoders

## 00 Why This Module Exists

A vision-language model never receives "an image". It receives a tensor made by a decoder, an orientation fix, an alpha rule, a resize kernel, a crop or pad or squash, a rescale, a normalization and a patch grid, and then a Vision Transformer (ViT) turns that tensor into a fixed number of tokens.
- Every step has parameters that are rarely logged, and different libraries choose them differently.
- A mismatch in any one of them silently changes what the encoder sees while the picture still "looks fine" to a human, and the model still answers confidently.
- The same steps fix the token count and the encoder cost before any language model is involved.

```mermaid
flowchart LR
    F["file / upload"] --> D["decode, EXIF transpose, alpha, RGB"]
    D --> G["geometry: resize kernel + crop / pad / squash"]
    G --> N["rescale /255, normalize mean, std"]
    N --> P["patchify: P x P conv, stride P"]
    P --> E["+ position embeddings, L pre-LN blocks"]
    E --> T["N tokens (+ CLS / registers) to pooling or projector"]
```
- Legend: EXIF: image metadata that can carry an orientation tag; P: patch side in pixels; CLS: learned class token; pre-LN: LayerNorm before each sub-layer.

*Notation note.*
- $H, W$ are the encoder input height and width in pixels after geometry; $P$ is the patch side; $C$ the channel count (3); $D$ the hidden size; $L$ the number of blocks.
- $N = HW/P^2$ counts patch tokens only. Prefix tokens (CLS, registers) are counted separately and written $N_{\text{pre}}$.
- FLOPs count one multiply-add as 2 FLOPs. "G" is $10^9$.
- $\mu_c, \sigma_c$ are the per-channel normalization mean and standard deviation of an encoder's published preprocessing.

Scope boundaries:
- Tiling/AnyRes, native-resolution packing (NaViT, SigLIP 2 NaFlex), 2D RoPE and M-RoPE, pixel-shuffle or token merging, and which encoder layer to export belong to Vision-Language Module 02. This module stops at one fixed-resolution image and the encoder's own output tokens.
- Contrastive training of these encoders (InfoNCE, CLIP and SigLIP losses) belongs to Vision-Language Module 03; zero-shot use and retrieval to Module 04.
- Projectors and how visual tokens enter the language model belong to Vision-Language Module 05; visual-token serving cost and the KV ledger to Module 12.
- Document legibility and OCR pixel budgets build on Lesson 1.2 and belong to Vision-Language Module 09.

**Research cutoff:** 2026-12-22.
- ViT (arXiv 2010.11929) §3.1, §3.2, Table 1 and App. D.4 Table 8 were read in the PDF; CLIP (2103.00020) §2.4–2.5 likewise. Other papers were read at the sections named in the registry.
- Source files were read at pinned commits of openai/CLIP, huggingface/transformers (`0012fdd5…`, newer than the previous module's `e5bbd1d6…` pin), pytorch-image-models, big_vision, LLaVA and Pillow on 2026-12-22. Nothing was executed except the arithmetic in §06.
- A verification pass on 2026-12-23 read the `openai/clip-vit-large-patch14-336` config and safetensors headers at pinned revisions, the venues of rows first listed as arXiv-only (CLM-031), and torchvision's own Pillow-comparison test (CLM-032).
- Open verification item: the publication venues of DINOv3 and SigLIP 2, listed as arXiv (TODO_VERIFY, CLM-033). Nothing in the module depends on them.

**Module Orientation**

- **Engineering problem:** make the encoder input reproducible from a raw upload, and predict the encoder's token count and compute for a fixed resolution before running it.
- **What you will do:**
  - write the pixel, geometry and token contracts of three real encoders (CLIP, SigLIP, LLaVA-1.5's padded CLIP) from pinned source;
  - compute normalized values, crop and pad losses, patch counts, embedding parameters and per-block FLOPs by hand;
  - trace patch embedding and position-embedding interpolation in three libraries that disagree on kernels;
  - break a preprocessing pipeline one field at a time and detect each break from tensors and embeddings, not answers;
  - compare predicted FLOPs with measured encoder latency.
- **Environment:** Python 3.10+, NumPy, Pillow, PyTorch with torchvision, `transformers` and `timm`; a small ViT or CLIP/SigLIP image encoder; CPU or one consumer GPU. A test set of phone photos with EXIF orientation, PNGs with alpha or `tRNS`, wide screenshots and odd-sized images.
- **Evidence rule:** separate source observations (**O**), derivations (**D**) and telemetry-dependent hypotheses (**H**). Paper numbers are author-reported and scoped to the authors' models, data and hardware.
- **If You Only Have One Week**: Lessons 1.1, 1.2 and 1.6. They cover where most real bugs live (pixel and geometry contracts) and where the cost lives (tokens and FLOPs as a function of resolution).

## 01 Baseline Assumptions

- Core [Module 00](../../advanced-ai-engineering/00-scientific-ai-engineering/README.md): paired comparisons, experimental units and the observation/derivation/hypothesis split.
- Core [Module 01](../../advanced-ai-engineering/01-foundation-model-internals/README.md): transformer blocks, residual streams, LayerNorm, attention and parameter/FLOP accounting.
- Core [Module 02](../../advanced-ai-engineering/02-inference-gpu-fundamentals/README.md): latency measurement and why FLOPs alone do not predict latency.
- Mathematical prerequisites: matrix multiplication, image tensors of shape $C \times H \times W$, convolution with stride, per-channel mean and standard deviation, cosine similarity.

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
  labs: 14h
  assessment: 3h
  source_trace: 1.5h
  total: 29h
```

Lesson instruction totals 420m (seven lessons at 60m); guided practice totals 210m (seven at 30m). LABs A–E total 14h (3h + 3h + 3h + 3h + 2h). The 1.5h source-trace budget covers openai/CLIP, `transformers`, `timm`, big_vision, LLaVA and Pillow together.

The learner must be able to turn an upload into the exact tensor a named encoder expects, state that encoder's pixel, geometry and token contracts, predict its token count, embedding parameters and FLOPs at a given resolution, choose and justify a position-embedding resize when the resolution changes, and prove parity between two pipelines with tensor and embedding evidence.

### LAYER 1: KNOWLEDGE / INSTRUCTIONAL LAYER

## 03 Knowledge Map

```mermaid
flowchart TD
    PX["Pixel contract: decode, EXIF, alpha, RGB, /255, mean/std"]
    GE["Geometry contract: kernel, antialias, crop / pad / squash"]
    PA["Patchify: conv P x P stride P, bias?, remainder pixels"]
    PE["Position embeddings: learned 1D, sincos2d, resize kernel"]
    BL["ViT blocks: pre-LN, MHSA, MLP 4D, CLS / registers"]
    PO["Pooling: CLS, GAP, MAP"]
    CO["Cost: N = HW/P^2, 24ND^2 + 4N^2D per block"]
    PAR["Parity: tensor diff, embedding cosine, serving dtype"]
    PX --> GE --> PA --> PE --> BL --> PO
    PA --> CO
    BL --> CO
    PX --> PAR
    GE --> PAR
    PE --> PAR
```
- Legend: MHSA: multi-head self-attention; GAP: global average pooling; MAP: multihead attention pooling.

Keep four loss boundaries separate:

1. **Pixel loss:** the values are wrong (orientation, alpha, channel order, scale, normalization) while the shape is right.
2. **Geometry loss:** content is cropped, padded away or distorted, or a different resize kernel blurs or aliases detail.
3. **Token loss:** the patch grid or position table does not match training (remainder pixels dropped, positions interpolated with a kernel the model never saw).
4. **Numerical loss:** the same math in a different operation order or dtype produces small differences that propagate into logits.

The learner should name which boundary a symptom crosses before touching the model.

## 04 Lessons

### Lesson 1.1 — The Pixel Contract: Decode, Orientation, Alpha and Normalization

**Engineering Question:** Which exact value-level steps turn an uploaded file into the numbers the pretrained patch embedding expects, and which of them fail silently?

**Concepts & Definitions:**
- **EXIF orientation:** phone cameras often store pixels sideways plus an orientation tag. Pillow's `ImageOps.exif_transpose` maps tag values 2–8 to transpose operations (6 → `ROTATE_270`), removes the tag and returns a copy unless `in_place=True` (**O**, CLM-009).
- **Decode-to-RGB:** `transformers` `load_image` calls `PIL.ImageOps.exif_transpose(image)` and then `image.convert("RGB")`; `load_image_as_tensor` passes `apply_exif_orientation=True` (**O**, CLM-009).
- **Alpha and `tRNS`:** a PNG can carry transparency in an `RGBA` mode or in a `tRNS` chunk while its mode stays `RGB`, `L` or `P`. A check on mode alone skips compositing; this was reported and fixed for several processors in `transformers` (**O**, CLM-023).
- **Rescale:** 8-bit values in $[0,255]$ divided by 255 into $[0,1]$.
- **Per-channel normalization:** subtract $\mu_c$ and divide by $\sigma_c$ from the encoder's published preprocessing. Three constant sets are common (**O**, CLM-005, CLM-007):
  - CLIP: $\mu = (0.48145466, 0.4578275, 0.40821073)$, $\sigma = (0.26862954, 0.26130258, 0.27577711)$;
  - ImageNet default: $\mu = (0.485, 0.456, 0.406)$, $\sigma = (0.229, 0.224, 0.225)$;
  - "ImageNet standard", used by SigLIP: $\mu = \sigma = (0.5, 0.5, 0.5)$, which maps $[0,1]$ to $[-1,1]$.

**Mechanism Explanation:**
- The patch embedding is a linear map trained on inputs with a known per-channel offset and scale. Wrong constants shift and scale every input; swapped channels feed red statistics into blue weights. Nothing raises, and the output stays fluent.
- Order matters. openai/CLIP's `_transform` runs `Resize` and `CenterCrop` before `_convert_image_to_rgb`, then `ToTensor` and `Normalize` (**O**, CLM-005). `transformers` converts to RGB at load time, before any geometry (**O**, CLM-009). Both are valid pipelines, but they are not bit-identical for images that are not already RGB.
- Orientation is a geometry fault that hides at the value level: rotating a tensor by 90 degrees leaves every per-channel mean and standard deviation unchanged. Statistics detect value faults; only metadata and spatially aligned diffs detect orientation faults.
- Backends inside one library can disagree. A `transformers` issue reported that the torchvision backend ignored EXIF for path, URL and base64 inputs while the PIL backend rotated them; at the pinned commit the loader passes `apply_exif_orientation=True` (**O**, CLM-023, CLM-009).

**Quantitative Model / Derivation:**

$$
x'_c = \frac{v_c/255 - \mu_c}{\sigma_c}, \qquad x''_c = \frac{x'_c - \mu_c}{\sigma_c}, \qquad x^{\text{raw}}_c = \frac{v_c - \mu_c}{\sigma_c}
$$

where:
- $v_c$ is the 8-bit value in channel $c$;
- $x'_c$ is the correct encoder input; $x''_c$ is the value after normalizing twice (client and server both normalize);
- $x^{\text{raw}}_c$ is the value when the $/255$ rescale is skipped.

Step by step:
1. Rescale: $v/255$.
2. Subtract the mean and divide by the standard deviation of the same encoder.
3. A second normalization subtracts $\mu$ from a value that is already centred and divides by $\sigma$ again, so values move about $\mu/\sigma \approx 1.8$ standard units negative and expand by $1/\sigma \approx 3.7$.
4. Skipping $/255$ inflates values by about 255 (**D**, CLM-028).

**Break cases:**
- Double normalization (client library plus server processor).
- `/255` skipped, or applied twice.
- CLIP constants on a SigLIP encoder (or the reverse): every value is rescaled by the wrong factor.
- BGR input from OpenCV into an RGB encoder.
- EXIF ignored on one code path only (CLM-023).
- `tRNS` transparency treated as opaque RGB: the transparent background becomes whatever colour the palette stores, often black.

**Worked Example (red value $v = 128$):**
- Rescale: $128/255 = 0.50196$.
- CLIP, correct: $(0.50196 - 0.48145466)/0.26862954 = 0.0763$.
- CLIP, normalized twice: $(0.0763 - 0.48145466)/0.26862954 = -1.508$. The previous module's $-1.509$ came from rounded constants.
- CLIP, $/255$ skipped: $(128 - 0.48145466)/0.26862954 \approx 474.7$.
- SigLIP ($\mu=\sigma=0.5$): $(0.50196 - 0.5)/0.5 = 0.0039$; ImageNet default: $(0.50196 - 0.485)/0.229 = 0.0741$.
- Range check: under CLIP red, pixel 0 maps to $-1.792$ and pixel 255 to $1.930$; under SigLIP the range is exactly $[-1, 1]$. Feeding CLIP-normalized tensors to a SigLIP encoder stretches its input range by about 1.8–1.9x (**D**, CLM-028).

**Knowledge Check:** Why do per-channel statistics catch double normalization but not a 90-degree rotation? Why can an RGB/BGR swap leave a grayscale scan almost unchanged but break a sunset photo?

**Guided Practice:** (a) Compute the CLIP-red and SigLIP inputs for $v = 200$. (b) For one EXIF-rotated phone photo, one `tRNS` PNG and one grayscale scan, log decoded mode, size before and after `exif_transpose`, whether alpha was composited and onto what colour, and per-channel mean and standard deviation after normalization; then rotate one correct tensor by 90 degrees and recompute.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) CLIP red $(200/255 - 0.48145466)/0.26862954 = 1.127$; SigLIP $(0.78431 - 0.5)/0.5 = 0.569$.
  - (b) A table per file; the rotated tensor has exactly the same channel statistics, and orientation is confirmed from the tag and width/height swap instead.
- *Common Failure*: checking only tensor shape, which is identical in every break case above.
- *Diagnostic Hint*: use channel statistics for value faults and an element-wise diff against the reference processor for geometry faults.
- *Concept to Revisit*: Pixel contract; normalization constants.

**Learning Outcome:** Reproduce an encoder's value pipeline exactly, and detect normalization, scale, channel, alpha and orientation faults with the right instrument for each.

*(Effort: 60m instruction, 30m practice)*

### Lesson 1.2 — The Geometry Contract: Resize Kernels, Crop, Pad and Squash

**Engineering Question:** How does an image of arbitrary size and aspect ratio become an $H \times W$ encoder input, and what does each policy delete, add or distort?

**Concepts & Definitions:**
- **Short-side resize + center crop (CLIP):** `Resize(n_px, interpolation=BICUBIC)` scales the short side to `n_px`, then `CenterCrop(n_px)` keeps the middle square (**O**, CLM-005). `CLIPImageProcessor` defaults to `resample=BICUBIC`, `size={"shortest_edge": 224}`, `crop_size` 224×224, `do_center_crop=True` (**O**, CLM-007). The CLIP paper states that a random square crop from resized images is the only training augmentation (**O**, CLM-004).
- **Squash (SigLIP):** `SiglipImageProcessor` resizes to an exact `{"height": 224, "width": 224}` with no crop, so non-square images are distorted rather than cropped (**O**, CLM-007).
- **Pad to square (LLaVA-1.5):** with `image_aspect_ratio == 'pad'`, `expand2square` pads the image to a square with the colour `tuple(int(x*255) for x in image_processor.image_mean)` and then runs the CLIP processor (**O**, CLM-013).
- **Antialiasing:** downsampling without a low-pass filter aliases. Parmar et al. show that default resizers in OpenCV, TensorFlow and PyTorch alias, that the filter width must follow the downsampling factor, and that the choice shifts downstream features; their evaluation is FID, not VLMs (**O**, CLM-014).
- **Library defaults:** the `transformers` torchvision backend's `resize` defaults to `antialias=True`, and its `center_crop` pads with 0 when the crop is larger than the image (**O**, CLM-010).

**Mechanism Explanation:**
- An encoder is trained under one geometry rule; that rule becomes part of its input distribution. Changing crop to squash changes object shapes; changing crop to pad changes scale and adds a uniform border.
- Crop keeps scale but deletes the ends of the long side. Pad keeps all content but shrinks it by the long side. Squash keeps all content at the short side's scale on one axis and the long side's on the other.
- Small text and thin lines are where these choices show. A glyph shrinks with the scale factor; once it is a fraction of a patch, the patch embedding mixes it with background before any attention happens.
- Backends disagree at the pixel level: a `transformers` issue reported that odd-pixel padding in `center_crop` landed on opposite sides in torchvision and numpy/PIL backends (**O**, CLM-023). A one-pixel shift is invisible to a human and visible in a tensor diff.

**Quantitative Model / Derivation:**

$$
s_{\text{crop}} = \frac{S}{\min(h, w)}, \qquad f_{\text{kept}} = \frac{S}{s_{\text{crop}} \max(h, w)} = \frac{\min(h,w)}{\max(h,w)}, \qquad s_{\text{pad}} = \frac{S}{\max(h, w)}, \qquad g' = g \cdot s
$$

where:
- $h, w$ are the decoded image height and width; $S$ is the square encoder side;
- $s$ is the scale factor of the chosen policy; $f_{\text{kept}}$ is the fraction of the long side that survives a center crop;
- $g$ is a glyph or feature height in source pixels and $g'$ its height in encoder pixels; $g'/P$ is that feature's size in patches.

Step by step:
1. Crop: scale the short side to $S$; the long side becomes $s_{\text{crop}}\max(h,w)$; keep the middle $S$.
2. Pad: scale the long side to $S$; content occupies $s_{\text{pad}}\min(h,w)$ of the short axis; fill the rest with the mean colour.
3. Squash: scale each axis separately; the aspect distortion is $\max(h,w)/\min(h,w)$.
4. For any policy, compare $g'$ with $P$ to see whether a detail survives patching.

**Break cases:**
- Center crop on screenshots, receipts or panoramas: content at the ends disappears with no error.
- Pad colour mismatch: padding with 0 instead of the processor mean adds a dark border the model never saw in LLaVA-style training.
- A resize without antialiasing at large downsampling factors: moiré and broken strokes (CLM-014).
- Two services using different resize libraries with "the same" bicubic setting. Pillow and torchvision antialiased bicubic are close but not guaranteed identical: torchvision's own test compares them only within a tolerance (mean absolute difference below 0.5 on the 0–255 scale and, for bicubic, a maximum difference of at most 15), with the comment "we can not exactly match PIL implementation" (**O**, CLM-032). Those are test bounds, not measured differences; compare with a declared tolerance and measure (LAB A).

**Worked Example (1080 × 2340 phone screenshot, $S = 336$, $P = 14$):**
- Crop: scale $336/1080 = 0.311$; the long side becomes $2340 \cdot 0.311 = 728$ px; the crop keeps $336/728 = 46.2\%$ of the height. The top and bottom 27% each are gone.
- Pad: scale $336/2340 = 0.1436$; content is $1080 \cdot 0.1436 = 155$ of 336 columns, about 46% of the canvas; nothing is cropped.
- A 20 px glyph becomes $6.2$ px (0.44 of a patch) under crop and $2.9$ px (0.21 of a patch) under pad.
- Squash to 336×336 keeps everything but compresses the vertical axis $2340/1080 = 2.17$ times more than the horizontal (**D**, CLM-027).

The trade is explicit: crop deletes more than half the screen, pad keeps it at less than half a patch per glyph. Neither is "correct"; which one the encoder was trained with is.

Three reference contracts side by side (class defaults at the pinned commits; a checkpoint's own preprocessing config can override size):

| field | CLIP (`_transform`, `CLIPImageProcessor`) | SigLIP (`SiglipImageProcessor`) | LLaVA-1.5 `pad` |
|---|---|---|---|
| resize | short side → $S$, bicubic | exact $S \times S$ | long side → $S$ inside the CLIP processor after padding |
| crop / pad | center crop $S$ | none (squash) | pad to square with mean colour × 255 first |
| constants | CLIP $\mu, \sigma$ | 0.5 / 0.5 | CLIP $\mu, \sigma$ |
| what is lost | ends of the long side | aspect ratio | scale of all content |
| source | CLM-005, CLM-007 | CLM-007 | CLM-013 |

**Knowledge Check:** Which policy would you expect to fail first on a receipt total printed at the very bottom, and which on a 7 px footnote? Why is "the image looks fine in the debug viewer" not evidence that the geometry contract is met?

**Guided Practice:** (a) For a 4032 × 3024 photo at $S = 336$, compute the crop's kept fraction, the pad content height and the squash distortion. (b) Run the same 20 images through `CLIPImageProcessor`, `SiglipImageProcessor` and LLaVA's `expand2square` + CLIP processor; save the tensors as images and annotate what each policy removed.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) Long side $4032 \cdot 336/3024 = 448$, crop keeps $336/448 = 75\%$ of the width; pad content height $3024 \cdot 336/4032 = 252$ rows ($75\%$); squash distortion $4/3$.
  - (b) A gallery with crop boundaries, pad regions and distortion marked per policy.
- *Common Failure*: reporting the encoder resolution without the policy that produced it.
- *Diagnostic Hint*: overlay the crop rectangle on the original image; most "model cannot see it" reports end there.
- *Concept to Revisit*: Geometry contract; antialiasing.

**Learning Outcome:** State and compute what a given geometry policy keeps, removes and distorts for any input size, and choose the policy the encoder was trained with.

*(Effort: 60m instruction, 30m practice)*

### Lesson 1.3 — Patchify: From Pixels to $N$ Tokens

**Engineering Question:** How does an $H \times W$ tensor become a sequence of $N$ vectors, and what is fixed in place by that choice?

**Concepts & Definitions:**
- **Patchification:** split the image into non-overlapping $P \times P$ patches, flatten each to $P^2 C$ numbers and project to $D$ with one shared linear map. The ViT paper defines $N = HW/P^2$ as "the resulting number of patches" (**O**, CLM-001).
- **Conv form:** every reference implementation uses a convolution with `kernel_size=patch_size, stride=patch_size`. openai/CLIP and `transformers` CLIP set `bias=False`; `transformers` ViT keeps the bias (**O**, CLM-006, CLM-008).
- **Remainder pixels:** big_vision's patch conv uses `padding="VALID"`, so pixels beyond the last full patch are dropped silently (**O**, CLM-012). `timm`'s `PatchEmbed` with `strict_img_size=True` instead asserts `Input height ({H}) doesn't match model`, and `dynamic_img_pad=False` by default (**O**, CLM-011).
- **PI-resize:** to change $P$ on a trained model, FlexiViT resizes the patch-embedding weights so that the token for a resized patch matches the original; vanilla resizing of the weights degrades accuracy while PI-resize holds (**O**, CLM-015). `timm` ships `resample_patch_embed` in the same family (**O**, CLM-011).

**Mechanism Explanation:**
- Pixels as tokens would make $N = HW$: 50,176 tokens at 224 px. Patching divides that by $P^2$.
- Detail smaller than a patch is mixed by one linear projection before any attention; the encoder can only recover it if the projection kept a direction for it.
- Flatten order is a contract field. Channel-first versus channel-last flattening gives a different but valid-looking sequence; the conv form avoids the question by owning its weight layout.
- CLIP adds a LayerNorm `ln_pre` after adding position embeddings and before the transformer (`x = self.ln_pre(x)`) (**O**, CLM-006). Code that reimplements CLIP's embedding without `ln_pre`, or with a conv bias, loads weights but computes a different function.
- SigLIP 2's fixed-resolution variants with patch 14 were obtained by PI-resizing a patch-16 embedding and continuing training (**O**, CLM-019).

**Quantitative Model / Derivation:**

$$
N = \Big\lfloor \frac{H}{P} \Big\rfloor \Big\lfloor \frac{W}{P} \Big\rfloor, \qquad \text{params}_{\text{patch}} = P^2 C D + b D, \qquad \text{params}_{\text{pos}} = (N + N_{\text{pre}}) D, \qquad r = H - P\lfloor H/P \rfloor
$$

where:
- the floor applies to VALID padding; for divisible inputs it is the ViT paper's $N = HW/P^2$;
- $b = 1$ if the patch conv has a bias (ViT in `transformers`) and $b = 0$ if not (CLIP);
- $N_{\text{pre}}$ counts prefix tokens that own a position (1 for CLS in ViT and CLIP);
- $r$ is the number of dropped rows (and likewise columns) under VALID padding.

Step by step:
1. Each patch holds $P \cdot P \cdot C$ numbers.
2. The shared projection is a $(P^2 C) \times D$ matrix, plus $D$ biases if present; it does not depend on $N$.
3. The learned position table has one row per position, so it does depend on the grid.
4. Under VALID padding, rows $H - r, \dots, H-1$ never reach the encoder (**D**, CLM-025).

**Break cases:**
- A 230 px input to a $P = 16$ big_vision model: $\lfloor 230/16 \rfloor = 14$ patches per side and 6 px dropped on each axis, 5.1% of the pixels, with no warning (**D**, CLM-025).
- Loading CLIP weights into a ViT class with a conv bias initialized to random values.
- Changing $P$ by resizing weights with plain interpolation instead of PI-resize (CLM-015).

How the three reference implementations treat an input that does not divide by $P$ (static reading at the pinned commits):

| implementation | patch conv | non-divisible or wrong-size input |
|---|---|---|
| openai/CLIP `VisionTransformer` | stride-$P$ conv, `bias=False`, then `ln_pre` | position table sized for `input_resolution`; a different grid does not match it (**O**, CLM-006) |
| `transformers` ViT / CLIP | stride-$P$ conv, bias on (ViT) / off (CLIP) | raises unless `interpolate_pos_encoding=True`; with it on, the conv drops remainder pixels (**O**, CLM-008) |
| `timm` `PatchEmbed` | stride-$P$ conv | asserts when `strict_img_size=True`; `dynamic_img_pad=False` by default (**O**, CLM-011) |
| big_vision `_Model` | stride-$P$ conv, `padding="VALID"` | remainder rows and columns dropped silently (**O**, CLM-012) |

**Worked Example:**
- ViT-B/16 at 224 px: $224/16 = 14$ per side, $N = 196$, 197 with CLS.
- $P = 32$ at 224 px: $N = 49$. $P = 14$ at 336 px: $N = 576$. $P = 16$ at 384 px: also $N = 576$. $P = 16$ at 1024 px: $N = 4096$.
- Patch-embed parameters: ViT-B/16 with bias $16 \cdot 16 \cdot 3 \cdot 768 + 768 = 590{,}592$; a CLIP-style L/14 without bias at $D = 1024$: $14 \cdot 14 \cdot 3 \cdot 1024 = 602{,}112$.
- Position table: ViT-B/16 at 224 has $197 \cdot 768 = 151{,}296$ entries; an L/14 at 336 with $D = 1024$ has $577 \cdot 1024 = 590{,}848$ (**D**, CLM-025). The released `openai/clip-vit-large-patch14-336` checkpoint has exactly these shapes: position table $[577, 1024]$ and patch conv $[1024, 3, 14, 14]$ without bias (**O**, CLM-031).
- Parameter check against the same checkpoint: its vision tower holds 303,507,456 parameters, excluding the visual projection (786,432 = $1024 \cdot 768$) and the integer `position_ids` buffer; `clip-vit-large-patch14` at 224 px holds 303,179,776. The difference is $(577 - 257) \cdot 1024 = 327{,}680$, exactly the extra position rows, since the patch-embedding and block weights do not depend on resolution (**O**, CLM-031).
- Same pixels, different $P$: at 224 px, $P = 14$ gives 256 tokens, $P = 16$ gives 196, a $1.31$x difference in tokens and in linear FLOPs.

**Knowledge Check:** Why does the patch-embedding parameter count not change with resolution while the position table does? What happens to an input of $225 \times 225$ in `transformers` ViT, `timm` and big_vision?

**Guided Practice:** (a) Compute $N$ for 448 px at $P = 14$; the dropped rows for 500 px at $P = 16$ under VALID padding; and the patch-embed parameters of a ViT-H/14 with bias ($D = 1280$). (b) Implement patchify with `reshape`/`permute` and with a stride-$P$ conv sharing the same weights, confirm identical outputs, then feed an image whose pixels encode their own coordinates and read the grid back.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) $32^2 = 1024$ tokens; $\lfloor 500/16 \rfloor = 31$ patches, $500 - 496 = 4$ rows dropped; $14 \cdot 14 \cdot 3 \cdot 1280 + 1280 = 753{,}920$.
  - (b) Max absolute difference at float noise; the coordinate image decoded in row-major order.
- *Common Failure*: matching shapes and declaring the two patchify paths equal.
- *Diagnostic Hint*: if two implementations differ by a permutation, sort neither; diff the coordinate image.
- *Concept to Revisit*: Patch embedding; remainder pixels.

**Learning Outcome:** Compute token counts and embedding sizes for any $(H, W, P)$, and trace how three libraries handle inputs that do not divide by $P$.

*(Effort: 60m instruction, 30m practice)*

### Lesson 1.4 — The ViT Encoder: Blocks, Class Token, Pooling and Registers

**Engineering Question:** What does the encoder compute on the $N$ patch vectors, and which output does a downstream system actually read?

**Concepts & Definitions:**
- **ViT forward (Eq. 1–4):** $z_0 = [x_{\text{class}}; x_p^1 E; \dots; x_p^N E] + E_{\text{pos}}$ with $E_{\text{pos}} \in \mathbb{R}^{(N+1) \times D}$; each block applies MSA and an MLP, each preceded by LayerNorm and wrapped in a residual; the MLP has two layers with a GELU (**O**, CLM-001).
- **Model sizes (Table 1):** ViT-B/L/H have 12/24/32 layers, $D$ 768/1024/1280, MLP 3072/4096/5120, 12/16/16 heads and 86M/307M/632M parameters (**O**, CLM-002). The MLP is $4D$ in all three.
- **CLIP specifics:** CLIP's MLP uses QuickGELU $x \cdot \sigma(1.702x)$ and adds `ln_pre` (**O**, CLM-006).
- **Pooling heads:** the output used as "the image vector" can be the CLS token, global average pooling, or a multihead attention pooling (MAP) head; Scaling ViT compares MAP with the class token (**O**, CLM-016).
- **Modern block variants:** ViT-22B uses parallel attention and MLP blocks, QK normalization and omitted biases (**O**, CLM-016). A 2023+ encoder may not be a 2020 ViT block.
- **Registers:** Darcet et al. find high-norm outlier tokens (about 10x the norm, about 2% of the sequence) in large ViTs and remove them by appending extra learnable "register" tokens (**O**, CLM-017). DINOv3 uses 4 registers (**O**, CLM-020).

**Mechanism Explanation:**
- The encoder never changes $N$; every block maps $N + N_{\text{pre}}$ vectors of width $D$ to the same shape. Token count is fixed by Lesson 1.3 before the first block runs.
- The residual stream keeps patch identity, so per-patch outputs remain spatially aligned with the input grid. That is why VLMs can export patch tokens instead of the pooled vector (which layer to export belongs to Vision-Language Module 02).
- Prefix tokens are positions too. A consumer that drops "the first token" to remove CLS will also drop or keep registers wrongly unless it reads the prefix count from the model.
- Outlier tokens matter downstream: attention maps and any per-token statistic are dominated by a few high-norm tokens unless registers absorbed them.

**Quantitative Model / Derivation:**

$$
z'_\ell = \text{MSA}(\text{LN}(z_{\ell-1})) + z_{\ell-1}, \qquad z_\ell = \text{MLP}(\text{LN}(z'_\ell)) + z'_\ell, \qquad \text{params}_{\text{blocks}} \approx 12 D^2 L
$$

where:
- $z_\ell \in \mathbb{R}^{(N+N_{\text{pre}}) \times D}$ is the residual stream after block $\ell$;
- the parameter estimate counts the four $D \times D$ attention projections ($4D^2$) and the two MLP matrices $D \times 4D$ and $4D \times D$ ($8D^2$), and ignores biases, LayerNorms and embeddings.

Step by step:
1. Attention projections: Q, K, V and output, $4D^2$.
2. MLP: $2 \cdot 4D^2 = 8D^2$.
3. Per block $12D^2$; times $L$.
4. Compare with Table 1: ViT-B $12 \cdot 768^2 \cdot 12 = 84.9$M versus 86M; ViT-L $302.0$M versus 307M; ViT-H $629.1$M versus 632M. The remainder is embeddings, biases and norms (**D**, CLM-026).

**Break cases:**
- Reading the CLS output of an encoder trained with a MAP head (or GAP): a valid vector that was never trained as the summary.
- Stripping one prefix token from a model with 1 CLS + 4 registers.
- Reimplementing a CLIP block with standard GELU instead of QuickGELU.

**Worked Example:**
- ViT-L/14 at 336 with CLS and 4 registers would carry $576 + 1 + 4 = 581$ tokens per block; without registers 577.
- Two percent of 576 patch tokens is about 11.5 tokens: in a model with the outlier pattern, roughly a dozen tokens dominate the norm statistics (author-reported proportion, CLM-017).
- The $12D^2L$ check above reproduces Table 1 within 2% for all three sizes (**D**, CLM-026).

**Knowledge Check:** Why can a VLM use patch tokens from an encoder whose pretraining only ever supervised a pooled vector? Where do the 1.1M parameters missing from the ViT-B estimate live?

**Guided Practice:** (a) Count the tokens per block for ViT-B/16 at 224 with CLS and 4 registers, and the $12D^2L$ estimate for ViT-B. (b) Load a CLIP and a DINO-style encoder, print the prefix-token count, pooling type, activation and whether `ln_pre` exists, and plot per-token output norms for 20 images.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) $196 + 1 + 4 = 201$; $84{,}934{,}656$ parameters versus 86M, about 1.07M short.
  - (b) A table of the four fields per model and a norm histogram showing whether a small set of tokens is far above the rest.
- *Common Failure*: assuming every encoder has exactly one prefix token and a CLS pooling head.
- *Diagnostic Hint*: read the prefix count and pooling type from the model config or forward code, not from a blog diagram.
- *Concept to Revisit*: Pooling heads; registers.

**Learning Outcome:** Trace a ViT forward pass, estimate its parameters from $D$ and $L$, and identify which output token or pooling a consumer must read.

*(Effort: 60m instruction, 30m practice)*

### Lesson 1.5 — Position Embeddings and Serving at a New Resolution

**Engineering Question:** What breaks when an encoder trained at one grid is served at another, and how do libraries resize the position table?

**Concepts & Definitions:**
- **Learned 1D position embeddings:** ViT adds a learnable vector per sequence position. Its App. D.4 Table 8 reports ImageNet 5-shot linear accuracy 0.61382 without position embeddings, 0.64206 with 1-D and 0.64001 with 2-D embeddings: 2-D was no better (author-reported) (**O**, CLM-003).
- **Fixed sincos2d:** big_vision offers `posemb: "learn"` or `"sincos2d"` (**O**, CLM-012).
- **Higher-resolution fine-tuning:** ViT keeps $P$ when fine-tuning at higher resolution, which enlarges the grid, and performs 2-D interpolation of the pretrained position embeddings according to their location in the image (**O**, CLM-003).
- **Interpolation kernels differ by library:**
  - `transformers` ViT and CLIP: `interpolate_pos_encoding` uses `mode="bicubic", align_corners=False`, leaves the CLS entry untouched, passes no antialias argument, and the forward raises `Input image size ... doesn't match model` unless `interpolate_pos_encoding=True` (**O**, CLM-008);
  - `timm` `resample_abs_pos_embed`: bicubic with `antialias=True`, `num_prefix_tokens=1` by default, and reshapes to the old $(h, w)$ so non-square grids work (**O**, CLM-011);
  - big_vision `resample_posemb`: `scipy.ndimage.zoom(grid, zoom, order=1)`, which is linear, square grids only; and the position embedding is added before the CLS token is prepended (**O**, CLM-012).
- **Interpolation bias:** QLIP's authors report for CLIP with fixed position embeddings that changing the image resolution by only a few pixels already substantially decreases recognition (author-reported) (**O**, CLM-021).

**Mechanism Explanation:**
- A learned position table is trained only at its grid points. Resizing it creates vectors the network never saw; how far they are from "right" depends on the kernel and the scale factor.
- Library choice changes the result: three reference libraries use three kernels (bicubic, bicubic+antialias, linear) for the "same" operation, so two services that both "interpolate positions" can disagree.
- When downsampling a grid (serving below the training resolution), antialiasing matters as it does for pixels in Lesson 1.2.
- Defaults protect you differently: `transformers` raises (with interpolation off) and `timm` asserts on a size mismatch; big_vision's VALID conv silently drops remainder pixels instead (CLM-008, CLM-011, CLM-012).

| library @ pinned commit | resize call | kernel | antialias | prefix rows | grid shape | on size mismatch |
|---|---|---|---|---|---|---|
| `transformers` ViT/CLIP | `interpolate_pos_encoding` | bicubic, `align_corners=False` | not passed (PyTorch default off) | CLS kept unchanged | square source grid; target `(H//P, W//P)` may be non-square | raises unless enabled |
| `timm` | `resample_abs_pos_embed` | bicubic | `True` | `num_prefix_tokens=1` default | old $(h, w)$, non-square allowed | `strict_img_size` asserts |
| big_vision | `resample_posemb` | `scipy.ndimage.zoom`, `order=1` | n/a | posemb added before CLS | square only | VALID conv drops remainder |

Code trace (static reading; the order of operations, not verbatim source), `transformers` ViT at the pinned commit (**O**, CLM-008):

```text
ViTEmbeddings.forward(pixel_values, bool_masked_pos=None, interpolate_pos_encoding=False)
  -> ViTPatchEmbeddings.forward: channel-count check (L64), then
     projection Conv2d(kernel=stride=patch_size), bias on (L60), flatten + transpose (L69, called at L136)  # (B, N, D)
  -> mask tokens substituted if bool_masked_pos is given (L138-143)
  -> CLS token prepended (L146-147)                                                # (B, N+1, D)
  -> if interpolate_pos_encoding (L149-150): + interpolate_pos_encoding(embeddings, height, width) (L89)
       if N == table patch rows and height == width (outside jit tracing): table returned unchanged (L103-104)
       else: CLS row kept | patch rows reshaped to a square grid of D-vectors (L114-116)
             -> resized to (height//P, width//P), mode="bicubic", align_corners=False (L111-123)
             -> flattened, CLS row re-prepended (L125-127)
     else (L151-157): size check against config.image_size
             # raises "Input image size ... doesn't match model" (L152-156)
       + the learned position table as trained (L157)
  -> dropout (L159)
```
- The size check is not the first step: it runs only when interpolation is off, after the patch conv and the CLS concatenation. A wrong-size input still raises before any transformer block runs (**O**, CLM-008).
- The early return matters for odd sizes. With interpolation on, a 225 px input at $P = 16$ gives $\lfloor 225/16 \rfloor^2 = 196$ patches, equal to a 224-trained table, and $H = W$, so the trained table is used unchanged and the conv drops the remainder pixel silently (**O**, CLM-008).
- `CLIPVisionEmbeddings` orders it differently: its size check runs before the patch conv (`modeling_clip.py` L204-207) (**O**, CLM-008).
- SigLIP 2's fixed-resolution variants resize the position embedding to the new grid and then keep training, rather than serving an interpolated table cold (**O**, CLM-019). Continued training after the resize is the reliable fix; inference-only interpolation is an approximation to test.
- Relative or rotary schemes (2D RoPE in DINOv3 with coordinates in $[-1,1]$; Perception Encoder reports "+0.3%" ImageNet val and "+0.9%" robustness from adding 2D RoPE, author-reported) change this problem; their mechanics belong to Vision-Language Module 02 (**O**, CLM-020).

**Quantitative Model / Derivation:**

$$
g_{\text{old}} = \frac{S_{\text{train}}}{P}, \qquad g_{\text{new}} = \frac{S_{\text{serve}}}{P}, \qquad E'_{\text{pos}} = \big[\, e_{\text{cls}};\ \mathcal{K}\big(\text{reshape}(E_{\text{grid}}, g_{\text{old}}, g_{\text{old}}, D),\ g_{\text{new}}\big) \,\big]
$$

where:
- $E_{\text{grid}}$ is the position table without prefix rows, reshaped to a 2-D grid of $D$-vectors;
- $\mathcal{K}$ is the resize kernel (bicubic, bicubic with antialias, or linear zoom);
- $e_{\text{cls}}$ is kept unchanged and re-prepended.

Step by step:
1. Split off prefix rows.
2. Reshape the rest to $g_{\text{old}} \times g_{\text{old}} \times D$.
3. Resize spatially with kernel $\mathcal{K}$ to $g_{\text{new}} \times g_{\text{new}}$.
4. Flatten and re-prepend the prefix rows.

**Break cases:**
- Serving a 224-trained ViT-B/16 at 384 without enabling interpolation in `transformers`: a raised error (good). With interpolation on: no error, and a 14×14 table is stretched to 24×24.
- Serving at 225 px: `transformers` raises with interpolation off; with it on, it uses the unchanged table and drops one pixel row and column, as big_vision does; `timm` asserts.
- Two services with different kernels give different embeddings for the same tensor; compare embeddings, not answers (Lesson 1.7).

**Worked Example:**
- ViT-B/16 trained at 224 (grid 14) served at 384: grid 24, so 196 learned positions become 576, a 1.71x per-axis stretch; the table grows from $197 \cdot 768$ to $577 \cdot 768$ entries (**D**, CLM-025).
- Served at 448: grid 28, 784 positions, an exact 2x per-axis stretch.
- Prediction for LAB C: cosine similarity between pooled embeddings at native and interpolated resolution is below 1 and falls as the stretch grows, and the three kernels give measurably different embeddings at the same stretch (**H**, CLM-029).

**Knowledge Check:** Why did 2-D learned positions not beat 1-D in ViT's ablation, yet resizing still has to treat the table as 2-D? Why does continued training after resizing fix what inference-only interpolation cannot?

**Guided Practice:** (a) Give $g_{\text{old}}$, $g_{\text{new}}$ and the new number of position rows (with CLS) for ViT-B/16 trained at 224 and served at 448, and for an input of 225 px. (b) In each of `transformers`, `timm` and big_vision at the pinned commits, find the resize call and write down kernel, antialias, prefix handling and square-only restriction.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) 14 → 28, $784 + 1 = 785$ rows; 225 px gives $\lfloor 225/16 \rfloor = 14$ with 1 remainder pixel and 197 rows; `transformers` rejects it with interpolation off, and with interpolation on returns the trained table unchanged (L103-104) while the conv drops the remainder.
  - (b) A four-column table matching CLM-008, CLM-011 and CLM-012 with file and line.
- *Common Failure*: writing "positions are interpolated" without the kernel.
- *Diagnostic Hint*: diff the resized position tables from two libraries directly before comparing model outputs.
- *Concept to Revisit*: Learned position embedding; interpolation kernel.

**Learning Outcome:** Predict and trace what each library does to the position table at a new resolution, and decide when to interpolate, retrain or refuse.

*(Effort: 60m instruction, 30m practice)*

### Lesson 1.6 — Token Count and Encoder FLOPs at Fixed Resolution

**Engineering Question:** How do encoder compute and its split between linear layers and attention change with resolution, and what does that say about latency?

**Concepts & Definitions:**
- **Per-block FLOPs (derived):** with an MLP width of $4D$ and 2 FLOPs per multiply-add, linear work is $24ND^2$ and attention score work is $4N^2D$ per block (**D**, CLM-026).
- **Crossover:** attention equals linear work at $N = 6D$.
- **Resolution scaling:** doubling the side length multiplies $N$ by 4, linear FLOPs by 4 and attention FLOPs by 16.
- **Tokens do not set latency across architectures:** FastVLM reports a ViT-L/14 at 336 px with 576 tokens at 127.4 ms encoder latency, and a FastViT-based encoder at 768 px also with 576 tokens at 34.5 ms, on the authors' hardware (author-reported) (**O**, CLM-018).
- **Scaling context:** Zhai et al. relate ViT error to data and compute scale; size alone does not fix cost at serving time (**O**, CLM-016).

**Mechanism Explanation:**
- Linear layers are applied per token, so their cost is linear in $N$. Attention compares every token with every other, so its score and weighted-sum work is quadratic.
- At typical VLM encoder resolutions (a few hundred tokens) linear layers dominate; only at thousands of tokens does attention take over. That is the reason fixed-resolution encoders are cheap and the reason Vision-Language Module 02 needs tiling or packing to go higher.
- FLOPs are a prediction, not a latency. Kernels, memory bandwidth, batch shape and the attention implementation all change measured time; FastVLM's two encoders with equal token counts differ by 3.7x in reported latency because their architectures differ, not their tokens (CLM-018).
- Fused attention kernels cut memory traffic, not these FLOPs (core [Module 05](../../advanced-ai-engineering/05-inference-optimization/README.md)).

**Quantitative Model / Derivation:**

$$
F_{\text{lin}} = 24 N D^2, \qquad F_{\text{attn}} = 4 N^2 D, \qquad \frac{F_{\text{attn}}}{F_{\text{lin}}} = \frac{N}{6D}, \qquad F_{\text{enc}} \approx L\,(F_{\text{lin}} + F_{\text{attn}})
$$

where:
- $N$ is the token count (prefix tokens ignored), $D$ the width, $L$ the number of blocks;
- $F_{\text{lin}}$ covers Q, K, V, output projection and the two MLP matrices;
- $F_{\text{attn}}$ covers $QK^\top$ and the product with $V$;
- softmax, LayerNorm, the patch embedding and pooling are ignored.

Step by step:
1. Q, K, V projections: $3 \cdot 2ND^2 = 6ND^2$.
2. Output projection: $2ND^2$.
3. MLP $D \to 4D \to D$: $2 \cdot 2 \cdot N \cdot D \cdot 4D = 16ND^2$.
4. Linear total $24ND^2$.
5. $QK^\top$: $2N^2D$; scores times $V$: $2N^2D$; attention total $4N^2D$.
6. Ratio $4N^2D / 24ND^2 = N/6D$ (**D**, CLM-026).

**Break cases:**
- Predicting latency from FLOPs across architectures (CLM-018).
- Timing a single cold run, or comparing runs where a different attention kernel was selected.
- Counting CLS and registers as negligible when $N$ is small (they are 2.5% of 201 tokens for ViT-B/16 with 4 registers).

**Worked Example (ViT-L geometry, $D = 1024$, $L = 24$, from ViT Table 1):**

| side (px), $P = 14$ | $N$ | $F_{\text{lin}}$ / block | $F_{\text{attn}}$ / block | ratio $N/6D$ | encoder total |
|---|---|---|---|---|---|
| 336 | 576 | 14.50 G | 1.36 G | 0.094 | 380.5 G |
| 672 | 2,304 | 57.98 G | 21.74 G | 0.375 | 1,913.4 G |
| 1344 | 9,216 | 231.93 G | 347.89 G | 1.5 | 13,915.7 G |

- From 336 to 1344 px tokens grow 16x and encoder FLOPs grow $36.6$x (**D**, CLM-026).
- ViT-B/16 at 224 ($N = 196$, $D = 768$, $L = 12$): $2.77$ G linear and $0.12$ G attention per block, $34.7$ G total.
- These use ViT-L from Table 1. The `openai/clip-vit-large-patch14-336` vision config has the same geometry: $D = 1024$, 24 layers, 16 heads, MLP 4096, image 336, patch 14, `quick_gelu` (**O**, CLM-031), so the 336 px row applies to that checkpoint.
- Prediction for LAB D: measured encoder time grows more slowly than predicted FLOPs at small $N$ (overheads dominate) and tracks them more closely at large $N$ for a fixed architecture, kernel and dtype (**H**, CLM-030).

**Knowledge Check:** For ViT-B ($D = 768$), at what $N$ do attention and linear FLOPs tie, and what square resolution at $P = 16$ is that? Why can two encoders with the same 576 tokens differ by more than 3x in latency?

**Guided Practice:** (a) Compute the ViT-B crossover and the matching resolution. (b) Time one encoder at three resolutions with warm-up and 20 repeats; plot median time against predicted FLOPs and record the attention implementation used.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) $N = 6 \cdot 768 = 4608$, about 68 patches per side, about $68 \cdot 16 = 1088$ px.
  - (b) A table with median and spread per resolution, device, dtype and attention backend; a plot showing where measured time departs from the FLOP line.
- *Common Failure*: reporting FLOPs as "speed".
- *Diagnostic Hint*: log the selected attention kernel per run; a backend switch looks like a non-linearity.
- *Concept to Revisit*: Crossover $N = 6D$; FLOPs versus latency.

**Learning Outcome:** Predict encoder FLOPs and their attention/linear split for any resolution, and test that prediction against measured latency.

*(Effort: 60m instruction, 30m practice)*

### Lesson 1.7 — Preprocessing Parity: Proving Two Pipelines Feed the Same Encoder

**Engineering Question:** How do you prove that a serving pipeline produces the same encoder input and output as the reference, and what tolerance is honest?

**Concepts & Definitions:**
- **Golden tensor:** the reference processor's output for a fixed image set, saved with processor name, version, kernel and every contract field.
- **Tensor parity:** element-wise difference between candidate and golden tensors, reported as max absolute difference and the count of differing elements, in the dtype the encoder runs in.
- **Embedding parity:** cosine similarity of encoder outputs (pooled and per-patch) for the two tensors.
- **Operation-order drift:** a vLLM issue (open) reports that GPU-side normalization in a different operation order differs from the reference by rounding: 96 of 24,576 BF16 image-patch elements differ, and the reporter saw a mean |Δlogprob| of 0.1528 on an Ascend run (**O**, CLM-024).
- **Hidden instability:** Wani et al. report that VLM answers can stay the same under perturbations while internal representations drift, and that larger models are not more robust (author-reported) (**O**, CLM-022). Res-Bench builds 14,400 samples over 12 resolution levels and adds stability metrics beyond accuracy (**O**, CLM-022).

**Mechanism Explanation:**
- Answer-level checks are too coarse: a single benchmark answer can survive a preprocessing change that moved every embedding. Compare tensors first, embeddings second, answers last.
- The first divergent stage is the bug. Diff after decode, after orientation, after geometry, after normalization, and after patch embedding; the first non-zero diff localizes the fault to one contract.
- Tolerance must match dtype. In BF16, two correct pipelines with different operation orders can differ in a fraction of elements by one unit in the last place; in FP32 the same pipelines should agree much more closely. Declare which dtype the parity test uses and why.
- Stage-wise diff, in order; stop at the first stage that fails:

```mermaid
flowchart LR
    A["decode + EXIF + alpha"] -->|"diff mode, size, pixels"| B["geometry"]
    B -->|"diff H x W, crop box, pixels"| C["rescale + normalize"]
    C -->|"diff channel stats, rho, delta_max"| D["patch embedding"]
    D -->|"diff tokens in serving dtype"| E["encoder output"]
    E -->|"pooled + per-patch cosine"| F["VLM answer / logprobs"]
```
- Legend: rho: fraction of differing elements; delta_max: largest absolute difference.

- Upgrades move several things at once. A `transformers` issue reported Qwen2.5-VL accuracy falling from 86.67% to 73.33% on 30 MMMU-Literature samples after an upgrade, with comments attributing it to several changes including attention, not preprocessing alone; it is evidence for pinning versions, not for any one cause (**O**, CLM-023).

**Quantitative Model / Derivation:**

$$
\delta_{\max} = \max_i |x^{\text{cand}}_i - x^{\text{gold}}_i|, \qquad \rho = \frac{\#\{i : x^{\text{cand}}_i \ne x^{\text{gold}}_i\}}{n}, \qquad c = \frac{\langle f(x^{\text{cand}}), f(x^{\text{gold}}) \rangle}{\|f(x^{\text{cand}})\|\,\|f(x^{\text{gold}})\|}
$$

where:
- $x^{\text{cand}}, x^{\text{gold}}$ are encoder input tensors with $n$ elements, in the serving dtype;
- $\rho$ is the fraction of differing elements;
- $f$ is the encoder (pooled output or each patch token) and $c$ the cosine similarity.

Step by step:
1. Fix the image set, including EXIF, `tRNS`, odd-size and wide images.
2. Produce golden tensors with the pinned reference processor.
3. Compute $\delta_{\max}$ and $\rho$ per image and per stage.
4. Run the encoder on both and compute $c$ for pooled and per-patch outputs.
5. Pass only if all three are inside thresholds fixed before the test.

**Break cases:**
- Parity tested in FP32 while serving runs BF16 (or the reverse).
- Parity tested only on square RGB JPEGs: EXIF, alpha and odd sizes never exercised.
- A threshold chosen after looking at the results.

**Worked Example:**
- The vLLM report's 96 of 24,576 elements is $\rho = 0.39\%$ (**O**, CLM-024).
- If the encoder input is a single 336 px image, $3 \cdot 336 \cdot 336 = 338{,}688$ elements; at the same rate about 1,323 would differ.
- A one-pixel center-crop shift (CLM-023) would instead make nearly every element differ while $\delta_{\max}$ stays small on smooth images: $\rho$ near 1 with small $\delta_{\max}$ points to geometry, $\rho$ small with $\delta_{\max}$ at one BF16 step points to operation order.

**Knowledge Check:** Why is "the answer did not change" weak evidence of parity? Which pattern of $(\rho, \delta_{\max})$ do you expect from a one-pixel shift, from double normalization, and from rounding?

**Guided Practice:** (a) Compute $\rho$ for the vLLM report and the expected number of differing elements for one 336 px image at the same rate. (b) Build a parity harness that stores golden tensors for 30 images and reports $\delta_{\max}$, $\rho$ and pooled/per-patch cosine at each stage for a candidate pipeline in FP32 and BF16.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) $96/24{,}576 = 0.39\%$; about 1,323 of 338,688.
  - (b) A per-stage table that names the first divergent stage for each break case injected in LAB A.
- *Common Failure*: reporting one aggregate cosine and no stage localization.
- *Diagnostic Hint*: print $\rho$ before $\delta_{\max}$; the pair separates geometry, value and rounding faults.
- *Concept to Revisit*: Golden tensor; serving dtype.

**Learning Outcome:** Build and defend a parity test that localizes preprocessing faults to one contract and uses a dtype-aware tolerance.

*(Effort: 60m instruction, 30m practice)*

## 05 Literature & Production Source Map

**REFERENCE / BASELINE**
- [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929) — Dosovitskiy et al., ICLR 2021. Reading pointers: §3.1 Eq. 1–4 (patch embedding, class token, learned 1D positions, pre-LN blocks); §3.2 (higher-resolution fine-tuning with 2-D position interpolation); Table 1 (B/L/H); App. D.4 Table 8 (position-embedding ablation) (**O**, CLM-001, CLM-002, CLM-003).
- [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020) — Radford et al., ICML 2021. Reading pointers: §2.4 (random square crop is the only augmentation), §2.5 (ViT-L/14 trained one extra epoch at 336 px) (**O**, CLM-004).
- [Improved Baselines with Visual Instruction Tuning](https://arxiv.org/abs/2310.03744) — Liu et al., CVPR 2024. The 336 px CLIP encoder; pad-to-square is read from the pinned code (**O**, CLM-013).
- [On Aliased Resizing and Surprising Subtleties in GAN Evaluation](https://arxiv.org/abs/2104.11222) — Parmar et al., CVPR 2022 (venue, CLM-031). Reading pointers: §1 Fig. 1, §3.2 (**O**, CLM-014).
- [FlexiViT: One Model for All Patch Sizes](https://arxiv.org/abs/2212.08013) — Beyer et al., CVPR 2023. Eq. 4 PI-resize, Fig. 4 (**O**, CLM-015).
- [Scaling Vision Transformers](https://arxiv.org/abs/2106.04560) — Zhai et al., CVPR 2022, and [Scaling Vision Transformers to 22 Billion Parameters](https://arxiv.org/abs/2302.05442) — Dehghani et al., ICML 2023: MAP head and modern block changes (**O**, CLM-016).
- [Vision Transformers Need Registers](https://arxiv.org/abs/2309.16588) — Darcet et al., ICLR 2024 (**O**, CLM-017).

**CURRENT DEFAULT** (the module's recommended baseline, derived from CLM-005, CLM-007, CLM-008, CLM-019 and CLM-023; not a survey of industry adoption): reproduce the encoder's published preprocessing exactly from its pinned processor (EXIF applied, alpha composited, RGB, its own geometry rule and constants), serve at the encoder's training resolution, refuse or explicitly enable position interpolation with a named kernel, read the prefix-token count and pooling type from the model, and gate releases on a stage-wise tensor and embedding parity test in the serving dtype. When a different resolution is needed for a fixed-resolution encoder, prefer a checkpoint trained at that resolution (as SigLIP 2's fixed-resolution variants were, CLM-019) over cold interpolation; dynamic-resolution alternatives belong to Vision-Language Module 02.

**WORKLOAD-DEPENDENT:**
- geometry policy (crop, pad, squash) is fixed by the encoder's training; choosing between encoders trained with different policies depends on whether content sits at image edges (Lesson 1.2);
- patch size and resolution trade tokens for detail (Lessons 1.3, 1.6);
- pooling head and register count depend on the encoder family (CLM-016, CLM-017);
- FLOP predictions hold within an architecture; across architectures measure (CLM-018).

**FRONTIER / NEWER WORK** (author-reported; none replaces a measured baseline):
- [SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features](https://arxiv.org/abs/2502.14786) — Tschannen et al. (2025, arXiv; venue TODO_VERIFY, CLM-033): fixed-resolution variants made by resizing position embeddings and PI-resizing patch 16 → 14, then continuing training; NaFlex belongs to Module 02 (**O**, CLM-019).
- [FastVLM: Efficient Vision Encoding for Vision Language Models](https://arxiv.org/abs/2412.13303) — Vasu et al., CVPR 2025: equal token counts, 3.7x latency difference across encoder architectures (**O**, CLM-018).
- [Perception Encoder: The best visual embeddings are not at the output of the network](https://arxiv.org/abs/2504.13181) — Bolya et al., NeurIPS 2025: 2D RoPE and attention pooling, each reported separately; and [DINOv3](https://arxiv.org/abs/2508.10104) — Siméoni et al. (2025, arXiv; venue TODO_VERIFY, CLM-033): 2D RoPE, patch 16 and 4 registers. Layer selection and RoPE mechanics belong to Module 02 (**O**, CLM-020).
- [QLIP: A Dynamic Quadtree Vision Prior Enhances MLLM Performance Without Retraining](https://arxiv.org/abs/2505.23004) — Chickering et al., ICLR 2026: interpolation bias of fixed position embeddings (**O**, CLM-021).
- [Res-Bench: Benchmarking the Robustness of Multimodal Large Language Models to Dynamic Resolution Input](https://arxiv.org/abs/2510.16926) — Li et al., AAAI 2026, and [Same Answer, Different Representations: Hidden instability in VLMs](https://arxiv.org/abs/2602.06652) — Wani et al., EMNLP 2026: measure stability and representations, not only answers (**O**, CLM-022).
- Pointers only, owned by Module 02: NaViT (arXiv 2307.06304), RoPE-ViT (arXiv 2403.13298), NativeRes-LLaVA (arXiv 2506.12776). VariViT (arXiv 2602.14615) handles variable image sizes with fixed patches but evaluates on 3D brain MRI only; not used here.

**LEGACY / INSUFFICIENT:**
- "resize to 224" as the whole input contract;
- position interpolation described without its kernel, antialias flag and prefix handling;
- center crop on documents or screenshots without stating what was removed;
- parity checked by answers or tensor shape only;
- latency estimated from token count or FLOPs across different encoder architectures;
- assuming every encoder pools from one CLS token.

**PRODUCTION SOURCE TRACE**

| Repository @ commit | File | Symbol | What to observe |
|---|---|---|---|
| openai/CLIP @ `d05afc436d78f1c48dc0dbf8e5980a9d471f35f6` | `clip/clip.py` | `_transform` (L79) | Resize BICUBIC → CenterCrop → RGB → ToTensor → Normalize with CLIP constants (**O**, CLM-005) |
| openai/CLIP @ same | `clip/model.py` | `VisionTransformer`, `QuickGELU` | conv `bias=False`; position table $(S/P)^2 + 1$; `ln_pre` (L229) (**O**, CLM-006) |
| huggingface/transformers @ `0012fdd57534259b2415c32ae0b7430bdf6bc4ea` | `src/transformers/utils/constants.py`; `models/clip/image_processing_clip.py`; `models/siglip/image_processing_siglip.py` | `OPENAI_CLIP_*`, `IMAGENET_*`; `CLIPImageProcessor`; `SiglipImageProcessor` | crop vs squash defaults and constants (**O**, CLM-007) |
| huggingface/transformers @ same | `models/vit/modeling_vit.py`; `models/clip/modeling_clip.py` | `ViTEmbeddings.interpolate_pos_encoding` (L89), forward size check in the `else` branch after patchify and CLS (L152-156); CLIP patch conv (L153), CLIP check before the conv (L204-207) | bicubic, `align_corners=False`, CLS untouched, early return when the grid already matches (L103-104); raise on mismatch (**O**, CLM-008) |
| huggingface/transformers @ same | `image_utils.py`; `image_processing_backends.py` | `load_image` (L514), `load_image_as_tensor` (L547); `TorchvisionBackend.resize`, `center_crop` (L388-394) | EXIF then RGB; `antialias=True`; zero pad when crop > image (**O**, CLM-009, CLM-010) |
| huggingface/pytorch-image-models @ `3832dfe21084ead36484f368c172be48c8987038` | `timm/layers/pos_embed.py`; `timm/layers/patch_embed.py` | `resample_abs_pos_embed` (L20); `PatchEmbed`; `resample_patch_embed` (L314) | bicubic + antialias; strict size assert; PI-resize family (**O**, CLM-011) |
| google-research/big_vision @ `7f662cea36eedf97ec34719202edfe3f1953de5b` | `big_vision/models/vit.py` | `resample_posemb` (L306); `_Model.__call__` | linear zoom, square only; VALID patch conv; `learn` / `sincos2d` (**O**, CLM-012) |
| haotian-liu/LLaVA @ `c121f0432da27facab705978f83c4ada465e46fd` | `llava/mm_utils.py` | `expand2square`, `process_images` | pad colour = processor mean × 255 (**O**, CLM-013) |
| python-pillow/Pillow @ `ddacb504eb4e1370cc0c66deb713c4d43038be47` | `src/PIL/ImageOps.py` | `exif_transpose` (L870) | orientation 2–8 → transpose; tag removed (**O**, CLM-009) |

Scope statement: all traces are static readings at the listed commits on 2026-12-22. Serving runtimes often reimplement preprocessing (for example on GPU) and must be checked with the parity harness of Lesson 1.7, not assumed equal to these references.

### LAYER 2: ENGINEERING PRACTICE LAYER

## 06 Engineering Labs

All labs follow `PREDICT → BUILD → MEASURE → EXPLAIN → BREAK → IMPROVE → FALSIFY`.

### LAB A — Reproduce and Break the Pixel Contract

- **Objective:** build a Pillow + NumPy preprocessing pipeline that matches `CLIPImageProcessor` and `SiglipImageProcessor` tensors within a pre-declared tolerance, then break it one pixel-contract field at a time.
- **Pre-Registered Hypothesis:** value faults (double normalization, missing `/255`, wrong constants, BGR) shift channel statistics and lower embedding cosine on every image; orientation and `tRNS` faults leave channel statistics nearly unchanged but appear in metadata and spatial diffs. Pillow and torchvision antialiased bicubic differ by a small, nonzero amount at the pinned versions; record $\delta_{\max}$ and mean absolute difference and compare them with torchvision's own test bounds (mean below 0.5, max at most 15 on 0–255) (**H**; bounds from CLM-032). Falsified for the resize step if the two tensors are bit-identical on every image.
- **Independent Variables:** EXIF handling, alpha compositing colour, channel order, constants, normalization count, resize backend.
- **Dependent Variables:** $\delta_{\max}$, $\rho$, per-channel mean and standard deviation, pooled and per-patch cosine against the golden embedding.
- **Break & Falsify:** CLIP constants on SigLIP; normalize twice; skip `/255`; drop EXIF on the URL path only; treat `tRNS` PNGs as opaque.
- **Alignment:** Lessons 1.1 and 1.7.
- **Effort Estimate:** 3h.

### LAB B — Geometry Policies on Screenshots and Photos

- **Objective:** measure what crop, pad and squash keep and remove on wide screenshots, tall receipts and photos, and how small text fares.
- **Pre-Registered Hypothesis:** crop removes the largest share of content on extreme aspect ratios; pad preserves content but drops small text below a fraction of a patch; the kept-fraction formula predicts the removed region exactly.
- **Independent Variables:** policy, aspect ratio, glyph height, resize backend and antialias flag.
- **Dependent Variables:** kept fraction, glyph height in patches, tensor diff between backends, a small text-presence probe (zero-shot or captioning) per image.
- **Break & Falsify:** pad with 0 instead of the mean colour; turn antialiasing off at 6x downsampling; shift the crop by one pixel.
- **Alignment:** Lesson 1.2.
- **Effort Estimate:** 3h.

### LAB C — Patch Grids and Position Interpolation

- **Objective:** verify patchify equivalence, then serve one encoder at native and off-native resolutions with three position-resize kernels.
- **Pre-Registered Hypothesis:** pooled-embedding cosine to the native run falls below 1 and decreases with stretch, and bicubic, bicubic+antialias and linear kernels give measurably different embeddings at the same stretch (**H**, CLM-029).
- **Independent Variables:** serving resolution (including non-divisible sizes), resize kernel, antialias flag, library.
- **Dependent Variables:** pooled and per-patch cosine to native, zero-shot top-1 on a fixed labelled set, raised errors or silent remainder drops.
- **Break & Falsify:** feed 225 px; interpolate without keeping CLS separate; transpose the grid before resizing.
- **Alignment:** Lessons 1.3, 1.4 and 1.5.
- **Effort Estimate:** 3h.

### LAB D — Predicted FLOPs versus Measured Encoder Latency

- **Objective:** compare the derived FLOP model with measured encoder time across resolutions and two architectures.
- **Pre-Registered Hypothesis:** for one architecture, kernel and dtype, measured time tracks predicted FLOPs better at large $N$ than at small $N$; across architectures equal token counts do not give equal latency (**H**, CLM-030).
- **Independent Variables:** resolution, encoder family, attention backend, dtype, batch size.
- **Dependent Variables:** median and spread of encoder time over 20 warm runs, predicted FLOPs, attention share, peak memory.
- **Break & Falsify:** time a cold first run; let the attention backend switch between resolutions; compare different dtypes.
- **Alignment:** Lesson 1.6.
- **Effort Estimate:** 3h.

### LAB E — Serving Parity Harness

- **Objective:** gate a candidate GPU preprocessing path against golden tensors and embeddings in the serving dtype.
- **Pre-Registered Hypothesis:** an operation-order change yields small $\rho$ with $\delta_{\max}$ at one BF16 step; a geometry change yields $\rho$ near 1; the harness names the first divergent stage for every injected fault from LABs A–C.
- **Independent Variables:** pipeline (reference, candidate), dtype, injected fault.
- **Dependent Variables:** per-stage $\delta_{\max}$ and $\rho$, pooled and per-patch cosine, mean |Δlogprob| of a downstream VLM on a fixed prompt set if available.
- **Break & Falsify:** run parity in FP32 while serving BF16; omit EXIF and `tRNS` images from the set.
- **Alignment:** Lesson 1.7.
- **Effort Estimate:** 2h.

**Runnable arithmetic check (CPU, synthetic; not a quality experiment):**
```python
import math

# Lesson 1.1: normalization arithmetic (CLIP red channel, SigLIP, ImageNet)
MU = (0.48145466, 0.4578275, 0.40821073)
SD = (0.26862954, 0.26130258, 0.27577711)
x = 128 / 255
once = (x - MU[0]) / SD[0]
twice = (once - MU[0]) / SD[0]
raw = (128 - MU[0]) / SD[0]
assert round(x, 5) == 0.50196
assert round(once, 4) == 0.0763 and round(twice, 3) == -1.508 and round(raw, 1) == 474.7
assert round((x - 0.5) / 0.5, 4) == 0.0039 and round((x - 0.485) / 0.229, 4) == 0.0741
lo, hi = (0 - MU[0]) / SD[0], (1 - MU[0]) / SD[0]
assert round(lo, 3) == -1.792 and round(hi, 3) == 1.930
assert 1.79 < -lo < 1.80 and 1.93 < hi < 1.94          # CLIP range vs SigLIP [-1, 1]
y = 200 / 255
assert round((y - MU[0]) / SD[0], 3) == 1.127 and round((y - 0.5) / 0.5, 3) == 0.569
assert round(MU[0] / SD[0], 1) == 1.8 and round(1 / SD[0], 1) == 3.7
# rotation leaves channel statistics unchanged
img = [[1, 2, 3], [4, 5, 6]]
rot = [list(r) for r in zip(*img[::-1])]
flat = lambda m: sorted(v for row in m for v in row)
assert rot != img and flat(rot) == flat(img)

# Lesson 1.2: crop / pad / squash geometry
h, w, S, P = 2340, 1080, 336, 14
long_side = h * S / w
assert long_side == 728.0 and round(S / long_side, 3) == 0.462
assert round(S / w, 3) == 0.311 and round(S / h, 4) == 0.1436
assert round(w * S / h) == 155 and round((w * S / h) / S, 2) == 0.46
assert round(20 * S / w, 1) == 6.2 and round(20 * S / w / P, 2) == 0.44
assert round(20 * S / h, 1) == 2.9 and round(20 * S / h / P, 2) == 0.21
assert round(h / w, 2) == 2.17 and round((1 - S / long_side) / 2, 2) == 0.27
assert 4032 * S / 3024 == 448 and S / 448 == 0.75
assert 3024 * S / 4032 == 252 and 252 / S == 0.75 and math.isclose(4032 / 3024, 4 / 3)

# Lesson 1.3: patch counts, parameters, remainder pixels
assert (224 // 16) ** 2 == 196 and (224 // 32) ** 2 == 49
assert (336 // 14) ** 2 == 576 and (384 // 16) ** 2 == 576 and (1024 // 16) ** 2 == 4096
assert 224 * 224 == 50_176
assert 16 * 16 * 3 * 768 + 768 == 590_592 and 14 * 14 * 3 * 1024 == 602_112
assert 197 * 768 == 151_296 and 577 * 1024 == 590_848
assert (224 // 14) ** 2 + 1 == 257 and 303_507_456 - 303_179_776 == (577 - 257) * 1024 == 327_680
assert 1024 * 768 == 786_432
assert 230 // 16 == 14 and 230 - 16 * 14 == 6
assert round((230 * 230 - 224 * 224) / (230 * 230), 3) == 0.051
assert (224 // 14) ** 2 == 256 and round(256 / 196, 2) == 1.31
assert (448 // 14) ** 2 == 1024 and 500 // 16 == 31 and 500 - 31 * 16 == 4
assert 14 * 14 * 3 * 1280 + 1280 == 753_920

# Lesson 1.4: tokens per block and 12 D^2 L parameter check against ViT Table 1
assert 576 + 1 + 4 == 581 and 196 + 1 + 4 == 201
assert 12 * 768 ** 2 * 12 == 84_934_656 and round(86e6 - 84_934_656, -4) == 1_070_000
for D, L, table in ((768, 12, 86e6), (1024, 24, 307e6), (1280, 32, 632e6)):
    est = 12 * D * D * L
    assert abs(est - table) / table < 0.02
assert round(12 * 1024 ** 2 * 24 / 1e6, 1) == 302.0 and round(12 * 1280 ** 2 * 32 / 1e6, 1) == 629.1
assert round(0.02 * 576, 1) == 11.5

# Lesson 1.5: position-grid stretch
assert 224 // 16 == 14 and 384 // 16 == 24 and round(24 / 14, 2) == 1.71
assert (448 // 16) ** 2 + 1 == 785 and 448 // 16 == 28
assert 225 // 16 == 14 and 225 - 14 * 16 == 1

# Lesson 1.6: FLOPs (2 FLOPs per multiply-add, MLP 4D)
lin = lambda n, d: 24 * n * d * d
att = lambda n, d: 4 * n * n * d
D, L = 1024, 24
rows = {576: (14.50, 1.36, 380.5), 2304: (57.98, 21.74, 1913.4), 9216: (231.93, 347.89, 13915.7)}
for n, (fl, fa, tot) in rows.items():
    assert round(lin(n, D) / 1e9, 2) == fl and round(att(n, D) / 1e9, 2) == fa
    assert round(L * (lin(n, D) + att(n, D)) / 1e9, 1) == tot
assert att(576, D) / lin(576, D) == 576 / 6144 and round(576 / 6144, 3) == 0.094
assert att(2304, D) / lin(2304, D) == 0.375 and att(9216, D) / lin(9216, D) == 1.5
assert round((lin(9216, D) + att(9216, D)) / (lin(576, D) + att(576, D)), 1) == 36.6
assert round(lin(196, 768) / 1e9, 2) == 2.77 and round(att(196, 768) / 1e9, 2) == 0.12
assert round(12 * (lin(196, 768) + att(196, 768)) / 1e9, 1) == 34.7
assert lin(4608, 768) == att(4608, 768) and 6 * 768 == 4608
assert round(math.sqrt(4608)) == 68 and 68 * 16 == 1088
assert round(127.4 / 34.5, 1) == 3.7
assert round(5 / 201, 3) == 0.025

# Lesson 1.7: parity rates
assert 96 / 24_576 == 0.00390625 and round(100 * 96 / 24_576, 2) == 0.39
assert 3 * 336 * 336 == 338_688 and round(338_688 * 96 / 24_576) == 1323
```

## 07 Break / Incident Scenarios

### Incident 01.1 — Sideways Photos, Black Logos and Drifting Logprobs After a Preprocessing Move

**Incident Symptoms:**
A team moves image preprocessing from the CPU PIL path of `transformers` to a GPU torchvision path inside its serving stack, and in the same release swaps a 224 px encoder for a checkpoint served at 384 px with position interpolation enabled. Benchmark accuracy on a square-JPEG regression set changes by less than one point. In production, some phone photos are described as rotated, transparent PNG logos are described as "on a black background", answers about receipt totals at the bottom of tall images fail, and logprob-based confidence scores shift on all traffic. No errors are logged.

**Diagnostic Protocol (Task):**
1. **Form Competing Hypotheses:** EXIF ignored on the GPU path for URL or base64 inputs (CLM-023); `tRNS` transparency not composited (CLM-023); geometry policy changed (crop where the old path squashed, or odd-pixel crop offset, CLM-023); a different resize kernel or antialias flag; constants of the old encoder applied to the new one; position interpolation with a kernel the checkpoint never saw (CLM-008, CLM-011, CLM-012); operation-order rounding in BF16 normalization (CLM-024); a real shift in upload types.
2. **Identify Missing Evidence:** processor class, version and every contract field for both paths; per-request original size, EXIF tag, mode and `tRNS` presence; final tensor shape; encoder checkpoint, training resolution and whether interpolation ran; serving dtype.
3. **Design Discriminating Measurements:** replay 50 production uploads (EXIF, `tRNS`, tall, odd-sized) through both paths with the LAB E harness and record the first divergent stage per image; run the old encoder on the new tensors and the new encoder on old tensors to separate preprocessing from model change; compare pooled cosine at 224 and 384 to isolate interpolation.
4. **Rank Explanations:** $\rho$ near 1 with matching statistics points to geometry or orientation; shifted channel statistics point to constants or normalization count; small $\rho$ at one BF16 step points to operation order; differences only when interpolation is on point to the position table.
5. **Intervene:** apply EXIF and alpha compositing at one shared loader for every input type; restore the encoder's own geometry rule and constants; serve the checkpoint at its training resolution or use one trained at 384; pin processor and runtime versions.
6. **Remeasure:** parity harness pass on the full fault set in the serving dtype; task accuracy by upload type (photos, PNG, tall documents) with intervals; logprob drift on a fixed prompt set against the old release.

### LAYER 3: MASTERY / ASSESSMENT LAYER

## 08 Mastery Assessment

### Enterprise Transfer Problem — One Encoder Contract for an Insurance Claims Intake

An insurer's claims assistant receives phone photos of damage (EXIF-rotated, 4032 × 3024), screenshots of repair estimates (1080 × 2340), and PNG scans with transparency. A VLM with a fixed-resolution ViT encoder must answer questions about all three. The team must choose between a CLIP-style crop encoder at 336 px and a SigLIP-style squash encoder at 384 px, keep the encoder under a fixed GPU budget, and prove that a new GPU preprocessing path is equivalent to the reference.

**Required Deliverables:**
1. the pixel, geometry and token contracts of both candidate encoders, read from pinned source with file and symbol;
2. hand-computed kept fraction, glyph size in patches and aspect distortion for the screenshot and photo under each encoder's policy;
3. token count, embedding parameter sizes and encoder FLOPs for each candidate, with assumptions stated;
4. a decision on position interpolation (refuse, interpolate with a named kernel, or use a checkpoint trained at the needed resolution) with LAB C evidence;
5. measured encoder latency against predicted FLOPs (LAB D);
6. a parity harness result in the serving dtype covering EXIF, `tRNS`, odd sizes and tall images (LAB E);
7. a diagnosis of Incident 01.1 separating pixel, geometry, token and numerical loss.

## 09 Required Evidence & Rubric

### Required Artifact: Encoder Input Contract Sheet and Parity Report

Submit the three contracts per encoder, the geometry calculations, the token and FLOP table, the LAB C interpolation results, the LAB D latency plot, the LAB E per-stage parity table and the incident diagnosis.

### Rubric Dimensions

- **Mechanism:** *Insufficient* says "resize and normalize". *Competent* names every contract field and the library that sets it. *Strong* predicts the effect of each field change on tensors and embeddings before measuring.
- **Mathematics:** *Insufficient* quotes $N = HW/P^2$. *Competent* computes kept fractions, parameters and FLOPs. *Strong* derives the FLOP split and parameter estimate and checks them against Table 1 and measurements.
- **Source trace:** *Insufficient* cites a blog. *Competent* cites files at pinned commits. *Strong* explains where three libraries disagree (kernels, prefix handling, remainder pixels) and why it matters.
- **Measurement:** *Insufficient* compares answers. *Competent* diffs tensors. *Strong* localizes the first divergent stage and uses a dtype-aware tolerance fixed in advance.
- **Operations:** *Insufficient* ignores versions. *Competent* pins processor and model. *Strong* logs every contract field per request and gates releases on parity.

## 10 Capability Traceability Matrix

| Capability | Taught | Practiced | Assessed | Evidence (artifact reviewers open) |
|---|---|---|---|---|
| Pixel contract and normalization | 1.1 | 1.1 Guided Practice (a) values, (b) file table; LAB A | Mastery deliverable 1; Incident 01.1 steps 1–4 | LAB A per-fault statistics and cosine table |
| Geometry contract | 1.2 | 1.2 Guided Practice (a) photo, (b) gallery; LAB B | Mastery deliverable 2; Incident 01.1 step 4 | LAB B kept-fraction and glyph-size table |
| Patchify and embedding sizes | 1.3 | 1.3 Guided Practice; LAB C | Mastery deliverable 3 | LAB C patchify equivalence and remainder-pixel log |
| ViT blocks, pooling and registers | 1.4 | 1.4 Guided Practice; LAB C | Mastery deliverables 1, 3 | Model field table (prefix count, pooling, activation, `ln_pre`) |
| Position interpolation | 1.5 | 1.5 Guided Practice (b) source trace; LAB C | Mastery deliverable 4; Incident 01.1 step 3 | LAB C cosine-vs-stretch per kernel |
| Encoder FLOPs and latency | 1.6 | 1.6 Guided Practice; LAB D | Mastery deliverables 3, 5 | LAB D measured-vs-predicted plot with backend log |
| Preprocessing parity | 1.7 | 1.7 Guided Practice; LAB E | Mastery deliverable 6; Incident 01.1 steps 3–6 | LAB E per-stage $\delta_{\max}$, $\rho$, cosine table |
| Pinned source trace | 1.1–1.5; §05 Production Source Trace | LABs A, C source reading | Mastery deliverable 1 | Trace of `_transform`, processors, `interpolate_pos_encoding`, `resample_abs_pos_embed`, `resample_posemb`, `expand2square`, `exif_transpose` |

## 11 Exit Criteria & Module Wrap-Up

### Exit Criteria

A learner passes when they can write the pixel, geometry and token contracts of a named encoder from pinned source, compute normalized values, kept fractions, patch counts, embedding sizes and encoder FLOPs by hand, explain and trace position-embedding resizing in three libraries, and prove parity between two preprocessing paths with stage-wise tensor and embedding evidence in the serving dtype.

### Module Wrap-Up (Final Mental Model Reconstruction)

A ViT encoder is a fixed function of a tensor, and the tensor is a contract. Pixel values, geometry, the patch grid and the position table each have one training-time instance; serving must reproduce all four, and cost is set by the grid before the first block runs. Diff tensors, then embeddings, then answers.

### Cost & Telemetry Hook

- [Lesson 22.1](../../advanced-ai-engineering/22-ai-economics/README.md): encoder cost per request from token count and measured encoder time, not from image count.
- [Lesson 23.1](../../advanced-ai-engineering/23-observability-reliability/README.md): emit processor name and version, original size, EXIF tag applied, alpha handling, geometry policy, final $H \times W$, $P$, prefix-token count, whether position interpolation ran and with which kernel, and serving dtype per request; alert on parity-harness failures and on shifts in per-channel input statistics.

## 12 Competency Targets

```yaml
competency:
  sfia: 5
  bloom: Analyze -> Evaluate
  solo: Relational
  dreyfus: Competent
```
