# Speech Module 03 — Self-Supervised Speech Representations

## 00 Why This Module Exists

Most modern speech systems start from an encoder that was pre-trained on unlabeled audio. wav2vec 2.0, HuBERT, WavLM, w2v-BERT, BEST-RQ and data2vec all learn by hiding parts of the input and predicting something about the hidden parts. A team that uses these encoders as black boxes keeps hitting the same problems:
- frame counts that are off by one, and timestamps that drift by a frame per second;
- masking configs copied from a paper into a library that uses a different convention;
- features taken from the wrong layer;
- batched inference that disagrees with single-utterance inference.

```mermaid
flowchart LR
    W["16 kHz waveform"] --> C["conv feature encoder<br/>(stride 320)"] --> M["span masking"] --> T["Transformer context network"] --> P["predict target<br/>at masked frames"]
    C --> Q["target maker:<br/>quantizer / k-means / random projection / EMA teacher"] --> P
```
- Legend: stride 320 samples = 20 ms at 16 kHz. The target maker differs by method; everything else is shared.

*Notation note.*
- $p$ is the probability that a frame **starts** a mask span; $M$ (wav2vec 2.0) or $l$ (HuBERT) is the span length in frames.
- `mask_prob` (fairseq, unilm) and `mask_time_prob` (Hugging Face) are **not** $p$. They store $p\cdot M$ (Lesson 3.3).
- $K$ is overloaded in the literature: wav2vec 2.0 distractor count ($K=100$), data2vec top-$K$ layers ($K=8$), and k-means cluster count. This module writes $K$ for distractors, $C$ for cluster count, and $K_{top}$ for data2vec layers.
- $\kappa$ is the contrastive temperature; $\tau$ is used both for the Gumbel temperature (wav2vec 2.0) and the EMA decay (data2vec). The lesson states which one is meant.

This module teaches one knowledge type: **how self-supervised speech encoders are built, trained, read out and fine-tuned**.
- Sampling, resampling and loudness belong to Speech Module 01; log-mel and feature-extractor parity to Speech Module 02.
- Neural codec tokens (RVQ, EnCodec, Mimi) and SSL-to-codec distillation belong to Speech Module 04. Lesson 3.7 only contrasts SSL units with codec tokens.
- CTC loss, alignment and decoding belong to Speech Module 05; here CTC is only the fine-tuning head.
- Speaker embeddings and diarization pipelines belong to Speech Module 07.

**Research cutoff:** 2026-11-29. Paper texts and pinned source files were read on 2026-11-30 for the dossier behind this revision. 2025-2026 papers, the review paper (2205.10643) and XEUS (2407.00837) were read at **abstract level only**; no body numbers are taken from them.

**Module Orientation**

- **Engineering problem:** choose, read out and fine-tune an SSL speech encoder so that frame timing, masking, targets, layer choice and batching are all correct and reproducible.
- **What you will do:** derive the 49 Hz frame count from the conv stack;
  - calibrate masking configs across paper, fairseq and Hugging Face conventions;
  - compute contrastive, cluster and regression losses by hand;
  - probe layers with a SUPERB-style weighted sum;
  - fine-tune with a CTC head under frozen and re-initialized layer policies;
  - trace fairseq, transformers and unilm source at pinned commits;
  - and diagnose a batch-dependent ASR regression.
- **Environment:** Python 3.10+, PyTorch, `transformers` pinned to a release you record, and optionally fairseq for source reading. CPU suffices for LAB A, B and E; LAB C and D run on a Colab-class GPU. Record checkpoint name and revision, `config.json`, feature-extractor settings, padding policy and seeds.
- **Evidence rule:** separate source observations (**O**), derivations (**D**), and telemetry-dependent hypotheses (**H**). WER and SUPERB numbers are author-reported and scoped to their model, data and decoding setup. Items marked TODO_VERIFY are unconfirmed and support no required outcome.
- **If You Only Have One Week**: Lessons 3.2, 3.3 and 3.6. They cover frame arithmetic, masking conventions and layer read-out, which cause most silent errors; the objective details (3.4, 3.5) and fine-tuning (3.7) build on them.

## 01 Baseline Assumptions

- Speech Module 01: sample rate, PCM formats, resampling.
- Speech Module 02: log-mel features and feature-extractor parity.
- Core Module 00: experimental units, paired comparisons, uncertainty.
- Core Module 01: Transformer encoder blocks, softmax cross entropy.
- Mathematical prerequisites: floor division, geometric probabilities, cosine similarity, softmax, logarithms, k-means.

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
  research_connection: REQUIRED

estimated_effort:
  instruction: 7h
  guided_practice: 4h
  labs: 21h
  assessment: 3h
  source_trace: 2h
  total: 37h
```

Lesson instruction totals 420m; guided practice totals 240m. LABs A–E total 21h (3 + 4 + 5 + 6 + 3). Source tracing (fairseq, transformers, unilm) is budgeted once at 2h.

The learner must be able to compute frame counts and masking statistics from any config, explain each SSL family by its target and collapse guard, select layers with a frozen weighted-sum probe, fine-tune with a reproducible and batch-invariant pipeline, and reject author-reported gains that do not transfer to their data.

### LAYER 1: KNOWLEDGE / INSTRUCTIONAL LAYER

## 03 Knowledge Map

```mermaid
flowchart TD
    IN["<b>Unlabeled audio</b><br/>16 kHz waveform or 80-dim log-mel"]
    FE["conv feature encoder<br/>49 frames per second"]
    MK["span masking<br/>p, M"]
    CTX["Transformer / Conformer<br/>context network"]
    TG["<b>Target families</b>"]
    Q1["learned Gumbel quantizer<br/>(wav2vec 2.0)"]
    Q2["offline k-means ids<br/>(HuBERT, WavLM)"]
    Q3["frozen random projection<br/>(BEST-RQ)"]
    Q4["EMA teacher layers<br/>(data2vec)"]
    USE["<b>Downstream</b><br/>layer probe / weighted sum / fine-tune"]

    IN --> FE --> MK --> CTX --> USE
    FE --> TG
    TG --> Q1
    TG --> Q2
    TG --> Q3
    TG --> Q4
    Q1 -- "contrastive" --> CTX
    Q2 -- "cross entropy" --> CTX
    Q3 -- "cross entropy" --> CTX
    Q4 -- "L2 regression" --> CTX
```
- Legend: EMA: exponential moving average; p: span-start probability; M: span length in frames.

Keep three error boundaries separate:

1. **Timing/config errors:** wrong frame count, wrong masking rate, wrong kernel list. These are arithmetic and are caught before any training.
2. **Objective errors:** collapsed codebooks, bad pseudo-labels, missing normalization. These show up in pre-training curves and codebook statistics.
3. **Read-out and transfer errors:** wrong layer, wrong freezing policy, padding/normalization mismatch, domain shift. These show up only on the downstream task.

## 04 Lessons

### Lesson 3.1 — The SSL Contract: Pretext Tasks, Targets and Families

**Engineering Question:**
What does an SSL speech encoder actually learn to predict, and what does that imply for how its features can be used?

**Concepts & Definitions:**

- **Pretext task:** a prediction problem built from unlabeled audio alone. In speech SSL it is almost always "predict something about masked frames from unmasked context".
- **Target:** what the model must predict at a masked frame. It can be a quantized latent from a learned codebook, an offline cluster id, a code from a frozen random quantizer, or a continuous teacher vector.
- **Feature encoder vs context network:** the feature encoder (a conv stack, or log-mel plus conv subsampling) produces local frames; the context network (Transformer or Conformer) mixes information across time. Masking is applied between them.
- **Taxonomy:** the review by Mohamed et al. groups SSL speech methods into generative, contrastive and predictive approaches (**O**, CLM-026). This module covers the contrastive family (wav2vec 2.0) and the predictive family (HuBERT, WavLM, BEST-RQ, data2vec); w2v-BERT combines both.
- **Downstream use:** (a) frozen features with a light head, (b) full or partial fine-tuning with a task head.

**Mechanism Explanation:**

Every family shares the same skeleton (**O**, CLM-004, CLM-010, CLM-014, CLM-015):

1. Encode audio into frames.
2. Choose spans of frames to hide.
3. Run the context network on the partially hidden sequence.
4. At hidden frames, compare the context output with a target made from the *unhidden* input (or a teacher).

What changes is the target, and with it the failure mode:

| family | target | loss | collapse guard |
|---|---|---|---|
| wav2vec 2.0 | learned product-quantized latent | contrastive vs distractors | diversity loss |
| HuBERT | offline k-means id | cross entropy | targets fixed outside the model |
| WavLM | HuBERT-style ids of the **clean** input, noisy/overlapped input | cross entropy | fixed targets |
| BEST-RQ | id from frozen random projection + codebook | cross entropy | input normalization, l2 normalization |
| data2vec | average of top-8 EMA-teacher layers | L2 regression | target instance norm, EMA |

Because the target is about *masked content*, the representation must encode what is predictable from context: phonetic and lexical content, but also speaker and channel properties that help prediction. SSL features are not content-only (Lesson 3.7).

**Quantitative Model / Derivation:**

Scale and label economics (**D**, CLM-027):
- 94k hours of 16 kHz, 16-bit PCM is $94000\times3600\times16000\times2=1.083\times10^{13}$ bytes, about 10.83 TB before augmentation.
- wav2vec 2.0's "10 minutes" of labels is 48 recordings of 12.5 s on average: $600/12.5=48$.

With 10 min of labels and LV-60k pre-training, wav2vec 2.0 reports 4.8/8.2 WER on LibriSpeech test-clean/other; with all 960 h, 1.8/3.3 (**O**, CLM-019). These are author-reported with LM decoding; they show what pre-training buys, not what your domain will get.

**Break cases:**
- the target encodes channel or speaker cues that the downstream task must ignore;
- pre-training audio is read speech, deployment audio is conversational or noisy;
- a "frozen features" benchmark result is used to justify a fine-tuning decision.

**Worked Example:**
*Input.* A team has 2,000 h of unlabeled call-center audio and 30 min of transcripts.

*Steps.*
- Label count: 30 min is 1,800 s, roughly 144 utterances at 12.5 s.
- Pre-training storage: $2000\times3600\times32000$ B $=230.4$ GB of int16 PCM.
- Decision: start from a public SSL checkpoint and continue pre-training only if a frozen probe on call-center audio shows a large gap to read speech (Lesson 3.6).

*Result.* The decision is driven by a probe, not by the 4.8/8.2 headline.

*Interpretation and limits.* The paper's low-label result used LibriSpeech-domain pre-training and LM decoding; the call-center gap is an empirical question.

**Knowledge Check:** Why does masking happen after the feature encoder and before the context network, and what would a target computed from the masked input teach?

**Guided Practice:** (a) Compute the int16 PCM size of 436K hours (XLS-R) and of 60k hours (Libri-Light). (b) For one target family, write which component is learned, which is fixed, and what prevents a trivial solution.

**Feedback Contract:**
- *Expected Evidence*: (a) $436000\times3600\times32000=5.02\times10^{13}$ B (about 50.2 TB); $60000\times3600\times32000=6.91\times10^{12}$ B (about 6.91 TB). (b) A row like the table above with the collapse guard named.
- *Common Failure*: Describing SSL as "unsupervised ASR", or assuming features contain only content.
- *Diagnostic Hint*: Ask "what would the model predict if it ignored the context?" That trivial solution is what the guard prevents.
- *Concept to Revisit*: Target; Collapse Guard.

**Learning Outcome:** Classify any SSL speech method by its target and guard, and size its data.

*(Effort: 40m instruction, 20m practice)*

### Lesson 3.2 — The Convolutional Front End: 49 Frames per Second

**Engineering Question:**
How many frames does an SSL encoder produce for a given audio length, and what audio does each frame see?

**Concepts & Definitions:**

- **Feature encoder:** seven 1-D convolution blocks with 512 channels, strides (5,2,2,2,2,2,2) and kernel widths (10,3,3,3,3,2,2). The wav2vec 2.0 paper states this yields "49 hz", a stride of about 20 ms and a receptive field of 400 samples (25 ms) (**O**, CLM-001). HuBERT, WavLM and XLS-R reuse it.
- **Total stride (jump):** the product of strides, $5\cdot2^6=320$ samples = 20 ms.
- **Receptive field:** the number of input samples that influence one output frame.
- **Frame count:** the number of output frames for $n$ input samples.
- **Group norm vs layer norm extractor:** BASE-style checkpoints normalize the first conv block with group norm over time; LV-60k checkpoints use layer norm. This decides padding behavior (Lesson 3.2 Break cases).

**Mechanism Explanation:**

A convolution with kernel $k$ and stride $s$ and no padding produces one output for every position where the kernel fits. The first layer turns 16,000 samples into 3,199 outputs, each covering 10 samples, 5 apart. Each later layer repeats this on the previous output. Hugging Face computes exactly this in `_get_feat_extract_output_lengths`, looping `floor((n - k)/s) + 1` over `conv_kernel` and `conv_stride` (**O**, CLM-003).

**Quantitative Model / Derivation:**

$$
n_{i}=\left\lfloor\frac{n_{i-1}-k_i}{s_i}\right\rfloor+1,\qquad
r_{i}=r_{i-1}+(k_i-1)\,J_{i-1},\qquad J_i=J_{i-1}s_i .
$$

where:
- $n_0$: input length in samples; $n_i$: output length after layer $i$ (frames)
- $k_i$, $s_i$: kernel width and stride of layer $i$ (in units of the previous layer's steps)
- $r_i$: receptive field after layer $i$ in input samples, $r_0=1$
- $J_i$: jump (input samples between adjacent outputs) after layer $i$, $J_0=1$

*Step-by-step.*

1. Receptive field: $r$ goes $1\to10\to20\to40\to80\to160\to240\to400$ while $J$ goes $1\to5\to10\to20\to40\to80\to160\to320$.
2. Frame recursion for $n_0=16000$: $3199\to1599\to799\to399\to199\to99\to49$.
3. Nested floors collapse (for integer offsets) to a closed form valid for $n\ge400$:

$$
N(n)=\left\lfloor\frac{n-400}{320}\right\rfloor+1 .
$$

where:
- $N(n)$: number of output frames for $n$ input samples
- 400: receptive field $r_7$; 320: total stride $J_7$

4. So 1 s gives 49, 2 s gives 99, 10 s gives 499, 30 s gives 1499, 600 s gives 29,999, and exactly 400 samples gives 1 frame (**D**, CLM-002). The naive $n/320$ gives 50, 100, 500, 1500.

**The documentation trap.** At the pinned transformers commit the `Wav2Vec2Config` docstring says `conv_kernel` defaults to `(10, 3, 3, 3, 3, 3, 3)`, but the code default is `(10, 3, 3, 3, 3, 2, 2)` (**O**, CLM-003). If you build a model from the docstring:
- the receptive field becomes 640 samples (40 ms): the last two steps add $2\cdot80$ and $2\cdot160$;
- frame count becomes $\lfloor(n-640)/320\rfloor+1$;
- a 400-sample input gives 0 frames instead of 1, and 16,100 samples give 49 instead of 50;
- over every integer length from 400 to 47,999 samples, 35,760 of 47,600 lengths get a different count (**D**, CLM-030).

Whole seconds at 16 kHz happen to agree (both give 49 for 16,000), which is why the mismatch survives casual testing.

**Break cases:**
- timestamps computed as `frame * 0.02` from the start, ignoring that frame $j$ covers samples $[320j, 320j+400)$, so its centre is at $320j+200$ samples, i.e. $20j+12.5$ ms;
- attention masks or CTC lengths computed as `n // 320`;
- streaming chunks shorter than 400 samples, which produce no frame;
- **padding with group-norm extractors:** the HF feature-extractor docstring says group-norm checkpoints were not trained with `attention_mask` and should be zero-padded without one, while layer-norm (lv60) checkpoints need `attention_mask` (**O**, CLM-020). Group norm computes per-channel statistics over the whole padded time axis, so padding can change outputs (**H**, CLM-021). In transformers issue #21534 a Hugging Face contributor reports that the group-norm BASE checkpoint is affected by padding while the layer-norm LARGE checkpoint is not, and calls the behaviour inherited from the official implementation; how the error scales with padding fraction is not shown there, so LAB E measures it;
- input normalization: `do_normalize=True` applies per-utterance $(x-\mu)/\sqrt{\sigma^2+10^{-7}}$ (**O**, CLM-020); WavLM's `normalize` flag is checkpoint-dependent (**O**, CLM-013).

**Worked Example (frame timing and padding statistics):**
*Input.* Two clips, 1.0 s (16,000 samples) and 3.0 s (48,000 samples), batched by zero-padding to 3.0 s.

*Steps.*
- Unpadded frame counts: $N(16000)=49$, $N(48000)=\lfloor47600/320\rfloor+1=149$.
- Padded short clip: 149 frames, of which the last 100 are computed partly or wholly from zeros. The valid output length must come from the original length (49), not from the padded tensor.
- Group-norm toy: suppose one first-layer channel produces values $(1,3,5,7)$ on the real audio and 0 on 8 padded steps. Unpadded: mean 4, variance 5, so the value 7 normalizes to $3/\sqrt5=1.342$. Padded (12 steps): mean $16/12=1.333$, variance $5.222$, so 7 normalizes to $2.480$.

*Result.* The same real sample is scaled differently because padding entered the statistics.

*Interpretation and limits.* The toy is one channel with made-up values; LAB E measures the effect on real checkpoints.

**Knowledge Check:** Why are 1 s at 16 kHz 49 frames and not 50? Why does the docstring/code mismatch never show up on whole-second test clips?

**Guided Practice:** (a) Run the recursion for 0.5 s, 0.3 s and 20 ms of audio. (b) Compute the centre time of frame 10. (c) Recompute the receptive field if only the first stride were 4 instead of 5.

**Feedback Contract:**
- *Expected Evidence*: (a) 8000 → 24 frames; 4800 → 14; 320 samples → 0 frames (below the 400-sample field). (b) $320\cdot10+200=3400$ samples = 212.5 ms. (c) $r=10+2\cdot4+2\cdot8+2\cdot16+2\cdot32+64+128=322$ samples, jump $4\cdot64=256$.
- *Common Failure*: Using $n/320$; trusting docstrings over `config.json` and code; padding group-norm batches with an attention mask the model never saw.
- *Diagnostic Hint*: Print `model._get_feat_extract_output_lengths(n)` and `config.conv_kernel` from the loaded checkpoint, not from docs.
- *Concept to Revisit*: Receptive Field; Padding Parity.

**Learning Outcome:** Derive frame counts, timestamps and receptive fields from a config and detect config/documentation mismatches.

*(Effort: 60m instruction, 35m practice)*

### Lesson 3.3 — Span Masking and the `mask_prob` Trap

**Engineering Question:**
What fraction of frames does a masking config actually hide, and how do paper, fairseq and Hugging Face numbers map to each other?

**Concepts & Definitions:**

- **Span masking:** choose start frames, then mask each start and the next $M-1$ frames; spans may overlap.
- **wav2vec 2.0 values:** $p=0.065$ of time steps are sampled as starts and $M=10$ frames are masked from each, giving about 49% masked frames with a mean span of 14.7 frames (299 ms). Masked frames are replaced by one shared trained vector; quantizer inputs are not masked (**O**, CLM-004).
- **HuBERT values:** $l=10$, $p=8\%$ (**O**, CLM-010).
- **fairseq wav2vec 2.0 `mask_prob`:** `Wav2Vec2Config` default 0.65, help text "probability of replacing a token with mask". `compute_mask_indices` draws `int(mask_prob * all_sz / float(mask_length) + np.random.rand())` spans (**O**, CLM-005). So `mask_prob` $=p\cdot M$.
- **HF `mask_time_prob`:** default 0.05, applied during fine-tuning as SpecAugment-style masking. The docstring says that if you reason from start probability, `mask_time_prob` should be `prob_vector_start * mask_time_length` (**O**, CLM-003). Same convention as fairseq, different regime.

**Mechanism Explanation:**

A frame is masked if any of the $M$ positions at or before it (within span reach) is a start. Overlapping spans merge, so the masked fraction is below $p\cdot M$ and merged spans are longer than $M$.

**Quantitative Model / Derivation:**

$$
f_{mask}=1-(1-p)^{M},\qquad E[\#\text{spans}]=p\,T=\frac{\texttt{mask\_prob}}{M}\,T .
$$

where:
- $f_{mask}$: expected fraction of frames masked (dimensionless)
- $p$: per-frame span-start probability; $M$: span length (frames)
- $T$: number of frames in the utterance
- `mask_prob`: library value $=p\cdot M$

*Step-by-step.*
1. A given frame $t$ is unmasked only if none of frames $t-M+1,\dots,t$ is a start.
2. With independent starts that has probability $(1-p)^M$; the complement is $f_{mask}$.
3. wav2vec 2.0: $1-0.935^{10}=0.489$, matching the paper's "approximately 49%" (**D**, CLM-006).
4. HuBERT: $1-0.92^{10}=0.566$. In fairseq convention $p=0.08$, $l=10$ is `mask_prob` $=0.8$ (**D**, CLM-006), and fairseq's released HuBERT pre-training YAMLs (BASE, LARGE, X-LARGE) set exactly `mask_prob: 0.80` (**O**, CLM-029). The 0.65 above belongs to wav2vec 2.0's `Wav2Vec2Config`; do not carry it into a HuBERT run.
5. HF fine-tuning default `mask_time_prob=0.05` means $p=0.005$ and $f_{mask}=1-0.995^{10}=0.049$.
6. Span count for 10 s (499 frames) at wav2vec 2.0's `mask_prob=0.65`: $0.65\cdot499/10=32.4$, so 32 or 33 spans after probabilistic rounding.

**Break cases:**
- **paper-to-config transcription:** entering the paper's $p=0.065$ as `mask_prob` gives $p=0.0065$ and $f_{mask}=1-0.9935^{10}=0.063$, about 6% masked instead of 49%. Pre-training becomes far too easy;
- entering 0.65 as HF `mask_time_prob` during fine-tuning masks about half of every utterance;
- short utterances: a fixed `min_masks` or rounding dominates when $T$ is small;
- BEST-RQ masks with probability 0.01 per input frame and length 400 ms, filling masked frames with $\mathcal N(0,0.1)$ noise (**O**, CLM-014). If starts are per 10 ms log-mel frame, the span is 40 frames and $f_{mask}=1-0.99^{40}=0.331$; the per-frame unit is an assumption here.

**Worked Example (simulation vs formula):**
*Input.* $T=1000$ frames, $p=0.065$, $M=10$, 400 seeded utterances, starts sampled without replacement as in fairseq.

*Steps.*
- Formula: $f_{mask}=0.489$.
- Simulation (see §06 check): mean masked fraction $0.489$, mean merged span $14.7$ frames.
- In time: $14.7\times20$ ms $=294$ ms. The paper's 299 ms is consistent with dividing by 49 frames per second ($14.7/49=0.300$ s); the paper does not show its arithmetic.

*Result.* The formula, the simulation and the paper agree on 49% and 14.7 frames.

*Interpretation and limits.* The independence model ignores utterance edges; for short utterances simulate instead.

**Knowledge Check:** Why is the masked fraction less than $p\cdot M$? What masked fraction does `mask_prob=0.065` produce in fairseq?

**Guided Practice:** (a) Compute $f_{mask}$ for $p=0.05, M=10$ and for $p=0.065, M=5$. (b) Translate HuBERT's paper setting into HF `mask_time_prob`. (c) Write a config linter that warns when `mask_prob` < 0.1 for pre-training.

**Feedback Contract:**
- *Expected Evidence*: (a) $1-0.95^{10}=0.401$; $1-0.935^{5}=0.285$. (b) $0.08\times10=0.8$. (c) A linter that prints $p$, $f_{mask}$ and expected spans per utterance for every config.
- *Common Failure*: Treating `mask_prob` as per-frame masking probability because its help text says so.
- *Diagnostic Hint*: Log the realized masked fraction per batch; it should match $1-(1-p)^M$ within a few percent.
- *Concept to Revisit*: Span Masking; Config Traps.

**Learning Outcome:** Convert any masking config between conventions and predict its masked fraction.

*(Effort: 55m instruction, 30m practice)*

### Lesson 3.4 — Contrastive Targets: wav2vec 2.0's Quantizer and Loss

**Engineering Question:**
How does wav2vec 2.0 build discrete targets while learning them, and what keeps the codebook from collapsing?

**Concepts & Definitions:**

- **Product quantization:** $G$ codebooks of $V$ entries; one entry per group is chosen and the entries are concatenated. wav2vec 2.0 uses $G=2$, $V=320$, a theoretical maximum of 102.4k codewords, entry size $d/G=128$ (BASE) or 384 (LARGE) (**O**, CLM-007).
- **Gumbel softmax (straight-through):** forward pass picks the argmax entry; backward pass uses the gradient of the Gumbel-softmax probabilities. Temperature anneals from 2 to 0.5 (BASE) or 0.1 (LARGE) by a factor 0.999995 per update (**O**, CLM-007).
- **Contrastive loss $L_m$:** at a masked step, identify the true quantized latent $q_t$ among $K+1$ candidates, with $K=100$ distractors sampled from other masked steps of the same utterance, using cosine similarity divided by $\kappa=0.1$ (**O**, CLM-007).
- **Diversity loss $L_d$:** encourages equal use of codebook entries by maximizing the entropy of the batch-averaged softmax per group; total loss $L=L_m+\alpha L_d$ with $\alpha=0.1$ (**O**, CLM-007).
- **w2v-BERT:** a contrastive module produces tokens and an MLM module predicts them; the authors report 5% to 10% relative WER reduction against conformer wav2vec 2.0 and HuBERT; codebook size 1024 (**O**, CLM-016).

**Mechanism Explanation:**

The quantizer sees the **unmasked** feature-encoder output; the context network sees the masked sequence. The model can only win the contrastive task by predicting the quantized content of the hidden frame from context. Because the codebook is learned jointly, a degenerate solution exists: map everything to a few codewords so positives and distractors look alike. The diversity loss pushes back.

**Quantitative Model / Derivation:**

$$
L_m=-\log\frac{\exp\!\big(\mathrm{sim}(c_t,q_t)/\kappa\big)}{\sum_{\tilde q\in Q_t}\exp\!\big(\mathrm{sim}(c_t,\tilde q)/\kappa\big)},\qquad
L_d=\frac{1}{GV}\sum_{g=1}^{G}-H(\bar p_g).
$$

where:
- $c_t$: context-network output at masked step $t$
- $q_t$: quantized latent of the unmasked input at $t$; $Q_t$: $q_t$ plus $K$ distractors
- $\mathrm{sim}(a,b)=a^\top b/(\|a\|\|b\|)$: cosine similarity; $\kappa$: temperature (0.1)
- $\bar p_g$: softmax distribution over the $V$ entries of group $g$, averaged over the batch, without Gumbel noise or temperature
- $H$: entropy; $G$, $V$: groups and entries per group

*Step-by-step.*
1. Logits are cosines divided by 0.1, so they lie in $[-10,10]$.
2. At initialization the model cannot tell candidates apart: $L_m\approx\ln(K+1)=\ln101=4.615$ (**D**, CLM-009). A loss stuck at 4.6 means nothing is learned.
3. The implementation maximizes perplexity instead of entropy: the fairseq loss term is `num_vars - prob_perplexity` (**O**, CLM-008), i.e. $(GV-\sum_g e^{H(\bar p_g)})/GV$ when normalized. Uniform use of all 320 entries in both groups gives perplexity $2\cdot320=640$ and loss 0.
4. Label capacity: $\log_2(320^2)=16.64$ bits per frame ceiling (**D**, CLM-009).

**Code trace (fairseq @ `3d262bb25690e4eb2e7d3c1309b1e9c406ca4b99`, `fairseq/models/wav2vec/wav2vec2.py`):**
- `Wav2Vec2Config`: `num_negatives=100`, `latent_vars=320`, `latent_groups=2`, `latent_temp=(2, 0.5, 0.999995)`, `logit_temp=0.1` (**O**, CLM-005).
- `compute_preds`: `logits = torch.cosine_similarity(x.float(), targets.float(), dim=-1)`, then `logits = logits / self.logit_temp`; negatives identical to the positive are set to `-inf` via `neg_is_pos` (**O**, CLM-008).
- `get_extra_losses`: diversity as `num_vars - prob_perplexity` (**O**, CLM-008).

**Break cases:**
- diversity weight set to 0: perplexity falls, many distractors equal the positive (masked by `neg_is_pos`), and the task becomes trivial;
- distractors sampled across utterances: speaker identity alone separates them, so the model learns speaker cues;
- utterances shorter than $K$ masked frames: distractors repeat.

**Worked Example (synthetic logits):**
*Input.* Toy $K=3$: cosine to positive 0.8, to distractors 0.5, 0.3, 0.6; $\kappa=0.1$.

*Steps.*
- Logits: 8, 5, 3, 6.
- $L_m=-8+\log(e^8+e^5+e^3+e^6)=0.1755$.
- Diversity toy: if each group uses only 10 entries uniformly, perplexity is $10+10=20$ and the normalized term is $(640-20)/640=0.969$.

*Result.* The contrastive term is small but the diversity term flags near-collapse.

*Interpretation and limits.* Real perplexity is computed from soft distributions over a batch, not from hard counts.

**Knowledge Check:** Why does the quantizer see the unmasked input? What value of $L_m$ indicates no learning with $K=100$?

**Guided Practice:** (a) Recompute the toy loss at $\kappa=1$. (b) Compute the diversity term if group 1 uses 320 entries uniformly and group 2 uses 32.

**Feedback Contract:**
- *Expected Evidence*: (a) logits 0.8, 0.5, 0.3, 0.6; $L_m=-0.8+\log(e^{0.8}+e^{0.5}+e^{0.3}+e^{0.6})=1.1525$. (b) $(640-352)/640=0.45$.
- *Common Failure*: Reading $\kappa$ as the Gumbel temperature; computing $L_d$ with Gumbel noise.
- *Diagnostic Hint*: Plot codebook perplexity per group during pre-training; a steady fall toward small values precedes collapse.
- *Concept to Revisit*: Contrastive Objective; Diversity Loss.

**Learning Outcome:** Compute and interpret the wav2vec 2.0 losses and trace them to code.

*(Effort: 65m instruction, 35m practice)*

### Lesson 3.5 — Predictive Targets: HuBERT, WavLM, BEST-RQ and data2vec

**Engineering Question:**
When the target is fixed outside the student, where does it come from, and what keeps each method from collapsing?

**Concepts & Definitions:**

- **HuBERT:** predicts offline cluster ids at masked frames, $L=\alpha L_m+(1-\alpha)L_u$ (masked and unmasked terms). Iteration 1: k-means, 100 clusters, on 39-dim MFCC (13 coefficients plus first and second derivatives). BASE iteration 2: 500 clusters on the **6th** transformer layer of the iteration-1 model. LARGE and X-LARGE: labels from the **9th** layer of iteration-2 BASE (**O**, CLM-010).
- **fairseq HuBERT code:** `compute_nce` scores against cluster-label embeddings with cosine/`logit_temp`; `feat2tar_ratio = label_rate * feature_ds_rate / sample_rate` aligns feature and label frames (**O**, CLM-011).
- **WavLM:** masked speech denoising and prediction. Some inputs are simulated noisy or overlapped; the targets are the pseudo-labels of the original speech at masked positions. Denoising applies to 20% of utterances; mixing-noise probability $p_n=0$ for Base and 10% for Base+ and Large, otherwise a secondary utterance is mixed; energy ratios $U(-5,5)$ dB for speech and $U(-5,20)$ dB for noise; mixed region under 50% of the utterance. Base+ and Large use 94k h and labels from the 9th layer of iteration-2 HuBERT Base (**O**, CLM-012).
- **Gated relative position bias:** WavLM scales a bucketed relative position bias by a content-dependent gate. Code: `gate_a, gate_b = sigmoid(proj).chunk(2)`; `gate_output = gate_a * (gate_b * gru_rel_pos_const - 1.0) + 2.0`; `num_buckets=320`, `max_distance=1280` in unilm (**O**, CLM-013).
- **BEST-RQ:** a frozen random projection $A$ (Xavier) and frozen standard-normal codebook (8192 entries, dimension 16) label each stacked log-mel vector by the nearest l2-normalized codeword (**O**, CLM-014).
- **data2vec:** the student regresses the average of the top $K_{top}=8$ blocks of an EMA teacher at masked steps, with L2 loss when `loss_beta=0`; each target layer gets parameter-free instance normalization for speech; EMA decay anneals 0.999 → 0.9999 over 30,000 updates (**O**, CLM-015).

**Mechanism Explanation:**

Fixed targets remove the joint-codebook collapse of Lesson 3.4, but each method needs another guard:
- HuBERT's guard is the target pipeline itself. Bad clusters produce bad features; the authors find iteration-1 BASE has its best clustering features around layer 6 and its last layers degrade dramatically, plausibly because they mimic poor MFCC labels (**O**, CLM-010). That is why iteration 2 clusters layer 6.
- BEST-RQ's guard is normalization: input normalized to zero mean, unit variance is "critical for preventing the random projection to collapse to a small subset of codes", and the l2 normalizations give more uniform codebook use (**O**, CLM-014).
- data2vec's guard is the slow EMA teacher plus target instance normalization, which the authors say helps prevent collapse to a constant representation (**O**, CLM-015).
- WavLM adds robustness: the input is corrupted but the label is not, so the model must denoise and separate the main speaker.

**Quantitative Model / Derivation:**

BEST-RQ label (Eq. 1 of the paper):

$$
y=\arg\min_{i}\left\lVert \frac{c_i}{\lVert c_i\rVert}-\frac{Ax}{\lVert Ax\rVert}\right\rVert
=\arg\max_i \cos(c_i,Ax).
$$

where:
- $x\in\mathbb R^{d}$: stacked input, $d=4\times80=320$ (four 10 ms log-mel frames)
- $A\in\mathbb R^{h\times d}$: frozen projection, $h=16$; $c_i\in\mathbb R^{h}$: frozen codeword, $i=1..8192$
- $y$: label id

*Step-by-step.* For unit vectors $\|u-v\|^2=2-2\,u^\top v$, so the smallest distance is the largest cosine. The label rate is one label per 4 input frames: $1/(4\times0.01)=25$ Hz; 8192 codes carry at most 13 bits (**D**, CLM-030, CLM-009).

data2vec teacher schedule:

$$
\tau(t)=\tau_0+(\tau_e-\tau_0)\min\!\left(1,\frac{t}{\tau_n}\right),\qquad \Delta\leftarrow\tau\Delta+(1-\tau)\theta .
$$

where:
- $\tau_0=0.999$, $\tau_e=0.9999$, $\tau_n=30{,}000$ updates
- $\Delta$: teacher weights; $\theta$: student weights; $t$: update count

*Step-by-step.* $\tau(15000)=0.999+0.0009\times0.5=0.99945$. The EMA averaging horizon $1/(1-\tau)$ grows from 1,000 to 10,000 updates (**D**, CLM-030): the teacher becomes slower as training stabilizes.

HuBERT chance levels: cross entropy starts near $\ln100=4.605$ (iteration 1) and $\ln500=6.215$ (iteration 2); 500 clusters carry at most 8.97 bits per frame (**D**, CLM-009).

**Code trace:**
- fairseq @ `3d262bb25690e4eb2e7d3c1309b1e9c406ca4b99`, `fairseq/models/hubert/hubert.py`: `HubertConfig`, `compute_nce`, `get_targets`, `feat2tar_ratio` (**O**, CLM-011); `examples/hubert/config/pretrain/*.yaml`: `mask_prob: 0.80` in all three released recipes (**O**, CLM-029).
- same commit, `examples/data2vec/models/data2vec_audio.py`: `average_top_k_layers=8`, `ema_decay=0.999`, `ema_end_decay=0.9999`, `loss_beta=0`, `instance_norm_target_layer` (**O**, CLM-015).
- transformers @ `04497fc3279bd954a65dce1fa2f43bac4dba2abd`, `models/wavlm/modeling_wavlm.py` lines 147 and 180-181; unilm @ `31c5b904ca1bf2afb4c234a6675c683a4e5fc7cd`, `wavlm/modules.py` lines 532-533 (**O**, CLM-013).

**Break cases:**
- HuBERT labels computed at a different frame rate than the model (`label_rate` mismatch shifts every target);
- k-means fitted on one domain and reused on another;
- BEST-RQ without input normalization, or a seed whose codebook is poorly used (the paper notes seed-dependent utilization);
- data2vec with $\tau$ too small: the teacher tracks the student and targets drift toward a constant.

**Worked Example 1 (BEST-RQ toy label):**
*Input.* $A=\begin{pmatrix}1&0&1\\0&1&-1\end{pmatrix}$, $x=(2,1,0.5)$, codewords $c_1=(1,0)$, $c_2=(0,1)$, $c_3=(-1,1)$.

*Steps.* $Ax=(2.5,0.5)$. Distances between unit vectors: 0.197, 1.268, 1.763. Cosines: 0.981, 0.196, $-0.555$.

*Result.* Label $y=1$ by both forms.

**Worked Example 2 (WavLM mixing budget):**
*Input.* Base+ settings: 20% of utterances mixed, $p_n=0.1$.

*Steps.* $P(\text{overlap speech})=0.2\times0.9=0.18$; $P(\text{noise})=0.2\times0.1=0.02$; $P(\text{clean})=0.8$ (**D**, CLM-027).

*Result.* Most of WavLM's robustness training is overlapped speech, not noise.

*Interpretation and limits.* Both toys check arithmetic; they say nothing about learned quality.

**Knowledge Check:** Which layer does HuBERT BASE iteration 2 cluster, and why not the last layer? Why does BEST-RQ need no codebook learning?

**Guided Practice:** (a) Compute $\tau$ at update 6,000 and at 45,000. (b) Change $x$ in Worked Example 1 to $(0,2,0)$ and find the label. (c) Compute WavLM Base's per-utterance probabilities.

**Feedback Contract:**
- *Expected Evidence*: (a) $0.999+0.0009\times0.2=0.99918$; 0.9999 (capped). (b) $Ax=(0,2)$, unit $(0,1)$, label $c_2$ (cosine 1). (c) $p_n=0$: overlap 0.2, noise 0, clean 0.8.
- *Common Failure*: Claiming HuBERT clusters the final layer; calling BEST-RQ's codebook "learned".
- *Diagnostic Hint*: For any target pipeline, log codebook or cluster usage histograms per batch.
- *Concept to Revisit*: Iterative Pseudo-labels; Target Collapse.

**Learning Outcome:** Explain each predictive family by its target source and collapse guard and reproduce its key numbers.

*(Effort: 75m instruction, 40m practice)*

### Lesson 3.6 — Layer Probing and the SUPERB Protocol

**Engineering Question:**
Which layer, or which mix of layers, should a downstream task read, and how should upstream models be compared?

**Concepts & Definitions:**

- **Layer probe:** a small model trained on one frozen layer's features to measure what that layer encodes.
- **SUPERB protocol:** frozen shared upstream, task-specialized lightweight heads; the framework collects hidden states from the pretrained model and combines them with a learnable weighted sum (**O**, CLM-017).
- **Hidden states count:** a 12-layer model exposes 13 states: the input to the first Transformer layer, plus 12 layer outputs. At the pinned `transformers` commit, state 0 is the conv projection output with the convolutional positional embedding already added, not the bare projection.
- **Layer-wise findings:** Pasad et al. find wav2vec 2.0 layers follow an autoencoder-like trend, word content is less represented in the final few layers, and the last layers change most in fine-tuning (**O**, CLM-018). HuBERT iteration-1 BASE has its best clustering features around layer 6 (**O**, CLM-010).
- **Task dependence (2025-2026, abstract level):** for audio deepfake detection, lower layers are most discriminative (2502.03559); Spoof-SUPERB finds XLS-R, UniSpeech-SAT and WavLM Large strongest and generative approaches degrading sharply under acoustic degradations; diarization/separation evaluation remains limited (**O**, CLM-024).

**Mechanism Explanation:**

Lower layers are close to acoustics; middle layers hold the most phonetic content; top layers specialize toward the pre-training target. Content tasks, speaker tasks and spoof detection prefer different depths. A learned softmax over layers lets each task choose, which is why SUPERB uses it.

**Quantitative Model / Derivation:**

$$
h_t=\sum_{l=0}^{L}\pi_l\,h_t^{(l)},\qquad \pi_l=\frac{e^{w_l}}{\sum_{j=0}^{L}e^{w_j}} .
$$

where:
- $h_t^{(l)}$: hidden state at frame $t$ from layer $l$ ($l=0$ is the pre-Transformer state)
- $w_l$: learnable scalar weight; $\pi_l$: softmax weight; $L$: Transformer layers

*Step-by-step.*
1. With $w=0$ everywhere, $\pi_l=1/(L+1)=1/13=0.0769$ for BASE.
2. If training raises $w_6=w_7=2$ and leaves the others at 0: $\pi_6=\pi_7=e^2/(11+2e^2)=0.287$, the rest $0.039$.
3. Report the learned $\pi$; it is a cheap layer-attribution measurement.

**Aggregate-score trap.** WavLM's Table I reports SUPERB "overall" scores of 74.6 (WavLM Large), 73.4 (Base+), 72.2 (HuBERT Large) and 70.4 (wav2vec 2.0 Large). The authors computed the overall score themselves: QbE multiplied by 100, each error rate replaced by $1-$error, then averaged over tasks (**O**, CLM-012). The 2.4-point gap $74.6-72.2$ (**D**, CLM-027) depends on that aggregation; it is not an official leaderboard number.

**Break cases:**
- last-layer-only features for content tasks;
- comparing upstreams with different head sizes or training budgets;
- reading weighted-sum weights without normalizing layer scales;
- speaker tasks judged with a benchmark that under-covers them.

**Worked Example (Pasad et al. Table 2, top-layer re-initialization):**
*Input.* wav2vec 2.0 BASE fine-tuned with SpeechBrain; best number of kept layers chosen on dev-clean (**O**, CLM-018).

| labels | kept | test-clean | test-other |
|---|---|---|---|
| 10 min | 9 | 49.0 → 44.1 | 56.7 → 51.8 |
| 1 h | 11 | 20.3 → 19.8 | 29.8 → 29.3 |
| 10 h | 11 | 11.3 → 10.9 | 20.6 → 19.4 |

*Steps.* Absolute gains: 4.9/4.9 at 10 min (10.0% and 8.6% relative); 0.5/0.5 at 1 h; 0.4/1.2 at 10 h (**D**, CLM-027).

*Result.* Re-initializing the top 1-3 layers helps most when labels are scarce.

*Interpretation and limits.* Author-reported, one model size, kept-layer count tuned on dev. These WERs are far above the paper-level 4.8/8.2 because the setups differ (decoding, recipe); compare deltas, not levels.

**Knowledge Check:** Why can the last layer of a pre-trained model be a worse feature than layer 6? What does the SUPERB overall score hide?

**Guided Practice:** (a) Compute softmax weights for $w=(0,\dots,0,1,1,1,0,\dots)$ with 13 states and three ones. (b) Design a probe experiment that tests (**H**, CLM-028).

**Feedback Contract:**
- *Expected Evidence*: (a) $e/(10+3e)=0.149$ for each of the three, $1/(10+3e)=0.055$ for the rest. (b) Per-layer linear probes for phone recognition and spoof EER, a weighted-sum probe, three seeds, paired intervals, learned $\pi$ reported.
- *Common Failure*: Picking a layer from a paper for a different task or model size.
- *Diagnostic Hint*: Plot per-layer probe score; if the top layers fall, do not use them alone and consider re-initializing them for low-label fine-tuning.
- *Concept to Revisit*: Layer Probing; SUPERB Protocol.

**Learning Outcome:** Select layers per task with a frozen weighted-sum probe and defend upstream comparisons.

*(Effort: 55m instruction, 40m practice)*

### Lesson 3.7 — Fine-Tuning and Transfer: CTC Heads, Freezing, Domains and Units

**Engineering Question:**
How should a pre-trained SSL encoder be fine-tuned, and when does its pre-training fail to transfer?

**Concepts & Definitions:**

- **CTC fine-tuning recipe (wav2vec 2.0):** add a randomly initialized output layer; train only it for the first 10k updates, then the Transformer too; never train the feature encoder; apply SpecAugment-like masking (**O**, CLM-019). CTC itself belongs to Speech Module 05.
- **`freeze_feature_encoder`:** transformers calls `self.wav2vec2.feature_extractor._freeze_parameters()` (**O**, CLM-019).
- **`masked_spec_embed`:** the vector that fills masked frames when `mask_time_prob>0`. Some checkpoints, such as `facebook/wav2vec2-base-960h`, do not contain it. In transformers versions before PR #49386 (issue #49385, closed 2026-10-29) the missing parameter was not initialized at all: `from_pretrained` skips `__init__` initialization for missing keys and `_init_weights` had no branch for it, so it held leftover memory (the issue shows values such as $3\times10^{35}$ and NaN) (**O**, CLM-022). PR #49386 adds the initialization. Record the transformers version and print the tensor's statistics after loading; the WER effect is not measured in any cited source.
- **Top-layer re-initialization:** re-initialize the top 1-3 layers before low-label fine-tuning (**O**, CLM-018).
- **Multilingual SSL:** XLS-R (436K h, 128 languages, up to 2B parameters), MMS (wav2vec 2.0 pre-training covering 1,406 languages; ASR for 1,107; LID for 4,017), XEUS (abstract: over 1M h, 4057 languages, adds dereverberation) (**O**, CLM-023).
- **SSL units vs codec tokens:** k-means ids of SSL layers ("semantic" units) differ from codec RVQ tokens built for reconstruction (Speech Module 04).

**Mechanism Explanation:**

Fine-tuning moves the top layers most (Lesson 3.6), so the low-label regime is fragile: too few labels to move them far, and their pre-training specialization may hurt. Freezing the conv encoder keeps the 49 Hz front end stable and saves memory. Staged unfreezing protects the pre-trained Transformer from a random head's large early gradients.

Transfer limits (abstract-level, 2025-2026) (**O**, CLM-025):
- child speech: for French child phoneme recognition WavLM base+ was best, and unfreezing transformer blocks greatly improved results;
- speaker information: WavLM features carry speaker identity that can be linearly separated (Eta-WavLM), a privacy and voice-conversion leakage concern;
- SpeechLLM inputs: continuous SSL features generally beat discrete tokens across six SLU tasks;
- interpretability: one frame superposes previous, current and next phone information in position-dependent orthogonal subspaces.

**Quantitative Model / Derivation:**

CTC needs at least as many frames as output labels (plus one blank between repeated labels). For an utterance of duration $D$ seconds with $c$ characters per second:

$$
N(16000D)\ \ge\ cD+r ,
$$

where:
- $N(\cdot)$: frame count from Lesson 3.2 (about $49D$)
- $c$: characters per second of the transcript
- $r$: number of adjacent repeated characters (each needs an extra blank frame)

*Step-by-step.* At 49 frames/s, a 3 s clip has 149 frames; 15 characters per second gives 45 labels plus a handful of repeats, comfortably feasible. Encoders with a 25 Hz label rate (BEST-RQ-style 4x stacking) leave less slack for fast speech or character units.

**Break cases:**
- unfreezing the conv encoder with small batches;
- HF `mask_time_prob` copied from pre-training (0.65 masks about half of every utterance);
- frame-to-time conversion at 1/49 s per frame (the paper's rounded "49 Hz") instead of the exact 20 ms jump: timestamps drift late by $50\,(1/49-1/50)$ s $=20.4$ ms per second, about one frame per second (**D**, CLM-002);
- a model that "works" on adult read speech but fails on children, accents or reverberant rooms;
- releasing features to third parties without considering speaker leakage.

**Worked Example (freezing budget):**
*Input.* wav2vec 2.0 BASE (about 95M parameters) fine-tuned with a 32-symbol CTC head on 768-dim outputs.

*Steps.* Head parameters: $768\times32+32=24{,}608$. First phase trains only these; second phase adds the Transformer; the conv encoder stays frozen throughout.

*Result.* The first 10k updates touch 0.03% of parameters, which protects the encoder from the random head.

*Interpretation and limits.* Parameter counts are approximate for the full model; the head count is exact for the stated shapes.

**Knowledge Check:** Why freeze the feature encoder but not the Transformer? When is top-layer re-initialization worth trying?

**Guided Practice:** (a) Check CTC feasibility for a 1 s clip with 20 characters and 2 repeated pairs at 49 and at 25 frames/s. (b) Write a fine-tuning manifest that records `mask_time_prob`, freezing schedule, re-initialized layers and whether `masked_spec_embed` was loaded.

**Feedback Contract:**
- *Expected Evidence*: (a) need $20+2=22$ frames: 49 ok; 25 frames (if $N=25$) ok but with 3 frames slack. (b) A manifest plus load-time warnings saved.
- *Common Failure*: Reporting a WER gain without the freezing and masking config.
- *Diagnostic Hint*: Search model-load logs for newly initialized weights before fine-tuning.
- *Concept to Revisit*: Frozen Feature Encoder; Top-layer Re-initialization.

**Learning Outcome:** Fine-tune an SSL encoder with a defended freezing, masking and re-initialization policy and identify transfer risks.

*(Effort: 70m instruction, 40m practice)*

## 05 Literature & Production Source Map

**REFERENCE / BASELINE**

- [wav2vec 2.0](https://arxiv.org/abs/2006.11477) — Baevski et al., NeurIPS 2020 (CLM-031). Reading pointers: Sec 3.1 (masking), Sec 3.2 Eq. 2-4 (losses), Sec 4.2 (encoder, quantizer, $\kappa$), Sec 4.3 (fine-tuning).
- [HuBERT](https://arxiv.org/abs/2106.07447) — Hsu et al., IEEE/ACM TASLP vol. 29, 2021 (DOI 10.1109/TASLP.2021.3122291; CLM-031). Sec IV-B (k-means), Sec IV-C (layer 6 / layer 9 teachers), Sec V-C (clustering quality across layers).
- [WavLM](https://arxiv.org/abs/2110.13900) — Chen et al., IEEE JSTSP vol. 16, 2022 (DOI 10.1109/JSTSP.2022.3188113; CLM-031). Algorithm 1, Sec IV-A, Table I.
- [SUPERB](https://arxiv.org/abs/2105.01051) — Yang et al., Interspeech 2021 (arXiv comment).
- [Layer-wise Analysis of a Self-supervised Speech Representation Model](https://arxiv.org/abs/2107.04734) — Pasad et al., ASRU 2021 (arXiv comment). Sec 5, Fig. 10, Table 2.
- [BEST-RQ](https://arxiv.org/abs/2202.01855) — Chiu et al., ICML 2022 (arXiv comment). Sec 3 Eq. 1, codebook-utilization discussion.
- [data2vec](https://arxiv.org/abs/2202.03555) — Baevski et al., ICML 2022, PMLR 162 (CLM-031). Sec 3 targets and normalization, speech setup.
- [w2v-BERT](https://arxiv.org/abs/2108.06209) — Chung et al., ASRU 2021 (DOI 10.1109/ASRU51503.2021.9688253; CLM-031).
- [Self-Supervised Speech Representation Learning: A Review](https://arxiv.org/abs/2205.10643) — Mohamed et al., IEEE JSTSP 2022 (DOI 10.1109/JSTSP.2022.3207050). Abstract-level reading.

**MULTILINGUAL / WORKLOAD-DEPENDENT**

- [XLS-R](https://arxiv.org/abs/2111.09296) — Babu et al., Interspeech 2022 (CLM-031).
- [MMS: Scaling Speech Technology to 1,000+ Languages](https://arxiv.org/abs/2305.13516) — Pratap et al., JMLR vol. 25, 2024 (CLM-031).
- [XEUS](https://arxiv.org/abs/2407.00837) — Chen et al., EMNLP 2024 main (CLM-031). Abstract-level reading.

**CURRENT DEFAULT** (this module's recommended baseline, derived from CLM-002, CLM-012, CLM-017, CLM-019; not an adoption survey): start from a public WavLM or HuBERT-family checkpoint for English general-purpose features, or XLS-R/MMS-family checkpoints for multilingual work; read features with a learned weighted sum over all layers; fine-tune with a frozen conv encoder, staged unfreezing and a CTC head; pin `config.json`, feature-extractor normalization and padding policy; compute frames with $\lfloor(n-400)/320\rfloor+1$.

**WORKLOAD-DEPENDENT:** upstream family, layer weights, re-initializing top layers (strongest at very low label counts per Pasad et al.), continued pre-training on in-domain audio, masking during fine-tuning, frozen vs fine-tuned use, continuous features vs discrete units for SpeechLLM input.

**FRONTIER / NEWER WORK (2025-2026, abstract-level; numbers author-reported and not imported):**
- [Comprehensive Layer-wise Analysis of SSL Models for Audio Deepfake Detection](https://arxiv.org/abs/2502.03559) — El Kheir et al., Feb 2025. Lower layers most discriminative; changes the CURRENT DEFAULT for spoof detection: probe lower layers first (CLM-024).
- [A SUPERB-Style Benchmark of Self-Supervised Speech Models for Audio Deepfake Detection](https://arxiv.org/abs/2603.01482) — Ali et al., March 2026 (DOI lists ASRU 2025). 20 models; XLS-R, UniSpeech-SAT and WavLM Large strongest; generative approaches degrade sharply under degradations (CLM-024).
- [On the Use of Self-Supervised Representation Learning for Speaker Diarization and Separation](https://arxiv.org/abs/2512.15224) — Baroudi et al., Dec 2025. Benchmark coverage gaps (CLM-024).
- [Self-Supervised Models for Phoneme Recognition: Applications in Children's Speech](https://arxiv.org/abs/2503.04710) — Medin et al., arXiv March 2025 (DOI lists Interspeech 2024). Unfreezing helps for child speech (CLM-025).
- [Eta-WavLM](https://arxiv.org/abs/2505.19273) — Ruggiero et al., Findings of ACL 2025 (CLM-031). Linear removal of speaker identity (CLM-025).
- [Speech Discrete Tokens or Continuous Features?](https://arxiv.org/abs/2508.17863) — Wang et al., EMNLP 2025 main (CLM-031). Continuous features generally better for SLU in SpeechLLMs; changes the CURRENT DEFAULT for SpeechLLM inputs toward continuous features unless a discrete interface is required (CLM-025).
- [Self-Supervised Speech Models Encode Phonetic Context via Position-dependent Orthogonal Subspaces](https://arxiv.org/abs/2603.12642) — Choi et al., arXiv preprint, March 2026; submitted to Interspeech 2026, acceptance not confirmed (TODO_VERIFY, CLM-032) (CLM-025).

**LEGACY / INSUFFICIENT:** last-layer-only features; $n/320$ frame counts and 1/49 s-per-frame timestamps; paper $p$ pasted into `mask_prob`; SUPERB overall score as the only selection criterion; unfreezing the conv encoder by default; MFCC/fbank-only features where SSL checkpoints exist for the language.

**PRODUCTION SOURCE TRACE**

- `facebookresearch/fairseq` @ `3d262bb25690e4eb2e7d3c1309b1e9c406ca4b99`, read 2026-11-30, static only:
  - `fairseq/models/wav2vec/wav2vec2.py`: `Wav2Vec2Config`, `compute_preds`, `get_extra_losses` (CLM-005, CLM-008).
  - `fairseq/data/data_utils.py`: `compute_mask_indices` (CLM-005).
  - `fairseq/models/hubert/hubert.py`: `HubertConfig`, `compute_nce`, `get_targets` (CLM-011).
  - `examples/hubert/config/pretrain/hubert_{base_librispeech,large_librivox,xlarge_librivox}.yaml`: `mask_prob: 0.80` (CLM-029).
  - `examples/data2vec/models/data2vec_audio.py`: `Data2VecAudioConfig`, EMA teacher (CLM-015).
- `huggingface/transformers` @ `04497fc3279bd954a65dce1fa2f43bac4dba2abd` (main, not a release), read 2026-11-30:
  - `configuration_wav2vec2.py`: defaults vs docstring (CLM-003).
  - `modeling_wav2vec2.py`: `_get_feat_extract_output_lengths`, `freeze_feature_encoder`, `masked_spec_embed` (CLM-003, CLM-019; initialization of a missing `masked_spec_embed` depends on whether the installed version includes PR #49386, CLM-022).
  - `feature_extraction_wav2vec2.py`: normalization, attention-mask guidance (CLM-020).
  - `models/wavlm/modeling_wavlm.py`: gated relative position bias (CLM-013).
- `microsoft/unilm` @ `31c5b904ca1bf2afb4c234a6675c683a4e5fc7cd`, read 2026-11-30: `wavlm/WavLM.py` (`WavLMConfig`, `compute_mask_indices`), `wavlm/modules.py` (CLM-005, CLM-013).
- Scope: implementation behavior at these commits; released checkpoints carry their own configs.

### LAYER 2: ENGINEERING PRACTICE LAYER

## 06 Engineering Labs

All labs follow `PREDICT → BUILD → MEASURE → EXPLAIN → BREAK → IMPROVE → FALSIFY`.

### LAB A — Frame Arithmetic and Config Audit

- **Hardware:** CPU.
- **Objective:** derive and verify frame counts, receptive fields and timestamps for three checkpoints against `_get_feat_extract_output_lengths`.
- **Pre-Registered Hypothesis:** the closed form $\lfloor(n-400)/320\rfloor+1$ matches the library for all tested lengths; a model built from the docstring kernels disagrees on about three quarters of non-whole-second lengths.
- **Independent Variables:** input length (including 399, 400, 16000, 16100 samples), kernel list (code vs docstring), checkpoint.
- **Dependent Variables:** frame count, receptive field, timestamp of frame centres, mismatch count.
- **Break & Falsify:** feed sub-400-sample chunks; build a config with docstring kernels; convert frames to time at 1/49 s per frame and measure word-timestamp drift on a 60 s clip (predicted about 1.22 s late at the end).
- **Alignment:** Lesson 3.2.
- **Effort Estimate:** 3h.

### LAB B — Masking and Objective Calibration

- **Hardware:** CPU.
- **Objective:** implement span masking, the wav2vec 2.0 contrastive and diversity losses, HuBERT cross entropy and the BEST-RQ quantizer on synthetic tensors and check them against hand values.
- **Pre-Registered Hypothesis:** realized masked fraction is within 0.02 of $1-(1-p)^M$ for $T\ge500$; losses at random initialization are within 5% of $\ln(K+1)$ and $\ln C$ when vectors are large. (Random $d$-dimensional vectors have cosine variance $1/d$, so the contrastive loss starts about $1/(2d\kappa^2)$ nats above $\ln(K+1)$: 0.20 at $d=256$, $\kappa=0.1$, which is 4% for $K=100$ and 6% for $K=20$, and far more at small $d$.)
- **Independent Variables:** $p$, $M$, $T$, convention (paper vs `mask_prob`), $\kappa$, $K$, diversity weight, normalization on/off for BEST-RQ.
- **Dependent Variables:** masked fraction, span lengths, loss values, codebook perplexity, BEST-RQ code-usage histogram.
- **Break & Falsify:** paste $p=0.065$ as `mask_prob`; set diversity weight 0; remove BEST-RQ input normalization on a skewed synthetic input and measure the number of codes used.
- **Alignment:** Lessons 3.3, 3.4 and 3.5.
- **Effort Estimate:** 4h.

### LAB C — Layer Probing with a Weighted Sum

- **Hardware:** COLAB-GPU (frozen feature extraction; small heads).
- **Objective:** probe every layer of one HuBERT-family and one WavLM checkpoint on phone recognition and speaker ID, then train a weighted-sum probe.
- **Pre-Registered Hypothesis:** (**H**, CLM-028) the weighted sum matches or beats the last layer; phone weight mass sits in middle layers, speaker mass lower.
- **Independent Variables:** checkpoint, layer, task, probe size, seed.
- **Dependent Variables:** per-layer PER and accuracy, learned $\pi$, paired intervals over three seeds.
- **Break & Falsify:** compare at unequal probe budgets and show the ranking flips; reject the hypothesis if last-layer probes are within CI of the weighted sum on both tasks.
- **Alignment:** Lesson 3.6.
- **Effort Estimate:** 5h.

### LAB D — Low-Label CTC Fine-Tuning Policies

- **Hardware:** COLAB-GPU.
- **Objective:** fine-tune wav2vec 2.0 BASE with a CTC head on 10 min and 1 h subsets under four policies: standard, frozen conv only, top-2 re-initialized, and HF `mask_time_prob` 0.05 vs 0.65.
- **Pre-Registered Hypothesis:** top-layer re-initialization helps more at 10 min than at 1 h; `mask_time_prob=0.65` hurts both.
- **Independent Variables:** label budget, freezing schedule, re-initialized layers, `mask_time_prob`, seed.
- **Dependent Variables:** dev/test WER with paired bootstrap CI, training time, load warnings (including `masked_spec_embed`).
- **Break & Falsify:** unfreeze the conv encoder; load `facebook/wav2vec2-base-960h` (no `masked_spec_embed`) and log the tensor's min, max and NaN count, then compare a transformers version before and after PR #49386 (**O**, CLM-022). Falsify if re-initialization gains are within CI at both budgets.
- **Alignment:** Lesson 3.7.
- **Effort Estimate:** 6h.

### LAB E — Batch and Normalization Parity

- **Hardware:** CPU.
- **Objective:** measure output differences between single and batched inference for a group-norm and a layer-norm checkpoint across padding ratios and normalization settings.
- **Pre-Registered Hypothesis:** (**H**, CLM-021; the issue #21534 report covers only the group-norm vs layer-norm contrast) group-norm differences grow with padding ratio; layer-norm with attention mask stays near float tolerance.
- **Independent Variables:** checkpoint norm type, padding ratio (0, 0.5, 0.67, 0.9), `attention_mask` on/off, `do_normalize`, WavLM `normalize`.
- **Dependent Variables:** max absolute feature difference, greedy CTC transcript difference, WER delta.
- **Break & Falsify:** pass `attention_mask` to a group-norm checkpoint; normalize over padded audio; reject if group-norm differences stay within tolerance.
- **Alignment:** Lesson 3.2 and Incident 03.1.
- **Effort Estimate:** 3h.

**Runnable arithmetic check (CPU, synthetic; not a quality experiment):**
```python
import math, random

K = [10, 3, 3, 3, 3, 2, 2]; S = [5, 2, 2, 2, 2, 2, 2]; KDOC = [10, 3, 3, 3, 3, 3, 3]

def frames(n, ks=K, ss=S, trace=False):
    out = [n]
    for k, s in zip(ks, ss):
        n = (n - k) // s + 1
        out.append(n)
    return out if trace else n

def rf(ks, ss):
    r, j = 1, 1
    for k, s in zip(ks, ss):
        r += (k - 1) * j
        j *= s
    return r, j

# Lesson 3.2: recursion, closed form, receptive field, docstring trap
assert frames(16000, trace=True) == [16000, 3199, 1599, 799, 399, 199, 99, 49]
assert [frames(n) for n in (400, 32000, 160000, 480000, 9600000)] == [1, 99, 499, 1499, 29999]
assert frames(48000) == 149 and frames(8000) == 24 and frames(4800) == 14 and frames(320) <= 0
assert all(frames(n) == (n - 400) // 320 + 1 for n in range(400, 48000))
assert rf(K, S) == (400, 320) and rf(KDOC, S) == (640, 320)
assert rf([10, 3, 3, 3, 3, 2, 2], [4, 2, 2, 2, 2, 2, 2]) == (322, 256)
assert frames(400, KDOC, S) == 0 and frames(16100) == 50 and frames(16100, KDOC, S) == 49
assert frames(16000, KDOC, S) == 49
assert sum(frames(n) != frames(n, KDOC, S) for n in range(400, 48000)) == 35760
assert 320 * 10 + 200 == 3400
v = [1, 3, 5, 7]; pad = v + [0] * 8
mu = sum(v) / 4; var = sum((a - mu) ** 2 for a in v) / 4
mu2 = sum(pad) / 12; var2 = sum((a - mu2) ** 2 for a in pad) / 12
assert (mu, var) == (4.0, 5.0)
assert math.isclose((7 - mu) / math.sqrt(var), 1.3416, abs_tol=1e-4)
assert math.isclose((7 - mu2) / math.sqrt(var2), 2.4797, abs_tol=1e-4)

# Lesson 3.3: masking
f = lambda p, m: 1 - (1 - p) ** m
assert math.isclose(f(0.065, 10), 0.4894, abs_tol=1e-4)
assert math.isclose(f(0.08, 10), 0.5656, abs_tol=1e-4)
assert math.isclose(f(0.005, 10), 0.0489, abs_tol=1e-4)
assert math.isclose(f(0.0065, 10), 0.0631, abs_tol=1e-4)
assert math.isclose(f(0.01, 40), 0.3310, abs_tol=1e-4)
assert math.isclose(f(0.05, 10), 0.4013, abs_tol=1e-4)
assert math.isclose(f(0.065, 5), 0.2854, abs_tol=1e-4)
assert math.isclose(0.65 / 10, 0.065) and math.isclose(0.08 * 10, 0.8)
assert math.isclose(0.65 * 499 / 10, 32.435)
random.seed(0); T, M, p = 1000, 10, 0.065; tot = 0; spans = []
for _ in range(400):
    mk = [0] * T
    for st in random.sample(range(T - M + 1), int(p * T)):
        for i in range(st, st + M):
            mk[i] = 1
    tot += sum(mk); run = 0
    for x in mk + [0]:
        if x:
            run += 1
        elif run:
            spans.append(run); run = 0
assert abs(tot / (400 * T) - 0.489) < 0.01
assert abs(sum(spans) / len(spans) - 14.7) < 0.3
assert math.isclose(14.7 * 0.020, 0.294) and math.isclose(14.7 / 49, 0.3)

# Lesson 3.4: contrastive and diversity
lse = lambda z: max(z) + math.log(sum(math.exp(x - max(z)) for x in z))
assert math.isclose(lse([8, 5, 3, 6]) - 8, 0.1755, abs_tol=1e-4)
assert math.isclose(lse([0.8, 0.5, 0.3, 0.6]) - 0.8, 1.1525, abs_tol=1e-4)
assert math.isclose(math.log(101), 4.6151, abs_tol=1e-4)
assert 320 ** 2 == 102400 and math.isclose(2 * math.log2(320), 16.6439, abs_tol=1e-4)
assert math.isclose((640 - 20) / 640, 0.96875) and math.isclose((640 - 352) / 640, 0.45)

# Lesson 3.5: BEST-RQ, data2vec, HuBERT, WavLM
def nrm(u):
    n = math.sqrt(sum(a * a for a in u))
    return [a / n for a in u]
A = [[1, 0, 1], [0, 1, -1]]; x = [2, 1, 0.5]
Ax = [sum(a * b for a, b in zip(r, x)) for r in A]
C = [[1, 0], [0, 1], [-1, 1]]
d = [math.dist(nrm(c), nrm(Ax)) for c in C]
assert Ax == [2.5, 0.5] and d.index(min(d)) == 0
assert [round(v, 3) for v in d] == [0.197, 1.268, 1.763]
Ax2 = [sum(a * b for a, b in zip(r, [0, 2, 0])) for r in A]
assert Ax2 == [0, 2] and [math.dist(nrm(c), nrm(Ax2)) for c in C].index(0.0) == 1
assert 4 * 80 == 320 and math.isclose(1 / (4 * 0.01), 25) and math.log2(8192) == 13
tau = lambda t: 0.999 + (0.9999 - 0.999) * min(1, t / 30000)
assert math.isclose(tau(15000), 0.99945) and math.isclose(tau(6000), 0.99918) and math.isclose(tau(45000), 0.9999)
assert round(1 / (1 - 0.999)) == 1000 and round(1 / (1 - 0.9999)) == 10000
assert math.isclose(math.log(100), 4.6052, abs_tol=1e-4) and math.isclose(math.log(500), 6.2146, abs_tol=1e-4)
assert math.isclose(math.log2(500), 8.9658, abs_tol=1e-4)
assert math.isclose(0.2 * 0.9, 0.18) and math.isclose(0.2 * 0.1, 0.02)

# Lesson 3.6: weighted sum, SUPERB gap, Pasad Table 2
sm = lambda w: [math.exp(a) / sum(math.exp(b) for b in w) for a in w]
assert math.isclose(sm([0.0] * 13)[0], 1 / 13)
w = [0] * 13; w[6] = w[7] = 2
assert math.isclose(sm(w)[6], 0.2866, abs_tol=1e-4) and math.isclose(sm(w)[0], 0.0388, abs_tol=1e-4)
w = [0] * 13; w[5] = w[6] = w[7] = 1
assert math.isclose(sm(w)[6], 0.149, abs_tol=1e-3) and math.isclose(sm(w)[0], 0.055, abs_tol=1e-3)
assert math.isclose(74.6 - 72.2, 2.4)
for a, b, dlt, rel in [(49.0, 44.1, 4.9, 10.0), (56.7, 51.8, 4.9, 8.6), (20.3, 19.8, 0.5, 2.5),
                       (29.8, 29.3, 0.5, 1.7), (11.3, 10.9, 0.4, 3.5), (20.6, 19.4, 1.2, 5.8)]:
    assert round(a - b, 1) == dlt and round((a - b) / a * 100, 1) == rel

# Lessons 3.1 and 3.7: scale, labels, CTC head
assert math.isclose(94000 * 3600 * 16000 * 2 / 1e12, 10.8288)
assert 600 / 12.5 == 48 and 1800 / 12.5 == 144
assert 2000 * 3600 * 32000 == 230_400_000_000
assert math.isclose(436000 * 3600 * 32000 / 1e12, 50.2272) and math.isclose(60000 * 3600 * 32000 / 1e12, 6.912)
assert 768 * 32 + 32 == 24608 and frames(16000) >= 20 + 2

# Frame-to-time drift at 1/49 s per frame vs the exact 20 ms jump
drift = lambda t: 50 * t * (1 / 49 - 1 / 50)
assert math.isclose(drift(1), 0.0204, abs_tol=1e-4) and math.isclose(drift(60), 1.2245, abs_tol=1e-4)
assert all(n // 320 - frames(n) in (0, 1) for n in range(400, 48000))
print("ok")
```

## 07 Break / Incident Scenarios

### Incident 03.1 — Batched ASR Disagrees with Single-Utterance ASR

**Incident Symptoms:**
A team fine-tuned a wav2vec 2.0 BASE checkpoint and moved inference from one-utterance-at-a-time to dynamic batching. Offline WER on the test set rises for short utterances only. Word timestamps drift late by roughly 20 ms per second of audio. A config review shows `mask_prob: 0.065` in the team's continued-pre-training run and `mask_time_prob: 0.65` in the fine-tuning config. A rebuilt model from documentation produces zero frames for some 25 ms streaming chunks.

**Diagnostic Protocol (Task):**
1. **Form Competing Hypotheses:** group-norm padding effect; `attention_mask` passed to a group-norm checkpoint; feature normalization computed over padded audio; frame-to-time conversion at 1/49 s per frame instead of the exact 20 ms jump (frame $j$ centred at $20j+12.5$ ms); docstring kernels in a rebuilt config; masking convention errors in pre-training (6% masked) and fine-tuning (about 49% masked); missing `masked_spec_embed` loaded as uninitialized memory on a pre-PR #49386 transformers version; domain shift in the short-utterance slice.
2. **Identify Missing Evidence:** checkpoint `config.json` (`feat_extract_norm`, `conv_kernel`), feature-extractor settings, padding ratios per batch, realized masked fractions logged during training, model-load warnings, timestamp code, per-length WER slices.
3. **Design Discriminating Measurements:** replay the same utterances single vs batched with padding ratio controlled (LAB E); recompute frame counts with the library function; recompute realized masked fraction for both configs; retest timestamps on a clip with known word boundaries.
4. **Rank Explanations:** a WER change that grows with padding ratio and disappears at ratio 0 points at padding; a drift linear in duration (about 20 ms per second) points at 1/49 s frame-to-time conversion; poor training curves point at masking.
5. **Intervene:** bucket batches by length or run group-norm models unbatched; remove `attention_mask` for group-norm checkpoints per the feature-extractor guidance; fix the timestamp formula; set `mask_prob=0.65` (paper $p=0.065$) and `mask_time_prob=0.05`; load configs from checkpoints, not docs.
6. **Remeasure:** batched vs single parity within tolerance, per-length WER slices with paired CI, timestamp error on the boundary clip, realized masked fractions logged per run.

### LAYER 3: MASTERY / ASSESSMENT LAYER

## 08 Mastery Assessment

### Enterprise Transfer Problem — Multilingual Contact-Center Speech Features

Design an SSL-based feature and ASR stack for a contact center with five languages, 8 kHz telephone audio upsampled to 16 kHz, children's and elderly callers, a privacy requirement that exported features must not identify callers, and batched GPU inference.

**Required Deliverables:**
1. upstream shortlist (English-centric vs XLS-R/MMS family) with a frozen weighted-sum probe on each language slice;
2. frame/timestamp specification with the conv-length recursion and a test for sub-400-sample chunks;
3. masking and objective config table in paper and library conventions for any continued pre-training;
4. layer-selection report with learned weights per task (content, speaker, spoof);
5. low-label fine-tuning ablation: freezing, staged unfreezing, top-layer re-initialization, `mask_time_prob`;
6. batch/normalization parity test for the chosen checkpoint;
7. speaker-leakage assessment of exported features and a mitigation decision;
8. pinned source trace of the masking, frame-length and normalization code paths;
9. an incident diagnosis separating timing, objective and read-out errors.

## 09 Required Evidence & Rubric

### Required Artifact: SSL Encoder Release Report

Submit the checkpoint and config manifest, frame and masking calculations, probe results with learned weights and seeds, fine-tuning ablation with paired intervals, parity test outputs, leakage assessment, and source trace.

### Rubric Dimensions

- **Mechanism:** *Insufficient* says "a pretrained encoder". *Competent* names the target, guard and layer behavior of the chosen family. *Strong* links each failure seen in the data to one of those components.
- **Mathematics:** *Insufficient* counts frames as $n/320$, converts frames to time at 1/49 s, or reads `mask_prob` as a per-frame rate. *Competent* computes frames, masked fraction and loss chance levels. *Strong* checks predictions against logs and library functions.
- **Evaluation:** *Insufficient* cites SUPERB overall scores. *Competent* runs frozen probes with seeds on target slices. *Strong* separates probe budget, aggregation and domain effects.
- **Implementation:** *Insufficient* trusts docs. *Competent* reads configs from checkpoints and pins commits. *Strong* traces the code path for each config value used.
- **Diagnosis:** *Insufficient* retrains on failure. *Competent* replays single vs batched and recomputes configs. *Strong* ranks timing, objective and read-out causes with discriminating measurements.
- **Operations and privacy:** *Insufficient* ignores speaker information. *Competent* measures leakage. *Strong* defends export policy with a measured mitigation.

## 10 Capability Traceability Matrix

| Capability | Taught | Practiced | Assessed | Evidence (artifact reviewers open) |
|---|---|---|---|---|
| Frame arithmetic and front-end config | 3.2 | 3.2 Guided Practice; LAB A | Mastery deliverable 2; Incident 03.1 steps 2-3 | LAB A frame/receptive-field table and docstring-vs-code mismatch count |
| Masking conventions | 3.3 | 3.3 Guided Practice; LAB B | Mastery deliverable 3; Incident 03.1 steps 1, 5 | Config linter output with $p$, $f_{mask}$, spans per utterance |
| Contrastive objective and codebook health | 3.4 | 3.4 Guided Practice; LAB B | Mastery deliverable 3 | Loss and perplexity checks against hand values |
| Predictive targets and collapse guards | 3.5 | 3.5 Guided Practice; LAB B | Mastery deliverables 3, 8 | BEST-RQ code-usage histogram with/without normalization; EMA schedule |
| Layer probing and upstream selection | 3.6 | 3.6 Guided Practice; LAB C | Mastery deliverables 1, 4 | Per-layer probe curves, learned weights, seeds and intervals |
| Fine-tuning policy | 3.7 | 3.7 Guided Practice; LAB D | Mastery deliverable 5 | Ablation table with paired CI and load-warning log |
| Batch/normalization parity | 3.2 | LAB E | Mastery deliverable 6; Incident 03.1 | Parity curves vs padding ratio for both norm types |
| Pinned source trace | 3.4, 3.5; §05 Production Source Trace | LAB A, B source reading | Mastery deliverable 8 | Trace of `compute_mask_indices`, `compute_preds`, `_get_feat_extract_output_lengths`, feature-extractor normalization |
| Transfer and privacy | 3.7 | LAB D | Mastery deliverables 1, 7 | Language/age slice WER and speaker-leakage probe |

## 11 Exit Criteria & Module Wrap-Up

### Exit Criteria

A learner passes when they can derive 49 frames per second from the conv stack and catch the docstring kernel mismatch, convert masking configs between paper, fairseq and Hugging Face conventions, compute contrastive, cluster and regression losses and their chance levels, explain each family's collapse guard, select layers with a frozen weighted-sum probe, fine-tune with a defended freezing and masking policy, and prove batch/normalization parity before release.

### Module Wrap-Up (Final Mental Model Reconstruction)

An SSL speech encoder is a frame clock (the conv stack), a hiding rule (span masking), and a target (quantizer, clusters, random codes or a teacher). Most production errors are not in the model but in the arithmetic around it: frames, masks, layers and padding. Measure those first, then argue about objectives.

### Cost & Telemetry Hook

- [Core Lesson 22.1](../../advanced-ai-engineering/22-ai-economics/README.md): cost per hour of audio for feature extraction and fine-tuning, including continued pre-training storage (10.83 TB per 94k h of int16 PCM).
- [Core Module 19](../../advanced-ai-engineering/19-model-adaptation/README.md): fine-tuning budget and ablation discipline for the LAB D policies.
- [Core Lesson 23.1](../../advanced-ai-engineering/23-observability-reliability/README.md): emit checkpoint revision, `feat_extract_norm`, padding ratio per batch, realized masked fraction during training and codebook perplexity; alert on batched-vs-single parity drift.

## 12 Competency Targets

```yaml
competency:
  sfia: 5
  bloom: Evaluate -> Create
  solo: Relational -> Extended Abstract
  dreyfus: Competent
```
