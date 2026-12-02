# Speech Module 04 — Neural Audio Codecs

## 00 Why This Module Exists

A neural audio codec turns a waveform into a short grid of integers and back. Speech language models, codec-LM TTS, full-duplex agents, and low-bitrate transmission all depend on that grid. The grid has a contract: sample rate, frame rate, number of codebooks, bits per codebook, quantizer type, causality, and any side information the decoder needs.
- A wrong frame rate shifts every timestamp.
- A wrong codebook count silently drops bits.
- A wrong quantizer recipe trains a codec whose codebooks are half empty.
- A wrong frame rate choice multiplies the step count of every downstream language model.

```mermaid
flowchart LR
    W["waveform (f_s)"] --> E["strided encoder"] --> Z["latent frames (r per s)"]
    Z --> QZ["quantizer: VQ / RVQ / FSQ"] --> I["Q integer indices per frame"]
    I --> D["decoder"] --> W2["reconstructed waveform"]
    I --> LM["speech / codec language model"]
```
- Legend: f_s: sample rate (Hz); r: frame rate (frames/s); Q: indices emitted per frame.

*Notation note.* Several letters are reused across papers:
- $r$ is the codec frame rate in frames per second. SoundStream also writes $r$ for a bitrate in bits per frame; this module renames that to $b$.
- $Q$ (SoundStream: $N_q$; EnCodec code: `n_q`) is the number of quantizer levels used.
- $K$ (SoundStream: $N$; EnCodec code: `bins`; DAC: `codebook_size`) is the number of entries per codebook.
- $L_i$ is the number of FSQ levels on dimension $i$.
- $T_{clip}$ is the training crop duration; $K_{clip}$ is the number of frames in one crop (the frame-rate paper writes $K$; renamed here to avoid clashing with codebook size).

This module covers codec anatomy, vector quantization, residual vector quantization (RVQ), bitrate scalability and entropy coding, finite scalar quantization (FSQ), semantic versus acoustic tokens, and frame rate, sequence length, and streaming.
- Sampling, PCM, and resampling belong to Speech Module 01.
- STFT and mel features (used in codec losses) belong to Speech Module 02.
- HuBERT and WavLM pretraining internals belong to Speech Module 03; here they appear only as distillation teachers.
- Mel vocoders belong to Speech Module 09.
- Codec language models (VALL-E, delay patterns, AR first codebook) belong to Speech Module 10.
- Streaming system design (lookahead, jitter buffers, capacity) belongs to Speech Module 11.
- MUSHRA, UTMOS, and speaker-similarity methodology belong to Speech Module 12.
- Full-duplex dialogue on Mimi tokens belongs to Speech Module 13.

**Research cutoff:** 2026-11-29.
- Papers were read from arXiv PDFs (SoundStream, EnCodec, DAC, FSQ, SpeechTokenizer, Moshi, U-Codec, the 2026 frame-rate study, ZipCodec) or from arXiv abstracts (all other frontier items) on 2026-11-29/30.
- Code was read statically with `gh api` at pinned SHAs on 2026-11-29/30; nothing was executed against a pretrained model.
- Venues come from the arXiv comment field, or from the publisher or proceedings record (Crossref, ACL Anthology, ICLR proceedings, TMLR listing) checked on 2026-12-01; the arXiv link is kept for reading.

**Module Orientation**

- **Engineering problem:** choose, audit, and operate a discrete audio tokenizer so that bitrate, token rate, latency, and downstream quality are predictable and reproducible.
- **What you will do:** derive token contracts from pinned code;
  - implement VQ, RVQ, and FSQ and measure codebook usage;
  - reproduce the RVQ zero-gradient bug;
  - separate nominal, entropy-coded, and token rates;
  - probe semantic versus acoustic levels;
  - test chunked-inference parity and the low-frame-rate training artifact;
  - and diagnose a codec migration incident.
- **Environment:** Python 3.10+, PyTorch for toy quantizers, pinned checkouts of `facebookresearch/encodec`, `descriptinc/descript-audio-codec`, and `kyutai-labs/moshi` at the SHAs in §05. A CPU is enough for Lessons and LABs A–B; LABs C–E use pretrained checkpoints (a Colab GPU is convenient, not required).
- **Evidence rule:** separate source observations (**O**), derivations (**D**), and hypotheses (**H**). Paper numbers are author-reported and scoped to their data, metric, and baseline.
- **If You Only Have One Week**: Lessons 4.1, 4.3, and 4.7. They cover the token contract arithmetic, the RVQ mechanism, and the frame-rate decision that drives downstream cost; the rest refine these three.

## 01 Baseline Assumptions

- Speech Module 01: sample rate, bit depth, PCM data rate, resampling.
- Speech Module 02: STFT, mel spectrograms (codec losses use multi-scale mel/STFT distances).
- Speech Module 03: self-supervised speech representations (HuBERT, WavLM) as feature extractors.
- Core Module 00: paired comparisons and uncertainty; Core Module 04: latency distributions.
- Mathematical prerequisites: vectors and L2 distance, logarithms base 2, entropy, gradients and the chain rule, floor/ceil arithmetic.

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
  instruction: 6.5h
  guided_practice: 3.5h
  labs: 19h
  assessment: 3h
  source_trace: 2h
  total: 34h
```

Lesson instruction totals 390m (50+55+55+50+45+60+75); guided practice totals 210m (25+30+30+30+25+35+35). LABs A–E total 19h (3+4+4+4+4). The source-trace budget covers the EnCodec, DAC, Moshi, and FSQ reading in §05.

The learner must be able to compute any codec's bitrate, token rate, and frame latency from its code; implement and debug VQ, RVQ, and FSQ; design bitrate-scalable training; evaluate semantic and acoustic token quality with more than one metric; and choose a frame rate for a downstream speech model while ruling out recipe artifacts and streaming bugs.

### LAYER 1: KNOWLEDGE / INSTRUCTIONAL LAYER

## 03 Knowledge Map

```mermaid
flowchart TD
    C["<b>Token contract</b><br/>f_s, r, Q, K, quantizer, causal, side info"]
    VQ["VQ: nearest code + STE + commitment"]
    RVQ["RVQ: quantize the residual Q times"]
    FSQ["FSQ: bound + round per dimension"]
    SC["Bitrate scalability<br/>quantizer dropout + entropy coding"]
    SEM["Semantic vs acoustic levels<br/>distillation, split RVQ"]
    FR["Frame rate, sequence length,<br/>streaming, training crops"]
    OUT["Downstream speech LM / transmission"]

    C --> VQ --> RVQ --> SC --> OUT
    VQ --> FSQ --> OUT
    RVQ --> SEM --> OUT
    C --> FR --> OUT
```
- Legend: STE: straight-through estimator; RVQ: residual vector quantization; FSQ: finite scalar quantization.

Keep three rates separate throughout:

1. **Token rate** $T=rQ$: how many integers per second a language model must handle.
2. **Nominal bitrate** $B=rQ\log_2K$: bits per second if every index is stored with fixed width.
3. **Transmitted bitrate**: the average after entropy coding, which can be lower than $B$ and varies per utterance.

And keep one cost separate from all three: **sequential steps** per second of audio for an autoregressive model, which depends on $r$ and on how the $Q$ levels of a frame are generated (Speech Module 10).

## 04 Lessons

### Lesson 4.1 — Codec Anatomy and the Token Contract

**Engineering Question:**
Given a codec checkpoint, how many frames, tokens, and bits per second does it produce, and how long is one frame?

**Concepts & Definitions:**

- **Encoder stride (hop):** the product of the encoder's downsampling ratios, $H=\prod_j s_j$ samples per latent frame.
- **Frame rate:** $r=f_s/H$ frames per second. The algorithmic frame duration is $H/f_s=1/r$ seconds.
- **Codebook (level):** a table of $K$ entries; one index per frame per level, $\log_2K$ bits.
- **Token contract:** $(f_s, H, r, Q, K, \text{quantizer type}, \text{causal}, \text{decoder side information})$. Two checkpoints with the same headline bitrate can differ in every other field.

SoundStream computes one embedding every $M=2\cdot4\cdot5\cdot8=320$ samples, which is 75 frames/s at 24 kHz and 13.3 ms per frame (**O**, CLM-001). EnCodec uses the same 320 stride: 75 latent steps/s at 24 kHz and 150 at 48 kHz, 1024-entry codebooks, and bandwidths 1.5/3/6/12/24 kbps for the 24 kHz model (**O**, CLM-003). DAC uses 44.1 kHz, stride 512, 9 codebooks, and lists "86 Hz" and "8 kbps" in Table 1 (**O**, CLM-008). Mimi uses 24 kHz, 12.5 Hz, 8 served codebooks of 2048 entries (**O**, CLM-014).

**Mechanism Explanation:**

The encoder is a stack of strided convolution blocks (SEANet in EnCodec and Mimi; Snake-activated blocks in DAC). Each block divides the time resolution by its ratio. The quantizer then emits $Q$ indices per frame. The decoder mirrors the encoder with transposed convolutions. Codecs are trained with reconstruction losses (waveform and multi-scale spectral) plus adversarial and feature-matching losses; this module treats the losses as given and focuses on the discrete interface.

In code, the frame rate is computed, not declared:
- EnCodec at the pinned SHA: `frame_rate = ceil(sample_rate / prod(encoder.ratios))` and `bits_per_codebook = log2(bins)` (**O**, CLM-004).
- DAC: `hop_length = prod(encoder_rates)` with `encoder_rates=[2, 4, 8, 8]` (**O**, CLM-011).
- Mimi: SEANet `ratios=[8, 6, 5, 4]` (960, so 25 Hz) followed by a resampling to `FRAME_RATE = 12.5` (**O**, CLM-016).

**Quantitative Model / Derivation:**

$$
r=\frac{f_s}{\prod_j s_j},\qquad B=r\,Q\log_2K,\qquad T=rQ,\qquad \Delta t=\frac{1}{r}
$$

where:

- $f_s$: sample rate (samples/s); $s_j$: the $j$-th encoder downsampling ratio (dimensionless);
- $r$: frame rate (frames/s); $\Delta t$: duration of one frame (s);
- $Q$: number of codebook levels emitted per frame; $K$: entries per codebook;
- $B$: nominal bitrate (bits/s), assuming fixed-width indices and no entropy coding;
- $T$: token rate (indices/s).

*Step-by-step.*

1. Multiply the strides to get the hop $H$; divide $f_s$ by $H$ to get $r$.
2. Bits per frame are $Q\log_2K$ because each of $Q$ indices selects one of $K$ entries.
3. Multiply by frames per second to get $B$; drop the $\log_2K$ factor to count tokens.
4. $K$ is not a constant: EnCodec and DAC use $1024$ (10 bits), Mimi uses $2048$ (11 bits). Always recompute $\log_2K$.
5. For a finite clip of $N$ samples, implementations pad: DAC pads right to a multiple of the hop, so the frame count is $\lceil N/H\rceil$.

The general formula and the PCM comparison are derived in (**D**, CLM-029).

**Break cases:**
- quoting "8 kbps" for DAC as if it were exact;
- assuming every codec uses 10-bit codebooks;
- reading frame rate from a model card instead of from `ratios` and the resampler;
- computing frames as $\lfloor N/H\rfloor$ when the codec pads to $\lceil N/H\rceil$;
- ignoring that Mimi's checkpoint has 32 trained codebooks but serves 8 by default (**O**, CLM-016).

**Worked Example (the exact DAC bitrate):**
*Input.* DAC 44.1 kHz: `encoder_rates=[2, 4, 8, 8]`, `n_codebooks=9`, `codebook_size=1024`.

*Steps.*
- Hop: $2\cdot4\cdot8\cdot8=512$ samples.
- Frame rate: $44{,}100/512=86.1328$ Hz (not 86).
- Bits per frame: $9\times\log_2 1024=9\times10=90$.
- Nominal bitrate: $86.1328\times90=7{,}751.95$ bps $\approx7.75$ kbps.
- PCM reference (16-bit mono): $44{,}100\times16=705{,}600$ bps; ratio $705{,}600/7{,}751.95=91.02\times$.
- The paper's $91.16\times$ is $705{,}600/(86\times90)=705{,}600/7{,}740$, i.e. it uses the rounded 86 Hz.
- A 10 s clip: $441{,}000$ samples, $\lceil441{,}000/512\rceil=862$ frames, $862\times9=7{,}758$ tokens.

*Result.* DAC's nominal rate is **7.75 kbps**; "8 kbps" is a rounded headline (**D**, CLM-009).

*Interpretation and limits.* A 3% rounding is harmless for marketing but not for a bit-exact storage budget, a timestamp-to-index map, or a comparison with a 7.5 kbps competitor.

**Worked Example 2 (three codecs side by side):**

| codec | $f_s$ | hop | $r$ (Hz) | $Q$ | $\log_2K$ | $B$ (bps) | $T$ (tok/s) | $\Delta t$ |
|---|---|---|---|---|---|---|---|---|
| EnCodec 24 kHz @ 6 kbps | 24,000 | 320 | 75 | 8 | 10 | 6,000 | 600 | 13.3 ms |
| DAC 44.1 kHz | 44,100 | 512 | 86.1328 | 9 | 10 | 7,751.95 | 775.2 | 11.6 ms |
| Mimi (8 levels) | 24,000 | 1,920 | 12.5 | 8 | 11 | 1,100 | 100 | 80 ms |

- Mimi: $8\cdot6\cdot5\cdot4=960$ gives 25 Hz; a further 2x downsample gives 12.5 Hz, so the overall stride is 1,920 samples = 80 ms (**D**, CLM-017).
- 24 kHz 16-bit PCM is 384 kbps: 64x the EnCodec 6 kbps stream and 349x Mimi (**D**, CLM-017, CLM-029).
- 10 s of audio: 6,000 EnCodec tokens versus 1,000 Mimi tokens.

**Knowledge Check:** Why can two codecs with the same nominal bitrate impose very different costs on a downstream autoregressive model?

**Guided Practice:** (a) EnCodec 48 kHz uses the same 320 stride and 10-bit codebooks. Compute $r$, $\Delta t$, and the number of codebooks at 6 kbps. (b) Compute $B$ and $T$ for Mimi if all 32 trained codebooks were served. (c) A 16 kHz codec with stride 320 and 12 codebooks of 1024: compute $r$ and $B$. (d) In a pinned checkout, print the code tensor shape for a 1 s input and confirm $Q$ and the frame count.

**Feedback Contract:**
- *Expected Evidence*: (a) $r=48{,}000/320=150$ Hz, $\Delta t=6.67$ ms, $Q=\lfloor6000/(10\times150)\rfloor=4$, $T=600$ tok/s. (b) $12.5\times32\times11=4{,}400$ bps, 400 tok/s. (c) $r=50$ Hz, $B=50\times12\times10=6{,}000$ bps. (d) A tensor of shape `[batch, Q, frames]` with frames $=\lceil N/H\rceil$ and the SHA recorded.
- *Common Failure*: using 10 bits for Mimi; using 86 Hz for DAC; reading $Q$ from a model card.
- *Diagnostic Hint*: recompute $r$ from the strides and resampler before trusting any headline number.
- *Concept to Revisit*: Token contract.

**Learning Outcome:** Derive a codec's frame rate, frame latency, nominal bitrate, and token rate from pinned code, and spot rounded headlines.

*(Effort: 50m instruction, 25m practice)*

### Lesson 4.2 — Vector Quantization, the Straight-Through Estimator, and Codebook Usage

**Engineering Question:**
How does a continuous latent become one integer, how does a gradient get through that choice, and how do you know the codebook is being used?

**Concepts & Definitions:**

- **Vector quantizer (VQ):** a codebook $\{e_1,\dots,e_K\}\subset\mathbb{R}^d$; a latent $z$ is replaced by its nearest entry $e_k$, and $k$ is the token.
- **Straight-through estimator (STE):** in the forward pass use $e_k$; in the backward pass copy the gradient to $z$ as if quantization were the identity. In code: `quantize = x + (quantize - x).detach()` (**O**, CLM-005).
- **Commitment loss:** a penalty $\|z-\mathrm{sg}(e_k)\|^2$ that keeps the encoder output near its chosen code; $\mathrm{sg}$ is stop-gradient (`detach`).
- **Codebook update:** either a gradient loss $\|\mathrm{sg}(z)-e_k\|^2$ or an exponential moving average (EMA) of assigned latents. EnCodec's `EuclideanCodebook` uses EMA decay 0.99, k-means initialisation, and replaces codes whose EMA cluster size falls below 2 (dead-code replacement) (**O**, CLM-005).
- **Codebook usage:** the fraction of entries used, and the entropy $H$ of the index distribution. **Perplexity** $2^H$ is the effective number of codes.
- **Codebook collapse:** many entries are never selected, so effective bits per index fall below $\log_2K$.

**Mechanism Explanation:**

A single large VQ is impractical at codec bitrates. SoundStream's example: at 6 kbps and 75 frames/s the budget is 80 bits per frame, so a single VQ would need $2^{80}$ entries, which the paper calls "obviously unfeasible" (**O**, CLM-001). Lesson 4.3 shows how RVQ avoids this. This lesson covers what every level of an RVQ still does.

Collapse happens because only selected codes receive updates; an entry that starts far from the data never gets chosen and never moves. Fixes:
- k-means initialisation and dead-code replacement (EnCodec, SoundStream);
- DAC's factorized codes: project the latent to a low dimension (8 or 32) for lookup, L2-normalise both latents and codes, and keep the code embedding in 1024 dimensions. DAC reports that EMA plus k-means still under-uses codebooks and that this change fixes it (**O**, CLM-010);
- removing learned codebooks altogether (FSQ, Lesson 4.5).

**Quantitative Model / Derivation:**

$$
k=\arg\min_j\|z-e_j\|_2^2,\qquad
\mathcal{L}_{VQ}=\|\mathrm{sg}(z)-e_k\|_2^2+\beta\,\|z-\mathrm{sg}(e_k)\|_2^2
$$

$$
H=-\sum_{j=1}^{K}p_j\log_2p_j,\qquad \text{perplexity}=2^{H}\le K
$$

where:

- $z\in\mathbb{R}^d$: one encoder latent frame; $e_j$: codebook entry $j$; $k$: selected index;
- $\mathrm{sg}(\cdot)$: stop-gradient; $\beta\ge0$: commitment weight (a recipe choice, not a universal constant);
- $p_j$: empirical frequency of index $j$ over a dataset; $H$: index entropy (bits); $2^H$: effective number of codes.

*Step-by-step.*

1. The first term moves only the code (the latent is frozen by $\mathrm{sg}$); EMA codebooks replace it with a running mean.
2. The second term moves only the encoder toward the frozen code.
3. With STE, the decoder's gradient with respect to the quantized vector is passed unchanged to $z$.
4. $H=\log_2K$ only when all codes are equally used; dead codes have $p_j=0$ and contribute nothing.

**Break cases:**
- a codebook with 1024 entries whose perplexity is 200 (effective 7.6 bits, not 10);
- EMA statistics reset by a checkpoint conversion;
- dead-code replacement disabled at fine-tuning time;
- comparing usage measured on training data with usage on a new language or domain.

**Worked Example (toy 2-D VQ):**
*Input.* Codebook $e_0=(0,0)$, $e_1=(1,0)$, $e_2=(0,1)$, $e_3=(3,3)$. Six latents: $(0.2,0.1)$, $(0.9,0.2)$, $(0.1,0.8)$, $(1.1,-0.1)$, $(0.6,0.5)$, $(-0.2,0.3)$.

*Steps.*
- Squared distances to the nearest code: $0.05\,(e_0)$, $0.05\,(e_1)$, $0.05\,(e_2)$, $0.02\,(e_1)$, $0.41\,(e_1)$, $0.13\,(e_0)$.
- For $(0.6,0.5)$: to $e_0$ is $0.61$, to $e_1$ is $0.16+0.25=0.41$, to $e_2$ is $0.36+0.25=0.61$, so $e_1$.
- Indices: $(0,1,2,1,1,0)$. Frequencies: $p=(2/6,3/6,1/6,0)$.
- Entropy: $H=1.459$ bits; perplexity $2^{1.459}=2.75$; usage 3 of 4 codes.
- Commitment term for $(0.6,0.5)$ with an illustrative $\beta=0.25$: $0.25\times0.41=0.1025$.

*Result.* $e_3$ is dead: it is far from all data, never selected, and never updated by EMA. Two bits are allocated per index but only 1.46 are carried.

*Interpretation and limits.* Dead-code replacement would re-seed $e_3$ at a random recent latent. Six points are a toy; real usage is measured over hours of audio, per codebook level.

**Knowledge Check:** Why does an unused codebook entry stay unused under EMA updates, and what three remedies does this module name?

**Guided Practice:** (a) A level with $K=8$ has measured frequencies $(0.4,0.3,0.2,0.1,0,0,0,0)$. Compute $H$, perplexity, effective bits, and dead codes. (b) Encode one hour of speech with a pinned codec and plot per-level perplexity.

**Feedback Contract:**
- *Expected Evidence*: (a) $H=1.846$ bits, perplexity $3.60$, effective 1.85 of 3 bits, 4 dead codes. (b) A per-level table of usage fraction and perplexity, the data slice, and the SHA.
- *Common Failure*: reporting usage on the training split only; computing entropy in nats and comparing with $\log_2K$.
- *Diagnostic Hint*: if perplexity is far below $K$, check initialisation, dead-code thresholds, and the lookup dimension before adding capacity.
- *Concept to Revisit*: Codebook usage; STE.

**Learning Outcome:** Implement VQ with STE and commitment, and measure and diagnose codebook collapse.

*(Effort: 55m instruction, 30m practice)*

### Lesson 4.3 — Residual Vector Quantization

**Engineering Question:**
How does a codec reach 80 bits per frame without a $2^{80}$-entry codebook, and where can its training silently break?

**Concepts & Definitions:**

- **Residual vector quantization (RVQ):** quantize $z$ with codebook 1, subtract the chosen code, quantize the residual with codebook 2, and so on for $Q$ levels. Decoding sums the chosen codes.
- **Per-level budget:** SoundStream splits the per-frame budget $b$ evenly: $N=2^{b/N_q}$, so $N_q=8$ at $b=80$ gives $N=1024$ (**O**, CLM-001).
- **Depth versus size:** at a fixed budget, more levels with smaller codebooks store fewer vectors.
- **Zero-gradient bug:** if the residual is formed by subtracting the STE output, later levels have no gradient path to the encoder (**O**, CLM-005; **D**, CLM-006).

**Mechanism Explanation:**

EnCodec's `ResidualVectorQuantization` (docstring: follows SoundStream Algorithm 1) implements it directly: `residual = x`; for each layer `indices = layer.encode(residual)`, `quantized = layer.decode(indices)`, `residual = residual - quantized`; decoding sums the layer outputs (**O**, CLM-005). Because each level quantizes what earlier levels missed, the first level carries coarse structure and later levels refine; dropping later levels lowers bitrate with graceful loss.

SoundStream Table II shows that at 6 kbps, $(N_q,N)=(8,1024)$, $(16,32)$, $(80,2)$ score ViSQOL 4.01, 3.98, 3.92: even 80 one-bit levels train (**O**, CLM-002). The paper's conclusion is that larger codebooks are slightly more efficient but cost memory, and RVQ scales gracefully with many small codebooks.

```mermaid
flowchart LR
    Z["z"] --> Q1["level 1: nearest e"] --> S1["r1 = z - e1"]
    S1 --> Q2["level 2: nearest e"] --> S2["r2 = r1 - e2"]
    S2 --> Q3["... level Q"]
    Q1 --> SUM["z_hat = e1 + e2 + ... + eQ"]
    Q2 --> SUM
    Q3 --> SUM
```
- Legend: z: encoder latent; e_q: code chosen at level q; r_q: residual after level q.

**Quantitative Model / Derivation:**

$$
r_0=z,\qquad k_q=\arg\min_j\|r_{q-1}-e^{(q)}_j\|,\qquad r_q=r_{q-1}-e^{(q)}_{k_q},\qquad \hat z=\sum_{q=1}^{Q}e^{(q)}_{k_q}
$$

where:

- $r_q$: residual after level $q$; $e^{(q)}_j$: entry $j$ of codebook $q$; $k_q$: index emitted at level $q$;
- $\hat z$: decoded latent; reconstruction error $z-\hat z=r_Q$.

*Step-by-step.*

1. By induction $r_Q=z-\sum_q e^{(q)}_{k_q}$, so the decoder sees exactly $z-r_Q$.
2. Storage is $Q\cdot K$ vectors versus $K^Q$ for a single joint codebook at the same bits.
3. Greedy level-by-level choice is not the jointly optimal code; a later level can only reduce what is left.

*Gradient path with STE (the issue #25 bug).* Let level 1 output $q_1=z+\mathrm{sg}(e_1-z)$, which equals $e_1$ in value.

$$
r_1=z-q_1=-\mathrm{sg}(e_1-z)\quad\Rightarrow\quad \frac{\partial r_1}{\partial z}=I-I=0
$$

where $I$ is the identity Jacobian.

1. $\partial q_1/\partial z=I$ because the stop-gradient term contributes 0.
2. So $r_1$ is a constant to autograd; level 2's commitment loss on $r_1$ cannot reach the encoder.
3. The decoder still gets $\partial\hat z/\partial z=I$ through $q_1$, so training runs and the bug is invisible in the main loss.
4. Fix: subtract a detached value, $r_1=z-\mathrm{sg}(q_1)$, giving $\partial r_1/\partial z=I$ (**D**, CLM-006).

At the pinned SHA, EnCodec's `VectorQuantization.forward` warns: "When using RVQ in training model, first check .../issues/25 . The bug wasn't fixed here for reproducibility." The issue links a vector-quantize-pytorch commit that changes `residual = residual - quantized` to `residual - quantized.detach()` (**O**, CLM-005).

**Break cases:**
- copying EnCodec's RVQ into a training loop without the detach fix;
- decoding with fewer levels than the model was trained to tolerate (no quantizer dropout, Lesson 4.4);
- swapping codebook order between export and import;
- assuming level 1 of an acoustic RVQ carries phonetic content (Lesson 4.6).

**Worked Example (RVQ on a scalar):**
*Input.* $x=0.83$; codebooks $C_1=\{0,0.5,1.0\}$, $C_2=\{-0.25,0,0.25\}$, $C_3=\{-0.1,0,0.1\}$.

*Steps.*
- Level 1: nearest to 0.83 is 1.0; residual $-0.17$.
- Level 2: nearest to $-0.17$ is $-0.25$ (distance 0.08, versus 0.17 for 0); residual $0.08$.
- Level 3: nearest to 0.08 is 0.1; residual $-0.02$.
- Reconstructions after 1, 2, 3 levels: $1.0$, $0.75$, $0.85$; absolute errors $0.17$, $0.08$, $0.02$.

*Result.* Indices $(2,0,2)$; each level shrinks the error.

**Worked Example 2 (budget and storage at 6 kbps):**
- Budget: $6000/75=80$ bits per frame.
- One VQ: $2^{80}=1.209\times10^{24}$ entries.
- $(8,1024)$: $8\times10=80$ bits, $8\times1024=8{,}192$ stored vectors.
- $(16,32)$: $16\times5=80$ bits, 512 vectors. $(80,2)$: 80 bits, 160 vectors (**D**, CLM-029).

*Interpretation and limits.* Storage falls by orders of magnitude while Table II's ViSQOL moves by 0.09; the quality cost is author-reported on one metric.

**Knowledge Check:** Why does the issue #25 bug not show up as a training crash or as an obviously worse main reconstruction loss?

**Guided Practice:** (a) Quantize $x=0.37$ with the same three codebooks; give indices, reconstructions, and errors. (b) Give the bits and stored vectors for $(40,4)$ at 80 bits. (c) Implement RVQ in PyTorch twice (with and without `detach` on the subtracted term) and print `r1.grad_fn` and the encoder gradient norm from level-2 commitment.

**Feedback Contract:**
- *Expected Evidence*: (a) Level 1: 0.5 (residual $-0.13$); level 2: $-0.25$ (distance 0.12 vs 0.13; residual $0.12$); level 3: 0.1 (residual $0.02$). Reconstructions $0.5, 0.25, 0.35$; errors $0.13, 0.12, 0.02$. Indices $(1,0,2)$. Level 2 barely helps: greedy choice is not optimal. (b) $40\times2=80$ bits, 160 vectors. (c) Zero encoder gradient from level-2 commitment without detach; nonzero with it.
- *Common Failure*: assuming every added level reduces error substantially; treating the STE output as a plain tensor.
- *Diagnostic Hint*: inspect gradient norms per level, not just the total loss.
- *Concept to Revisit*: STE; residual recursion.

**Learning Outcome:** Implement RVQ, compute its storage and bit budget, and find and fix the zero-gradient bug.

*(Effort: 55m instruction, 30m practice)*

### Lesson 4.4 — Bitrate Scalability: Quantizer Dropout and Entropy Coding

**Engineering Question:**
How does one codec serve several bitrates, and which "bitrate" should a capacity plan or a language model budget use?

**Concepts & Definitions:**

- **Quantizer dropout:** during training, use only the first $n_q\le Q$ levels for some examples so the decoder learns to work with truncated codes.
  - SoundStream samples $n_q$ uniformly in $[1,N_q]$ per example, giving one model for 3–18 kbps (**O**, CLM-001).
  - DAC applies dropout to a fraction $p$ of each batch; it reports that dropout on every example degrades full-bandwidth reconstruction and that $p=0.5$ is a good compromise (**O**, CLM-011).
- **Bandwidth-to-levels rule:** EnCodec maps a requested bandwidth to $n_q=\max(1,\lfloor B_{req}\cdot1000/(\log_2K\cdot r)\rfloor)$ (**O**, CLM-004).
- **Entropy coding:** a model of index probabilities plus an arithmetic coder transmits fewer bits than $\log_2K$ per index on average. EnCodec trains a small Transformer LM over codes for this (**O**, CLM-007).

**Mechanism Explanation:**

DAC's `ResidualVectorQuantize.forward` at the pinned SHA, in training mode:
1. `n_quantizers = ones(B) * n_codebooks + 1` (all levels for everyone);
2. `dropout = randint(1, n_codebooks + 1, (B,))`;
3. `n_dropout = int(B * quantizer_dropout)`; the first `n_dropout` examples get `dropout` levels;
4. a per-example mask zeroes the contribution of levels at or beyond each example's count.

The model default is `quantizer_dropout=False`, `conf/base.yml` sets `1.0`, and `conf/final/44khz.yml` sets `0.5` (**O**, CLM-011). The final config matches the paper's choice. Which config produced the released weights is assumed, not proven.

Entropy coding changes the transmitted bitrate but not the token stream: a codec LM still predicts fixed-alphabet indices at rate $T$. EnCodec Table 1 reports average entropy-coded bandwidths of 0.9, 1.9, 4.1, and 8.9 kbps for nominal 1.5, 3, 6, and 12 kbps (**O**, CLM-007). The 2026 ECC benchmark argues that explicit probability modelling remains underexplored in learned speech codecs and reports large BD-rate reductions from an entropy-constrained scalar codec (author-reported, abstract level) (**O**, CLM-023).

**Quantitative Model / Derivation:**

$$
n_q=\max\!\left(1,\left\lfloor\frac{1000\,B_{req}}{r\log_2K}\right\rfloor\right),\qquad B_{actual}=n_q\,r\log_2K
$$

$$
\mathbb{E}[n_q]_{\text{uniform}}=\frac{1+Q}{2},\qquad
P(n_q=Q)_{\text{DAC}}=(1-p)+\frac{p}{Q},\qquad
\mathbb{E}[n_q]_{\text{DAC}}=(1-p)\,Q+p\,\frac{1+Q}{2}
$$

where:

- $B_{req}$: requested bandwidth (kbps); $B_{actual}$: delivered nominal bitrate (bps);
- $Q$: total levels; $p$: DAC dropout fraction of the batch;
- the uniform case is SoundStream's per-example sampling over $\{1,\dots,Q\}$.

*Step-by-step.*

1. EnCodec floors: a request between supported points silently delivers fewer levels.
2. Under uniform sampling every level count is equally likely, so full-bitrate examples are only $1/Q$ of training.
3. Under DAC's rule, a fraction $1-p$ always gets all levels, and the dropped fraction still hits $Q$ with probability $1/Q$.
4. DAC's `int(B * p)` floors per batch, so with small batches the realised fraction differs from $p$.

**Break cases:**
- requesting 5 kbps from EnCodec 24 kHz and getting 4.5 kbps;
- budgeting LM tokens from an entropy-coded bitrate;
- fine-tuning a codec with dropout disabled and then serving truncated codes;
- a batch of 1 with $p=0.5$: `int(0.5)=0`, so dropout never fires.

**Worked Example (EnCodec bandwidths and DAC dropout):**
*Input.* EnCodec 24 kHz: $r=75$, $\log_2K=10$, so 750 bps per level.

*Steps.*
- 1.5, 3, 6, 12, 24 kbps give $n_q=2,4,8,16,32$.
- A 5 kbps request: $\lfloor5000/750\rfloor=6$ levels, $B_{actual}=4{,}500$ bps.
- Entropy coding (Table 1): $0.9/1.5=0.60$ (40% fewer bits), $4.1/6=0.683$, $8.9/12=0.742$.
- SoundStream with $Q=8$: $\mathbb{E}[n_q]=4.5$; full-bitrate examples $1/8$.
- DAC with $Q=9$, $p=0.5$, batch 12: `n_dropout = 6`; $P(n_q=9)=0.5+0.5/9=0.556$; $\mathbb{E}[n_q]=0.5\cdot9+0.5\cdot5=7.0$.

*Result.* DAC's rule spends more than half of training at full bitrate; SoundStream's spends one eighth. This is the mechanism DAC's authors give for the full-bandwidth quality they report at $p=0.5$; the attribution is theirs, not an ablation run here.

*Interpretation and limits.* Entropy-coded savings are averages over the authors' content and vary per utterance; LM token budgets do not change.

**Knowledge Check:** A product team says "the codec runs at 0.9 kbps, so the TTS LM handles 0.9 kbps of tokens." What is wrong?

**Guided Practice:** (a) EnCodec 24 kHz, request 10 kbps: $n_q$ and $B_{actual}$. (b) DAC with $p=0.25$, batch 16: `n_dropout`, $P(n_q=9)$. (c) With a pretrained bitrate-scalable codec, decode the same file with 1..Q levels and plot a log-mel distance per level.

**Feedback Contract:**
- *Expected Evidence*: (a) $n_q=\lfloor10000/750\rfloor=13$, $B_{actual}=9{,}750$ bps. (b) `n_dropout = 4`; $P=0.75+0.25/9=0.778$. (c) A monotone curve per content type with $r$, $Q$, $K$ stated and the SHA recorded.
- *Common Failure*: confusing transmitted and token rates; assuming dropout fraction $p$ is exact per batch.
- *Diagnostic Hint*: print `n_q` after setting a bandwidth, and the shape of the code tensor.
- *Concept to Revisit*: Three rates (§03).

**Learning Outcome:** Design and audit bitrate-scalable training and keep nominal, transmitted, and token rates separate.

*(Effort: 50m instruction, 30m practice)*

### Lesson 4.5 — Finite Scalar Quantization

**Engineering Question:**
Can a codec get discrete tokens without learning a codebook at all, and what does that change?

**Concepts & Definitions:**

- **Finite scalar quantization (FSQ):** project the latent to a few dimensions (typically under 10), bound each dimension, and round it to $L_i$ integer levels; gradients use STE (**O**, CLM-012).
- **Implicit codebook:** the product of level sets, size $\prod_iL_i$. Nothing is learned in it, so there are no dead entries, no commitment loss, no reseeding.
- **Level sets:** the FSQ paper's Table 1 suggests $[8,6,5]$, $[8,5,5,5]$, $[7,5,5,5,5]$, $[8,8,8,6,5]$, $[8,8,8,5,5,5]$ for roughly $2^8$ to $2^{16}$ codes, with heuristic $L_i\ge5$; the authors report about 100% codebook usage (**O**, CLM-012).
- **Mixed-radix index:** the token is $\sum_id_i\prod_{j<i}L_j$ for level digits $d_i\in\{0,\dots,L_i-1\}$.

**Mechanism Explanation:**

The paper's bound for odd $L$ is $z\mapsto\lfloor L/2\rfloor\tanh(z)$ then round. The third-party lucidrains implementation at the pinned SHA handles even $L$ with an offset: `half_l = (L - 1) * (1 + eps) / 2`, `offset = 0.5` for even $L$, `shift = atanh(offset / half_l)`, `bounded = tanh(z + shift) * half_l - offset`, then `round_ste`. `codebook_size = prod(levels)` and the basis is `cumprod([1] + levels[:-1])` (**O**, CLM-012).

In audio, FSQ appears in NVIDIA's LFSC (1.89 kbps, 21.5 frames/s) and in Stable Codec (Transformer codec, FSQ bottleneck, 400 or 700 bps) (author-reported, abstract level) (**O**, CLM-020). RVQ is still common; FSQ is a recipe choice, not a universal replacement.

**Quantitative Model / Derivation:**

$$
\hat z_i=\operatorname{round}\big(f_{L_i}(z_i)\big),\qquad |C|=\prod_{i=1}^{d}L_i,\qquad
\text{index}=\sum_{i=1}^{d}d_i\prod_{j<i}L_j
$$

where:

- $z_i$: dimension $i$ of the projected latent; $f_{L_i}$: bounding function mapping to the range of $L_i$ levels;
- $d_i=\hat z_i+\lfloor L_i/2\rfloor$: digit in $\{0,\dots,L_i-1\}$ (centred levels shifted to non-negative);
- $|C|$: implicit codebook size; bits per frame $\log_2|C|$ (not an integer in general).

*Step-by-step.*

1. Bounding guarantees $\hat z_i$ lands in exactly $L_i$ values.
2. Rounding has zero derivative almost everywhere; STE passes the gradient through.
3. The basis for $[8,5,5,5]$ is $[1,8,40,200]$; the first dimension is least significant.
4. Because every level combination is a valid code and nearby latents map to nearby grid points, usage stays high without auxiliary losses.

**Break cases:**
- assuming $[8,5,5,5]$ is exactly 10 bits (it is 1,000 codes, 9.97 bits);
- decoding indices with a different basis order;
- mixing the paper's bound with an implementation's even-$L$ offset when porting checkpoints;
- choosing very small $L_i$ (2 or 3) against the paper's heuristic.

**Worked Example (FSQ with $[8,5,5,5]$):**
*Input.* $z=(0.3,-0.8,0.1,2.0)$, lucidrains bound with $\epsilon=10^{-3}$.

*Steps.*
- $L=8$ (even): $half\_l=3.5035$, offset 0.5; bounded $=0.960$, rounded $1$, digit $1+4=5$.
- $L=5$: bounded values $-1.329$, $0.200$, $1.930$; rounded $-1, 0, 2$; digits $1, 2, 4$.
- Index: $5\cdot1+1\cdot8+2\cdot40+4\cdot200=893$.
- Codebook size: $8\cdot5\cdot5\cdot5=1000$; $\log_21000=9.966$ bits.

*Result.* Token 893 of 1,000 (**D**, CLM-013).

*Interpretation and limits.* A 75 Hz codec with four such FSQ groups would carry $75\times4\times9.966=2{,}990$ bps nominal; packing needs 10 bits per index unless entropy-coded.

**Knowledge Check:** Which three pieces of VQ training machinery does FSQ remove, and what does it give up in exchange?

**Guided Practice:** (a) Give $|C|$, bits, and the basis for $[7,5,5,5,5]$, then the index of digits $(6,0,4,1,2)$. (b) Decode index 859 under $[8,5,5,5]$ back to digits. (c) Swap the RVQ of LAB B's toy codec for FSQ at matched bits and compare usage.

**Feedback Contract:**
- *Expected Evidence*: (a) $|C|=4{,}375$, 12.10 bits, basis $[1,7,35,175,875]$; index $6+0+140+175+1750=2{,}071$. (b) $859=3+2\cdot8+1\cdot40+4\cdot200$, digits $(3,2,1,4)$. (c) Usage near 100% for FSQ; VQ usage reported per level.
- *Common Failure*: treating index order as the paper's when the implementation reverses it.
- *Diagnostic Hint*: round-trip `codes_to_indices` and `indices_to_codes` on random digits.
- *Concept to Revisit*: Implicit codebook; mixed radix.

**Learning Outcome:** Implement FSQ, compute its codebook size and indices, and argue when it is preferable to learned VQ.

*(Effort: 45m instruction, 25m practice)*

### Lesson 4.6 — Semantic versus Acoustic Tokens

**Engineering Question:**
Which codec levels carry what is said and which carry how it sounds, and how do you verify that claim?

**Concepts & Definitions:**

- **Acoustic tokens:** codes of a reconstruction-trained codec (EnCodec, DAC). They preserve timbre and detail but were not designed to make linguistic content easy to model.
- **Semantic tokens:** discretized self-supervised features (HuBERT, WavLM) that capture phonetic content and discard much speaker and channel detail.
- **Semantic distillation:** train a codec level to predict a teacher's features. SpeechTokenizer (arXiv comment: ICLR 2024) distils HuBERT into the first RVQ layer so later layers carry the residual paralinguistic information (**O**, CLM-018).
- **Split RVQ (Mimi):** a plain VQ receives WavLM distillation; a 7-level RVQ runs in parallel on the same latent; their outputs are summed (**O**, CLM-014).
- **ABX error:** a phonetic discriminability test on token sequences; lower is better.

**Mechanism Explanation:**

Moshi's argument: if semantic distillation targets the first level of a single RVQ, the residual for later levels is defined by that semantic code, so "the latter needs to trade audio quality for phonetic discriminability." Split RVQ removes the coupling by quantizing in parallel (**O**, CLM-014). In code at the pinned SHA: `SplitResidualVectorQuantizer(n_q_semantic=1)` builds `rvq_first` (no quantizer dropout) and `rvq_rest`, and returns `semantic_result.x + acoustic_result.x` (**O**, CLM-016).

WavLM runs at 50 Hz with 1024-d features; Mimi average-pools with stride 4 and kernel 8 to reach 12.5 Hz. The paper notes the pooling must be non-causal even though Mimi itself is causal; the teacher is only used in training (**O**, CLM-014).

X-Codec takes another route: inject semantic features before RVQ and add a semantic reconstruction loss after it, reporting lower TTS WER than acoustic-only codecs (abstract level) (**O**, CLM-018).

```mermaid
flowchart LR
    Z["latent (12.5 Hz)"] --> VQ1["plain VQ (semantic)<br/>distil WavLM"]
    Z --> RVQ7["7-level RVQ (acoustic)"]
    VQ1 --> S["sum"]
    RVQ7 --> S
    S --> DEC["decoder"]
```
- Legend: both branches see the same latent; the acoustic RVQ does not quantize the semantic residual.

**Quantitative Model / Derivation:**

Author-reported Moshi numbers (**O**, CLM-015):
- Split RVQ: MUSHRA $57.8\to64.0$ ($+6.2$), ABX error $6.5\%\to8.1\%$ ($+1.6$ points).
- Adversarial-only training: MUSHRA 81.0 versus 58.8 for the non-adversarial variant, while its VisQOL is only 1.84. The authors conclude VisQOL correlates poorly with perceived quality and rely on MUSHRA.

Bit split for Mimi at 12.5 Hz with 11-bit codebooks:

$$
B_{sem}=r\log_2K=12.5\times11=137.5\ \text{bps},\qquad B_{ac}=7\,r\log_2K=962.5\ \text{bps}
$$

where $B_{sem}$ is the semantic level's nominal rate and $B_{ac}$ the acoustic levels' rate; together 1,100 bps.

*Step-by-step.* One-eighth of the bits carry the distilled content stream; a language model that predicts only level 1 first (Speech Module 10, Speech Module 13) is predicting 137.5 bps of mostly linguistic information.

**Break cases:**
- assuming level 1 of an acoustic codec (EnCodec) is semantic;
- selecting a codec variant by one objective metric (VisQOL) that disagrees with listeners;
- probing tokens with a high-capacity probe and attributing its skill to the tokens;
- evaluating only reconstruction when the use case is ASR, speaker ID, or LM generation. Codec-SUPERB proposes application-level plus signal-level evaluation for exactly this reason (**O**, CLM-030).

**Worked Example (what the split buys):**
*Input.* Moshi's reported ablation and Mimi's contract.

*Steps.*
- Without split: better ABX (6.5%) but MUSHRA 57.8.
- With split: MUSHRA 64.0 at ABX 8.1%. Trade: $+6.2$ MUSHRA for $+1.6$ ABX points.
- WavLM pooling window: kernel $8/50=0.16$ s, hop $4/50=0.08$ s = one Mimi frame.
- Semantic-only decode budget: 137.5 bps, 12.5 tokens/s.

*Result.* The split reduces the conflict but does not remove it; the choice depends on whether the downstream task values phonetic discriminability or listening quality.

*Interpretation and limits.* One evaluation set, author-reported, and PDF extraction lost Table 3's configuration checkmarks; only numbers stated in prose and Table 4 rows are used. Whether level 1 of SpeechTokenizer or Mimi beats later levels on a phone probe in your data is a hypothesis to test (**H**, CLM-026). BiMTokenizer (Sec. 3.3, Table 1, author-reported) makes the same choice as SpeechTokenizer inside one residual stack: $Q=5$ Residual Spherical Leech Quantization levels at 12.5 Hz, level 1 trained with a semantic distillation loss and levels 2–5 as the acoustic residual chain. Its codebook has 196,560 entries (the number of minimal vectors of the Leech lattice), so $\log_2K=17.58$ bits and $B=12.5\times5\times17.58\approx1{,}099$ bps, the reported ~1.10 kbps (**O**, CLM-023). Because level 1 feeds the residual of levels 2–5, Moshi's coupling argument applies to it; whether its first level trades away acoustic quality is untested here.

**Knowledge Check:** Why does distilling into the first level of a single RVQ constrain the acoustic levels, and how does summing parallel quantizers change that?

**Guided Practice:** (a) Compute nominal bitrate and tokens/s for Mimi with the semantic level plus 3 acoustic levels. (b) Train linear phone probes on each level of a pinned SpeechTokenizer or Mimi checkpoint and report accuracy with intervals. (c) Resynthesize with 1, 2, 4, 8 levels; report WER and speaker-embedding cosine.

**Feedback Contract:**
- *Expected Evidence*: (a) $12.5\times4\times11=550$ bps, 50 tokens/s. (b) Per-level accuracy table, probe capacity fixed, data slice and SHA. (c) A two-metric curve showing which degrades first.
- *Common Failure*: calling any first level "semantic"; reporting one metric.
- *Diagnostic Hint*: compare the same probe on random codes to establish a floor.
- *Concept to Revisit*: Split RVQ; metric validity.

**Learning Outcome:** Explain and test the semantic/acoustic division of codec levels with probes and more than one quality metric.

*(Effort: 60m instruction, 35m practice)*

### Lesson 4.7 — Frame Rate, Sequence Length, and Streaming

**Engineering Question:**
How low can the frame rate go for a speech LM, what breaks when it does, and what breaks when you encode in chunks or streams?

**Concepts & Definitions:**

- **Sequential steps:** the number of positions an autoregressive model generates one after another. For a flat sequence it is $rQ\cdot$duration; for frame-level models with a per-frame depth model or delay pattern it is about $r\cdot$duration plus offsets (Speech Module 10).
- **Bits per frame:** $B/r$. Lower $r$ at the same $B$ means each frame must carry more information.
- **Training crop:** codec training uses random fixed-length crops of $T_{clip}$ seconds, giving $K_{clip}=\lfloor T_{clip}\,r\rfloor$ frames per example. DAC's configs set `train/AudioDataset.duration: 0.38` (**O**, CLM-011).
- **Algorithmic latency floor:** a causal codec cannot emit a frame until $1/r$ seconds of audio arrive: 13.3 ms for SoundStream (Table III also shows 7.5/13/26 ms for other strides (**O**, CLM-002)), 80 ms for Mimi.
- **Chunked inference:** encoding a long file in windows; **streaming state:** buffers carried between calls of a causal model.

**Mechanism Explanation:**

Moshi's sequence argument: 8 codebooks at 12.5 Hz is 100 steps per second if flattened; 5 minutes is 30,000 steps, against about 3–4 text tokens per second for speech (**O**, CLM-014). Lowering $r$ is therefore the main lever on LM cost.

Frontier tokenizers (abstract-level, author-reported):
- single codebook: WavTokenizer (arXiv comment: ICLR 2025) at 40 or 75 tokens per second for 24 kHz; TaDiCodec at 6.25 Hz and 0.0875 kbps with a text-aware diffusion decoder; FocalCodec (arXiv comment: NeurIPS 2025) with a single binary codebook at 0.16–0.65 kbps; Llasa with a single-layer VQ codec and one Transformer (**O**, CLM-019);
- multi-level, very low rate: U-Codec at 5 Hz moving LLM TTS from 3-layer RVQ at 50 Hz to 32-layer RVQ at 5 Hz with about 3x faster inference; FlexiCodec (arXiv comment: ICLR 2026) with dynamic frame rates controllable between 3 and 12.5 Hz; LFSC at 21.5 frames/s (**O**, CLM-020);
- streaming: ZipCodec at 6.25 Hz, 0.80 kbps, 160 ms theoretical latency, 842M parameters (**O**, CLM-023).

TaDiCodec's decoder is conditioned on text, so its bitrate is not comparable with a text-free codec: the token contract must name decoder side information.

**The low-rate cliff is partly a recipe artifact.** Gichamba et al. (arXiv comment: accepted at Interspeech 2026) reproduce a quality cliff at 6.25 Hz and find that a fixed $T_{clip}=0.38$ s (following DAC) leaves $K_{clip}=2$ frames per crop at 6.25 Hz versus 19 at 50 Hz, starving the decoder of inter-token context; corrected, WER degrades smoothly down to 3.1 and 1.6 Hz (**O**, CLM-021). This changes the CURRENT DEFAULT: a low-frame-rate failure is not evidence of a fundamental floor until crop length is controlled.

**Chunking and streaming break code identity.** DAC's `CodecMixin.compress` encodes long inputs in windows (`win_duration` default 1.0 s) with convolution padding disabled. Open issue #39 reports that concatenated chunk codes differ from whole-file codes, about 5 ms of audio repeats per boundary, and codes cannot be indexed by timestamp × 86 Hz (**O**, CLM-024). In Moshi's MLX port at the pinned SHA, `SeanetResnetBlock.reset_state()` resets its convolutions but not the `StreamingAdd` buffers that `StreamingAdd.step` carries between calls, matching open issue #407, a user report (no maintainer reply) that multi-call `decode_step` breaks (**O**, CLM-024). The bug is specific to the MLX port: the PyTorch `SEANetResnetBlock.forward` at the same SHA returns a plain `u + v` with no `StreamingAdd` buffer, and its streaming state lives in `StreamingConv1d`, cleared by `reset_streaming` (**O**, CLM-024). Moshi issue #381 reports Mimi losing content above about 5–6 kHz; the only maintainer reply is a stated guess (Mimi was trained mostly on English speech, whose energy lies mostly below 5 kHz), not a confirmed cause (TODO_VERIFY, CLM-028).

**Quantitative Model / Derivation:**

$$
S_{flat}=r\,Q\,D,\qquad S_{frame}\approx r\,D,\qquad b_{frame}=\frac{B}{r},\qquad K_{clip}=\lfloor T_{clip}\,r\rfloor,\qquad \tau_{min}=\frac{1}{r}
$$

where:

- $D$: audio duration (s); $S_{flat}$: steps if all levels are flattened; $S_{frame}$: steps if each frame's levels come from one step (plus small delay offsets);
- $b_{frame}$: bits per frame; $K_{clip}$: frames per training crop; $\tau_{min}$: frame-latency floor (s) of a causal codec.

*Step-by-step.*

1. Halving $r$ halves $S_{frame}$ and doubles the information each frame must carry.
2. $K_{clip}$ falls linearly with $r$; to keep the decoder's training context, $T_{clip}$ must grow as $1/r$, raising per-example cost (**D**, CLM-022).
3. $\tau_{min}$ grows as $1/r$: a 6.25 Hz causal codec cannot beat 160 ms; ZipCodec's 160 ms latency is exactly one frame.
4. Whether wall-clock time tracks $S_{frame}$ or total tokens depends on the per-frame depth model; this is a hypothesis to measure (**H**, CLM-027).

**Break cases:**
- declaring a frame-rate floor from a model trained with 0.38 s crops;
- comparing TaDiCodec's 0.0875 kbps with a codec whose decoder gets no text;
- training an LM on codes extracted with chunked encoding and evaluating on whole-file codes;
- reusing a streaming codec object across utterances without resetting all state;
- mapping timestamps to indices with a rounded frame rate.

**Worked Example (sequence, bits, context, latency):**
*Steps.*
- Mimi, 5 min: $300\times12.5=3{,}750$ frames; flattened $3{,}750\times8=30{,}000$ tokens (**D**, CLM-017).
- U-Codec versus a 50 Hz baseline: $5\times32=160$ tokens/s versus $50\times3=150$ tokens/s; frames per second 5 versus 50 (10x fewer frame steps at similar token count).
- Bits per frame: TaDiCodec $87.5/6.25=14$ (equivalent to one $2^{14}$-entry index; the actual codebook size was not read); ZipCodec $800/6.25=128$; LFSC $1890/21.5=87.9$; Mimi $1100/12.5=88$.
- Crop context with $T_{clip}=0.38$ s: $\lfloor0.38\times86.1328\rfloor=32$, $\lfloor0.38\times50\rfloor=19$, $\lfloor0.38\times12.5\rfloor=4$, $\lfloor0.38\times6.25\rfloor=2$.
- Keeping $K_{clip}=19$ at 6.25 Hz needs $T_{clip}\ge19/6.25=3.04$ s, $8\times$ the default crop (**D**, CLM-022).
- Latency floors: Mimi 80 ms; 6.25 Hz 160 ms.
- DAC chunking of a 10 s file with 1 s windows: 9 boundaries; at the reported ~5 ms each, about 45 ms of repeated audio.

*Result.* Low frame rates buy LM steps but cost per-frame bits, crop length, and latency; part of the reported quality loss was the crop, not the rate.

*Interpretation and limits.* Bits per frame from a headline bitrate assume fixed-rate coding; dynamic frame rates (FlexiCodec) make $r$ an average.

**Knowledge Check:** A team finds their 6.25 Hz codec unintelligible and concludes 12.5 Hz is the floor. Which training-recipe quantity must they report before that conclusion is credible?

**Guided Practice:** (a) Give the crop length needed for $K_{clip}=19$ at 3.1 Hz. (b) Give frames and flattened tokens for 30 s of Mimi audio and frames for 60 s at FlexiCodec's 3 Hz. (c) Encode a 30 s file whole and in 1 s chunks with pinned DAC; report index mismatch rate by distance to the nearest boundary.

**Feedback Contract:**
- *Expected Evidence*: (a) $19/3.1=6.13$ s. (b) Mimi 375 frames, 3,000 tokens; FlexiCodec 180 frames at 3 Hz. (c) A mismatch-by-position plot per codebook level, window length stated, SHA recorded (tests **H**, CLM-025).
- *Common Failure*: reporting mismatch as one global percentage; ignoring padding mode.
- *Diagnostic Hint*: align by sample offset, not by rounded frame rate.
- *Concept to Revisit*: Training crop; streaming state.

**Learning Outcome:** Choose a frame rate from steps, bits per frame, crop context, and latency, and detect chunking and streaming artifacts.

*(Effort: 75m instruction, 35m practice)*

## 05 Literature & Production Source Map

**REFERENCE / BASELINE**

- [Neural Discrete Representation Learning (VQ-VAE)](https://arxiv.org/abs/1711.00937) — van den Oord et al. (2017). Origin of codebook, STE, and commitment loss (background for Lesson 4.2; not separately registered).
- [SoundStream](https://arxiv.org/abs/2107.03312) — Zeghidour et al., IEEE/ACM Transactions on Audio, Speech, and Language Processing 30:495–507, 2022 (DOI 10.1109/TASLP.2021.3129994; arXiv v1 July 2021). Reading pointers: §III-A strides; §III-C RVQ, Algorithm 1, quantizer dropout; Tables II–III (CLM-001, CLM-002).
- [High Fidelity Neural Audio Compression (EnCodec)](https://arxiv.org/abs/2210.13438) — Défossez et al., Transactions on Machine Learning Research (TMLR), 2023 (arXiv October 2022). Reading pointers: §3.1–3.3, Table 1 (CLM-003, CLM-007).
- [High-Fidelity Audio Compression with Improved RVQGAN (DAC)](https://arxiv.org/abs/2306.06546) — Kumar et al. (arXiv comment: NeurIPS 2023 spotlight). Reading pointers: Table 1; §3.2 factorized codes; §3.3 quantizer dropout; broader impact (CLM-008, CLM-010, CLM-011).
- [Finite Scalar Quantization](https://arxiv.org/abs/2309.15505) — Mentzer et al., ICLR 2024 (arXiv September 2023). Reading pointers: §3.1–3.2, Table 1 (CLM-012).

**CURRENT DEFAULT** (the module's recommended baseline, derived from CLM-004, CLM-009, CLM-014, CLM-021, CLM-024; not a survey of industry adoption): a pinned codec manifest (SHA, $f_s$, $r$, $Q$, $K$, quantizer type, causal flag, side information, chunking policy); bitrate and token rate recomputed from code; RVQ with factorized/L2 lookup and dropout fraction $p\approx0.5$, or FSQ; for speech LMs, a low-frame-rate codec with a distilled semantic level (Mimi-style 12.5 Hz is the best-documented open option in this module's evidence); low-rate failures checked against training crop length; chunk/stream parity tests before extracting LM training data.

**WORKLOAD-DEPENDENT:** sample rate and domain (speech vs music vs general audio); RVQ vs FSQ vs lattice quantizers; number of levels served; entropy coding for transmission; semantic teacher and split vs single RVQ; frame rate (3–25 Hz for speech LMs, 50–86 Hz for high-fidelity general audio); causal vs non-causal.

**SEMANTIC / ACOUSTIC TOKENS**

- [SpeechTokenizer](https://arxiv.org/abs/2308.16692) — Zhang et al. (arXiv comment: ICLR 2024): HuBERT distilled into RVQ level 1 (CLM-018).
- [Codec Does Matter (X-Codec)](https://arxiv.org/abs/2408.17175) — Ye et al. (2024): semantic features before RVQ, semantic loss after (CLM-018).
- [Moshi / Mimi](https://arxiv.org/abs/2410.00037) — Défossez et al. (2024 technical report): §3.3, §3.3.2, §3.4.1, Tables 3–4 (CLM-014, CLM-015).
- [Codec-SUPERB](https://arxiv.org/abs/2402.13071) — Wu et al., Findings of ACL 2024, pp. 10330–10348 (DOI 10.18653/v1/2024.findings-acl.616): application-level codec evaluation (CLM-030).

**FRONTIER / NEWER WORK (2025–2026; author-reported; abstract-level unless noted)**

- [WavTokenizer](https://arxiv.org/abs/2408.16532) (arXiv comment: ICLR 2025): one quantizer, 40 or 75 tokens/s at 24 kHz (CLM-019).
- [Llasa](https://arxiv.org/abs/2502.04128) (Feb 2025): single-layer VQ codec + one Transformer; frame rate not stated in the abstract (CLM-019).
- [FocalCodec](https://arxiv.org/abs/2502.04465) (arXiv comment: NeurIPS 2025): single binary codebook, 0.16–0.65 kbps (CLM-019).
- [TaDiCodec](https://arxiv.org/abs/2508.16790) (Aug 2025): 6.25 Hz, 0.0875 kbps, single-layer codebook, text-aware diffusion decoder (CLM-019). Changes Lesson 4.7: the contract must name decoder side information.
- [LFSC](https://arxiv.org/abs/2409.12117) (2024) and [Stable Codec](https://arxiv.org/abs/2411.19842) (2024): FSQ codecs at 1.89 kbps / 21.5 fps and 400–700 bps (CLM-020). Changes Lesson 4.5: FSQ is in production-grade speech codecs.
- [U-Codec](https://arxiv.org/abs/2510.16718) (Oct 2025; PDF read): 5 Hz, 32-level RVQ (CLM-020).
- [FlexiCodec](https://arxiv.org/abs/2510.00981) (arXiv comment: ICLR 2026): dynamic 3–12.5 Hz (CLM-020).
- [Probing Low Frame Rate Degradation](https://arxiv.org/abs/2606.16969) (arXiv comment: Interspeech 2026; PDF read): the 6.25 Hz cliff is a crop-length artifact (CLM-021). Changes Lesson 4.7's CURRENT DEFAULT.
- [ZipCodec](https://arxiv.org/abs/2609.11642) (Sep 2026; PDF read): streaming 6.25 Hz, 0.80 kbps, 160 ms (CLM-023).
- [BiMTokenizer](https://arxiv.org/abs/2609.00562) (arXiv comment: EMNLP 2026 Main): single-tower, ~1.1 kbps, 5 Residual Spherical Leech Quantization levels at 12.5 Hz with a 196,560-entry codebook; level 1 semantic-distilled, levels 2–5 acoustic (Sec. 3.3, Table 1 read) (CLM-023). Changes Lesson 4.6: first-level distillation is still used at ~1 kbps.
- [ECC rate-distortion benchmark](https://arxiv.org/abs/2606.11631) (Jun 2026): entropy-constrained scalar codec; BD-rate reductions author-reported (CLM-023). Changes Lesson 4.4: entropy modelling is an active lever again.

**LEGACY / INSUFFICIENT:** quoting bitrate without $Q$, $K$, and exact $r$; assuming 10-bit codebooks; selecting codecs by one signal metric; treating an acoustic codec's first level as semantic; copying EnCodec's RVQ training path without the detach fix; inferring a frame-rate floor without controlling crop length; extracting LM data with unchecked chunking.

**PRODUCTION SOURCE TRACE** (static reading 2026-11-29/30; nothing executed)

- `facebookresearch/encodec@0e2d0aed29362c8e8f52494baf3e6f99056b214f` (main, 2023-06-20):
  - `encodec/model.py`: `EncodecModel.__init__` (`frame_rate`, `bits_per_codebook`), `_get_model`, `encodec_model_24khz`; `segment`/`overlap=0.01` for overlap-add (CLM-004).
  - `encodec/quantization/vq.py`: `get_bandwidth_per_quantizer`, `get_num_quantizers_for_bandwidth` (CLM-004).
  - `encodec/quantization/core_vq.py`: `EuclideanCodebook` (EMA 0.99, dead-code threshold 2, k-means), `VectorQuantization.forward` (STE + issue #25 warning), `ResidualVectorQuantization.forward/encode/decode` (CLM-005).
- `descriptinc/descript-audio-codec@c7cfc5d2647e26471dc394f95846a0830e7bec34` (main, 2023-07-20):
  - `dac/model/dac.py`: `DAC.__init__` defaults (CLM-011); `dac/nn/quantize.py`: `VectorQuantize`, `ResidualVectorQuantize.forward` (CLM-010, CLM-011).
  - `conf/base.yml` (`quantizer_dropout: 1.0`), `conf/final/44khz.yml` (`0.5`), both `train/AudioDataset.duration: 0.38` (CLM-011).
  - `dac/model/base.py`: `CodecMixin.compress` windowed encoding (CLM-024).
- `kyutai-labs/moshi@e6a55d2722a65870ef52a6c9f6ecfc0e90f38362` (main, 2026-05-16):
  - `moshi/moshi/models/loaders.py`: `SAMPLE_RATE`, `FRAME_RATE`, `_seanet_kwargs`, `_quantizer_kwargs`, `get_mimi`; `moshi/moshi/models/compression.py`: `MimiModel.__init__`; `moshi/moshi/quantization/vq.py`: `SplitResidualVectorQuantizer` (CLM-016).
  - `moshi_mlx/moshi_mlx/modules/seanet.py`: `SeanetResnetBlock.reset_state`, `StreamingAdd.step` (CLM-024); contrast `moshi/moshi/modules/seanet.py`: `SEANetResnetBlock.forward` (plain `u + v`, no `StreamingAdd`) (CLM-024).
- `lucidrains/vector-quantize-pytorch@649c7a79962a217d32d8f9ba85bfa23fbe114036` (third-party): `finite_scalar_quantization.py` `FSQ.bound`, `codes_to_indices`, `round_ste` (CLM-012); fix commit `ecf2f7c7c7701029488500b6b3d46b7c895063bf` in `residual_vq.py` (CLM-005).
- Scope: these are reference implementations at one revision; forks and later releases must be re-read.

### LAYER 2: ENGINEERING PRACTICE LAYER

## 06 Engineering Labs

All labs follow `PREDICT → BUILD → MEASURE → EXPLAIN → BREAK → IMPROVE → FALSIFY`.

### LAB A — Token Contract Audit from Pinned Code

- **Hardware:** CPU.
- **Objective:** produce a codec manifest for EnCodec 24 kHz, DAC 44.1 kHz, and Mimi from the pinned code and verify it against real code tensors.
- **Pre-Registered Hypothesis:** at least one headline number (bitrate, frame rate, or codebook count) differs from the value recomputed from code.
- **Independent Variables:** codec, requested bandwidth or served level count, input duration (1 s, 10 s, 10.003 s).
- **Dependent Variables:** $r$, $\Delta t$, $Q$, $\log_2K$, $B$, $T$, code tensor shape, padded frame count.
- **Break & Falsify:** feed a 10.003 s clip, request a bandwidth between supported points, and load Mimi with `num_codebooks=32`.
- **Alignment:** Lesson 4.1, Lesson 4.4.
- **Effort Estimate:** 3h.

### LAB B — VQ, RVQ, and FSQ from Scratch

- **Hardware:** CPU.
- **Objective:** implement VQ (gradient and EMA), RVQ (with and without the detach fix), and FSQ on a toy autoencoder over log-mel frames; measure usage and gradients.
- **Pre-Registered Hypothesis:** without the detach fix, encoder gradient from levels 2..Q commitment is exactly zero; FSQ usage exceeds VQ usage at matched bits.
- **Independent Variables:** quantizer type, levels, codebook size, lookup dimension, dead-code threshold, detach fix.
- **Dependent Variables:** per-level perplexity and dead-code count, per-level gradient norms, reconstruction error by level count.
- **Break & Falsify:** disable dead-code replacement, set lookup dimension to the full latent, initialise one codebook far from the data.
- **Alignment:** Lessons 4.2, 4.3, 4.5.
- **Effort Estimate:** 4h.

### LAB C — Bitrate Frontier and Entropy Gap

- **Hardware:** COLAB-GPU optional; CPU workable on short clips.
- **Objective:** measure quality against level count and compare nominal, empirical-entropy, and token rates.
- **Pre-Registered Hypothesis:** empirical per-level entropy is below $\log_2K$ for every level, most for late levels; quality saturates earlier for clean speech than for music.
- **Independent Variables:** levels used, content type (clean speech, noisy speech, music), codec.
- **Dependent Variables:** log-mel distance, a listening note, per-level empirical entropy, implied entropy-coded rate, tokens/s.
- **Break & Falsify:** decode with fewer levels than encoded on a codec trained without dropout (or with dropout disabled in a fine-tune).
- **Alignment:** Lesson 4.4.
- **Effort Estimate:** 4h.

### LAB D — Semantic versus Acoustic Level Probe

- **Hardware:** COLAB-GPU optional.
- **Objective:** test whether level 1 of a distilled codec is more phonetic than later levels and which levels carry speaker identity.
- **Pre-Registered Hypothesis:** (**H**, CLM-026).
- **Independent Variables:** codec (EnCodec, SpeechTokenizer or Mimi), level, number of levels used in resynthesis.
- **Dependent Variables:** linear phone-probe accuracy per level, WER and speaker-embedding cosine of resynthesis, paired bootstrap intervals; one listening panel note.
- **Break & Falsify:** run the same probe on EnCodec level 1 and on shuffled codes.
- **Alignment:** Lesson 4.6.
- **Effort Estimate:** 4h.

### LAB E — Low Frame Rate, Crops, and Chunk Parity

- **Hardware:** COLAB-GPU for the training sweep; CPU for parity checks.
- **Objective:** reproduce the crop-length effect on a small codec and measure chunked-versus-whole code parity.
- **Pre-Registered Hypothesis:** at a fixed crop of 0.38 s, a low-rate variant degrades sharply; at matched $K_{clip}$ the degradation is smoother (tests CLM-021 on your data); chunk mismatches concentrate near boundaries (**H**, CLM-025); generation time tracks frame steps (**H**, CLM-027).
- **Independent Variables:** frame rate (50, 12.5, 6.25 Hz), crop length (0.38 s vs matched $K_{clip}$), chunk window (0.5/1/2/5 s), streaming reset policy.
- **Dependent Variables:** WER and mel distance of resynthesis, mismatch rate by boundary distance, streaming multi-call output difference, AR step count and wall time.
- **Break & Falsify:** reuse a streaming decoder across utterances without full reset; map timestamps with 86 Hz instead of 86.1328 Hz.
- **Alignment:** Lesson 4.7; Incident 04.1.
- **Effort Estimate:** 4h.

**Runnable arithmetic check (CPU, synthetic; not a quality experiment):**
```python
import math

def close(a, b, tol=1e-3):
    return math.isclose(a, b, rel_tol=0, abs_tol=tol)

# Lesson 4.1: token contracts
r_dac = 44100 / 512
assert close(r_dac, 86.1328, 1e-4)
assert close(r_dac * 9 * 10, 7751.95, 0.01)
assert close(705600 / (r_dac * 90), 91.02, 0.01) and close(705600 / (86 * 90), 91.16, 0.01)
assert math.ceil(441000 / 512) == 862 and 862 * 9 == 7758
assert 24000 // 320 == 75 and 75 * 8 * 10 == 6000 and close(320 / 24000 * 1000, 13.333)
assert 8 * 6 * 5 * 4 == 960 and 24000 / 960 == 25 and 24000 / 1920 == 12.5
assert 12.5 * 8 * math.log2(2048) == 1100 and 12.5 * 8 == 100
assert 24000 * 16 == 384000 and 384000 / 6000 == 64 and close(384000 / 1100, 349.09, 0.01)
assert 48000 / 320 == 150 and math.floor(6000 / (10 * 150)) == 4
assert 12.5 * 32 * 11 == 4400 and 16000 / 320 == 50 and 50 * 12 * 10 == 6000

# Lesson 4.2: toy VQ
cb = [(0, 0), (1, 0), (0, 1), (3, 3)]
xs = [(0.2, 0.1), (0.9, 0.2), (0.1, 0.8), (1.1, -0.1), (0.6, 0.5), (-0.2, 0.3)]
d2 = lambda a, b: (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2
idx = [min(range(4), key=lambda k: d2(x, cb[k])) for x in xs]
assert idx == [0, 1, 2, 1, 1, 0]
H = lambda p: -sum(q * math.log2(q) for q in p if q > 0)
assert close(H([2 / 6, 3 / 6, 1 / 6, 0]), 1.459) and close(2 ** H([2 / 6, 3 / 6, 1 / 6]), 2.749)
assert close(0.25 * d2((0.6, 0.5), (1, 0)), 0.1025, 1e-9)
assert close(H([.4, .3, .2, .1]), 1.846) and close(2 ** H([.4, .3, .2, .1]), 3.596)

# Lesson 4.3: RVQ
def rvq(x, books):
    rec, out = 0.0, []
    for c in books:
        k = min(range(len(c)), key=lambda j: abs(x - rec - c[j]))
        rec += c[k]
        out.append((k, round(rec, 6)))
    return out
books = ([0, 0.5, 1.0], [-0.25, 0, 0.25], [-0.1, 0, 0.1])
assert rvq(0.83, books) == [(2, 1.0), (0, 0.75), (2, 0.85)]
assert rvq(0.37, books) == [(1, 0.5), (0, 0.25), (2, 0.35)]
assert 6000 / 75 == 80 and 2 ** 80 == 1208925819614629174706176
assert (8 * 10, 8 * 1024) == (80, 8192) and (16 * 5, 16 * 32) == (80, 512) and (80 * 1, 80 * 2) == (80, 160)
assert (40 * 2, 40 * 4) == (80, 160)
# STE zero-gradient: residual = x - (x + sg(e - x)); with sg frozen, d residual / dx = 0
x0, e1, h = 0.83, 1.0, 1e-6
c = e1 - x0  # stop-gradient constant
r1 = lambda x: x - (x + c)
r1_fixed = lambda x: x - (x0 + c)  # subtract detached value
assert close((r1(x0 + h) - r1(x0)) / h, 0.0, 1e-6)
assert close((r1_fixed(x0 + h) - r1_fixed(x0)) / h, 1.0, 1e-6)

# Lesson 4.4: bandwidth rule and dropout
nq = lambda bw, fr=75, bits=10: int(max(1, math.floor(bw * 1000 / (bits * fr))))
assert [nq(b) for b in (1.5, 3, 6, 12, 24)] == [2, 4, 8, 16, 32]
assert nq(5) == 6 and nq(5) * 750 == 4500 and nq(10) == 13 and nq(10) * 750 == 9750
assert close(0.9 / 1.5, 0.6) and close(4.1 / 6, 0.683) and close(8.9 / 12, 0.742)
assert (1 + 8) / 2 == 4.5
assert int(12 * 0.5) == 6 and close(0.5 + 0.5 / 9, 0.556) and 0.5 * 9 + 0.5 * 5 == 7.0
assert int(16 * 0.25) == 4 and close(0.75 + 0.25 / 9, 0.778) and int(1 * 0.5) == 0

# Lesson 4.5: FSQ
def fsq_digit(z, L, eps=1e-3):
    half_l = (L - 1) * (1 + eps) / 2
    off = 0.5 if L % 2 == 0 else 0.0
    b = math.tanh(z + math.atanh(off / half_l)) * half_l - off
    return int(round(b) + L // 2)
L = [8, 5, 5, 5]
digits = [fsq_digit(z, l) for z, l in zip([0.3, -0.8, 0.1, 2.0], L)]
assert digits == [5, 1, 2, 4]
basis = [1, 8, 40, 200]
assert sum(d * b for d, b in zip(digits, basis)) == 893 and 3 + 2 * 8 + 1 * 40 + 4 * 200 == 859
assert [math.prod(v) for v in ([8, 6, 5], [8, 5, 5, 5], [7, 5, 5, 5, 5], [8, 8, 8, 6, 5], [8, 8, 8, 5, 5, 5])] == [240, 1000, 4375, 15360, 64000]
assert close(math.log2(1000), 9.966) and close(math.log2(4375), 12.095)
assert 6 + 0 * 7 + 4 * 35 + 1 * 175 + 2 * 875 == 2071
assert close(75 * 4 * math.log2(1000), 2989.7, 0.1)

# Lesson 4.6: semantic split
assert 12.5 * 11 == 137.5 and 7 * 12.5 * 11 == 962.5 and 12.5 * 4 * 11 == 550
assert close(64.0 - 57.8, 6.2) and close(8.1 - 6.5, 1.6)
assert 8 / 50 == 0.16 and 4 / 50 == 0.08

# Lesson 4.7: frame rate, crops, latency
assert 300 * 12.5 == 3750 and 3750 * 8 == 30000 and 30 * 12.5 == 375 and 375 * 8 == 3000 and 60 * 3 == 180
assert 5 * 32 == 160 and 50 * 3 == 150
assert 87.5 / 6.25 == 14 and 800 / 6.25 == 128 and close(1890 / 21.5, 87.9, 0.01) and 1100 / 12.5 == 88
assert [math.floor(0.38 * r) for r in (r_dac, 50, 12.5, 6.25)] == [32, 19, 4, 2]
assert close(19 / 6.25, 3.04) and close(3.04 / 0.38, 8.0) and close(19 / 3.1, 6.129)
assert 1 / 12.5 == 0.08 and 1 / 6.25 == 0.16 and 9 * 5 == 45
# BiMTokenizer contract (author-reported): 5 levels, 12.5 Hz, 196,560 entries
assert close(math.log2(196560), 17.584, 1e-3) and close(12.5 * 5 * math.log2(196560), 1099.0, 0.5)
print("all codec arithmetic checks passed")
```

## 07 Break / Incident Scenarios

### Incident 04.1 — TTS Quality Drops After a Codec Migration

**Incident Symptoms:**
A team migrates its codec-LM TTS from EnCodec 24 kHz at 6 kbps to DAC 44.1 kHz to "get higher fidelity at a similar 8 kbps." They re-extract training tokens with the library's chunked `compress`, retrain the LM, and update the forced-alignment tool to map timestamps at 86 frames/s. After release: WER on long prompts rises, word timestamps drift late through long utterances, faint clicks occur about once per second, one serving region sounds muffled, and the AR step count per utterance is 15% higher than budgeted.

**Diagnostic Protocol (Task):**
1. **Form Competing Hypotheses:** frame-rate rounding (86 vs 86.1328 Hz); chunk-boundary code mismatch between training data and serving; a region decoding with fewer levels than encoded; sample-rate mismatch (24 vs 44.1 kHz) somewhere in the pipeline; a streaming state carried across requests; quantizer-dropout mismatch in a fine-tuned checkpoint; genuine LM regression; step budget computed from tokens/s of the old codec.
2. **Identify Missing Evidence:** codec manifests (SHA, $f_s$, $r$, $Q$, $K$, chunk window, padding) for extraction, training, and each serving region; code tensor shapes; per-region decoder level count; timestamp map formula; per-utterance step counts.
3. **Design Discriminating Measurements:**
   - recompute drift: at 86 vs 86.1328 Hz the index error is 0.13 frames per second of audio, about 4 frames (46 ms) after 30 s;
   - re-encode 50 files whole and chunked; plot mismatch by distance to 1 s boundaries and listen at boundaries;
   - decode identical codes with each region's config; compare level counts and sample rates;
   - recompute the step budget: DAC $r$ is $86.13/75=1.148\times$ EnCodec's frame rate, so frame-level steps rise by about 15% at the same duration.
4. **Rank Explanations:** order by which measurement reproduces each symptom alone: drift by the rounded map; clicks by chunk boundaries; muffling by the region config; step count by the frame-rate ratio; WER by the residual after those fixes.
5. **Intervene:** compute timestamps from `hop_length/sample_rate`; re-extract tokens whole-file or with overlap matched to serving; pin the decoder level count and sample rate per region; reset all streaming state per request; recompute capacity from the new $r$.
6. **Remeasure:** WER and timestamp error on long prompts, boundary mismatch rate, per-region config diff, step count per second, listening check; keep a rollback to the EnCodec manifest until all pass.

### LAYER 3: MASTERY / ASSESSMENT LAYER

## 08 Mastery Assessment

### Enterprise Transfer Problem — One Tokenizer for a Voice Product Line

A company needs discrete audio tokens for three products: a streaming voice agent (latency budget 200 ms to first audio), an offline TTS model trained on 50k hours, and an archival compressor for call recordings with a storage target. Choose one codec or justify two.

**Required Deliverables:**
1. a codec manifest per candidate (SHA or checkpoint hash, $f_s$, hop, $r$, $Q$, $K$, quantizer, causal flag, side information, chunking policy) with $B$, $T$, and $\Delta t$ recomputed from code;
2. a frame-latency and sequential-step budget for the voice agent and TTS model, including the delay pattern or depth model assumption;
3. a codebook-usage report per level on the company's languages and channels;
4. a bitrate frontier (levels vs quality) per content type, with nominal, empirical-entropy, and token rates separated;
5. a semantic/acoustic probe (phone accuracy, WER, speaker similarity) with paired intervals and at least one listening test;
6. a chunk/stream parity test and a streaming-reset test for the chosen implementation;
7. a low-frame-rate decision that controls training crop length if a custom codec is trained;
8. a pinned source trace and a misuse/consent note (DAC's broader-impact warning, watermarking in Speech Module 10);
9. a migration and rollback plan that keeps old and new token datasets from mixing.

## 09 Required Evidence & Rubric

### Required Artifact: Codec Token Contract and Release Report

Submit the codec manifests, recomputed rate tables, code-tensor shape logs, usage and entropy tables, bitrate and probe results with intervals, parity and streaming tests, source trace, and the migration/rollback decision.

### Rubric Dimensions

- **Mechanism:** *Insufficient* says "the codec compresses audio." *Competent* traces strides, quantizer levels, and decoder. *Strong* links each failure (collapse, zero-gradient, chunk mismatch) to a code path.
- **Mathematics:** *Insufficient* quotes headline bitrates. *Competent* recomputes $B$, $T$, $\Delta t$, $n_q$, and FSQ indices. *Strong* derives the STE zero-gradient result and crop-context scaling and checks them against code.
- **Evaluation:** *Insufficient* reports one metric. *Competent* separates rates and uses two quality metrics. *Strong* uses probes, listening tests, and intervals, and explains metric disagreements.
- **Implementation:** *Insufficient* uses a library call without pins. *Competent* pins SHAs and prints tensor shapes. *Strong* implements VQ/RVQ/FSQ and reproduces a source-level bug.
- **Diagnosis:** *Insufficient* blames "the new codec." *Competent* separates contract, data-extraction, and model causes. *Strong* reproduces each symptom with one discriminating measurement.
- **Operations:** *Insufficient* mixes token datasets. *Competent* versions manifests. *Strong* proves parity, resets, and rollback.

## 10 Capability Traceability Matrix

| Capability | Taught | Practiced | Assessed | Evidence (artifact reviewers open) |
|---|---|---|---|---|
| Token contract arithmetic | 4.1 | 4.1 Guided Practice (a)–(d); LAB A | Mastery deliverables 1–2; Incident 04.1 step 3 | LAB A manifest with recomputed $r$, $B$, $T$, $\Delta t$ and code shapes |
| VQ, STE, codebook usage | 4.2 | 4.2 Guided Practice; LAB B | Mastery deliverable 3 | LAB B per-level perplexity and dead-code table |
| RVQ and the zero-gradient bug | 4.3 | 4.3 Guided Practice (c); LAB B | Mastery deliverable 8 | LAB B gradient norms with and without detach, pinned trace of `core_vq.py` |
| Bitrate scalability and entropy | 4.4 | 4.4 Guided Practice; LAB C | Mastery deliverable 4 | LAB C frontier with nominal, entropy, and token rates |
| FSQ | 4.5 | 4.5 Guided Practice; LAB B | Mastery deliverable 3 | LAB B FSQ usage and index round-trip |
| Semantic vs acoustic tokens | 4.6 | 4.6 Guided Practice; LAB D | Mastery deliverable 5 | LAB D probe table with intervals and listening note |
| Frame rate, crops, streaming | 4.7 | 4.7 Guided Practice; LAB E | Mastery deliverables 2, 6–7, 9; Incident 04.1 | LAB E crop sweep, parity plot, reset test, step counts |

## 11 Exit Criteria & Module Wrap-Up

### Exit Criteria

A learner passes when they can recompute any codec's frame rate, bitrate, token rate, and frame latency from pinned code; implement VQ, RVQ, and FSQ and measure usage; derive and reproduce the RVQ zero-gradient bug; separate nominal, entropy-coded, and token rates; test semantic/acoustic claims with probes and two quality metrics; and justify a frame rate while controlling crop length and proving chunk/stream parity.

### Module Wrap-Up (Final Mental Model Reconstruction)

A codec is a contract: strides set the clock, levels and codebook sizes set the bits, the quantizer recipe decides whether those bits are used, and the frame rate sets the downstream model's step count and latency floor. Recompute every headline from code, measure usage and parity, and judge tokens by what the downstream task needs, not by bitrate alone.

### Cost & Telemetry Hook

- [Core Module 22](../../advanced-ai-engineering/22-ai-economics/README.md): cost per second of generated speech scales with sequential steps ($r$ and level structure), not with transmitted bitrate.
- [Core Module 23](../../advanced-ai-engineering/23-observability-reliability/README.md): emit the codec manifest hash, served level count, sample rate, and streaming reset counts with every request; alert on manifest mismatch between token extraction and serving.

## 12 Competency Targets

```yaml
competency:
  sfia: 5
  bloom: Evaluate -> Create
  solo: Relational -> Extended Abstract
  dreyfus: Competent
```
