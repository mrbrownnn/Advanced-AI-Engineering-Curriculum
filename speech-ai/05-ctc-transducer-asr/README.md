# Speech Module 05 — CTC and Transducer ASR

## 00 Why This Module Exists

A streaming-capable ASR model is a frame classifier wrapped in an alignment model. The encoder emits one vector per frame. A CTC, RNN-T, or TDT head then turns that frame sequence into a shorter token sequence without being told where any token is in time.
- Most failures in these systems come from the alignment model, not the network: an infeasible frame budget, a blank index that two libraries disagree on, a joint tensor that does not fit in memory, a word bonus that adds words, or a timestamp read from a spike instead of a boundary.
- None of these show up as "the model is bad". All of them show up as WER, latency, memory, or timing errors that the training loss does not explain.

```mermaid
flowchart LR
    W["16 kHz audio"] --> F["log-mel, 10 ms hop"] --> S["subsampling 4x or 8x"] --> E["Conformer encoder"]
    E --> C["CTC head"]
    E --> T["RNN-T / TDT joint"]
    C --> D["greedy or beam + n-gram LM"]
    T --> D2["greedy / beam + LM fusion"]
    D --> O["tokens + frame indices"]
    D2 --> O
    O --> A["forced alignment -> word times"]
```
- Legend: CTC: connectionist temporal classification; RNN-T: recurrent neural network transducer; TDT: token-and-duration transducer; LM: language model.

*Notation note.*
- $T$ is the number of encoder frames after subsampling; $U$ is the number of target tokens; $V$ is the output size including blank unless stated.
- $\varnothing$ (or `_` in code) is the blank symbol. Its index is a library convention, not a law (0 in some APIs, the last class in others).
- $\mathcal{B}$ is the CTC collapse map. $r$ is the number of adjacent repeated labels in a target.
- $\alpha$ is overloaded: forward variables in Lessons 5.1/5.4/5.5, the n-gram LM weight in Lesson 5.2. The LM weight is written $\alpha_{LM}$ where both appear.

Scope boundaries:
- Waveform, STFT and log-mel features belong to Speech Module 02; self-supervised encoders (wav2vec 2.0, HuBERT) and their CTC fine-tuning recipes belong to Speech Module 03.
- Whisper-style encoder-decoder (AED) ASR, 30 s windows, long-form decoding and hallucination belong to Speech Module 06.
- Chunked and cache-aware streaming, lookahead and endpointing belong to Speech Module 11.
- WER/CER normalization, confidence intervals and slice reporting belong to Speech Module 12. This module uses WER as a given metric.

**Research cutoff:** 2026-11-29.
- Graves et al. 2006 (CTC), Conformer (arXiv 2005.08100), TDT (arXiv 2304.06795) and arXiv 2610.17782 were read in full. Other papers were checked by arXiv abstract and metadata on 2026-11-30; the registry records which.
- Source files were read at pinned commits of pytorch/audio, k2, icefall and NeMo on 2026-11-30; NeMo's `RNNTJoint` output width was read on 2026-12-01 (CLM-030).
- No open verification items remain in this revision; every number is either observed at a pinned source, derived and checked by the python block in §06, or marked as an author-reported paper result.

**Module Orientation**

- **Engineering problem:** choose, train, decode and debug CTC and transducer ASR so that WER, throughput, memory and word timing all meet a declared contract.
- **What you will do:**
  - compute a CTC loss by hand and by forward recursion, and find when it is infeasible;
  - decode with greedy and beam search plus an n-gram LM, and tune the LM weight and word bonus;
  - relate subsampling factor to frame rate, attention cost and CTC feasibility;
  - size the RNN-T joint tensor and cut it with pruned RNN-T;
  - trace TDT frame skipping in NeMo source and predict its speed-up;
  - fuse an external LM into a transducer with and without internal-LM subtraction;
  - extract word timestamps with forced alignment and measure their bias.
- **Environment:** Python 3.10+, PyTorch, torchaudio (maintenance phase; `forced_align` and `rnnt_loss` present at the pinned commit), and either NeMo or k2/icefall. The arithmetic check runs on CPU with the standard library. Labs A, B and E fit on one consumer GPU or CPU with small models; LABs C and D need one GPU.
- **Evidence rule:** separate source observations (**O**), derivations (**D**) and telemetry-dependent hypotheses (**H**). Paper numbers are author-reported and scoped to their model, data, hardware and baseline.
- **If You Only Have One Week**: Lessons 5.1, 5.4 and 5.7. They cover the CTC lattice and its feasibility bound, the transducer lattice and its memory cost, and why spike times are not word times. Decoding, encoders, TDT and fusion build on those three.

## 01 Baseline Assumptions

- Core Module 00: experimental units, paired comparisons, uncertainty and causal diagnosis.
- Core Modules 02/04: GPU memory arithmetic, throughput, latency distributions and batching.
- Speech Module 02: log-mel features, window and hop, and feature-extractor parity.
- Speech Module 12: WER definition and text normalization (used here as a fixed metric).
- Mathematical prerequisites: probability products and sums, log-space arithmetic, dynamic programming, softmax, and big-O memory counting.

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

Lesson instruction totals 420m (seven lessons at 60m); guided practice totals 210m (seven at 30m). LABs A–E total 17h (3h + 3h + 4h + 4h + 3h). The 2h source-trace budget covers torchaudio, k2/icefall and NeMo together.

The learner must be able to derive and compute the CTC and transducer objectives, decide frame rate and token unit together, decode with an external LM and justify its weights, size and prune transducer training memory, predict and measure TDT speed-up, and produce word timestamps whose error is measured rather than assumed.

### LAYER 1: KNOWLEDGE / INSTRUCTIONAL LAYER

## 03 Knowledge Map

```mermaid
flowchart TD
    FE["log-mel frames, 10 ms"] --> SUB["subsampling: 40 ms or 80 ms frames"]
    SUB --> ENC["Conformer / FastConformer encoder"]
    ENC --> CTC["CTC: per-frame softmax with blank"]
    ENC --> JOIN["transducer joint: encoder x prediction network"]
    CTC --> CDEC["CTC decoding: greedy, prefix beam, n-gram LM"]
    JOIN --> RNNT["RNN-T: blank advances one frame"]
    JOIN --> TDT["TDT: token plus duration, skips frames"]
    RNNT --> TDEC["transducer decoding + shallow fusion / ILME"]
    TDT --> TDEC
    CDEC --> HYP["token sequence"]
    TDEC --> HYP
    HYP --> FA["forced alignment"]
    FA --> TS["word timestamps"]
```
- Legend: ILME: internal language model estimation; n-gram LM: count-based language model (for example KenLM).

Keep four loss boundaries separate:

1. **Feasibility loss:** the frame budget cannot hold the target ($T < U + r$), so the loss is infinite or the alignment is forced into garbage.
2. **Acoustic/alignment loss:** the encoder and head put mass on wrong paths; this shows up in greedy WER.
3. **Search/fusion loss:** the decoder, beam width, LM weight or word bonus picks a worse hypothesis than the model's own best.
4. **Timing loss:** the transcript is correct, but word times come from spikes, frame quantization or a biased aligner.

The learner should be able to name which boundary a given symptom crosses before touching any hyperparameter.

## 04 Lessons

### Lesson 5.1 — The CTC Objective: Blank, Collapse, and the Forward Lattice

**Engineering Question:** How does CTC turn $T$ frame-level softmax outputs into the probability of a $U$-token transcript, and when is that probability exactly zero?

**Concepts & Definitions:**
- **Blank ($\varnothing$):** an extra output unit meaning "no label at this frame". CTC's softmax has one more unit than there are labels (**O**, CLM-001).
- **Path $\pi$:** a length-$T$ sequence over labels plus blank. Its probability is the product of per-frame outputs, which assumes the outputs are conditionally independent given the network state (**O**, CLM-001).
- **Collapse map $\mathcal{B}$:** merge adjacent repeats, then delete blanks. Graves' examples: $\mathcal{B}(a{-}ab{-}) = \mathcal{B}({-}aa{-}{-}abb) = aab$ (**O**, CLM-001).
- **Extended label sequence $l'$:** the target with a blank before, between and after every label, length $2U+1$ (**O**, CLM-002).
- **Feasibility bound:** $T \ge U + r$. torchaudio documents the same bound as $L_{\text{log\_probs}} \ge L_{\text{label}} + N_{\text{repeat}}$ with "aabbc" having 2 repeats (**O**, CLM-003).

**Mechanism Explanation:**
- CTC does not predict alignments. It sums over every alignment that collapses to the target.
- The order of collapse matters. Repeats merge first, so "ll" becomes "l" unless a blank sits between the two l's. That is why "hello" needs a blank inside "ll" and why repeats cost extra frames.
- The sum over paths is exponential if enumerated, but it factorizes over a lattice of $(2U+1)$ states by $T$ frames, which makes it a dynamic program.
- The skip transition $s-2 \to s$ (jump over a blank) is allowed only when the destination is a label that differs from the label two positions back. Without that rule, "ll" would collapse to "l".
- Frontier note: for LLM-sized vocabularies the $T \times V$ output itself becomes the memory problem. Pruned CTC restricts the alignment computation to target tokens plus blank while keeping full-vocabulary normalization, and its authors prove the loss and gradients are unchanged (**O**, CLM-026).

**Quantitative Model / Derivation:**

$$
p(l \mid x) = \sum_{\pi \in \mathcal{B}^{-1}(l)} \prod_{t=1}^{T} y^{t}_{\pi_t}
$$

$$
\alpha_t(s) = \begin{cases} \big(\alpha_{t-1}(s) + \alpha_{t-1}(s-1)\big)\, y^{t}_{l'_s} & \text{if } l'_s = \varnothing \text{ or } l'_{s-2} = l'_s \\ \big(\alpha_{t-1}(s) + \alpha_{t-1}(s-1) + \alpha_{t-1}(s-2)\big)\, y^{t}_{l'_s} & \text{otherwise} \end{cases}
$$

$$
p(l \mid x) = \alpha_T(|l'|) + \alpha_T(|l'|-1), \qquad T_{\min} = U + r, \qquad \text{cells} = (2U+1)\,T
$$

where:
- $y^t_k$ is the softmax output for symbol $k$ at frame $t$;
- $l'$ is the extended sequence, $|l'| = 2U+1$, indexed from 1;
- $\alpha_t(s)$ is the total probability of all path prefixes of length $t$ that end in state $s$ of $l'$;
- initialization: $\alpha_1(1) = y^1_{\varnothing}$, $\alpha_1(2) = y^1_{l_1}$, all others 0;
- $r$ is the number of adjacent equal pairs in $l$.

Step by step:
1. Build $l'$ by interleaving blanks: "ab" becomes `_ a _ b _` (5 states).
2. Initialize frame 1: you may start in the leading blank or the first label.
3. At each frame, each state collects mass from itself, from the state above, and (for a label that differs from the label two back) from two states above.
4. Multiply by the frame's output for that state's symbol.
5. Finish in the last label or the trailing blank.
6. The loss is $-\ln p(l|x)$. Implementations work in log space or rescale per frame because the products underflow (**O**, CLM-002).

The feasibility bound follows from the lattice: each label needs one frame, and each repeat needs an additional blank frame between the copies (**D**, CLM-004).

**Break cases:**
- $T < U + r$: no path exists, the loss is $+\infty$ (or masked to zero by `zero_infinity`-style options, which hides the problem).
- A target that contains the blank index: torchaudio `forced_align` raises `ValueError` (**O**, CLM-003); a hand-written loss silently treats the token as blank.
- Character vocabulary plus aggressive subsampling: see Lesson 5.3.

**Worked Example (synthetic, target "ab", $T=3$, symbols `_ a b`):**

Per-frame outputs:

| frame | `_` | `a` | `b` |
|---|---|---|---|
| 1 | 0.2 | 0.7 | 0.1 |
| 2 | 0.5 | 0.2 | 0.3 |
| 3 | 0.3 | 0.1 | 0.6 |

Paths of length 3 that collapse to "ab": `aab`, `abb`, `_ab`, `a_b`, `ab_`.
- `aab` = 0.7·0.2·0.6 = 0.084
- `abb` = 0.7·0.3·0.6 = 0.126
- `_ab` = 0.2·0.2·0.6 = 0.024
- `a_b` = 0.7·0.5·0.6 = 0.210
- `ab_` = 0.7·0.3·0.3 = 0.063
- Sum $p(\text{ab}|x) = 0.507$; the forward recursion gives the same 0.507, and the loss is $-\ln 0.507$.

Collapse checks from the old module: `hh_e_ll_loo` → "hello"; `hhellloo` → "helo" (the missing blank between the two l's loses one l).

Feasibility: "hello" has $U=5$, $r=1$, so $T_{\min}=6$; $|l'|=11$; at 25 fps a 2 s clip has $T=50$ and $11 \times 50 = 550$ lattice cells; at 12.5 fps $T=25$ and 275 cells (**D**, CLM-004).

**Knowledge Check:** Why does "aabbc" need 7 frames when it has only 5 labels? Why does the skip rule forbid jumping from the first `l` to the second `l` in "hello"?

**Guided Practice:** (a) Recompute the worked example for target "aa" with the same table (remember the forced blank) and confirm by enumeration. (b) Run `torch.nn.functional.ctc_loss` on a random $T \times V$ tensor for "hello" with $T = 5, 6, 7$ and record where the loss becomes finite.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) Only `a_a` collapses to "aa" at $T=3$; $p = 0.7 \cdot 0.5 \cdot 0.1 = 0.035$.
  - (b) Infinite at $T=5$, finite from $T=6$, matching $U + r = 6$.
- *Common Failure*: Collapsing blanks before merging repeats, which makes `l_l` and `ll` look the same.
- *Diagnostic Hint*: Print the extended sequence $l'$ and mark which skip transitions are legal before computing anything.
- *Concept to Revisit*: Extended label sequence; feasibility bound.

**Learning Outcome:** Compute a CTC likelihood by enumeration and by recursion, and predict infeasibility from $U$, $r$ and $T$.

*(Effort: 60m instruction, 30m practice)*

### Lesson 5.2 — CTC Decoding: Greedy, Prefix Beam Search, and n-gram LM Fusion

**Engineering Question:** Given CTC posteriors, how do you find a good transcript, and how do you add text-only knowledge without breaking it?

**Concepts & Definitions:**
- **Best-path (greedy) decoding:** take the argmax at each frame, then apply $\mathcal{B}$. It is cheap but not guaranteed to return the most probable labelling (**O**, CLM-002).
- **Prefix search / prefix beam search:** keeps a set of label prefixes and their total probability (summed over paths), extending them frame by frame. Exact prefix search can grow exponentially; beams bound it (**O**, CLM-002).
- **Shallow fusion:** log-linear interpolation of the acoustic score with an external LM score at each beam step (**O**, CLM-017).
- **LM weight $\alpha_{LM}$ and word-insertion bonus $\beta$:** NeMo's `BeamCTCInfer` passes `ngram_lm_alpha` as the LM weight and `beam_beta` as the word insertion weight to KenLM-backed decoders; `BeamCTCInferConfig` defaults both to 1.0 (**O**, CLM-019).

**Mechanism Explanation:**
- Greedy decoding picks one path. The labelling's probability is a sum over many paths, so a labelling spread over many medium paths can beat the single best path.
- Beam search over prefixes fixes this by merging paths that collapse to the same prefix, tracking separately the mass ending in blank and ending in the last label (so a repeat can be extended correctly).
- An n-gram LM scores words, not frames. It is applied when a prefix completes a word, which makes word count a hidden variable: each word adds a negative log-probability. The bonus $\beta$ offsets that, otherwise the decoder prefers deletions.
- The same bonus, set too high, buys insertions. $\alpha_{LM}$ and $\beta$ must be tuned jointly on dev data that matches the target domain.
- Blank index again: NeMo documents that `blank_index` can be 0 or `len(vocabulary)` (**O**, CLM-019). A decoder built for one convention reading logits from the other produces fluent garbage.

**Quantitative Model / Derivation:**

$$
\hat{W} = \arg\max_{W} \Big[ \log p_{\text{CTC}}(W \mid x) + \alpha_{LM} \log p_{LM}(W) + \beta\,|W| \Big]
$$

where:
- $p_{\text{CTC}}(W|x)$ is the CTC prefix probability of the token sequence spelling $W$;
- $p_{LM}(W)$ is the n-gram probability of the word sequence;
- $|W|$ is the number of words;
- $\alpha_{LM}, \beta$ are tuned on dev data.

Step by step:
1. Compute the acoustic log score of each surviving prefix.
2. When a word boundary is emitted, add $\alpha_{LM}$ times the LM log-probability of that word given its history.
3. Add $\beta$ per completed word.
4. Prune to the beam width and continue.

**Break cases:**
- Best path versus best labelling: with two frames and $p(\varnothing)=0.6$, $p(a)=0.4$ at each frame, the best path `__` has probability 0.36 and collapses to the empty string, but "a" has total probability $0.4^2 + 2\cdot0.4\cdot0.6 = 0.64$.
- LM trained on a different text normalization (casing, digits) from the acoustic tokenizer: fusion lowers WER on clean dev and raises it on real traffic.
- $\beta$ tuned on a short-utterance dev set applied to long-form: insertion rate rises.

**Worked Example (synthetic scores, $\alpha_{LM}=0.5$):**

| hypothesis | $\log p_{\text{CTC}}$ | $\log p_{LM}$ | words | score at $\beta=0$ | score at $\beta=1$ |
|---|---|---|---|---|---|
| A "recognize speech" | −4.0 | −6.0 | 2 | −7.0 | −5.0 |
| B "wreck a nice beach" | −3.6 | −9.5 | 4 | −8.35 | −4.35 |

At $\beta=0$ the LM prefers A. At $\beta=1$ the four-word hypothesis B wins on word bonus alone (**D**, CLM-020).

**Knowledge Check:** Why can greedy CTC output the empty string while the most probable labelling is non-empty? Which symptom (insertions or deletions) do you expect when $\beta$ is too large?

**Guided Practice:** (a) Find the $\beta$ at which A and B tie. (b) Decode a small dev set with a KenLM model across a grid of $\alpha_{LM} \in \{0, 0.3, 0.6, 1.0\}$ and $\beta \in \{0, 0.5, 1, 2\}$, and plot WER, insertion rate and deletion rate.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) $-7 + 2\beta = -8.35 + 4\beta$ gives $\beta = 0.675$.
  - (b) A grid with insertion and deletion rates separated; the chosen point justified on dev and reported once on test.
- *Common Failure*: Tuning $\alpha_{LM}$ with $\beta$ fixed at a default and reporting the best test WER.
- *Diagnostic Hint*: If WER improves but insertions rise, lower $\beta$ before touching $\alpha_{LM}$.
- *Concept to Revisit*: Shallow fusion; word-insertion bonus.

**Learning Outcome:** Decode CTC output with and without an n-gram LM and defend the chosen weights with error-type evidence.

*(Effort: 60m instruction, 30m practice)*

### Lesson 5.3 — Conformer and FastConformer: Frame Rate Is a Design Variable

**Engineering Question:** How do subsampling factor and encoder design change cost, CTC feasibility and timing resolution?

**Concepts & Definitions:**
- **Conformer block:** half-step FFN, multi-head self-attention with relative sinusoidal positional encoding, a convolution module (pointwise conv with GLU, depthwise conv, BatchNorm, Swish, pointwise conv), a second half-step FFN, and a final LayerNorm (**O**, CLM-005).
- **Subsampling:** convolutional downsampling before the blocks. Conformer goes from a 10 ms to a 40 ms frame rate (4x) (**O**, CLM-005).
- **FastConformer:** a redesigned downsampling scheme reported 2.8x faster than Conformer, with limited-context attention plus a global token for long-form audio up to 11 hours (author-reported) (**O**, CLM-006).
- **Encoder frame rate:** feature hop times the subsampling factor. 10 ms × 4 = 40 ms (25 fps); 10 ms × 8 = 80 ms (12.5 fps) (**D**, CLM-007).

**Mechanism Explanation:**
- Attention cost grows with $T^2$ and convolution cost with $T$. Halving $T$ cuts attention score work by 4x, which is why 8x subsampling is attractive for long audio and large batches.
- The same halving halves the frame budget for CTC and transducers and doubles the timestamp quantization step.
- The pinned NeMo FastConformer hybrid TDT-CTC config uses 16 kHz audio, 25 ms/10 ms Hann windows, 128 mel features, 17 layers, d_model 512, 8 heads, `rel_pos` attention, `dw_striding` subsampling with factor 8, conv kernel 9, and recommends a 1024-piece SentencePiece unigram tokenizer (**O**, CLM-006).
- Compare with the Conformer paper: Table 1 lists S/M/L at 10.3M/30.7M/118.8M parameters, 16/16/17 layers, dims 144/256/512, 4/4/8 heads and kernel 32, with a single-LSTM RNN-T decoder; Conformer-L reports LibriSpeech test-clean/test-other WER 2.1/4.3 without an LM and 1.9/3.9 with one (author-reported) (**O**, CLM-005).
- A 1024-piece subword vocabulary is what makes 80 ms frames feasible: it lowers $U$ per second well below a character vocabulary.

**Quantitative Model / Derivation:**

$$
\Delta_{\text{enc}} = h \cdot k, \qquad T = \frac{D}{\Delta_{\text{enc}}}, \qquad \frac{\text{attn}(k_1)}{\text{attn}(k_2)} = \Big(\frac{k_2}{k_1}\Big)^2, \qquad \text{feasible iff } D\,\rho + r \le \frac{D}{\Delta_{\text{enc}}}
$$

where:
- $h$ is the feature hop (0.01 s), $k$ the subsampling factor, $\Delta_{\text{enc}}$ the encoder frame duration;
- $D$ is audio duration in seconds, $T$ the encoder frames;
- $\rho$ is the token rate (tokens per second) and $r$ the repeats in the target.

Step by step:
1. 30 s at 10 ms hop is 3000 feature frames; 8x subsampling leaves 375 encoder frames.
2. 10 s gives 250 frames at 4x and 125 at 8x; attention score work at 8x is $(250/125)^2 = 4$ times smaller.
3. A character CTC model on fast speech: assume (synthetic) 15 chars/s and one repeat on a 2 s clip. It needs 31 frames. 80 ms gives 25 (infeasible); 40 ms gives 50 (feasible) (**D**, CLM-007).

**Break cases:**
- Swapping a 4x encoder for an 8x encoder under a character tokenizer: infinite CTC losses on fast speakers, masked as zero if `zero_infinity` is on.
- Changing feature hop (Speech Module 02) without changing subsampling: all frame-to-time conversions shift silently.
- Comparing WER between encoders without fixing tokenizer, decoder and LM.

**Worked Example:** A team moves a call-center model from Conformer (4x, 40 ms) to FastConformer (8x, 80 ms) to fit 2x more streams per GPU. For a 10 s turn, $T$ drops from 250 to 125, attention score work drops 4x, the 1024-piece BPE keeps $U$ near 30 tokens (feasible), and timestamp quantization goes from ±20 ms to ±40 ms. The decision is acceptable for transcripts; for word-level redaction it must be re-measured in Lesson 5.7.

**Knowledge Check:** Which two quantities halve when the subsampling factor doubles, and which quantity quarters? Why does the FastConformer recipe pair 8x subsampling with a subword tokenizer?

**Guided Practice:** (a) For a 4 s clip spoken at 18 chars/s with two repeats, decide feasibility at 40 ms and 80 ms for character CTC. (b) Profile a small Conformer at subsampling 4 and 8 on the same batch: record $T$, encoder time, peak memory and greedy CTC WER.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) Need $4 \cdot 18 + 2 = 74$ frames; 40 ms gives 100 (feasible), 80 ms gives 50 (infeasible).
  - (b) A table with the same tokenizer and data, showing the time and memory change and any WER change with its uncertainty.
- *Common Failure*: Reporting only the encoder speed-up and not the infeasible-utterance count.
- *Diagnostic Hint*: Count utterances with $T < U + r$ in the training manifest before training.
- *Concept to Revisit*: Feasibility bound (Lesson 5.1); subsampling.

**Learning Outcome:** Choose subsampling factor and token unit together and state their effect on cost, feasibility and timing resolution.

*(Effort: 60m instruction, 30m practice)*

### Lesson 5.4 — RNN-T: The Transducer Lattice, Its Memory Cost, and Pruning

**Engineering Question:** Why does RNN-T model label dependencies that CTC cannot, and why does its loss need so much memory?

**Concepts & Definitions:**
- **Prediction network:** a model over previously emitted labels (an LSTM, or a stateless embedding of the last tokens in recent recipes).
- **Joint network:** combines encoder frame $t$ with prediction state $u$ and outputs a distribution over vocabulary plus blank at every lattice node $(t,u)$ (**O**, CLM-008).
- **Transducer step rule:** a blank advances one frame; a token advances one label without consuming a frame (**O**, CLM-008).
- **Joint tensor:** logits of shape (batch, max seq length, max target length + 1, class) in torchaudio's `rnnt_loss`, whose default `blank=-1` means the last class (**O**, CLM-009).
- **Pruned RNN-T:** compute a cheap "simple" loss with a joiner linear in the two embeddings, take pruning bounds from its gradients, and evaluate the full joiner only inside a window of `s_range` symbols per frame (**O**, CLM-011).

**Mechanism Explanation:**
- CTC's outputs are conditionally independent across frames, so the model cannot condition token $u$ on tokens before it. RNN-T adds the prediction network to remove that assumption (Graves 2012) (**O**, CLM-008).
- The price is a 2-D lattice: every frame meets every label position. The loss needs a $V$-way softmax at each of $T(U+1)$ nodes, so memory scales as $T \cdot U \cdot V$ instead of $T \cdot V$.
- Pruning works because alignments are monotonic: at frame $t$, only a narrow band of label positions is plausible. k2's `get_rnnt_prune_ranges(px_grad, py_grad, boundary, s_range)` returns a (B, T, s_range) tensor of kept symbol indices, monotonic in $t$; `rnnt_loss_pruned` consumes it (**O**, CLM-011).
- The icefall zipformer recipe at the pinned commit runs `rnnt_loss_smoothed` → `get_rnnt_prune_ranges` → `do_rnnt_pruning` → `rnnt_loss_pruned` with `--prune-range` 5, `--lm-scale` 0.25 and `--simple-loss-scale` 0.5. During warm-up the simple-loss scale starts at 1.0 and the pruned-loss scale at 0.1 (**O**, CLM-011).
- Frontier: Flash RNN-T fuses the joint and loss with optional tiled recomputation. On H100 the authors report 24–39% higher throughput with 26–56% less memory than the fastest baseline, and a tiled mode with ninefold less memory at 16% lower throughput (author-reported) (**O**, CLM-027).

**Quantitative Model / Derivation:**

$$
\alpha(t,u) = \alpha(t-1,u)\,P(\varnothing \mid t-1,u) + \alpha(t,u-1)\,P(y_u \mid t,u-1), \qquad P(y \mid x) = \alpha(T,U)\,P(\varnothing \mid T,U)
$$

$$
M_{\text{RNNT}} = B\,T\,(U+1)\,V\,b, \qquad M_{\text{CTC}} = B\,T\,V\,b, \qquad M_{\text{pruned}} = B\,T\,s\,V\,b, \qquad N_{\text{align}} = \binom{T+U-1}{U}
$$

where:
- $\alpha(1,0) = 1$ initializes the recursion (**O**, CLM-008);
- $B$ is batch size, $b$ bytes per element (4 for fp32), $s$ = `s_range`;
- $N_{\text{align}}$ counts alignments: sequences of $T$ blanks and $U$ tokens that end with a blank.

Step by step:
1. Count lattice nodes: $T(U+1)$.
2. Each node holds $V$ logits: multiply by $V$ and by bytes per element.
3. Multiply by batch size; note this is before gradients.
4. For pruning, replace $U+1$ by $s$.

**Break cases:**
- Blank-index mismatch: torchaudio `rnnt_loss` treats the last class as blank by default (**O**, CLM-009), torchaudio `forced_align` uses 0 (**O**, CLM-003). Training with one convention and decoding with the other produces a model that "never stops" or "never emits".
- `s_range` smaller than the minimum the k2 code checks for: the code warns and raises the range; a recipe that hides warnings hides the change.
- Padding to the batch maximum $U$ multiplies memory for every short utterance; sort or bucket by length.

**Worked Example:**
- Alignment count, $T=3$, $U=2$: $\binom{4}{2} = 6$ alignments (enumerate: the last step is a blank, and the other 2 blanks and 2 tokens can be ordered in 6 ways). For $T=4$, $U=3$ there are 20.
- Memory: 10 s at 25 fps ($T=250$), $U=60$, $V=1024$, fp32: $250 \cdot 61 \cdot 1024 \cdot 4 = 62{,}464{,}000$ bytes per utterance; batch 32 is 1,998,848,000 B, about 2.0 GB, before gradients. CTC for the same utterance: 1,024,000 B, 61x less (**D**, CLM-010).
- Pruned with $s=5$: $250 \cdot 5 \cdot 1024 \cdot 4 = 5{,}120{,}000$ bytes, $61/5 = 12.2$x smaller (**D**, CLM-012).
- Greedy decoding cost: one joint call per blank frame plus one per token, $T + U = 125 + 30 = 155$ calls for 10 s at 80 ms with 30 tokens (**D**, CLM-010).

**Knowledge Check:** Why does RNN-T memory scale with $U$ while CTC memory does not? Why is pruning safe for speech but would be unsafe for a task whose outputs reorder the input?

**Guided Practice:** (a) Compute $M_{\text{RNNT}}$ for 20 s at 12.5 fps, $U=80$, $V=1024$, fp16, batch 16. (b) Measure peak memory of torchaudio `rnnt_loss` and k2 pruned loss on the same synthetic batch for $U \in \{20, 60, 120\}$.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) $T=250$; $16 \cdot 250 \cdot 81 \cdot 1024 \cdot 2 = 663{,}552{,}000$ B, about 0.66 GB.
  - (b) A table showing dense memory growing with $U$ and pruned memory nearly flat in $U$.
- *Common Failure*: Counting only forward logits and then being surprised by out-of-memory in backward.
- *Diagnostic Hint*: Log the padded (max) $T$ and $U$ per batch, not the means.
- *Concept to Revisit*: Joint tensor; pruning window.

**Learning Outcome:** Derive the RNN-T recursion, size its memory, and choose pruning or fused kernels with a stated memory budget.

*(Effort: 60m instruction, 30m practice)*

### Lesson 5.5 — TDT and Multi-Blank: Skipping Frames on Purpose

**Engineering Question:** How can a transducer emit fewer decoder steps than frames without losing accuracy, and how much faster does it really get?

**Concepts & Definitions:**
- **Multi-blank transducer:** adds "big blank" symbols that consume two or more frames when emitted, trained with logit under-normalization; the authors report relative inference speed-ups over +90% on LibriSpeech and +139% on German MLS (author-reported) (**O**, CLM-016).
- **TDT (Token-and-Duration Transducer):** the joint emits a token distribution and a separate duration distribution, independently normalized: $P(v,d|t,u) = P_T(v|t,u)\,P_D(d|t,u)$ (**O**, CLM-013).
- **Duration set $\mathcal{D}$:** the allowed frame advances. The paper's main configs are $\{0,\dots,4\}$ ("0-4") and $\{0,\dots,8\}$; the NeMo config uses `tdt_durations: [0, 1, 2, 3, 4]` (**O**, CLM-013, CLM-006).
- **Blank-duration rule:** blank with duration 0 is disallowed in training, and NeMo's greedy decoder forces a predicted blank duration of 0 to 1 so decoding always advances (**O**, CLM-013, CLM-014).
- **Hybrid TDT-CTC:** the NeMo recipe trains an auxiliary CTC head beside the TDT head with `ctc_loss_weight` 0.3 and TDT loss parameters sigma 0.02, omega 0.1 (**O**, CLM-006).

**Mechanism Explanation:**
- RNN-T must make one joint call per frame just to say "nothing here". Speech is mostly "nothing here" at the token level: the TDT paper reports an audio-to-text ratio of about 5.5:1 on LibriSpeech test-other at 40 ms frames (**O**, CLM-013).
- TDT lets one call say "nothing for the next $d$ frames" or "token $v$, then move $d$ frames". A token with $d=0$ lets several tokens be emitted at the same frame.
- Output width depends on whether "vocabulary" counts blank, and the paper and NeMo count differently:
  - The paper's example counts blank inside the vocabulary: 1024 symbols (blank included) + 5 durations = 1029 logits, split into the first 1024 (token head, blank included) and the last 5 (duration head), each normalized separately (**O**, CLM-013).
  - NeMo counts tokenizer pieces only. `RNNTJoint` sets `num_classes = len(vocabulary)` and builds `_num_classes = num_classes + 1 + num_extra_outputs` ("1 is for blank"); with a 1024-piece tokenizer and `num_extra_outputs` = 5 durations the joint emits 1024 + 1 + 5 = 1030 logits, blank sits at index 1024 (`len(vocabulary)`), and `logits[:, :-num_durations]` is the 1025-wide token head (**O**, CLM-030, CLM-014).
  - Shape check when loading a NeMo checkpoint with a 1024-piece tokenizer: 1030 for TDT with durations [0..4], 1025 for plain RNN-T. Seeing 1029 means someone applied the paper's counting to NeMo (**O**, CLM-030).
- At inference, NeMo advances time with `time_indices.add_(durations * active_mask)` (**O**, CLM-014).
- The paper reports LibriSpeech test-clean WER/decoding time RNNT 2.14/256 s, TDT 0-4 2.17/129 s (1.98X), TDT 0-8 2.11/117 s (2.19X), and on a repeated-digits test 59.95% WER for an LSTM RNN-T versus 5.78% for TDT 0-8 (author-reported) (**O**, CLM-013).
- Open ASR Leaderboard observes that CTC and TDT decoders give the best inverse real-time factor while Conformer encoders with transformer decoders give the best average WER (author-reported) (**O**, CLM-024). The current open TDT checkpoint family includes Parakeet-TDT-0.6B-v3, a 600M-parameter model for 25 languages (author-reported) (**O**, CLM-025).

**Quantitative Model / Derivation:**

$$
\alpha(t,u) = \sum_{d \in \mathcal{D}\setminus\{0\}} \alpha(t-d,u)\,P(\varnothing,d \mid t-d,u) + \sum_{d \in \mathcal{D}} \alpha(t-d,u-1)\,P(y_u,d \mid t-d,u-1), \qquad P(y \mid x) = \alpha(T+1,U)
$$

$$
N_{\text{TDT}} \ge \max\!\Big(U, \Big\lceil \frac{T}{d_{\max}} \Big\rceil\Big), \qquad N_{\text{RNNT}} = T + U, \qquad \text{joint-call speed-up} \le \frac{T+U}{\max(U, \lceil T/d_{\max} \rceil)}
$$

where:
- $\mathcal{D}$ is the duration set and $d_{\max}$ its maximum;
- $N$ counts joint calls in greedy decoding;
- the bound counts calls only. Encoder time is unchanged, so wall-clock speed-up is lower.

Step by step:
1. Every emitted token needs a call: $N \ge U$.
2. Every call moves at most $d_{\max}$ frames: $N \ge \lceil T/d_{\max} \rceil$.
3. Compare with RNN-T greedy at $T+U$.

**Break cases:**
- Duration set too coarse for fast speech: tokens with long durations skip frames that held the next token.
- Batched TDT advances by the minimum duration across the batch in the paper's batched inference, so batch speed-up depends on the slowest-advancing utterance (**O**, CLM-013).
- Loading a TDT checkpoint into an RNN-T decoder (or the reverse): the logit width differs by the number of durations (1030 vs 1025 in NeMo for a 1024-piece tokenizer); the error may be a shape mismatch or, worse, a silent slice that reads duration logits as tokens.

**Worked Example (synthetic, $T=10$ frames, output "hi"):**

| step | (token, duration) | $t$ before → after | output |
|---|---|---|---|
| 1 | (blank, 2) | 0 → 2 | |
| 2 | (h, 1) | 2 → 3 | h |
| 3 | (i, 0) | 3 → 3 | i |
| 4 | (blank, 4) | 3 → 7 | |
| 5 | (blank, 4) | 7 → 11 (stop, ≥ 10) | |

Five joint calls produce "hi"; RNN-T greedy needs $T + U = 12$, so 2.4x fewer calls. For $T=125$, $U=30$, $d_{\max}=4$: $N_{\text{TDT}} \ge 32$, so at most $155/32 = 4.84$x fewer calls than RNN-T (**D**, CLM-015). The paper's 1.98X and 2.19X are wall-clock ratios ($256/129$, $256/117$), well inside that bound.

Hypothesis for LAB D: the end-to-end speed-up is smaller than the joint-call reduction and shrinks as the encoder's share of compute grows or $T/U$ falls (**H**, CLM-028).

**Knowledge Check:** Why must blank never have duration 0? Why can a token have duration 0? What does the paper's repeated-digits result suggest about the LSTM prediction network? A NeMo TDT model with a 512-piece tokenizer and durations [0, 1, 2, 4, 8]: how wide is its joint output and what is the blank index? (Answer: 512 + 1 + 5 = 518, blank 512.)

**Guided Practice:** (a) Compute the joint-call bound for $T=375$ (30 s at 80 ms), $U=90$, $d_{\max}=4$ and for $d_{\max}=8$. (b) In NeMo source at the pinned commit, find where blank duration 0 is replaced by 1 and where time advances, and write the two lines in your trace.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) $d_{\max}=4$: $\max(90, 94) = 94$ calls, bound $465/94 \approx 4.95$x; $d_{\max}=8$: $\max(90, 47) = 90$, bound $465/90 \approx 5.17$x (now token-limited).
  - (b) `masked_fill_(torch.logical_and(durations == 0, blank_mask), 1)` and `time_indices.add_(durations * active_mask)` with file and line at the pinned commit.
- *Common Failure*: Quoting the paper's speed-up as the expected production speed-up without measuring encoder share.
- *Diagnostic Hint*: Profile encoder and decoder time separately before claiming any decoder speed-up.
- *Concept to Revisit*: Joint-call count; RNN-T step rule (Lesson 5.4).

**Learning Outcome:** Explain TDT's factorized output and recursion, bound its speed-up, and trace its frame-advance rule in source.

*(Effort: 60m instruction, 30m practice)*

### Lesson 5.6 — LM Fusion for Transducers: Shallow Fusion and Internal-LM Subtraction

**Engineering Question:** How do you add a target-domain text LM to a transducer whose prediction network already acts as a language model?

**Concepts & Definitions:**
- **Shallow fusion:** add $\lambda \log p_{\text{ext}}$ to each beam extension's score; Kannan et al. report 9.1% relative WER reduction on Google Voice Search for an attention model with a neural wordpiece LM (author-reported) (**O**, CLM-017).
- **Internal LM:** the E2E model's implicit language model, learned from its training transcripts and living mostly in the prediction network.
- **ILME:** estimate the internal-LM score by removing the acoustic components and subtract it during fusion; with 30K-hour RNN-T and AED models the authors report up to 15.5% (out-of-domain) and 6.8% (in-domain) relative WER reduction over shallow fusion (author-reported) (**O**, CLM-018).
- **Density-ratio view:** subtracting the source-domain LM and adding the target-domain LM approximates swapping the prior, a Bayes-rule argument.

**Mechanism Explanation:**
- A transducer trained on source-domain speech has learned source-domain word statistics. Adding an external LM counts language evidence twice for source-domain words and once for new ones.
- ILME removes one copy of the source prior so the external LM can move probability toward target-domain words.
- The internal-LM estimate is approximate. It is obtained by running the prediction and joint networks with the acoustic contribution removed, so its quality is model-specific.
- CTC heads have no prediction network, so their "internal LM" is weaker; the n-gram fusion of Lesson 5.2 is the usual path. For hybrid TDT-CTC models, both decoders can be compared on the same encoder.

**Quantitative Model / Derivation:**

$$
\text{score}_{\text{SF}}(y) = \log p_{\text{E2E}}(y \mid x) + \lambda \log p_{\text{ext}}(y), \qquad \text{score}_{\text{ILME}}(y) = \text{score}_{\text{SF}}(y) - \mu \log p_{\text{ILM}}(y)
$$

where:
- $\lambda$ is the external LM weight and $\mu$ the internal-LM weight, tuned on target-domain dev data;
- $p_{\text{ILM}}$ is the estimated internal LM;
- scores apply per beam extension (token) and accumulate over the hypothesis.

Step by step:
1. Score the extension with the transducer.
2. Add $\lambda$ times the external LM log-probability.
3. Subtract $\mu$ times the internal-LM log-probability.
4. Re-rank and prune the beam.

**Break cases:**
- $\mu$ tuned on in-domain data and applied out of domain: the subtraction removes useful priors.
- An external LM with a different tokenizer from the transducer: scores are misaligned per token.
- Fusion weights tuned with one beam width and deployed with another.

**Worked Example (synthetic per-token log scores, $\lambda=0.5$, $\mu=0.3$):**

| token | $\log p_{\text{E2E}}$ | $\log p_{\text{ext}}$ | $\log p_{\text{ILM}}$ | SF | ILME |
|---|---|---|---|---|---|
| X (source-domain word) | −1.0 | −2.0 | −0.4 | −2.0 | −1.88 |
| Y (target-domain word) | −1.6 | −1.0 | −2.0 | −2.1 | −1.5 |

Shallow fusion keeps X because the transducer's own prior favours it. ILME subtracts that prior and Y wins (**D**, CLM-020 gives the same log-linear form for CTC).

**Knowledge Check:** Why does ILME help more out of domain than in domain? What happens to ILME when $\mu$ is set equal to $\lambda$ and the external LM equals the internal LM?

**Guided Practice:** (a) Find the $\mu$ at which X and Y tie under ILME. (b) On a domain-shifted dev set, sweep $\lambda$ and $\mu$ for beam search on a transducer; report WER and the fraction of target-domain terms recognized.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) $-2.0 + 0.4\mu = -2.1 + 2.0\mu$ gives $\mu = 0.0625$.
  - (b) A $\lambda \times \mu$ grid with domain-term recall; the chosen point selected on dev only.
- *Common Failure*: Tuning on the test set or reporting only the best grid point.
- *Diagnostic Hint*: Inspect hypotheses where SF and ILME disagree; they show which prior is being removed.
- *Concept to Revisit*: Shallow fusion; internal LM.

**Learning Outcome:** Fuse an external LM into transducer decoding, decide whether to subtract the internal LM, and defend the weights with domain-sliced evidence.

*(Effort: 60m instruction, 30m practice)*

### Lesson 5.7 — Word Timestamps: Spikes, Spans, and Forced Alignment

**Engineering Question:** When a CTC or TDT model returns the right words, how accurate are the times attached to them, and how do you make them better?

**Concepts & Definitions:**
- **Spike:** the frame where CTC emits a non-blank argmax. Trained CTC networks tend to output spikes separated by strongly predicted blanks (Graves 2006, Figure 1 and Section 3.2) (**O**, CLM-002).
- **Greedy CTC timestamp:** NeMo's `GreedyCTCInfer` sets `hypothesis.timestamp` to the frame indices of non-blank argmax frames (**O**, CLM-021). These are spike positions, not word boundaries.
- **Forced alignment:** given the transcript, find the most probable CTC path (Viterbi) and read token spans from it. torchaudio's `forced_align` (blank default 0, batch size 1 only) and `merge_tokens` (spans from a frame label sequence) implement this (**O**, CLM-003).
- **Peaky CTC:** most frames inside a word go to blank. Zolkepli reports that MMS-300M forced paths on 11,025 clean TIMIT test words place a median 67% of in-word frames on blank, and the first character frame lands a median 33 ms after the human word start (IQR 10–53 ms) (author-reported) (**O**, CLM-022).
- **Label priors:** training CTC with label priors boosts paths with fewer blanks, giving less peaky posteriors; the authors report 12–40% improvement in boundary errors on Buckeye and TIMIT, similar to MFA on Buckeye and behind it on TIMIT (author-reported) (**O**, CLM-023).

**Mechanism Explanation:**
- CTC's objective is indifferent to where inside a word the label spike sits, as long as the collapse is right. Training finds paths with one spike per token and blank elsewhere because that is cheap.
- So a spike marks "the model was sure here", typically after the word has started. The span from first to last non-blank frame of a word is closer to the boundary, but still short of it when the word's ends are blank.
- Frame quantization adds ±half a frame: ±40 ms at 80 ms frames.
- On clean TIMIT Zolkepli reports word-boundary MAE of 19.1 ms for MFA, 37.5 ms for the torchaudio MMS procedure, 46.8 ms for ctc-forced-aligner defaults, 29.2 ms for ctc-forced-aligner span edges and 46.9 ms for WhisperX (author-reported) (**O**, CLM-022). The decoding rule alone (span edges versus defaults) moves the error by 17.6 ms on the same model.
- Production pattern: the Canary-1B-v2 report produces timestamps with the NeMo Forced Aligner using an auxiliary CTC model next to its AED model (author-reported) (**O**, CLM-025). Timestamps from AED models themselves belong to Speech Module 06.

**Quantitative Model / Derivation:**

$$
\pi^{*} = \arg\max_{\pi \in \mathcal{B}^{-1}(l)} \prod_{t=1}^{T} y^{t}_{\pi_t}, \qquad \text{start}_w = \Delta_{\text{enc}} \cdot t^{\text{first}}_w, \qquad \text{end}_w = \Delta_{\text{enc}} \cdot (t^{\text{last}}_w + 1), \qquad |\epsilon_{\text{quant}}| \le \frac{\Delta_{\text{enc}}}{2}
$$

where:
- $\pi^{*}$ is the Viterbi path constrained to the known transcript (same lattice as Lesson 5.1 with max instead of sum);
- $t^{\text{first}}_w$, $t^{\text{last}}_w$ are the first and last non-blank frames of word $w$ on $\pi^{*}$;
- $\Delta_{\text{enc}}$ is the encoder frame duration and $\epsilon_{\text{quant}}$ the quantization error relative to frame centres.

Step by step:
1. Run the encoder; keep log-probabilities and the frame duration.
2. Force-align the known transcript; reject utterances with $T < U + r$.
3. Merge the frame path into token spans.
4. Group token spans into words with the tokenizer's word-boundary marker.
5. Convert frames to seconds with the true frame duration, including any feature offset.

**Break cases:**
- Using greedy spike indices as word starts in subtitles: words appear late.
- Converting frames with the wrong frame duration (40 ms vs 80 ms): times drift linearly through the file.
- Forced alignment on a wrong transcript: the aligner still returns spans, now for the wrong words.
- Blank index mismatch between the model and `forced_align` (default 0).

**Worked Example (synthetic, 80 ms frames):** frame labels `_ _ h h _ i _ _` (frames 0–7).
- Spans from merging: h = frames 2–3, i = frame 5.
- Span-edge word "hi": start $2 \cdot 0.08 = 0.16$ s, end $6 \cdot 0.08 = 0.48$ s.
- Greedy spike timestamps: frames [2, 3, 5]; the first spike gives the same start here, but in real peaky output the spike usually lands later than the first in-word frame.
- Quantization: ±0.04 s at 80 ms frames.

Hypothesis for LAB E: spike start times are biased late against a reference, and span edges from forced alignment do not remove that start bias; they mainly change word ends (**H**, CLM-029). When the greedy text equals the transcript, the greedy path is also the best forced path, so both methods give the same start frame.

**Knowledge Check:** Why is a CTC spike a confidence event and not a boundary event? Which two independent errors make up a timestamp error at 80 ms frames?

**Guided Practice:** (a) For the worked example at 40 ms frames, give start, end and quantization bound. (b) Force-align 50 utterances with a reference alignment; report signed start error and MAE for spike times and span edges.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) Start 0.08 s, end 0.24 s, bound ±0.02 s.
  - (b) Per-word signed errors with median and bootstrap interval for both methods.
- *Common Failure*: Reporting MAE only, which hides a constant late bias that a fixed offset could remove.
- *Diagnostic Hint*: Plot signed start error against word duration; a constant shift and a duration-dependent shift have different fixes.
- *Concept to Revisit*: Spike versus span; frame duration.

**Learning Outcome:** Produce word timestamps by forced alignment, quantify their bias and spread, and choose between spike, span-edge and prior-trained aligners.

*(Effort: 60m instruction, 30m practice)*

## 05 Literature & Production Source Map

**REFERENCE / BASELINE**
- [Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks](https://www.cs.toronto.edu/~graves/icml_2006.pdf) — Graves, Fernández, Gomez, Schmidhuber, Proc. 23rd ICML (2006), pp. 369–376, doi 10.1145/1143844.1143891. Reading pointers: Section 3.1 Eq. 2–3 (paths and $\mathcal{B}$), Section 3.2 (best path, prefix search), Section 4.1 Eq. 5–8 (forward recursion), Table 1 (**O**, CLM-001, CLM-002).
- [Sequence Transduction with Recurrent Neural Networks](https://arxiv.org/abs/1211.3711) — Graves (2012), ICML 2012 Representation Learning workshop. Checked at abstract level; the recursion used here is the TDT paper's restatement (**O**, CLM-008).
- [Conformer](https://arxiv.org/abs/2005.08100) — Gulati et al., Interspeech 2020. Reading pointers: Figure 1, Eq. 1, Table 1, Table 2 (**O**, CLM-005).
- [Pruned RNN-T](https://arxiv.org/abs/2206.13236) — Kuang et al. (2022). Abstract-level check (**O**, CLM-011).
- [Shallow fusion analysis](https://arxiv.org/abs/1712.01996) — Kannan et al. (2017). Abstract-level check (**O**, CLM-017).
- [Internal LM estimation](https://arxiv.org/abs/2011.01991) — Meng et al., SLT 2021. Abstract-level check (**O**, CLM-018).

**CURRENT DEFAULT** (the module's recommended baseline, derived from CLM-006, CLM-011, CLM-013 and CLM-024; not a survey of industry adoption): a FastConformer or Conformer encoder with subword tokenizer; a TDT or RNN-T head trained with a pruned or fused transducer loss, with an auxiliary CTC head; greedy decoding for throughput-bound services and beam search plus a tuned external LM where domain words matter; word times from forced alignment with measured bias, not from spikes.

**WORKLOAD-DEPENDENT:**
- subsampling factor (4x vs 8x) against token rate and timing needs (Lesson 5.3);
- CTC versus TDT versus AED: CTC/TDT for RTFx, AED for best average WER on the Open ASR Leaderboard (author-reported) (**O**, CLM-024);
- duration set, LM weights, ILME weight, beam width;
- [TDT](https://arxiv.org/abs/2304.06795) speed-ups (ICML 2023, PMLR 202) are wall-clock on the paper's setup (**O**, CLM-013); multi-blank RNN-T ([arXiv 2211.03541](https://arxiv.org/abs/2211.03541), ICASSP 2023) is its predecessor (**O**, CLM-016);
- [Fast Conformer](https://arxiv.org/abs/2305.05084), ASRU 2023 (**O**, CLM-006);
- label-prior CTC for alignment ([arXiv 2406.02560](https://arxiv.org/abs/2406.02560), ICASSP 2024) (**O**, CLM-023).

**FRONTIER / NEWER WORK** (author-reported; none replaces a measured baseline):
- [Canary-1B-v2 & Parakeet-TDT-0.6B-v3: Efficient and High-Performance Models for Multilingual ASR and AST](https://arxiv.org/abs/2509.14128) — Sekoyan et al. (2025): 600M-parameter multilingual TDT for 25 languages; CTC-based forced alignment for timestamps beside an AED model (**O**, CLM-025).
- [Open ASR Leaderboard: Towards Reproducible and Transparent Multilingual and Long-Form Speech Recognition Evaluation](https://arxiv.org/abs/2510.06961) — Srivastav et al. (2025): 86 systems, 12 datasets, WER and RTFx (**O**, CLM-024).
- [Pruned CTC for Memory-Efficient Large-Vocabulary ASR Training](https://arxiv.org/abs/2609.33645) — Yang et al. (2026): exact CTC restricted to target tokens plus blank; 5.1x memory reduction at 17% step overhead with a 180K vocabulary and Zipformer-M (**O**, CLM-026).
- [Flash RNN-T: Memory-Efficient Joint Network and Transducer Loss Computation](https://arxiv.org/abs/2610.23409) — Ashraf (2026): fused, optionally tiled joint and loss (**O**, CLM-027).
- [Where Words Begin and End](https://arxiv.org/abs/2610.17782) — Zolkepli (2026): peaky blanks make aligners start words late; aligner MAE table on TIMIT (**O**, CLM-022).
- Not covered and not cited: Zipformer, CR-CTC, InterCTC and Emformer are known related work whose content was not read for this revision.

**LEGACY / INSUFFICIENT:**
- greedy CTC spike indices reported as word boundaries;
- RNN-T trained with a dense joint at large $V$ and $U$ without a memory budget;
- LM weights tuned on test or with a fixed default $\beta$;
- a paper's speed-up quoted as a production speed-up without encoder/decoder profiling;
- character CTC on 80 ms frames without a feasibility count;
- mixing blank-index conventions across loss, decoder and aligner.

**PRODUCTION SOURCE TRACE**

| Repository @ commit | File | Symbol | What to observe |
|---|---|---|---|
| pytorch/audio @ `efaadd2ab0a31d871c9bb6b05262e302d07d4fe8` | `src/torchaudio/functional/_alignment.py` | `forced_align` (L12), `merge_tokens` (L96) | blank=0 default; `ValueError` if blank in targets; length bound; batch size 1 (**O**, CLM-003) |
| pytorch/audio @ same | `src/torchaudio/functional/functional.py` | `rnnt_loss` (L1747) | logits (B, T, U+1, C); blank=-1 → last class; fused log-softmax (**O**, CLM-009) |
| k2-fsa/k2 @ `527bfa80d45e3eba7f14d8e98d8d6474b6854c62` | `k2/python/k2/rnnt_loss.py` | `rnnt_loss_simple` (L228), `get_rnnt_prune_ranges` (L636), `rnnt_loss_pruned` (L1351) | monotonic (B, T, s_range) windows (**O**, CLM-011) |
| k2-fsa/icefall @ `380850824ac01049cedcc6cd667fdbc6fd372496` | `egs/librispeech/ASR/zipformer/model.py`, `train.py` | `AsrModel.forward_transducer`; `--prune-range` | simple → ranges → pruning → pruned loss; defaults 5 / 0.25 / 0.5 (**O**, CLM-011) |
| NVIDIA/NeMo @ `085f576a789000f2d0e4de5a71677080c46979f4` | `examples/asr/conf/fastconformer/hybrid_transducer_ctc/fastconformer_hybrid_tdt_ctc_bpe.yaml` | encoder, `tdt_durations`, loss | 8x `dw_striding`, durations [0..4], sigma 0.02, omega 0.1, CTC weight 0.3 (**O**, CLM-006) |
| NVIDIA/NeMo @ same | `nemo/collections/asr/parts/submodules/transducer_decoding/tdt_label_looping.py` | `GreedyBatchedTDTLabelLoopingComputer` (L199) | token/duration split; blank duration 0 → 1; time advance (**O**, CLM-014) |
| NVIDIA/NeMo @ same | `nemo/collections/asr/modules/rnnt.py`; `nemo/collections/asr/models/rnnt_bpe_models.py` | `RNNTJoint.__init__` (L1471-1473); `cfg.joint.num_classes = len(vocabulary)` (L241) | joint width = vocabulary + 1 blank + `num_extra_outputs` (1030 for 1024 pieces and 5 durations) (**O**, CLM-030) |
| NVIDIA/NeMo @ same | `nemo/collections/asr/parts/submodules/ctc_greedy_decoding.py` | `GreedyCTCInfer._greedy_decode_logprobs` (L335) | timestamps = non-blank argmax frames (**O**, CLM-021) |
| NVIDIA/NeMo @ same | `nemo/collections/asr/parts/submodules/ctc_beam_decoding.py` | `BeamCTCInfer`, `BeamCTCInferConfig` | `ngram_lm_alpha` = LM weight, `beam_beta` = word insertion weight (**O**, CLM-019) |

Scope statement: all traces are static readings at the listed commits. torchaudio is in a maintenance phase; re-check symbol presence before depending on it. NeMo's joint-width convention (blank appended after the tokenizer pieces) is a NeMo choice, not the TDT paper's counting; assert the width at load time rather than assuming either.

### LAYER 2: ENGINEERING PRACTICE LAYER

## 06 Engineering Labs

All labs follow `PREDICT → BUILD → MEASURE → EXPLAIN → BREAK → IMPROVE → FALSIFY`.

### LAB A — CTC Loss, Feasibility, and n-gram Decoding

- **Objective:** implement the CTC forward recursion, match a library loss, and decode with an n-gram LM whose weights are tuned on dev.
- **Pre-Registered Hypothesis:** the hand recursion matches `torch.nn.functional.ctc_loss` to numerical tolerance; utterances with $T < U + r$ are exactly those with infinite loss; a tuned $(\alpha_{LM}, \beta)$ lowers dev WER while a large $\beta$ raises insertions.
- **Independent Variables:** target length and repeats, $T$, LM weight, word bonus, beam width.
- **Dependent Variables:** loss values, infeasible-utterance count, WER split into substitutions/insertions/deletions, decode time.
- **Break & Falsify:** put the blank index in the target; swap blank 0 and last-class conventions; set $\beta$ to 3; use an LM trained on differently normalized text.
- **Alignment:** Lessons 5.1 and 5.2.
- **Effort Estimate:** 3h.

### LAB B — Subsampling, Frame Rate, and Feasibility

- **Objective:** compare 4x and 8x subsampling on the same data and tokenizers, measuring cost, feasibility and WER.
- **Pre-Registered Hypothesis:** 8x roughly halves encoder frames and cuts attention memory about 4x; with a character tokenizer it creates infeasible utterances on fast speech, and with a 1024-piece BPE it does not.
- **Independent Variables:** subsampling factor, tokenizer (character vs BPE), speaking-rate slice.
- **Dependent Variables:** $T$, peak memory, encoder time, infeasible count, greedy CTC WER with uncertainty.
- **Break & Falsify:** speed-perturb audio to 1.3x; change feature hop without changing frame-to-time conversion.
- **Alignment:** Lesson 5.3.
- **Effort Estimate:** 3h.

### LAB C — Transducer Memory: Dense, Pruned, and Fused

- **Objective:** measure training memory and time for dense RNN-T loss, k2 pruned loss and (if available) a fused kernel.
- **Pre-Registered Hypothesis:** dense memory grows linearly in padded $U$ and is a small multiple of $B\,T\,(U+1)\,V\,b$ at the training peak (logits, log-softmax and their gradients are all $V$ wide); pruned memory is nearly flat in $U$; too small `s_range` degrades dev WER.
- **Independent Variables:** padded $U$, $V$, batch size, `s_range`, loss implementation, length bucketing.
- **Dependent Variables:** peak memory, step time, loss value agreement, dev WER after a fixed budget.
- **Break & Falsify:** disable length bucketing; set `s_range` to 1 and 2; swap blank convention between loss and decoder.
- **Alignment:** Lesson 5.4.
- **Effort Estimate:** 4h.

### LAB D — TDT versus RNN-T Decoding and LM Fusion

- **Objective:** measure the decoding speed-up of TDT over RNN-T on the same encoder, and compare shallow fusion and ILME on a domain-shifted set.
- **Pre-Registered Hypothesis:** joint calls drop by about $\bar d\,(1+U/T)$, where $\bar d$ is the mean emitted duration (RNN-T needs $T+U$ calls, TDT about $T/\bar d$), the end-to-end speed-up is smaller and depends on $T/U$ and encoder share (**H**, CLM-028); ILME beats shallow fusion on domain terms out of domain.
- **Independent Variables:** decoder head, duration set, batch size, $T/U$ slice, $\lambda$, $\mu$, beam width.
- **Dependent Variables:** joint calls, decoder time, encoder time, RTFx, WER, domain-term recall.
- **Break & Falsify:** use a test set of repeated digits; batch utterances of very different lengths; load a NeMo TDT checkpoint (1030-wide joint for 1024 pieces) into a 1025-wide RNN-T decoding path and record whether it fails loudly or decodes garbage.
- **Alignment:** Lessons 5.5 and 5.6.
- **Effort Estimate:** 4h.

### LAB E — Word Timestamps and Aligner Bias

- **Objective:** produce word timestamps three ways (greedy spikes, forced-alignment span edges, a prior-trained or external aligner if available) and measure their error.
- **Pre-Registered Hypothesis:** spike start times are biased late beyond half a frame; on correctly decoded words, span edges leave the start error unchanged and change only the end error (**H**, CLM-029).
- **Independent Variables:** timestamp method, frame rate, noise or codec condition, word duration.
- **Dependent Variables:** signed start/end error, MAE, bias by word duration, bootstrap intervals.
- **Break & Falsify:** align against a wrong transcript; use the wrong frame duration; mismatch blank index with `forced_align`.
- **Alignment:** Lesson 5.7.
- **Effort Estimate:** 3h.

**Runnable arithmetic check (CPU, synthetic; not a quality experiment):**
```python
import itertools
import math

def collapse(path, blank="_"):
    merged = [k for k, _ in itertools.groupby(path)]
    return "".join(c for c in merged if c != blank)

# Lesson 5.1: collapse, toy CTC likelihood, feasibility
assert collapse("hh_e_ll_loo") == "hello"
assert collapse("hhellloo") == "helo"
assert collapse("a_ab_") == "aab" and collapse("_aa__abb") == "aab"
P = [{"_": .2, "a": .7, "b": .1}, {"_": .5, "a": .2, "b": .3}, {"_": .3, "a": .1, "b": .6}]
def path_prob(p):
    return math.prod(P[t][c] for t, c in enumerate(p))
paths = ["".join(p) for p in itertools.product("_ab", repeat=3) if collapse("".join(p)) == "ab"]
assert sorted(paths) == sorted(["aab", "abb", "_ab", "a_b", "ab_"])
brute = sum(path_prob(p) for p in paths)

def ctc_forward(P, target, blank="_"):
    ext = [blank]
    for c in target:
        ext += [c, blank]
    S, T = len(ext), len(P)
    a = [[0.0] * S for _ in range(T)]
    a[0][0], a[0][1] = P[0][ext[0]], P[0][ext[1]]
    for t in range(1, T):
        for s in range(S):
            v = a[t - 1][s] + (a[t - 1][s - 1] if s >= 1 else 0.0)
            if s >= 2 and ext[s] != blank and ext[s] != ext[s - 2]:
                v += a[t - 1][s - 2]
            a[t][s] = v * P[t][ext[s]]
    return a[T - 1][S - 1] + a[T - 1][S - 2], S

fwd, S = ctc_forward(P, "ab")
assert S == 5 and math.isclose(brute, fwd) and math.isclose(fwd, 0.507)
assert math.isclose(path_prob("a_b"), 0.21) and math.isclose(path_prob("aab"), 0.084)
aa_paths = [p for p in ("".join(q) for q in itertools.product("_ab", repeat=3)) if collapse(p) == "aa"]
assert aa_paths == ["a_a"] and math.isclose(path_prob("a_a"), 0.035)

def min_frames(y):
    return len(y) + sum(1 for i in range(1, len(y)) if y[i] == y[i - 1])
assert min_frames("hello") == 6 and min_frames("aabbc") == 7
assert 2 * 5 + 1 == 11 and 11 * 50 == 550 and 11 * 25 == 275

# Lesson 5.2: best path vs best labelling, fusion scores
assert math.isclose(0.6 ** 2, 0.36) and math.isclose(0.4 ** 2 + 2 * 0.4 * 0.6, 0.64)
def fused(ctc, lm, words, alpha, beta):
    return ctc + alpha * lm + beta * words
A, B = (-4.0, -6.0, 2), (-3.6, -9.5, 4)
assert math.isclose(fused(*A, 0.5, 0.0), -7.0) and math.isclose(fused(*B, 0.5, 0.0), -8.35)
assert math.isclose(fused(*A, 0.5, 1.0), -5.0) and math.isclose(fused(*B, 0.5, 1.0), -4.35)
assert math.isclose(fused(*A, 0.5, 0.675), fused(*B, 0.5, 0.675))

# Lesson 5.3: frame rates, attention ratio, feasibility
assert 30 * 100 == 3000 and 3000 // 8 == 375
assert round(10 / 0.04) == 250 and round(10 / 0.08) == 125
assert (250 / 125) ** 2 == 4.0
assert 2 * 15 + 1 == 31 and 31 > 2 * 12.5 and 31 <= 2 * 25
assert 4 * 18 + 2 == 74 and 74 <= 4 * 25 and 74 > 4 * 12.5

# Lesson 5.4: alignment count, memory, pruning, greedy calls
def rnnt_paths(T, U):
    return sum(1 for seq in itertools.product("BL", repeat=T + U)
               if seq.count("B") == T and seq[-1] == "B")
assert rnnt_paths(3, 2) == math.comb(4, 2) == 6
assert rnnt_paths(4, 3) == math.comb(6, 3) == 20
assert 250 * 61 * 1024 == 15_616_000 and 250 * 61 * 1024 * 4 == 62_464_000
assert 32 * 62_464_000 == 1_998_848_000
assert 250 * 1024 * 4 == 1_024_000 and 62_464_000 // 1_024_000 == 61
assert 250 * 5 * 1024 * 4 == 5_120_000 and math.isclose(61 / 5, 12.2)
assert 125 + 30 == 155
assert 16 * 250 * 81 * 1024 * 2 == 663_552_000

# Lesson 5.5: TDT trace and joint-call bounds
assert 1024 + 5 == 1029                      # TDT paper: 1024 already includes blank
V_nemo, n_dur = 1024, 5                      # NeMo: tokenizer pieces, blank appended
assert V_nemo + 1 + n_dur == 1030 and (V_nemo + 1 + n_dur) - n_dur == 1025
assert 512 + 1 + 5 == 518
t, calls, out = 0, 0, []
for tok, d in [("_", 2), ("h", 1), ("i", 0), ("_", 4), ("_", 4)]:
    calls += 1
    if tok != "_":
        out.append(tok)
    t += max(d, 1) if tok == "_" else d
assert t == 11 and calls == 5 and "".join(out) == "hi"
assert math.isclose((10 + 2) / 5, 2.4)
assert max(30, math.ceil(125 / 4)) == 32 and round(155 / 32, 2) == 4.84
assert round(256 / 129, 2) == 1.98 and round(256 / 117, 2) == 2.19
assert max(90, math.ceil(375 / 4)) == 94 and round(465 / 94, 2) == 4.95
assert max(90, math.ceil(375 / 8)) == 90 and round(465 / 90, 2) == 5.17

# Lesson 5.6: shallow fusion vs ILME
def sf(e2e, ext, lam):
    return e2e + lam * ext
def ilme(e2e, ext, ilm, lam, mu):
    return sf(e2e, ext, lam) - mu * ilm
X, Y = (-1.0, -2.0, -0.4), (-1.6, -1.0, -2.0)
assert math.isclose(sf(X[0], X[1], 0.5), -2.0) and math.isclose(sf(Y[0], Y[1], 0.5), -2.1)
assert math.isclose(ilme(*X, 0.5, 0.3), -1.88) and math.isclose(ilme(*Y, 0.5, 0.3), -1.5)
assert math.isclose(ilme(*X, 0.5, 0.0625), ilme(*Y, 0.5, 0.0625))

# Lesson 5.7: spans and timestamps
frames = ["_", "_", "h", "h", "_", "i", "_", "_"]
spans, prev = [], None
for i, tok in enumerate(frames):
    if tok != "_" and tok == prev:
        spans[-1][2] = i + 1
    elif tok != "_":
        spans.append([tok, i, i + 1])
    prev = tok
assert spans == [["h", 2, 4], ["i", 5, 6]]
assert math.isclose(spans[0][1] * 0.08, 0.16) and math.isclose(spans[-1][2] * 0.08, 0.48)
assert math.isclose(spans[0][1] * 0.04, 0.08) and math.isclose(spans[-1][2] * 0.04, 0.24)
assert [i for i, tok in enumerate(frames) if tok != "_"] == [2, 3, 5]
assert math.isclose(0.08 / 2, 0.04) and math.isclose(0.04 / 2, 0.02)
assert math.isclose(46.8 - 29.2, 17.6)
```

## 07 Break / Incident Scenarios

### Incident 05.1 — Lower WER, Late Subtitles, and a Training Job That Stopped Learning

**Incident Symptoms:**
A release swaps a 4x Conformer RNN-T for an 8x FastConformer hybrid TDT-CTC model and adds an n-gram LM to the CTC path used for subtitles. Offline WER on the main test set improves. Customers report subtitle words appearing late and some short words missing; insertion rate on long calls rose; the next fine-tuning run on a new character-level accent set shows a flat loss with many zeroed batches; a forced-alignment batch job fails on some files with `ValueError`.

**Diagnostic Protocol (Task):**
1. **Form Competing Hypotheses:** frame-duration mismatch in time conversion (40 ms vs 80 ms); spike timestamps used as starts; peaky-CTC aligner bias; feasibility failures ($T < U + r$) masked by `zero_infinity` under a character tokenizer at 80 ms; blank-index mismatch between the new model and `forced_align` (default 0) or the decoder; LM word bonus tuned on short utterances; LM text normalization mismatch; TDT duration skipping short words; data or traffic shift.
2. **Identify Missing Evidence:** model, tokenizer and blank-index manifests; encoder frame duration; per-utterance $T$, $U$, $r$; count of infinite or zeroed losses; decoder config ($\alpha_{LM}$, $\beta$, beam); timestamp method used by the subtitle service; reference alignments for a sample; WER error types by utterance length.
3. **Design Discriminating Measurements:** recompute times from frames with both durations and compare drift patterns (linear drift means wrong duration; constant shift means spike bias); count $T < U + r$ in the new training manifest; replay decoding with $\beta$ at 0 and the dev-tuned value on long calls; force-align a sample with explicit `blank=` and compare spans to references; compare TDT and auxiliary CTC transcripts for missing short words.
4. **Rank Explanations:** order by which measurement first diverges from the old release; do not attribute late subtitles to the model before excluding time conversion and timestamp method.
5. **Intervene:** fix the frame duration in time conversion; switch subtitles to forced-alignment span edges with a measured offset; switch the fine-tuning set to the model's subword tokenizer or drop infeasible items; set blank index explicitly at every API boundary; re-tune $\beta$ on long-form dev.
6. **Remeasure:** signed start error and MAE against references, insertion and deletion rates by length, infeasible count, loss curve without masking, alignment job error rate, and WER with uncertainty on the original and new slices.

### LAYER 3: MASTERY / ASSESSMENT LAYER

## 08 Mastery Assessment

### Enterprise Transfer Problem — Multilingual Contact-Center Transcription with Redaction

Design ASR for a contact center in three languages: transcripts feed analytics, and word timestamps drive audio redaction of card numbers (digit strings) within a ±100 ms contract. Throughput must handle a nightly backlog on a fixed GPU budget, and a product catalog of new terms changes weekly.

**Required Deliverables:**
1. encoder and head choice (CTC, RNN-T, TDT, hybrid) with subsampling factor, tokenizer and a feasibility count on real call audio;
2. one hand-verified CTC likelihood or alignment on a toy target, plus a library match;
3. transducer training memory budget with dense, pruned or fused loss, and the chosen `s_range` or kernel;
4. decoding plan: greedy versus beam, external LM with $(\alpha_{LM}, \beta)$ or $(\lambda, \mu)$ tuned on dev, and catalog-term recall;
5. measured TDT versus RNN-T (or CTC) throughput with encoder and decoder time separated;
6. repeated-digit test results, since card numbers are repeated-digit strings;
7. word-timestamp method with signed error, MAE and the share of digits inside ±100 ms;
8. pinned source trace for loss, decoder and aligner, including every blank-index convention;
9. an incident diagnosis separating feasibility, acoustic, search/fusion and timing loss.

## 09 Required Evidence & Rubric

### Required Artifact: ASR Alignment Trace and Release Report

Submit model/tokenizer/blank manifests, feasibility counts, loss and memory measurements, decoder grids, throughput profiles, timestamp error distributions, source trace and the rollback decision.

### Rubric Dimensions

- **Mechanism:** *Insufficient* says "the model outputs text". *Competent* explains blank, collapse, transducer steps and durations. *Strong* links each symptom to feasibility, acoustic, search or timing loss.
- **Mathematics:** *Insufficient* quotes the CTC formula. *Competent* computes likelihoods, bounds and memory. *Strong* derives bounds from the lattice and checks them against measurements.
- **Decoding:** *Insufficient* uses library defaults. *Competent* tunes LM weights on dev. *Strong* separates insertion/deletion effects and domain-term recall and justifies ILME or not.
- **Performance:** *Insufficient* quotes paper speed-ups. *Competent* measures RTFx. *Strong* separates encoder, decoder and joint calls and explains the gap to the bound.
- **Timing:** *Insufficient* uses spike times. *Competent* force-aligns. *Strong* measures signed bias and spread against references and states the contract share.
- **Operations:** *Insufficient* ignores conventions. *Competent* pins versions. *Strong* asserts blank index and frame duration at every boundary and has a rollback.

## 10 Capability Traceability Matrix

| Capability | Taught | Practiced | Assessed | Evidence (artifact reviewers open) |
|---|---|---|---|---|
| CTC objective and feasibility | 5.1 | 5.1 Guided Practice (a) "aa" enumeration, (b) loss vs $T$; LAB A | Mastery deliverables 1–2; Incident 05.1 step 3 (infeasible count) | LAB A recursion-vs-library match and infeasible-utterance list |
| CTC decoding and n-gram fusion | 5.2 | 5.2 Guided Practice (a) tie $\beta$, (b) $\alpha_{LM} \times \beta$ grid; LAB A | Mastery deliverable 4; Incident 05.1 step 3 (word bonus replay) | LAB A decoder grid with S/I/D split |
| Encoder frame rate and subsampling | 5.3 | 5.3 Guided Practice; LAB B | Mastery deliverable 1; Incident 05.1 steps 1–3 | LAB B 4x vs 8x table with feasibility counts |
| Transducer lattice and memory | 5.4 | 5.4 Guided Practice (a) sizing, (b) dense vs pruned; LAB C | Mastery deliverable 3 | LAB C memory-vs-$U$ plot and `s_range` sweep |
| TDT frame skipping | 5.5 | 5.5 Guided Practice (a) bounds, (b) source trace; LAB D | Mastery deliverables 5–6 | LAB D joint calls, encoder/decoder time, RTFx, repeated-digit WER |
| Transducer LM fusion | 5.6 | 5.6 Guided Practice; LAB D | Mastery deliverable 4 | LAB D $\lambda \times \mu$ grid with domain-term recall |
| Word timestamps | 5.7 | 5.7 Guided Practice (a) conversion, (b) bias measurement; LAB E | Mastery deliverable 7; Incident 05.1 steps 3–6 | LAB E signed error distributions per method |
| Pinned source trace | 5.1, 5.4, 5.5, 5.7; §05 Production Source Trace | LABs A, C, D, E source reading | Mastery deliverable 8 | Trace of `forced_align`, `rnnt_loss`, `get_rnnt_prune_ranges`, TDT label looping and CTC greedy/beam at pinned commits |

## 11 Exit Criteria & Module Wrap-Up

### Exit Criteria

A learner passes when they can compute a CTC likelihood and its feasibility bound, decode with a tuned external LM, choose subsampling and tokenizer together, size and prune a transducer loss, bound and measure TDT speed-up, decide on internal-LM subtraction, and deliver word timestamps with measured bias, all with blank-index and frame-duration conventions stated at every boundary.

### Module Wrap-Up (Final Mental Model Reconstruction)

CTC and transducers are alignment models sitting on a frame classifier. Every number in a release (WER, RTFx, memory, timing) is set by four things: the frame budget, the lattice the loss sums over, the search that picks a path, and the rule that turns frames into seconds. Measure each one separately before changing any of them.

### Cost & Telemetry Hook

- [Lesson 22.1](../../advanced-ai-engineering/22-ai-economics/README.md): cost per audio hour that meets the declared WER and timing contract, with encoder and decoder GPU time separated.
- [Lesson 22.4](../../advanced-ai-engineering/22-ai-economics/README.md): reuse of cached encoder outputs counts only if model, feature extractor and frame duration match.
- [Lesson 23.1](../../advanced-ai-engineering/23-observability-reliability/README.md) and [Lesson 23.4](../../advanced-ai-engineering/23-observability-reliability/README.md): emit model and tokenizer version, blank index, frame duration, infeasible-utterance rate, decoder config, joint calls per second of audio, and timestamp method; alert on RTFx and insertion rate, not on loss alone.

## 12 Competency Targets

```yaml
competency:
  sfia: 5
  bloom: Evaluate -> Create
  solo: Relational -> Extended Abstract
  dreyfus: Competent
```
