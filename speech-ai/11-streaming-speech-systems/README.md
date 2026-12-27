# Speech Module 11 — Streaming Speech Systems

## 00 Why This Module Exists

An offline ASR or TTS model answers "what was said" or "how should this sound." A streaming system must also answer "how soon" and "how stable," while audio is still arriving and while the listener is already waiting.
- Latency is not one number. It is waiting for audio, waiting for future context, waiting for confirmation, computing, transporting, and buffering.
- A streaming transcript can be fast and wrong, then rewritten. Users see the rewrites.
- A streaming voice can start fast and then stutter, because generation fell behind playback.

```mermaid
flowchart LR
    MIC["mic capture"] --> NET1["transport (RTP / WebSocket)"] --> VAD["VAD + endpointing"] --> ASR["chunked ASR: partial -> committed"]
    ASR --> APP["application / LLM"] --> TTS["streaming TTS"] --> NET2["transport"] --> JB["reorder buffer + playout delay"] --> SPK["playback"]
```
- Legend: VAD: voice activity detection; ASR: automatic speech recognition; TTS: text-to-speech; RTP: Real-time Transport Protocol.

This module teaches one knowledge type: **the latency, stability, and capacity mechanics of streaming speech**. It covers chunked and lookahead-bounded encoders, commit policies for offline models run in streaming mode (LocalAgreement, AlignAtt), fixed-delay stream models, real-time factor (RTF) and stream capacity, VAD-gated endpointing as a latency term, streaming TTS, and the packet-reorder and playout buffers on the listener side.

Scope boundaries:
- Sample rates, frames and hop sizes belong to Speech Module 01; log-mel features to Speech Module 02.
- CTC, RNN-T and Conformer architecture and decoding belong to Speech Module 05; Whisper-style encoder-decoder internals (tokenizer, 30 s window, long-form heuristics) belong to Speech Module 06.
- VAD model internals and diarization belong to Speech Module 07. Here VAD appears only as a frame size and a latency term.
- TTS model families belong to Speech Modules 08-10; here only their streaming behavior.
- Latency metric definitions for evaluation, with confidence intervals, belong to Speech Module 12.
- The turn-taking state machine, barge-in policy, and full-duplex speech LMs belong to Speech Module 13.
- Queueing theory builds on core [Module 04](../../advanced-ai-engineering/04-serving-scheduling-capacity/README.md); media clocks and RTP timestamps on core [Module 21](../../advanced-ai-engineering/21-multimodal-ai-systems/README.md), Lesson 21.4.

**Research cutoff:** 2026-11-29.
- Pinned sources were re-read on 2026-11-30 at the commits listed in §05: `ufal/whisper_streaming`, `ufal/SimulStreaming`, `wenet-e2e/wenet`, `snakers4/silero-vad`, `wiseman/py-webrtcvad`, `kyutai-labs/delayed-streams-modeling`, and `aiortc/aiortc`; libwebrtc NetEq was read on 2026-12-01 (design doc and delay-manager headers).
- 2025-2026 papers were read at abstract level, except VibeVoice-ASR-Streaming and Selective Lookahead, whose latency definitions were read in the arXiv full text. Emformer's setup, latency definition and Tables 1-3 were read in full text. Every paper number is author-reported and was not reproduced.
- All per-update compute times in worked examples are hypothetical inputs, not measurements.
- No `TODO_VERIFY` items remain. The chunk and right-context settings of current production runtimes are not given here; reading them from your own runtime's configuration is an exercise in LAB B.

**Module Orientation**

- **Engineering problem:** deliver transcripts and synthesized audio within a latency budget, with stable partial output, no playback gaps, and a known number of concurrent streams per device.
- **What you will do:**
  - decompose committed-word latency into algorithmic, compute, and transport terms;
  - compute the true lookahead of a chunk-masked encoder from its masks and depth;
  - trace LocalAgreement-2 and AlignAtt commit policies in pinned source;
  - compute per-stream RTF and capacity, and diagnose lag that grows over time;
  - budget endpointing and decide when speculative execution pays;
  - size a streaming-TTS playout delay and separate it from packet reordering.
- **Environment:** Python 3.10+, a streaming-capable ASR runtime (`whisper_streaming` or `SimulStreaming` with a Whisper backend, or a WeNet/U2 chunked model), a VAD (Silero or WebRTC VAD), any streaming TTS, and a real-time audio replayer with injectable network delay, loss, and reordering. CPU suffices for single streams and all arithmetic; a GPU is optional for concurrency tests.
- **Evidence rule:** separate source observations (**O**), derivations (**D**), and hypotheses that need measurement (**H**). Paper numbers stay scoped to the authors' model, data, and hardware.
- **If You Only Have One Week**: Lessons 11.1, 11.4, 11.7. They give the latency budget, the capacity arithmetic, and the playout bound; every other decision in the module plugs into those three.

## 01 Baseline Assumptions

- Speech Module 01: sample rate, frame, hop; converting samples to seconds.
- Speech Modules 05 and 06: which ASR families emit tokens before the utterance ends (transducers, CTC) and which need the whole window (attention encoder-decoder).
- Core [Module 04](../../advanced-ai-engineering/04-serving-scheduling-capacity/README.md): utilization, queueing delay, and why delay grows without bound when arrival rate exceeds service rate.
- Core [Module 21](../../advanced-ai-engineering/21-multimodal-ai-systems/README.md), Lesson 21.4: RTP timestamps and media clocks.
- Mathematical prerequisites: arithmetic series, uniform distributions, floor, longest common prefix, and maxima over an interval.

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
  instruction: 5h
  guided_practice: 3h
  labs: 14h
  assessment: 2h
  source_trace: 1.5h
  total: 25.5h
```

Lesson instruction totals 300m (45+45+45+40+40+40+45); guided practice totals 180m (25+25+30+25+25+25+25). LABs A-D total 14h. The 1.5h source-trace budget covers the seven pinned repositories in §05 and is counted once.

The learner must be able to predict the latency interval of a committed word from chunk, lookahead, commit policy and compute; read a streaming encoder's real lookahead from its masks; stream an offline model with a stable commit policy and bounded buffer; compute RTF and stream capacity; budget endpointing; size a playout buffer from measured chunk arrival; and diagnose lag that grows over time.

### LAYER 1: KNOWLEDGE / INSTRUCTIONAL LAYER

## 03 Knowledge Map

```mermaid
flowchart TD
    A["Audio arrival: chunk C, lookahead A"]
    E["Encoder masks: receptive field, chunk bound"]
    P["Commit policy: LocalAgreement / AlignAtt / fixed delay"]
    R["Compute: RTF per update, concurrency, capacity"]
    V["Endpointing: VAD frame, timeout, anticipation"]
    T["Output: streaming TTS, reorder buffer, playout delay"]
    L["user-perceived latency + stability + no gaps"]

    A --> E --> P --> L
    A --> R --> L
    A --> V --> L
    P --> T --> L
```
- Legend: C: audio per update (s); A: future audio the model waits for (s); RTF: processing time divided by audio duration.

Keep three latency sources separate:

1. **Algorithmic latency:** audio the system must wait for before it can decide: chunk, lookahead, confirmation updates, silence timeout, playout delay. It exists with infinitely fast hardware.
2. **Compute latency:** time to process one update. It grows with load when streams share a device.
3. **Transport latency:** network one-way delay and the jitter that the receiver must absorb.

Only compute latency shrinks with faster hardware. The other two are design choices, and they are where most streaming latency lives.

## 04 Lessons

### Lesson 11.1 — Latency Anatomy of a Committed Word

**Engineering Question:**
When a user says a word, how long until it appears as committed text, and which parts of that delay can be engineered away?

**Concepts & Definitions:**

- **Chunk size $C$:** seconds of new audio consumed per update.
- **Lookahead $A$:** seconds of future audio the model must see after a chunk before it emits output for that chunk. In a chunked transducer it is the right context; in a delayed-streams model it is the fixed text delay; in a sliding-window Whisper loop it is zero and is replaced by confirmation updates.
- **Commit policy:** the rule that turns unstable partial hypotheses into committed text. A policy that needs agreement across $n$ consecutive updates adds $(n-1)$ extra chunks of waiting.
- **Compute time $t_c$** per update, and **transport time $t_n$** from client to server (plus the return path if the display is on the client).
- **Committed-word latency:** time from the end of the spoken word to its committed display. It is measured from the *word end*, not from the chunk boundary.

Committed-word latency lies in an interval (**D**, CLM-006):

$$
L_{\text{commit}} \in \big[\,A + (n-1)C + t_c + t_n,\;\; C + A + (n-1)C + t_c + t_n\,\big]
$$

where:

- $L_{\text{commit}}$ is the delay from the end of the spoken word to its committed display, in seconds;
- $C$ is the chunk size and $A$ the lookahead, in seconds;
- $n \ge 1$ is the number of consecutive updates that must agree before commit ($n = 1$ commits immediately);
- $t_c$ is compute time per update and $t_n$ is transport time, in seconds.

*Step-by-step reading.*

1. Updates happen at chunk boundaries every $C$ seconds. A word ending exactly at a boundary waits only for the lookahead $A$: best case $A$.
2. A word ending just after a boundary waits almost $C$ for the next boundary, then $A$: worst case $C + A$.
3. If word end times are uniform within a chunk, the wait is uniform on $[A, C+A]$, so its mean is $C/2 + A$.
4. A commit policy needing $n$ agreeing updates adds $(n-1)C$: the word must survive $n-1$ further updates.
5. Each update costs $t_c$ and the result travels $t_n$. These are the only hardware-dependent terms.

The algorithmic part of the mean, $C/2 + A$ for $n=1$, is what papers usually report as "latency," so check which terms a quoted number includes before comparing it:
- Emformer's *algorithmic latency induced by the encoder* (EIL) is the mean over the frames of a center block: the leftmost frame waits the center block plus the look-ahead, the rightmost waits the look-ahead, so EIL $=$ look-ahead $+\,0.5\times$ center block, which is $A + C/2$ with no compute (**O**, CLM-030).
- VibeVoice-ASR-Streaming reports the expected algorithmic delay $C/2 + T_{\text{lookahead}}$, the same $n=1$ term, with chunk and lookahead counted in latent frames of 133.3 ms (**O**, CLM-007).
- Selective Lookahead instead *measures* per-word emission delay from each word's forced-aligned acoustic end to the end of the audio consumed when the word is committed, over correctly recognized words only and without compute time (**O**, CLM-030). That is $L_{\text{commit}} - t_c - t_n$ measured directly, including any deferral, and it censors wrong words.

**Mechanism Explanation:**

Shrinking $C$ lowers the algorithmic term but multiplies the number of updates per second, which multiplies compute (Lesson 11.4) and usually costs accuracy because each decision sees less context. Lookahead $A$ buys accuracy at a fixed latency cost. A confirmation policy buys stability at a cost of $(n-1)C$.

Three families map onto the same formula:
- **Chunked encoders with right context** (Conformer/transducer, U2): $A>0$, $n=1$. Lesson 11.2 shows how to read $A$ from the masks.
- **Offline encoder-decoder models run in streaming mode**: $A=0$, $n=2$ for LocalAgreement-2; AlignAtt instead sets a frame threshold that behaves like $A$ with $n=1$ (Lesson 11.3).
- **Delayed streams modeling:** a decoder-only model over time-aligned audio and text where the text stream is delayed by a fixed amount; that delay is $A$ and $n=1$. Kyutai's released STT models use 0.5 s and 2.5 s delays (**O**, CLM-022).

For scale: Moshi's authors describe cascaded VAD-ASR-LLM-TTS pipelines as having "a latency of several seconds between interactions" and report 160 ms theoretical, 200 ms practical latency for their full-duplex model (**O**, CLM-023). The cascaded budget you build here is what Speech Module 13 compares against.

```mermaid
sequenceDiagram
    participant U as "Speaker"
    participant S as "Server"
    participant D as "Display"
    U->>S: "word ends at t=0 (mid-chunk)"
    Note over S: "wait to chunk boundary (0..C)"
    Note over S: "wait lookahead A"
    Note over S: "wait (n-1) confirming updates"
    S->>S: "compute t_c"
    S->>D: "commit, transport t_n"
```

**Break cases:**
- latency measured from the chunk boundary, which hides up to $C$;
- an encoder whose real lookahead is larger than its configured chunk (Lesson 11.2);
- $t_c$ measured on an idle device and reused at peak load;
- words revised more than $n$ times, which push commit beyond the interval.

**Worked Example (sliding-window loop with agreement vs chunked model):**
*Input.* Sliding-window loop: $C = 1.0$ s, $A = 0$, $n = 2$, $t_c = 0.30$ s, $t_n = 0.05$ s (hypothetical).

*Steps.*
- Best case: $0 + (2-1)\times1.0 + 0.30 + 0.05 = 1.35$ s.
- Worst case: $1.0 + 0 + 1.0 + 0.30 + 0.05 = 2.35$ s.
- Mean, uniform word ends: $0.5 + 1.0 + 0.35 = 1.85$ s.

*Same $t_c$, $t_n$, chunked model:* $C = 0.64$ s, $A = 0.32$ s, $n = 1$:
- Range $[0.32 + 0.35,\; 0.96 + 0.35] = [0.67, 1.31]$ s; mean $0.32 + 0.32 + 0.35 = 0.99$ s.

*Paper check (VibeVoice-ASR-Streaming, author-reported).* Frame $= 133.3$ ms. A 22-frame chunk is $2.933$ s and a 4-frame lookahead is $0.533$ s, so $C/2 + A = 1.467 + 0.533 = 2.00$ s. A 15-frame chunk ($2.0$ s) gives $1.0 + 0.533 = 1.53$ s. Their lookahead sweep at 22 frames, $L \in \{0, 2, 4\}$, gives $1.47$, $1.73$, $2.00$ s: each two-frame step costs $0.267$ s (**O**, CLM-007).

*Paper check (Emformer, author-reported).* Center block 1280 ms with 320 ms look-ahead: EIL $= 320 + 0.5 \times 1280 = 960$ ms. Center 640 ms: $320 + 320 = 640$ ms. The low-latency setting, center 80 ms with 40 ms look-ahead, gives $40 + 40 = 80$ ms (**O**, CLM-030). Adding this lesson's hypothetical $t_c + t_n = 0.35$ s to the 960 ms setting gives a mean committed-word latency of 1.31 s, not 0.96 s.

*Result.* The chunked model commits roughly 0.86 s sooner on average because it needs no confirming update, not because it computes faster. In the VibeVoice configuration, two lookahead frames cost the same latency as shrinking the chunk by four frames.

**Knowledge Check:** Halving $C$ in the sliding-window example from 1.0 s to 0.5 s: what happens to the worst-case commit latency, and what new cost appears?

**Guided Practice:** Instrument one streaming run. For every committed word log its end time (forced alignment or model timestamps), the update that first emitted it, and the update that committed it. Plot the distribution of $L_{\text{commit}}$ against the predicted interval.

**Feedback Contract:**
- *Expected Evidence*: a histogram whose bulk lies inside the predicted interval; the Knowledge Check answer: worst case falls from 2.35 s to $0.5 + 0.5 + 0.35 = 1.35$ s, while updates per second double, so compute per audio second doubles (Lesson 11.4).
- *Common Failure*: measuring from the chunk boundary instead of the word end, which hides the $C$ term.
- *Diagnostic Hint*: if many words exceed the upper bound, $t_c$ under load is larger than assumed; log it per update.
- *Concept to Revisit*: Algorithmic versus compute latency.

**Learning Outcome:** Predict and measure the committed-word latency interval from chunk, lookahead, commit policy, and compute time.

*(Effort: 45m instruction, 25m practice)*

### Lesson 11.2 — Lookahead, Receptive Field, and Chunk-Masked Encoders

**Engineering Question:**
How much future audio does a "streaming" encoder actually wait for, and how do chunk masks keep that bounded regardless of depth?

**Concepts & Definitions:**

- **Encoder frame duration $f_s$:** seconds per encoder output frame. With 10 ms feature frames and 4x subsampling, $f_s = 40$ ms; the WeNet source comment states that 100 feature frames (1 s) become 25 frames after 4x subsampling (**O**, CLM-008).
- **Per-layer right context $r$:** future frames a self-attention or convolution layer may read.
- **Future receptive field:** total future audio the top layer's output depends on, after stacking layers.
- **Chunk mask:** an attention mask in which frame $i$ attends from a left limit up to the last frame of its own chunk, never into the next chunk.
- **Dynamic chunk training:** sampling a different chunk size per training batch so one model can decode at several chunk sizes.
- **Memory bank / left-context cache:** a summary of past chunks (Emformer) or cached keys and values that bounds per-chunk compute.

Two lookahead regimes (**D**, CLM-011):

$$
A_{\text{per-layer}} = L\,r\,f_s,
\qquad
A_{\text{chunk}}^{\max} = (K-1)\,f_s,
\qquad
\bar A_{\text{chunk}} = \frac{K-1}{2}\,f_s
$$

where:

- $L$ is the number of encoder layers and $r$ the right context per layer, in frames;
- $K$ is the chunk size in encoder frames;
- $f_s$ is the encoder frame duration in seconds;
- $A_{\text{chunk}}^{\max}$ and $\bar A_{\text{chunk}}$ are the worst-case and mean (over positions in the chunk) future context under a chunk mask.

*Step-by-step.*

1. One layer with right context $r$ makes output frame $i$ depend on inputs up to $i + r$.
2. Stacking a second layer: frame $i$ reads frames up to $i + r$ of layer one, each of which reads up to $r$ more, so up to $i + 2r$. After $L$ layers, $i + Lr$. Lookahead grows linearly with depth.
3. Under a chunk mask, frame $i$ in chunk $c$ attends only up to the last frame of chunk $c$, in every layer. All frames it reads are in chunk $c$ or earlier, so composing layers can never cross the chunk end. Depth no longer matters.
4. A frame at position $j \in \{0,\dots,K-1\}$ inside its chunk sees $K-1-j$ future frames: maximum $K-1$ at $j=0$, mean $(K-1)/2$.
5. Separately, the chunk itself must be complete before it is processed: that is the $C = K f_s$ waiting term of Lesson 11.1. Do not count it twice: in Lesson 11.1 the wait to the chunk boundary already contains the within-chunk future context, so for a pure chunk mask $A = 0$ and only extra right-context chunks add to $A$.

Selective Lookahead (accepted to IEEE SLT 2026) names the same problem, "a little future context per layer makes the lookahead grow with the number of layers," and caps each chunk's future receptive field at a constant number of chunks with one rule shared by self-attention and the depthwise convolution (**O**, CLM-012). The convolution matters: a non-causal Conformer convolution leaks $\lfloor k/2 \rfloor$ future frames per layer unless it is also chunk-bounded.

**Mechanism Explanation:**

At the pinned WeNet commit, `subsequent_chunk_mask(size, chunk_size, num_left_chunks)` sets row $i$ true from `start = max((i // chunk_size - num_left_chunks) * chunk_size, 0)` (or 0 if `num_left_chunks < 0`) up to `ending = min((i // chunk_size + 1) * chunk_size, size)`. `add_optional_chunk_mask` then:
- in training with `use_dynamic_chunk`, draws `chunk_size = randint(1, max_len)`; if it exceeds `max_len // 2` and `enable_full_context`, uses full context, otherwise maps it to `chunk_size % max_chunk_size + 1`, with `max_chunk_size = 25` by default;
- in decoding, uses `decoding_chunk_size > 0` as a fixed chunk, or full context if negative;
- intersects the chunk mask with the padding mask (**O**, CLM-008).

This is the U2 recipe: a hybrid CTC/attention Conformer trained with dynamic chunks streams CTC n-best hypotheses and rescores them with the attention decoder at the end; the authors report 5.42% CER at 640 ms latency on AISHELL-1 (**O**, CLM-009). Emformer bounds per-chunk compute differently: it distills long history into an augmented memory bank and caches left-context keys and values. Its right context is an explicit look-ahead block; in parallel training it avoids "look-ahead context leaking" across layers by placing a hard copy of each segment's look-ahead block at the start of the input sequence, so $A$ stays one block regardless of depth (**O**, CLM-010). The authors' 120M-parameter, 36-layer hybrid model with sMBR training reports LibriSpeech WER 2.50%/5.62% (test-clean/test-other) at 960 ms EIL (look-ahead 320 ms, center 1280 ms) and 3.01%/7.09% at 80 ms EIL (look-ahead 40 ms, center 80 ms, memory bank length 0) (**O**, CLM-010). EIL is defined in Lesson 11.1; it excludes compute. Time-shifted contextual attention with dynamic right-context masking is reported to give 10-13.9% relative WER reduction on LibriSpeech by bringing future information into chunked inference (**O**, CLM-013).

```mermaid
flowchart LR
    X["frames of chunk c"] --> M["mask row i: start .. end of chunk c"]
    M --> L1["layer 1"] --> L2["layer 2"] --> LN["layer L"]
    LN --> Y["output never depends on chunk c+1"]
```

**Break cases:**
- a "640 ms chunk" model whose convolution is non-causal, so real lookahead grows with depth;
- `num_left_chunks` set at decoding but not trained (`use_dynamic_left_chunk` off), so the model never saw truncated history;
- a decoding chunk size outside the trained range (above `max_chunk_size`) without full-context training;
- caching keys and values across chunks while recomputing convolution state from scratch, which changes outputs at chunk edges.

**Worked Example (receptive field and the WeNet mask):**
*Input.* $f_s = 40$ ms. Encoder A: 12 layers, per-layer right context $r = 2$. Encoder B: chunk mask with $K = 16$.

*Steps.*
- Encoder A lookahead: $12 \times 2 \times 0.04 = 0.96$ s, on top of any chunking.
- Encoder B chunk wait: $16 \times 0.04 = 0.64$ s. Within-chunk future context: worst $15 \times 0.04 = 0.60$ s at the first frame, mean $7.5 \times 0.04 = 0.30$ s; independent of depth.
- WeNet's default `max_chunk_size = 25` frames is $25 \times 0.04 = 1.0$ s, matching its comment.
- `subsequent_chunk_mask(4, 2)` yields rows `[1,1,0,0], [1,1,0,0], [1,1,1,1], [1,1,1,1]`: frames 0-1 see only chunk 0; frames 2-3 see chunks 0-1.
- With `num_left_chunks = 1`, $K = 2$, size 6, row 5 starts at $\max((2 - 1)\times2, 0) = 2$: frames 2-5. Attention width is bounded by $(1+1)K = 4$ frames, so per-frame cost no longer grows with stream length.

*Paper check (author-reported).* Selective Lookahead uses 48 ms encoder frames (8 ms mel hop, 6x subsampling) and an operating chunk of $S = 16$ frames, $16 \times 48 = 768$ ms. It reports matching the best static-lookahead WER (6.5% on test-clean) at 306 ms median latency versus 860 ms for one-chunk static lookahead ($R=1$), a 554 ms (64%) reduction (**O**, CLM-012). The latency is per-word emission delay from forced-aligned word ends over correctly recognized words, without compute (**O**, CLM-030). Each deferred chunk moves the commit point by a whole 768 ms chunk, so lookahead is paid in chunk units; deferring only where it helps is what lowers the median.

*Result.* A 12-layer encoder with only two future frames per layer waits longer (0.96 s) than a 16-frame chunk encoder's whole chunk (0.64 s). Always compute lookahead from the masks, not from a configuration name.

**Knowledge Check:** A Conformer uses chunk-masked attention with $K = 16$ but a symmetric depthwise convolution with kernel 15 in each of 12 layers. What is its worst-case future receptive field at a chunk's last frame?

**Guided Practice:** Build `subsequent_chunk_mask` for size 12, $K = 4$, `num_left_chunks` $\in \{-1, 0, 1\}$, then compose it with itself three times (boolean matrix product) to show the three-layer receptive field never crosses a chunk end. Repeat with a per-frame mask allowing $r=1$ future frame and show growth to 3 frames.

**Feedback Contract:**
- *Expected Evidence*: composed masks with identical chunk-end boundaries for every layer count; the per-frame mask's reach growing as $L r$. Knowledge Check: the convolution leaks 7 frames per layer, so the last frame of a chunk reaches at least $12 \times 7 = 84$ frames (3.36 s) ahead through convolution alone, and attention in later chunks can extend it further, unless the convolution is chunk-bounded.
- *Common Failure*: treating the chunk mask's guarantee as holding for the whole block, when convolution or relative-position modules have their own reach.
- *Diagnostic Hint*: perturb audio after the chunk end and check whether the chunk's outputs change; any change means leakage.
- *Concept to Revisit*: Receptive field composition; chunk mask.

**Learning Outcome:** Determine a streaming encoder's actual lookahead from its masks, convolution, and depth, and explain how dynamic chunk training supports several chunk sizes.

*(Effort: 45m instruction, 25m practice)*

### Lesson 11.3 — Streaming an Offline Model: Re-Decoding and Commit Policies

**Engineering Question:**
How can a model trained on whole 30 s windows emit text while audio is arriving, without showing users a transcript that keeps changing?

**Concepts & Definitions:**

- **Partial hypothesis:** the current best transcript of uncommitted audio; it may change at the next update.
- **Re-decoding loop:** each update appends new audio to a buffer and re-runs the model on the whole buffer.
- **LocalAgreement-$n$:** commit the longest common prefix of the last $n$ hypotheses. `whisper_streaming` implements $n = 2$ (**O**, CLM-001).
- **AlignAtt:** stop decoding when the decoder's cross-attention for the next token points within a threshold of the end of the available audio, because that token may depend on audio not yet heard (**O**, CLM-005).
- **Truncation detection:** deciding whether the buffer ends mid-word; if so, drop the last decoded word (**O**, CLM-005).
- **Buffer trimming:** removing committed audio from the buffer so re-decoding cost stays bounded.
- **Revision (flicker):** a displayed word that is later changed or removed. A simple stability metric is revisions per committed word.

LocalAgreement-2 commit rule:

$$
\text{commit}_k = \operatorname{LCP}\!\left(H_{k-1}^{\,>\tau},\, H_k^{\,>\tau}\right)
$$

where:

- $H_k$ is the word sequence decoded at update $k$, each word with start and end times;
- $H^{\,>\tau}$ keeps only words starting after $\tau = t_{\text{last commit}} - 0.1$ s, the overlap guard in `HypothesisBuffer.insert`;
- $\operatorname{LCP}$ is the longest common prefix, compared word text by word text.

*Step-by-step.*

1. `insert` receives the new hypothesis with absolute times and drops words that start at or before the last committed time minus 0.1 s; it also removes 1- to 5-word n-grams that repeat the tail of committed text.
2. `flush` walks the new hypothesis and the previous one in parallel; while the words match it appends them to `commit`, updates `last_commited_time`, and pops them; at the first mismatch it stops.
3. The remainder of the new hypothesis becomes the buffer compared at the next update. Committed text is never changed afterwards.

**Mechanism Explanation:**

At `ufal/whisper_streaming@6da90b44…`, `OnlineASRProcessor.process_iter` transcribes the whole `audio_buffer`, calls `insert` and `flush`, and, when the buffer exceeds `buffer_trimming_sec` (default `("segment", 15)`), trims audio up to the end of a completed segment; `--min-chunk-size` defaults to 1.0 s and "waits up to this time to do processing" (**O**, CLM-001, CLM-002). The authors report 3.3 s latency on an unsegmented long-form set (IJCNLP-AACL 2023 demo), and the README at the pinned commit says the project is being replaced in 2025 by SimulStreaming (**O**, CLM-003).

SimulStreaming applies AlignAtt to Whisper. Its README documents `--frame_threshold`: "decode only until this number of frames from the end of audio," with "one frame is 0.02 seconds for large-v3"; the Simul-Whisper CIF truncation model (`--cif_ckpt_path`), noting there is no CIF model for large-v3 and that without one the last word is always trimmed; `--vac` (a VAD controller) as "Recommended"; and an author claim of being about 5 times faster than WhisperStreaming (**O**, CLM-004). Simul-Whisper itself reports an average absolute WER degradation of 1.46% at a 1 s chunk, without fine-tuning (**O**, CLM-005).

```mermaid
flowchart TD
    A["append chunk to buffer"] --> B["decode whole buffer"]
    B --> C{"policy"}
    C -- "LocalAgreement-2" --> D["commit LCP of last two hypotheses"]
    C -- "AlignAtt" --> E["emit tokens until attention is within threshold of buffer end"]
    E --> F["drop last word if truncated"]
    D --> G["trim buffer at committed segment"]
    F --> G
```

**Break cases:**
- words cut at a chunk end are decoded as a different word and, under AlignAtt without truncation handling, committed;
- disabling trimming: decoder time grows with session length (Lesson 11.4, Incident 11.1);
- repeated phrases straddling the commit point duplicated when the n-gram guard is removed;
- measuring flicker only on committed text, which is zero by construction.

**Worked Example (LocalAgreement-2 and AlignAtt thresholds):**
*Input.* Three consecutive hypotheses over the same uncommitted audio: $H_1$ = "the cat", $H_2$ = "the cap sat", $H_3$ = "the cap sat on".

*Steps.*
- After $H_2$: $\operatorname{LCP}(H_1, H_2)$ = "the". Commit "the".
- After $H_3$: $\operatorname{LCP}(H_2, H_3)$ = "the cap sat"; "the" is already committed and filtered, so commit "cap sat".
- Displayed partials changed "cat" to "cap" once: 1 revision over 3 committed words, 0.33 revisions per committed word.

*AlignAtt arithmetic.* With 0.02 s frames, a `--frame_threshold` of 25 (an example value, not a default) stops decoding 0.5 s before the end of available audio, so it acts like $A = 0.5$ s with $n = 1$. A full 30 s window is $30 / 0.02 = 1500$ encoder frames.

*Result.* LocalAgreement never rewrites committed text but pays one extra chunk; AlignAtt pays a fixed threshold instead and relies on truncation handling at the buffer end.

**Knowledge Check:** Why does LocalAgreement never change committed text, and what exactly does it trade for that guarantee in Lesson 11.1's formula?

**Guided Practice:** Run a streaming transcript under LocalAgreement-2 and under AlignAtt with frame thresholds $\{10, 25, 50\}$. Log every displayed partial with its update index; compute revisions per committed word, mean commit latency, and WER against an offline transcript of the same audio.

**Feedback Contract:**
- *Expected Evidence*: a table policy × threshold with revisions, latency, WER; larger thresholds lower revisions and raise latency by about threshold × 0.02 s.
- *Common Failure*: comparing policies at different chunk sizes, which confounds the policy with $C$.
- *Diagnostic Hint*: diff consecutive partials word by word; a revision that recurs at chunk edges points to truncation, not policy.
- *Concept to Revisit*: Commit policy; truncation detection.

**Learning Outcome:** Trace and configure a commit policy for an offline encoder-decoder model, and measure its stability-latency trade-off.

*(Effort: 45m instruction, 30m practice)*

### Lesson 11.4 — RTF, Re-Transcription Cost, and Stream Capacity

**Engineering Question:**
How much compute does one live stream consume, how many streams fit on one device, and how do you tell saturation from a per-stream leak?

**Concepts & Definitions:**

- **Real-Time Factor:** $\text{RTF} = \text{processing time} / \text{audio duration}$. For a live stream the relevant RTF is per update, at the actual concurrency.
- **Fixed-window encoder:** the reference Whisper encoder pads every input to 30 s, so encoder cost per update is the same whether the buffer holds 2 s or 29 s (window contract in Speech Module 06).
- **Re-transcription:** each update re-runs the model on audio already processed.
- **Utilization target $u_{\max}$:** the fraction of device time you allow streams to consume, strictly below 1, leaving headroom for variation.
- **Backlog:** queued work in device-seconds; when it grows, caption lag grows.

Per-stream RTF, capacity, and untrimmed re-work (**D**, CLM-014):

$$
\text{RTF}_{\text{stream}} = \frac{t_e + t_d}{C},
\qquad
N_{\max} = \left\lfloor \frac{u_{\max}}{\text{RTF}_{\text{stream}}} \right\rfloor,
\qquad
W_k = C\,\frac{k(k+1)}{2}
$$

where:

- $t_e$ is encoder time per update and $t_d$ decoder time per update, in seconds;
- $C$ is audio advanced per update, in seconds;
- $u_{\max} < 1$ is the utilization target (this module uses 0.8);
- $N_{\max}$ is the number of concurrent streams to admit on one device without batching;
- $W_k$ is the total audio-seconds processed after $k$ updates if the buffer grows by $C$ each update and is neither padded nor trimmed.

*Step-by-step.*

1. In real time one update happens every $C$ seconds of audio, and each costs $t_e + t_d$ device seconds. Device seconds per audio second is their ratio.
2. $N$ streams load the device to $N\,\text{RTF}_{\text{stream}}$. Requiring $N\,\text{RTF}_{\text{stream}} \le u_{\max}$ gives the floor.
3. At exactly 1 there is no spare capacity: any variation in $t_e$ or $t_d$ starts a backlog that never clears. Between $u_{\max}$ and 1 the queue is stable on average but the tail rises sharply (core Module 04, Lesson 4.4).
4. If the buffer grows by $C$ per update, update $j$ processes $jC$ seconds; summing $j = 1..k$ gives $C\,k(k+1)/2$, quadratic in stream length. Trimming committed audio is what bounds it.

Above saturation, total RTF $R = \sum_s \text{RTF}_s > 1$ makes the backlog grow linearly (**D**, CLM-015):

$$
\frac{d\,\text{lag}}{dt} = \max(0,\; R - 1)
$$

where $\text{lag}$ is the delay between audio arrival and its processing, in seconds, and $t$ is wall-clock time. Each wall-clock second brings $R$ device-seconds of work and the device serves 1.

**Mechanism Explanation:**

Offline benchmarks report RTF for one long file processed once. A sliding-window stream processes each second of audio many times, so its RTF is set by $C$ and the window, not by offline throughput. Batching updates from many streams raises $N_{\max}$ but adds waiting for the batch to form, another latency term. Two failure signatures differ:
- **aggregate saturation:** lag grows only at peak concurrency, at slope $R - 1$ once $R > 1$. The slope is per second of arriving audio and assumes fixed-size updates; a client that takes all waiting audio in one update behaves differently;
- **per-stream leak:** lag grows even for one stream alone, because $t_d$ grows with an untrimmed buffer (CLM-002 shows the trim that prevents it).

VibeVoice-ASR-Streaming gives a measured anchor: the authors check that a chunk is decoded before the next is complete, reporting 146-208 ms per 2000 ms chunk for the 7B 15-frame model on one A100 at batch size one, RTF at most 0.104 (**O**, CLM-007). That is single-stream, batch-one; concurrency was not measured.

**Break cases:**
- $t_e$ measured with a short unpadded input, which underestimates the padded encoder;
- capacity planned at $u_{\max} = 1$;
- batching enabled without counting batch-formation wait in Lesson 11.1's $t_c$;
- assuming a per-chunk RTF measured at batch one holds under concurrent kernels.

**Worked Example (chunk size versus capacity):**
*Input.* Hypothetical $t_e = 0.12$ s, $t_d = 0.08$ s, $u_{\max} = 0.8$.

*Steps.*
- $C = 1.0$ s: $\text{RTF} = 0.20$, $N_{\max} = \lfloor 0.8/0.20 \rfloor = 4$. Five streams would load the device to exactly 100%.
- $C = 0.5$ s: $\text{RTF} = 0.40$, $N_{\max} = 2$.
- $C = 0.25$ s: $\text{RTF} = 0.80$, $N_{\max} = 1$.
- Untrimmed growth: with $C = 1$ s, 30 updates process $1 + 2 + \dots + 30 = 465$ audio-seconds for 30 s of speech, 15.5 times the audio.
- Paper anchor: at RTF 0.104, a sequential-serving extrapolation gives $\lfloor 0.8 / 0.104 \rfloor = 7$ streams. This is an arithmetic bound under the one-at-a-time assumption, not a measured capacity.

*Lag slope.* Lag rising from 2 s to 40 s in 20 minutes is $(40-2)/1200 = 0.0317$ s/s, so $R \approx 1.032$: the device is only 3% over capacity, yet lag never recovers.

*Result.* Cutting the chunk from 1 s to 0.25 s saves at most 0.75 s of worst-case algorithmic latency per word but cuts capacity from four streams to one. A small overload produces a large, steadily growing lag.

**Knowledge Check:** Why can a model with offline RTF 0.05 still fall behind in a live sliding-window deployment with four concurrent users?

**Guided Practice:** Measure $t_e$ and $t_d$ per update at $C \in \{0.25, 0.5, 1.0, 2.0\}$ s with one stream; compute predicted $N_{\max}$; then run $N_{\max}$ and $N_{\max}+1$ streams for 20 minutes and plot lag over time. Pre-register the prediction in LAB C (CLM-029).

**Feedback Contract:**
- *Expected Evidence*: a table of $C$, $t_e$, $t_d$, RTF, $N_{\max}$; flat lag at $N_{\max}$; at $N_{\max}+1$ a slope of $\max(0, R - 1)$. $N_{\max}$ keeps headroom ($u_{\max}<1$), so $N_{\max}+1$ streams may still give $R\le1$ and flat lag; add streams until $R>1$ to see growth.
- *Common Failure*: offline RTF used for capacity; Knowledge Check answer: offline RTF counts each audio second once, while re-transcription with small $C$ and a padded window can make per-stream RTF many times larger, and four streams sum their RTFs.
- *Diagnostic Hint*: if lag grows below predicted capacity, check whether $t_d$ grows with buffer length (no trimming).
- *Concept to Revisit*: Re-transcription; saturation knee.

**Learning Outcome:** Compute per-stream RTF and capacity, predict lag slope above saturation, and distinguish saturation from a per-stream leak.

*(Effort: 40m instruction, 25m practice)*

### Lesson 11.5 — VAD Gating, Endpoint Latency, and Streaming State

**Engineering Question:**
How much of end-of-turn delay is a policy choice, and what do learned and anticipatory endpointers buy and cost?

**Concepts & Definitions:**

- **VAD frame $f$:** the audio duration a VAD labels at once. Silero VAD requires 512 samples at 16 kHz or 256 at 8 kHz, 32 ms either way; its `get_speech_timestamps` defaults to threshold 0.5, minimum speech 250 ms, minimum silence 100 ms, padding 30 ms (**O**, CLM-016). WebRTC VAD accepts 16-bit mono PCM at 8/16/32/48 kHz in 10, 20 or 30 ms frames, aggressiveness 0-3 (**O**, CLM-017).
- **Endpointing:** declaring that the user's turn has ended; classically a silence timeout $T_s$.
- **Cutoff error:** declaring the end while the user is still mid-turn.
- **Endpoint anticipation:** predicting the end before it happens so downstream LLM and TTS work can start speculatively.
- **Streaming state:** encoder caches, decoder context, and prompts carried across chunks; per-turn reset discards it.

End-of-turn latency with a fixed timeout (**D**, CLM-018):

$$
L_{\text{end}} = T_s + f + t_f
$$

where:

- $L_{\text{end}}$ is the time from the user's last speech frame to a final transcript;
- $T_s$ is the silence timeout;
- $f$ is one VAD frame (the detector needs one non-speech frame to start the timer);
- $t_f$ is final ASR processing after the endpoint.

*Step-by-step.* The last speech frame ends; the next frame must be classified non-speech ($f$); silence must then persist for $T_s$; only then does final processing run ($t_f$). Only $t_f$ is compute.

**Mechanism Explanation:**

A short $T_s$ responds quickly but cuts users off during natural pauses; a long $T_s$ feels sluggish. Three 2025-2026 lines of work change the trade-off (all author-reported):
- A streaming endpointer on neural audio codec features with label-delay training reports, at a fixed 160 ms median latency, 42.7% (single-stream) and 37.5% (two-stream) relative cutoff-error reductions against its baselines, and a 1200 ms median response-time improvement with 35% fewer cutoffs when integrated with a codec-based speech LLM (**O**, CLM-019).
- Endpoint Anticipation (Interspeech 2026) forecasts end of turn up to 2.56 s early, enabling speculative LLM and TTS; in the Unmute framework it reports a 505 ms average latency reduction for a 28.4% increase in speculative computation (**O**, CLM-020).
- Stateful inference: resetting streaming ASR state each turn discards context and hurts onsets; keeping cross-utterance state gave 15-21% average relative WER reduction at utterance onsets on the authors' benchmarks (**O**, CLM-021).

VAD gating also feeds capacity: SimulStreaming recommends its VAD controller (`--vac`), and skipping silence lowers the effective per-stream RTF of Lesson 11.4. Barge-in policy and the full turn-taking state machine are Speech Module 13 topics.

**Break cases:**
- a timeout tuned on read speech, deployed on conversational speech with long thinking pauses;
- VAD frame size mismatched to the library (WebRTC rejects 25 ms frames; Silero rejects 480-sample chunks at 16 kHz);
- the system's own TTS leaking into the mic and keeping VAD "in speech";
- speculative work that is never cancelled when the user continues.

**Worked Example (endpoint budget and speculation economics):**
*Input.* $T_s = 0.50$ s, WebRTC frame $f = 0.03$ s, $t_f = 0.15$ s (hypothetical).

*Steps.*
- $L_{\text{end}} = 0.50 + 0.03 + 0.15 = 0.68$ s; the timeout is $0.50/0.68 = 74\%$ of it.
- Silero frame: $512/16000 = 256/8000 = 0.032$ s.
- Speculation (paper numbers): $505 / 28.4 \approx 17.8$ ms of average latency saved per percentage point of extra computation. Whether that pays depends on your cost per LLM/TTS call and on how often speculation is discarded.

*Result.* Most end-of-turn delay is the timeout, a policy, not compute. Replacing it with a model is the lever; speculation converts latency into extra compute at a measurable exchange rate.

**Knowledge Check:** Lowering $T_s$ from 0.50 to 0.30 s saves 200 ms. Which measurement must accompany that change before release, and why is mean latency alone insufficient?

**Guided Practice:** On recordings with natural mid-sentence pauses, sweep $T_s \in \{0.3, 0.5, 0.8, 1.2\}$ s with Silero and WebRTC VAD; count premature endpoints and measure $L_{\text{end}}$. Then compare per-turn state reset against carried state on onset words.

**Feedback Contract:**
- *Expected Evidence*: a cutoff-rate versus $L_{\text{end}}$ curve per VAD; onset-word WER with and without state reset.
- *Common Failure*: reporting latency without the cutoff rate. Knowledge Check answer: the cutoff (premature endpoint) rate on conversational pauses, because a faster endpoint that cuts users off forces a repeat turn costing seconds.
- *Diagnostic Hint*: label each premature endpoint with the pause length that triggered it; the pause-length distribution sets $T_s$.
- *Concept to Revisit*: Algorithmic latency; cutoff error.

**Learning Outcome:** Budget endpoint latency, choose between fixed, learned, and anticipatory endpointing on a stated latency-cutoff-compute trade-off, and set a state-carrying policy.

*(Effort: 40m instruction, 25m practice)*

### Lesson 11.6 — Streaming TTS: Text Lookahead and Time-To-First-Audio

**Engineering Question:**
How soon can synthesized speech start while the LLM is still writing the text, and what does starting early cost in prosody and stability?

**Concepts & Definitions:**

- **Time-To-First-Audio (TTFA):** time from the start of LLM output (or the request) to the first audible sample at the listener.
- **Text lookahead $k$:** how many words (or phonemes) beyond the one being spoken the TTS needs before generating it.
- **Sentence-boundary chunking:** start synthesis only after a complete sentence or clause.
- **Full-stream (incremental-text) TTS:** generate audio while text arrives, with bounded text lookahead.
- **TTS RTF $\rho$:** generation time divided by generated audio duration.

Text-wait component of TTFA under a constant LLM rate:

$$
T_{\text{text}} = \frac{m}{v},
\qquad
\text{TTFA} = T_{\text{text}} + t_0 + t_n + B
$$

where:

- $m$ is the number of words the TTS must receive before it starts (sentence length for sentence chunking, $1 + k$ for full-stream TTS with lookahead $k$);
- $v$ is the LLM text rate in words per second;
- $t_0$ is TTS time to the first audio chunk, $t_n$ transport, and $B$ the client playout delay counted from the arrival of the first chunk. Lesson 11.7 counts $B$ from the TTS request, so its bound already contains $t_0$: subtract $t_0$ before using it here.

*Step-by-step.* The TTS cannot start until $m$ words exist ($m/v$); then it needs $t_0$ for the first chunk; the chunk travels $t_n$; the client holds it $B$ before playing.

**Mechanism Explanation:**

Classic TTS trained on whole utterances must wait for a sentence, which makes $m$ large. Streaming-text designs shrink $m$:
- SpeakStream trains a decoder-only TTS on interleaved text-speech data so it absorbs streaming LLM text while generating, and reports state-of-the-art first-token latency (**O**, CLM-025).
- VoXtream maps incoming phonemes to audio tokens with a monotonic alignment and "a limited look-ahead that does not delay onset," and reports 102 ms initial delay on GPU (ICASSP 2026) (**O**, CLM-025).
- Delayed streams modeling runs TTS as the mirror of its ASR: the audio stream is delayed relative to text, so the delay is the text lookahead (**O**, CLM-022).

The cost of small $m$ is prosody and stability. Liu et al. name two failure modes for LLM-based TTS with streaming text, "unnatural prosody due to missing lookahead and long-form collapse due to unbounded context," and fix them with boundary-aware early stopping plus a sliding-window prompt; they report long-form WER falling from 71.0% for a CosyVoice-style interleaved baseline to 4.8% (**O**, CLM-026). Bounded context in TTS plays the same role as buffer trimming in Lesson 11.3.

**Break cases:**
- a sentence splitter waiting on abbreviations ("Dr.") or numbers, inflating $m$;
- unbounded prompt context in long answers, leading to collapse;
- TTFA measured at server send time, missing $t_n$ and $B$;
- a first chunk generated at full model warm-up cost (large $t_0$).

**Worked Example (sentence vs full-stream start):**
*Input.* LLM rate $v = 8$ words/s; first sentence 12 words; full-stream TTS with $k = 2$; $t_0 = 0.15$ s, $t_n = 0.05$ s, $B = 0.10$ s (all hypothetical).

*Steps.*
- Sentence chunking: $T_{\text{text}} = 12/8 = 1.50$ s; TTFA $= 1.50 + 0.15 + 0.05 + 0.10 = 1.80$ s.
- Full-stream: $T_{\text{text}} = 3/8 = 0.375$ s; TTFA $= 0.375 + 0.30 = 0.675$ s.
- A reference budget with the first sentence ready at 0.40 s gives $0.40 + 0.15 + 0.05 + 0.10 = 0.70$ s.
- Paper check: $71.0 - 4.8 = 66.2$ points of absolute long-form WER reduction.

*Result.* Text waiting, not synthesis speed, dominates TTFA for sentence chunking; full-stream TTS removes 1.1 s here but must manage prosody with limited lookahead.

**Knowledge Check:** Why does a faster TTS model (smaller $t_0$) barely change TTFA in the sentence-chunking case?

**Guided Practice:** Feed an LLM's token stream at 4, 8 and 16 words/s into a sentence-chunked TTS and a streaming-text TTS; measure client-side TTFA and rate prosody breaks at chunk joins on 20 long answers.

**Feedback Contract:**
- *Expected Evidence*: TTFA versus $v$ for both modes matching $m/v + t_0 + t_n + B$; a list of join artifacts per mode.
- *Common Failure*: measuring TTFA from the TTS request instead of LLM start, hiding $T_{\text{text}}$. Knowledge Check answer: $t_0$ is 0.15 s of 1.80 s; the 1.50 s text wait dominates.
- *Diagnostic Hint*: timestamp first LLM token, TTS start, first chunk sent, first sample rendered on one clock.
- *Concept to Revisit*: Algorithmic latency; text lookahead.

**Learning Outcome:** Decompose TTFA into text wait, synthesis, transport and playout, and choose a text-lookahead policy with its prosody risk stated.

*(Effort: 40m instruction, 25m practice)*

### Lesson 11.7 — Transport, Reorder Buffers, and Playout Delay

**Engineering Question:**
Once audio is being sent, how much buffering prevents gaps, and which component in the stack actually provides it?

**Concepts & Definitions:**

- **Playout delay $B$:** time from start of synthesis (or first arrival) to start of playback; the only knob that trades latency for gap-free audio.
- **Underrun:** playback reaches the end of buffered audio before the next chunk arrives, producing a gap.
- **Jitter $J$:** variation in arrival delay to absorb.
- **Reorder buffer:** puts packets back in sequence order and assembles frames. It does not by itself choose a playout delay in seconds.
- **Adaptive jitter buffer:** a playout controller that estimates jitter and adjusts $B$. libwebrtc's audio jitter buffer, NetEq, is one (**O**, CLM-031); the aiortc class below is not.
- **Transport:** WebSocket runs over TCP, so one lost packet delays every later packet (head-of-line blocking); WebRTC carries media over RTP/UDP and tolerates loss.

Playout bound (**D**, CLM-024):

$$
B \ge \max_{0 \le \tau \le U}\big(a(\tau) - \tau\big) + J,
\qquad
B \ge t_0 + \max\big(0,\; (\rho - 1)\,U\big) + J
$$

where:

- $a(\tau)$ is the time, from the start of synthesis, at which audio for utterance time $\tau$ is available at the client before jitter;
- $U$ is the utterance duration, $t_0$ the time to the first chunk, $\rho$ the TTS RTF after the first chunk, all in seconds except $\rho$;
- $J$ is the worst-case arrival jitter, in seconds.

*Step-by-step.*

1. Playback starting after $B$ needs audio for $\tau$ at $B + \tau$, so no underrun requires $a(\tau) \le B + \tau$ for all $\tau$: the general bound.
2. Constant-rate model: $a(\tau) = t_0 + \rho\tau$. Then $B \ge t_0 + (\rho - 1)\tau$ for every $\tau \le U$; the worst case is $\tau = U$ if $\rho > 1$ and $\tau = 0$ otherwise.
3. Each chunk can arrive up to $J$ late, so add $J$.

**Mechanism Explanation:**

When $\rho < 1$ generation stays ahead and only startup and jitter need buffering. When $\rho > 1$ (overloaded or slow TTS) the buffer grows with utterance length, so long answers start late or stutter. Use measured $a(\tau)$, not average RTF: bursty chunk arrival can need more than the constant-rate bound.

What a "jitter buffer" class actually does is worth reading. At `aiortc/aiortc@5f9b0d96…`, `JitterBuffer` "puts the RTP packets of a stream back in order and assembles them into frames" (**O**, CLM-027):
- `capacity` is a **packet count** and must be a power of 2 (asserted);
- `prefetch` is the number of complete frames needed to release the oldest; the buffer keeps `max(prefetch - 1, 0)` complete frames back;
- a packet more than `MAX_MISORDER = 100` sequence numbers behind resets the buffer unless flagged as a retransmission; a packet beyond `capacity` force-releases complete frames and drops the oldest;
- only video has a time-based give-up (`MAX_VIDEO_WAIT`, one second of 90 kHz clock); audio waits for a missing packet until overflow;
- `RTCRtpReceiver` builds `JitterBuffer(capacity=16, prefetch=4)` for audio.

There is no jitter estimate and no adaptive delay: it is a reorder-and-assemble buffer with a fixed packet-count hold. Converting it to time (**D**, CLM-028): with one packet per frame of duration $p$, the steady hold after a frame completes is $(\text{prefetch} - 1)\,p$. A frame counts as complete only when a packet with the next timestamp arrives, so the delay from a packet's arrival to its release is $\text{prefetch}\times p$ (80 ms at $p=20$ ms); the longest wait for a missing packet is about $\text{capacity}\times p$. Playout delay in seconds, sized from the bound above, is a separate decision.

Contrast libwebrtc's NetEq, the audio jitter buffer and packet-loss concealer, read at `c7c03645…` (**O**, CLM-031):
- its design doc calls it "an adaptive jitter buffer, meaning that the buffering delay is continuously optimized based on the network conditions";
- `InsertPacket` discards a packet that is too late for playout and updates inter-arrival statistics, from which `DelayManager::Update` derives a new target level;
- `DelayManager` combines a histogram-based `UnderrunOptimizer`, which picks a delay so that underrun probability stays below $1 - q$ with `Config::quantile` $q = 0.95$, and a `ReorderOptimizer`;
- `GetAudio` returns 10 ms per call and, when the filtered buffer level is above or below target, accelerates or preemptively expands playout, or conceals a missing packet (expand).

So NetEq adapts $B$ to measured jitter and trades small time-stretch artifacts for gap-free audio, while aiortc waits a fixed number of packets and leaves $B$ to you. NetEq is audio only, and which browsers ship it was not checked.

```mermaid
flowchart LR
    N["RTP packets (out of order)"] --> R["reorder by sequence number (capacity packets)"]
    R --> F["assemble frames, hold prefetch-1"]
    F --> D["decoder"] --> P["playout buffer B seconds"] --> S["speaker"]
```

**Break cases:**
- calling a packet reorder buffer "the jitter buffer" and never sizing $B$;
- a slow first chunk ($t_0$ large) with $B \approx J$: underrun at the very start;
- $\rho > 1$ under load (Lesson 11.4 saturation applied to TTS);
- TCP head-of-line blocking showing up as periodic multi-hundred-ms stalls.

**Worked Example (playout sizing and aiortc in seconds):**
*Input.* $U = 8$ s, $J = 0.10$ s, $t_0 = 0.15$ s (hypothetical).

*Steps.*
- $\rho = 0.5$: $B \ge 0.15 + 0 + 0.10 = 0.25$ s.
- $\rho = 1.25$: $B \ge 0.15 + 0.25 \times 8 + 0.10 = 2.25$ s.
- $\rho = 0.5$ with a slow first chunk $t_0 = 0.50$ s: $B \ge 0.60$ s. Measured arrivals $(\tau, a) = (0, 0.50), (1, 1.00), (2, 1.50)$ give $\max(a - \tau) = 0.50$, so $B \ge 0.60$ s too.
- $\rho = 1.2$, $U = 10$ s, ignoring $t_0$ and $J$: $(1.2 - 1)\times 10 = 2.0$ s of startup buffer.
- aiortc audio at an assumed $p = 20$ ms: hold $(4-1)\times 20 = 60$ ms; longest wait for a missing packet $\approx 16 \times 20 = 320$ ms. `capacity=16` passes the power-of-2 check ($16 \mathbin{\&} 15 = 0$).

*Result.* A 25% TTS slowdown turns a 0.25 s playout delay into 2.25 s for an 8 s answer. The aiortc buffer releases a packet about 80 ms after it arrives (60 ms after its frame completes) and can stall up to about 320 ms on a lost packet, but it never adapts $B$ to measured jitter; an adaptive buffer such as NetEq instead moves its target so that late arrivals beyond it stay below 5% of its recent arrival-delay histogram. Neither removes the $(\rho - 1)U$ term, which is generation falling behind, not network jitter.

**Knowledge Check:** Why can splitting a long answer into sentences, each synthesized and buffered separately, avoid the $(\rho - 1)U$ penalty only partly when $\rho > 1$?

**Guided Practice:** Stream TTS to a client through a link with injected delay, jitter, loss, and reordering. Vary $B$; record client TTFA and underruns. Repeat with TTS slowed to $\rho = 1.2$. Separately, feed a reordered RTP sequence into aiortc's `JitterBuffer(16, 4)` and log when each frame is released.

**Feedback Contract:**
- *Expected Evidence*: underruns vanish once $B$ exceeds the measured-arrival bound; at $\rho = 1.2$ the needed $B$ grows with $U$; frame release log showing a 3-frame hold and a stall until the missing packet or overflow.
- *Common Failure*: TTFA measured at the server. Knowledge Check answer: each sentence still needs $(\rho-1)U_s$ of buffer and the gaps move to sentence boundaries; the total deficit $(\rho-1)U$ is unchanged unless generation of later sentences overlaps playback of earlier ones with spare compute.
- *Diagnostic Hint*: timestamp first-chunk send and first-sample render against one clock; the difference is transport plus buffers.
- *Concept to Revisit*: Playout delay; reorder buffer versus adaptive playout.

**Learning Outcome:** Size a playout delay from measured chunk arrival, TTS RTF and jitter, and state what a given jitter-buffer implementation does and does not provide.

*(Effort: 45m instruction, 25m practice)*

## 05 Literature & Production Source Map

**REFERENCE / BASELINE**

- [Turning Whisper into Real-Time Transcription System](https://arxiv.org/abs/2307.14743) — Macháček, Dabre, and Bojar (IJCNLP-AACL 2023 system demonstrations; venue from the ACL Anthology citation in the repository README). Reading pointer: the LocalAgreement-$n$ policy and buffer trimming; section numbers not opened (Lesson 11.3, CLM-003).
- [Sequence Transduction with Recurrent Neural Networks](https://arxiv.org/abs/1211.3711) — Graves (2012). Frame-synchronous transducer output; architecture depth is in Speech Module 05.
- [Transformer Transducer](https://arxiv.org/abs/2002.02562) — Zhang et al. (2020) and [Conformer](https://arxiv.org/abs/2005.08100) — Gulati et al. (2020). Limited-context streaming encoders; details in Speech Module 05.
- [Robust Speech Recognition via Large-Scale Weak Supervision (Whisper)](https://arxiv.org/abs/2212.04356) — Radford et al. (2022). The 30 s window contract behind constant per-update encoder cost (Speech Module 06).
- [Emformer](https://arxiv.org/abs/2010.10759) — Shi et al. (2020; submitted to ICASSP 2021). Reading pointer: Sec 2.2.4 (look-ahead leaking), Sec 3.2.1 (EIL), Tables 1-3 (hybrid settings). Memory bank and left-context cache (Lesson 11.2, CLM-010, CLM-030). Its relative WER-reduction percentages differ between abstract and body, so none is quoted here.
- [U2: Unified Streaming and Non-streaming Two-pass E2E ASR](https://arxiv.org/abs/2012.05481) — Zhang et al. (2020). Dynamic chunk training (Lesson 11.2, CLM-009).
- [Dual-mode ASR](https://arxiv.org/abs/2010.06030) — Yu et al. (2020) and [Lookahead When It Matters](https://arxiv.org/abs/2305.04159) — Strimel et al. (2023): one model for streaming and full context; adaptive lookahead. Listed for further reading; no claim is drawn from them here.
- [AlignAtt](https://arxiv.org/abs/2305.11408) — Papi, Turchi, Negri (2023) and [Simul-Whisper](https://arxiv.org/abs/2406.10052) — Wang et al. (Interspeech 2024). Attention-guided policy and truncation detection (Lesson 11.3, CLM-005).

**CURRENT DEFAULT** (the module's recommended baseline, derived from CLM-006, CLM-014, CLM-018, CLM-024; not a survey of industry adoption):
- a written latency budget split into algorithmic, compute and transport terms, measured from word end and at the listener's ear;
- for Whisper-family models, an attention-guided policy (AlignAtt via SimulStreaming) with VAD control and buffer bounds; for trainable models, a chunk-masked encoder whose real lookahead is computed from its masks;
- admission control at $u_{\max}/\text{RTF}_{\text{stream}}$ with lag-slope alerts;
- an endpoint policy chosen on a measured cutoff-latency curve;
- client-side playout delay sized from measured chunk arrival, separate from packet reordering.

**WORKLOAD-DEPENDENT:** chunk size, lookahead, agreement $n$ versus attention threshold, VAD type and timeout, speculation, text lookahead, playout delay, transport (WebRTC versus WebSocket), batching.

**FRONTIER / NEWER WORK** (author-reported; none reproduced):
- [Simultaneous Translation with Offline Speech and LLM Models in CUNI Submission to IWSLT 2025](https://arxiv.org/abs/2506.17077) — Macháček et al. (June 2025). Origin of SimulStreaming; the repository claims about 5x speed over WhisperStreaming (CLM-004).
- [Delayed Streams Modeling](https://arxiv.org/abs/2509.08753) — Zeghidour et al., Kyutai (September 2025). Fixed inter-stream delay as lookahead for ASR and TTS; released STT delays 0.5 s and 2.5 s (CLM-022).
- [Time-Shifted Contextual Attention and Dynamic Right Context Masking](https://arxiv.org/abs/2502.15158) — Le and Chau (arXiv February 2025; comment says Interspeech 2024). 10-13.9% relative WER reduction on LibriSpeech (CLM-013).
- [Streaming Endpointer with Neural Audio Codecs and Label-Delayed Training](https://arxiv.org/abs/2506.07081) — Udupa et al. (June 2025). 42.7%/37.5% relative cutoff reductions at 160 ms median latency (CLM-019).
- [SpeakStream](https://arxiv.org/abs/2505.19206) — Bai et al. (May 2025) and [VoXtream](https://arxiv.org/abs/2509.15969) — Torgashov et al. (ICASSP 2026): streaming-text TTS; VoXtream 102 ms initial delay on GPU (CLM-025).
- [Prosodic Boundary-Aware Streaming Generation for LLM-Based TTS](https://arxiv.org/abs/2603.06444) — Liu et al. (March 2026). Long-form WER 71.0% to 4.8% against a CosyVoice-style baseline (CLM-026).
- [Endpoint Anticipation for Low-Latency Spoken Dialogue](https://arxiv.org/abs/2606.13450) — Udupa et al. (Interspeech 2026). 2.56 s early forecasts; 505 ms saved for 28.4% more speculative compute (CLM-020).
- [Beyond Fresh Starts: Stateful Inference for Streaming ASR](https://arxiv.org/abs/2608.22101) — Chattopadhyay et al. (August 2026). 15-21% relative onset WER reduction from carried state (CLM-021). Changes the CURRENT DEFAULT of Lesson 11.5: do not reset streaming state per turn without measuring onsets.
- [VibeVoice-ASR-Streaming Technical Report](https://arxiv.org/abs/2609.02812) — Tu et al. (September 2026). Expected algorithmic delay $C/2 + T_{\text{lookahead}}$ (Appendix B, Table 7); RTF at most 0.104 at batch one (Table 8) (CLM-007).
- [Selective Lookahead for Attention-Based Streaming ASR](https://arxiv.org/abs/2609.37611) — Jia, Tamm, Van hamme (IEEE SLT 2026). Depth-independent lookahead; 306 ms versus 860 ms median per-word emission delay at matched WER, Sec IV-B defines the metric (CLM-012, CLM-030). Changes the CURRENT DEFAULT of Lesson 11.2: report lookahead including convolution reach.
- [Moshi](https://arxiv.org/abs/2410.00037) — Défossez et al. (2024). Full-duplex comparison point, 160 ms theoretical / 200 ms practical (CLM-023); design depth in Speech Module 13.
- Also seen, identity confirmed from abstracts only: FlashTTS (arXiv 2606.09141) and VoiceChat-TTS (arXiv 2608.13831), both streaming TTS for interactive agents; no claim is drawn from them.

**LEGACY / INSUFFICIENT:**
- offline RTF quoted as streaming capacity;
- latency measured from chunk boundaries or at server send time;
- configured chunk size quoted as lookahead without checking masks and convolution reach;
- a single fixed silence timeout with no cutoff measurement;
- `whisper_streaming` as a new deployment (its authors point to SimulStreaming);
- a packet reorder buffer treated as playout-delay control.

**PRODUCTION SOURCE TRACE** (read 2026-11-30; static reading, nothing executed)

- `ufal/whisper_streaming@6da90b44b7e50d79695e68166d2a2c7609c75abb`, file `whisper_online.py` (CLM-001, CLM-002, CLM-003):
  - `HypothesisBuffer.insert`: keeps words with start `> last_commited_time - 0.1`, removes 1-5-word n-gram overlap with committed text.
  - `HypothesisBuffer.flush`: comment "returns commited chunk = the longest common prefix of 2 last inserts".
  - `OnlineASRProcessor.__init__(..., buffer_trimming=("segment", 15))`; `process_iter` trims once the buffer exceeds `buffer_trimming_sec`.
  - argparse `--min-chunk-size` default 1.0; README note on replacement by SimulStreaming.
- `ufal/SimulStreaming@077ea37d5ab4ff98bc567e4507f140dc4e5d5ad6`, `README.md` (CLM-004): `--frame_threshold` (0.02 s frames for large-v3), `--cif_ckpt_path` / `--never_fire`, `--vac` recommended, `--audio_max_len`, `--audio_min_len`.
- `wenet-e2e/wenet@be6ad97fdb512589df113042f7ff3a29d392fb38`, `wenet/utils/mask.py` (CLM-008): `subsequent_chunk_mask`, `add_optional_chunk_mask`.
- `snakers4/silero-vad@446da2ad95fc90d67a3b12e12ea3f5410b9b3ec4`, `src/silero_vad/utils_vad.py` (CLM-016): `OnnxWrapper.__call__`, `get_speech_timestamps`, `VADIterator`.
- `wiseman/py-webrtcvad@e283ca41df3a84b0e87fb1f5cb9b21580a286b09`, `README.rst` (CLM-017).
- `kyutai-labs/delayed-streams-modeling@4c4f65e147df056adf3346290d64c7b9649b18c9`, `README.md` (CLM-022).
- `aiortc/aiortc@5f9b0d96bfe5acd80b132d36281bbebb4ef4699c`, `src/aiortc/jitterbuffer.py` and `src/aiortc/rtcrtpreceiver.py` (CLM-027): `JitterBuffer.add`, `_remove_frames`, `smart_remove`; audio receiver `JitterBuffer(capacity=16, prefetch=4)`.
- libwebrtc `webrtc.googlesource.com/src@c7c03645e85d88b79aec39b7ab93cec18fd61f59` (read 2026-12-01), `modules/audio_coding/neteq/g3doc/index.md`, `delay_manager.h`, `underrun_optimizer.h`, `reorder_optimizer.h` (CLM-031): `InsertPacket`/`GetAudio` flow, `DelayManager::Config` (`quantile = 0.95`), `DelayManager::Update`, `UnderrunOptimizer`, `ReorderOptimizer`.
- Scope: one reference implementation per mechanism, not the only valid design. Re-pin before relying on defaults.

### LAYER 2: ENGINEERING PRACTICE LAYER

## 06 Engineering Labs

All labs follow `PREDICT → BUILD → MEASURE → EXPLAIN → BREAK → IMPROVE → FALSIFY`.

### LAB A — Commit Policy and Chunk-Size Frontier

- **Hardware:** CPU for single-stream runs; GPU optional.
- **Objective:** map committed-word latency, revisions per committed word, and WER against chunk size and commit policy (LocalAgreement-2, AlignAtt thresholds, a fixed-delay model if available).
- **Pre-Registered Hypothesis:** at equal $C$, AlignAtt with threshold $\theta$ commits about $C - \theta \cdot 0.02$ s sooner than LocalAgreement-2 on average, at a higher revision or truncation-error rate when truncation handling is off.
- **Independent Variables:** $C$, policy, frame threshold, truncation handling, VAD control.
- **Dependent Variables:** $L_{\text{commit}}$ distribution from word end times, revisions per committed word, WER versus offline, truncation errors at chunk ends.
- **Break & Falsify:** disable truncation handling; disable buffer trimming on a 20-minute recording; cut words exactly at chunk ends.
- **Alignment:** Lessons 11.1 and 11.3.
- **Effort Estimate:** 4h.

### LAB B — Measure an Encoder's True Lookahead

- **Hardware:** CPU.
- **Objective:** measure the future receptive field of a chunk-masked encoder by perturbation and compare it with the mask arithmetic.
- **Pre-Registered Hypothesis:** with chunk-bounded attention and causal (or chunk-bounded) convolution, perturbing audio after a chunk end changes no output of that chunk; with a symmetric convolution, changes reach up to at least $L\lfloor k/2 \rfloor$ frames back.
- **Independent Variables:** decoding chunk size, `num_left_chunks`, convolution causality (or a toy encoder built from the WeNet masks).
- **Dependent Variables:** maximum output change per position after a future perturbation, measured lookahead in ms, WER per chunk size.
- **Break & Falsify:** decode at a chunk size above the trained `max_chunk_size`; use left chunks never seen in training.
- **Exercise (runtime settings):** read the chunk and right-context settings of the streaming runtime you deploy from its configuration, convert them to $C$ and $A$ in seconds, compute $A + C/2$ (the EIL form of Lesson 11.1), and compare with your perturbation measurement. This module gives no values for any production runtime.
- **Alignment:** Lesson 11.2.
- **Effort Estimate:** 3h.

### LAB C — Capacity and Lag Slope Under Load

- **Hardware:** GPU preferred; CPU with a small model acceptable.
- **Objective:** verify the RTF/capacity model and the lag-slope signature of saturation versus per-stream leaks.
- **Pre-Registered Hypothesis:** CLM-029 (**H**, CLM-029): $N_{\max}(C)$ within one stream of the formula; lag flat at $N_{\max}$, slope $\max(0, R-1)$ above it.
- **Independent Variables:** $C$, stream count, trimming on/off, VAD gating, batching.
- **Dependent Variables:** per-update $t_e$, $t_d$, buffer length, queue depth, lag over 20 minutes, utilization.
- **Break & Falsify:** run $N_{\max}+1$, then add streams until $R>1$; disable trimming with one stream; enable batching and measure batch-formation wait.
- **Alignment:** Lesson 11.4 and Incident 11.1.
- **Effort Estimate:** 3h.

### LAB D — Endpointing, Streaming TTS, and Playout

- **Hardware:** CPU; network emulator (for example Linux `tc netem`) for delay, jitter, loss, and reordering.
- **Objective:** tune endpointing on a cutoff-latency curve and size a playout delay for streaming TTS under jitter, separating packet reordering from playout.
- **Pre-Registered Hypothesis:** premature endpoints fall and $L_{\text{end}}$ rises monotonically with $T_s$; underruns vanish once $B$ exceeds the measured-arrival bound; aiortc's audio buffer adds about 3 frames of hold and does not change with injected jitter, whereas a NetEq-based receiver's target delay rises with injected jitter.
- **Independent Variables:** VAD type, $T_s$, state reset per turn, text lookahead mode, $B$, jitter, loss, TTS $\rho$.
- **Dependent Variables:** cutoff rate, $L_{\text{end}}$, onset WER, client TTFA, underrun count, frame release times.
- **Break & Falsify:** play TTS into the mic without echo cancellation; 200 ms jitter bursts; slow TTS to $\rho = 1.2$; drop one packet in an RTP sequence.
- **Alignment:** Lessons 11.5, 11.6, 11.7.
- **Effort Estimate:** 4h.

**Runnable arithmetic check (CPU, synthetic; not a quality experiment):**
```python
import math

# Lesson 11.1: committed-word latency
def commit_range(C, A, n, tc, tn):
    lo = A + (n - 1) * C + tc + tn
    return lo, lo + C, lo + C / 2
lo, hi, mean = commit_range(1.0, 0.0, 2, 0.30, 0.05)
assert math.isclose(lo, 1.35) and math.isclose(hi, 2.35) and math.isclose(mean, 1.85)
lo, hi, mean = commit_range(0.64, 0.32, 1, 0.30, 0.05)
assert math.isclose(lo, 0.67) and math.isclose(hi, 1.31) and math.isclose(mean, 0.99)
assert math.isclose(1.85 - 0.99, 0.86)
assert math.isclose(commit_range(0.5, 0.0, 2, 0.30, 0.05)[1], 1.35)   # knowledge check
# VibeVoice-ASR-Streaming expected delay C/2 + lookahead, 133.3 ms frames
fr = 0.4 / 3
vv = lambda chunk, look: chunk * fr / 2 + look * fr
assert round(22 * fr, 1) == 2.9 and round(15 * fr, 1) == 2.0
assert round(vv(22, 4), 2) == 2.00 and round(vv(15, 4), 2) == 1.53
assert [round(vv(22, L), 2) for L in (0, 2, 4)] == [1.47, 1.73, 2.00]
assert round(2 * fr, 3) == 0.267

# Lesson 11.2: receptive field and WeNet chunk mask
fs = 0.04
assert math.isclose(12 * 2 * fs, 0.96)
assert math.isclose(16 * fs, 0.64) and math.isclose(15 * fs, 0.60) and math.isclose(7.5 * fs, 0.30)
assert math.isclose(25 * fs, 1.0) and 100 // 4 == 25
def chunk_mask(size, k, left=-1):
    m = []
    for i in range(size):
        start = 0 if left < 0 else max((i // k - left) * k, 0)
        end = min((i // k + 1) * k, size)
        m.append([1 if start <= j < end else 0 for j in range(size)])
    return m
assert chunk_mask(4, 2) == [[1, 1, 0, 0], [1, 1, 0, 0], [1, 1, 1, 1], [1, 1, 1, 1]]
assert chunk_mask(6, 2, 1)[5] == [0, 0, 1, 1, 1, 1]
def compose(a, b):
    n = len(a)
    return [[1 if any(a[i][t] and b[t][j] for t in range(n)) else 0 for j in range(n)] for i in range(n)]
m = chunk_mask(12, 4)
m3 = compose(compose(m, m), m)
assert m3 == m                                   # depth does not extend chunk-bounded lookahead
r1 = [[1 if j <= i + 1 else 0 for j in range(12)] for i in range(12)]
r3 = compose(compose(r1, r1), r1)
assert max(j for j in range(12) if r3[0][j]) == 3   # per-layer right context grows as L*r
assert 12 * (15 // 2) == 84 and math.isclose(84 * fs, 3.36)
assert 860 - 306 == 554 and round(554 / 860, 2) == 0.64
# Selective Lookahead: 48 ms frames (8 ms hop x 6), S = 16 chunk
assert 8 * 6 == 48 and 48 * 16 == 768
# Emformer EIL = look-ahead + 0.5 x center block (ms)
eil = lambda look, center: look + 0.5 * center
assert eil(320, 1280) == 960 and eil(320, 640) == 640 and eil(40, 80) == 80
assert math.isclose(0.96 + 0.35, 1.31)

# Lesson 11.3: LocalAgreement-2 and AlignAtt
def lcp(a, b):
    out = []
    for x, y in zip(a.split(), b.split()):
        if x != y:
            break
        out.append(x)
    return out
assert lcp("the cat", "the cap sat") == ["the"]
assert lcp("the cap sat", "the cap sat on") == ["the", "cap", "sat"]
assert round(1 / 3, 2) == 0.33
assert math.isclose(25 * 0.02, 0.5) and round(30 / 0.02) == 1500

# Lesson 11.4: RTF, capacity, re-transcription, lag slope
u_max = 0.8
for C, n_max in [(1.0, 4), (0.5, 2), (0.25, 1)]:
    rtf = (0.12 + 0.08) / C
    assert math.floor(u_max / rtf + 1e-9) == n_max
    assert n_max * rtf <= u_max + 1e-9 < 1
assert math.isclose(5 * 0.20, 1.0)
assert sum(range(1, 31)) == 465 and 465 / 30 == 15.5
assert math.floor(0.8 / 0.104) == 7
slope = (40 - 2) / (20 * 60)
assert round(slope, 4) == 0.0317 and round(1 + slope, 3) == 1.032

# Lesson 11.5: endpointing
assert math.isclose(0.50 + 0.03 + 0.15, 0.68) and round(0.50 / 0.68, 2) == 0.74
assert 512 / 16000 == 256 / 8000 == 0.032
assert round(505 / 28.4, 1) == 17.8

# Lesson 11.6: TTFA
assert math.isclose(12 / 8 + 0.15 + 0.05 + 0.10, 1.80)
assert math.isclose(3 / 8 + 0.15 + 0.05 + 0.10, 0.675)
assert math.isclose(0.40 + 0.15 + 0.05 + 0.10, 0.70)
assert round(71.0 - 4.8, 1) == 66.2

# Lesson 11.7: playout and aiortc buffer arithmetic
buf = lambda t0, rho, U, J: t0 + max(0.0, (rho - 1) * U) + J
assert math.isclose(buf(0.15, 0.5, 8, 0.10), 0.25)
assert math.isclose(buf(0.15, 1.25, 8, 0.10), 2.25)
assert math.isclose(buf(0.50, 0.5, 8, 0.10), 0.60)
assert math.isclose(buf(0.0, 1.2, 10, 0.0), 2.0)
def buf_measured(arrivals, J):
    return max(0.0, max(a - tau for tau, a in arrivals)) + J
assert math.isclose(buf_measured([(0.0, 0.50), (1.0, 1.00), (2.0, 1.50)], 0.10), 0.60)
capacity, prefetch, p = 16, 4, 0.020
assert capacity & (capacity - 1) == 0
assert math.isclose(max(prefetch - 1, 0) * p, 0.060)
assert math.isclose(capacity * p, 0.320)

# Incident 11.1: lag growth
assert math.isclose(2 + (1.032 - 1) * 1200, 40.4)
```

## 07 Break / Incident Scenarios

### Incident 11.1 — Live Captions Drift Further Behind During Peak Hours

**Incident Symptoms:**
A live-caption service built on a sliding-window Whisper loop is fine in the morning. During afternoon peaks, caption lag for long meetings grows steadily from about 2 s to over 40 s within 20 minutes and never recovers until the meeting ends. Short meetings look normal. GPU utilization is near 100%. WER is unchanged. A recent release switched the commit policy and turned off VAD control "to reduce cutoffs".

**Diagnostic Protocol (Task):**
1. **Form Competing Hypotheses:** total RTF above 1 at peak concurrency; untrimmed buffers making $t_d$ grow with meeting length; VAD control disabled so silence is decoded; batching wait added to every update; network backlog on WebSocket/TCP; a client rendering bottleneck.
2. **Identify Missing Evidence:** concurrent stream count over time, per-update $t_e$, $t_d$, buffer length, server queue depth, VAD-gated fraction, client receive timestamps, release diff.
3. **Design Discriminating Measurements:** replay one long meeting alone and at peak concurrency, with and without VAD control. Saturation predicts lag growth only under concurrency at slope $R - 1$ (here about 0.032, so $R \approx 1.032$); an untrimmed buffer predicts growth even alone; disabled VAD predicts a higher per-stream RTF in silence-heavy meetings.
4. **Rank Explanations:** compare measured total RTF at peak with 1 and the observed slope with $R - 1$; check buffer length against `buffer_trimming_sec`.
5. **Intervene:** restore VAD control; enforce trimming at committed segments; cap concurrency at $u_{\max}/\text{RTF}_{\text{stream}}$ with admission control; increase $C$ under load as a degradation mode.
6. **Remeasure:** lag over time for long meetings at peak, streams per device, WER, and cutoff rate with the intervention active.

### LAYER 3: MASTERY / ASSESSMENT LAYER

## 08 Mastery Assessment

### Enterprise Transfer Problem — Live Captions and Spoken Replies for a Support Line

Design the streaming path for a support line that shows live captions to a human agent and speaks automated replies to callers, with targets of 1.5 s mean committed-caption latency, 0.8 s TTFA at the caller, and no more than 2% premature endpoints, on a fixed GPU budget.

**Required Deliverables:**
1. a latency budget table splitting each target into algorithmic, compute and transport terms, with $C$, $A$, policy, $T_s$ or endpointer, text lookahead, and $B$ chosen and justified;
2. the true lookahead of the chosen encoder from masks and convolution (LAB B), or the frame threshold of the chosen AlignAtt policy;
3. RTF and $N_{\max}$ per device from measured $t_e$, $t_d$ and a justified $u_{\max}$, with an admission rule and a lag-slope alert;
4. LAB A evidence for commit policy and chunk size, including revisions per committed word;
5. LAB D evidence for endpointing (cutoff curve, state policy), TTFA decomposition, and playout delay, stating what the transport's jitter buffer does;
6. a pinned source trace for the commit policy and buffer implementation used;
7. an Incident 11.1 diagnosis plan applied to this system.

## 09 Required Evidence & Rubric

### Required Artifact: Streaming Latency Budget and Stability Report

Submit the budget table, lookahead measurement, LAB A frontier, LAB C capacity and lag plots, LAB D endpoint and playout results, the source trace, and the Incident 11.1 diagnosis.

### Rubric Dimensions

- **Mechanism:** *Insufficient* says "use smaller chunks for lower latency." *Competent* separates algorithmic, compute and transport latency. *Strong* predicts the latency interval, lookahead and capacity before measuring and explains each mismatch.
- **Mathematics:** *Insufficient* quotes formulas. *Competent* states assumptions for the commit interval, RTF, and playout bound. *Strong* validates them against logged word ends, update times, and chunk arrivals.
- **Implementation:** *Insufficient* uses library defaults. *Competent* cites pinned defaults. *Strong* traces commit, trimming, mask, and reorder logic in source and tests their edge cases.
- **Quantitative:** *Insufficient* quotes offline RTF. *Competent* computes per-stream RTF and $N_{\max}$. *Strong* links lag slope to total RTF and separates saturation from leaks.
- **User experience:** *Insufficient* reports latency only. *Competent* measures revisions, cutoffs, and underruns. *Strong* chooses parameters on a stated trade-off between them.
- **Research use:** *Insufficient* imports paper numbers as facts. *Competent* labels them author-reported. *Strong* states which result changes a default and what measurement would confirm it locally.

## 10 Capability Traceability Matrix

| Capability | Taught | Practiced | Assessed | Evidence (artifact reviewers open) |
|---|---|---|---|---|
| Committed-word latency budget | 11.1 | 11.1 Guided Practice; LAB A | Deliverable 1 | Commit-latency histogram against the predicted interval |
| Encoder lookahead from masks | 11.2 | 11.2 Guided Practice; LAB B | Deliverable 2 | Perturbation map and mask arithmetic |
| Commit policy for offline models | 11.3 | 11.3 Guided Practice; LAB A | Deliverables 4, 6 | Policy × threshold table with revisions, latency, WER; source trace |
| RTF and capacity | 11.4 | 11.4 Guided Practice; LAB C | Deliverable 3; Incident 11.1 | $C$/RTF/$N_{\max}$ table and lag-over-time plot with slope |
| Endpointing and state | 11.5 | 11.5 Guided Practice; LAB D | Deliverable 5 | Cutoff-latency curve; onset WER with and without reset |
| Streaming TTS and TTFA | 11.6 | 11.6 Guided Practice; LAB D | Deliverables 1, 5 | TTFA decomposition on one clock |
| Playout and reorder buffers | 11.7 | 11.7 Guided Practice; LAB D | Deliverable 5 | Underruns versus $B$; frame release log |

## 11 Exit Criteria & Module Wrap-Up

### Exit Criteria

A learner passes when they can predict committed-word latency and stream capacity from chunk, lookahead, commit policy and measured compute; compute an encoder's true lookahead; configure and trace a commit policy; distinguish saturation from per-stream leaks by lag slope; choose an endpoint policy from a cutoff-latency curve; decompose TTFA; and size a playout delay while stating what the jitter buffer in their stack does.

### Module Wrap-Up (Final Mental Model Reconstruction)

Streaming latency is mostly waiting by design: chunk, lookahead, confirmation, timeout, text, and playout. Compute is the smaller term until load pushes total RTF toward 1, after which it dominates and grows without bound. Write the budget first, measure from the user's word and at the listener's ear, read lookahead from masks rather than names, and check total RTF against 1 before blaming the model.

### Cost & Telemetry Hook

- [Lesson 22.1](../../advanced-ai-engineering/22-ai-economics/README.md): cost per stream-hour follows from per-stream RTF and $N_{\max}$, not offline RTF; speculative endpointing adds a measurable compute fraction.
- [Lesson 23.1](../../advanced-ai-engineering/23-observability-reliability/README.md): emit per-update $t_e$, $t_d$, buffer length, commit lag, revisions, cutoff events, client TTFA and underruns, and alert on lag slope so Incident 11.1 is visible before users report it.

## 12 Competency Targets

```yaml
competency:
  sfia: 5
  bloom: Analyze -> Evaluate
  solo: Relational
  dreyfus: Competent
```
