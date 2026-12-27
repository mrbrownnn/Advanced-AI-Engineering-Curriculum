# Speech Module 07 — Voice Activity Detection and Speaker Diarization

## 00 Why This Module Exists

"Who spoke when" looks like one output, but it comes from a chain of decisions, and each one can fail on its own.
- A voice activity detector (VAD) decides which frames contain speech.
- A local segmentation model decides how many speakers are active in each short chunk, and when overlap happens.
- A speaker-embedding model turns each speaker turn into a vector.
- Clustering links those vectors across the whole recording.
- A scorer turns the result into a diarization error rate (DER) under a collar and overlap convention that is easy to change without noticing.

```mermaid
flowchart LR
    A["audio"] --> V["VAD / local segmentation"] --> E["speaker embeddings"] --> C["clustering / linking"] --> R["RTTM: who spoke when"] --> S["DER / JER scorer"]
```
- Legend: VAD: voice activity detection; RTTM: the standard text format for timed speaker labels; DER: diarization error rate; JER: Jaccard error rate.

The cascaded design spreads errors from stage to stage, and the classic cascade was never designed to detect overlapping speech (**O**, CLM-001). End-to-end neural diarization (EEND) and hybrid pipelines fix part of this, but they bring their own limits: a speaker cap, a chunk length, and a clustering threshold. This module teaches one knowledge type in depth: **how speech-activity and speaker-identity decisions are made, combined, and measured**.

*Notation note.* $K$ is a speaker count. $K_{\max}$ (or "max speakers per chunk") is the most speakers a local model can output; $m$ is the most speakers it allows to overlap in one frame. $\theta_{\text{on}}/\theta_{\text{off}}$ are VAD hysteresis thresholds. $c$ is a scoring collar in seconds. $d$ is a Euclidean distance between unit-normalized embeddings, never a duration.

Scope boundaries:
- Framing, STFT, and log-mel/MFCC extraction belong to Speech Module 02. Here we only consume those features.
- WavLM and other self-supervised backbones belong to Speech Module 03. Here they appear only as diarization front-ends.
- Word timestamps from CTC/transducer and Whisper-style ASR belong to Speech Modules 05 and 06. Speaker-attributed transcripts reuse this module's RTTM output.
- Streaming latency budgets, lookahead, and capacity belong to Speech Module 11. Lesson 7.5 covers only the diarization-specific slot and cache mechanism.
- Confidence intervals and significance tests for DER belong to Speech Module 12.
- Endpointing and turn-taking for voice agents belong to Speech Module 13. A VAD that cuts a sentence there is an agent failure, not a DER failure.

**Research cutoff:** 2026-11-29. Source code was read at the pinned commits in §05 on 2026-11-29. The pyannote.metrics collar implementation, the pyannote segmentation-task defaults, the pyannote-audio 3.1.1 tag, and the x-vector paper were read on 2026-11-30. The WebRTC VAD header, SCTK `md-eval.pl`, the dscore scorer, VBx §3 (eq. 13), the BUT MLC-SLM tables, the pyannote-audio README benchmark, and the community-1 model card were read on 2026-12-01. Paper numbers marked author-reported come from the abstracts or tables named in the registry and were not reproduced.

**Module Orientation**

- **Engineering problem:** produce speaker-attributed timelines whose errors can be traced to one stage, and report them under a stated scoring convention.
- **What you will do:**
  - build a hysteresis VAD and reproduce Silero's post-processing state machine;
  - compare energy and neural VADs across frame sizes and SNRs;
  - extract and score speaker embeddings;
  - cluster them with an explicit distance threshold;
  - train or replay a powerset segmentation model;
  - trace the pinned pyannote pipeline;
  - score DER and JER under four collar and overlap settings;
  - and diagnose a release where DER improved but speaker labels got worse.
- **Environment:** Python 3.10+, CPU for every arithmetic check, and a pinned diarization toolkit (pyannote-audio, NeMo, or DiariZen) with a versioned evaluation set and RTTM references. A GPU is optional and used only for segmentation training in LAB C.
- **Evidence rule:** separate source observations (**O**), derivations (**D**), and telemetry-dependent hypotheses (**H**). Paper numbers are author-reported. They belong to the paper's datasets, collar, overlap rule, and baseline.
- **If You Only Have One Week**: Lessons 7.1, 7.4, and 7.7. They cover VAD decisions, the clustering threshold that controls speaker confusion, and the scoring convention that controls whether two DERs can be compared at all. Embeddings, EEND, and the full pipeline build on these three.

## 01 Baseline Assumptions

- Speech Module 01: sample rates, frames, and resampling; a 16 kHz model fed 8 kHz audio is out of contract.
- Speech Module 02: windowing, STFT, log-mel features, and MFCCs (ECAPA-TDNN consumes 80-dimensional MFCCs).
- Speech Module 03: what a frozen self-supervised representation is (DiariZen and ClusterVAD build on one).
- Core Module 00: experimental units, paired comparisons, and causal diagnosis.
- Mathematical prerequisites: logarithms and decibels, vectors and cosine similarity, binary cross entropy, softmax, permutations and binomial coefficients, set union and intersection.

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
  instruction: 6h
  guided_practice: 3.5h
  labs: 18h
  assessment: 3h
  source_trace: 2h
  total: 32.5h
```

Lesson instruction totals 360m and guided practice totals 210m. LABs A–E total 18h (3.5 + 3.5 + 4 + 4 + 3). The 2h source-trace budget covers Silero, pyannote-audio, pyannote.metrics, SpeechBrain, NeMo, and DiariZen at the pinned commits, and is counted once.

The learner must be able to:
- tune a VAD from its state machine rather than by feel;
- explain what a speaker embedding and a cosine threshold mean geometrically;
- choose between clustering, EEND, and hybrid designs given overlap and speaker-count constraints;
- trace a pinned production pipeline;
- and report DER/JER with every convention that changes the number.

### LAYER 1: KNOWLEDGE / INSTRUCTIONAL LAYER

## 03 Knowledge Map

```mermaid
flowchart TD
    IN["<b>Inputs</b><br/>16 kHz audio + reference RTTM + scoring contract"]
    VAD["VAD: energy or neural, hysteresis, min durations"]
    SEG["Local segmentation: EEND / powerset, K_max per chunk"]
    EMB["Speaker embeddings: x-vector / ECAPA"]
    CLU["<b>Clustering / linking</b><br/>AHC, VBx, slot linking"]
    OUT["Global diarization timeline"]
    SC["<b>Scoring</b><br/>DER = miss + FA + confusion; JER"]

    IN --> VAD
    IN --> SEG
    VAD --> EMB
    SEG --> EMB
    EMB --> CLU --> OUT --> SC
```
- Legend: EEND: end-to-end neural diarization; ECAPA: ECAPA-TDNN speaker encoder; AHC: agglomerative hierarchical clustering; VBx: Bayesian HMM clustering of x-vectors; FA: false alarm.

Keep three error boundaries separate:

1. **Activity error (miss + false alarm):** speech detected where there is none, or missed, including the second speaker in an overlap. VAD, segmentation, and overlap handling own this.
2. **Identity error (confusion):** speech detected but given the wrong global speaker. Embeddings, clustering threshold, speaker count, and slot linking own this.
3. **Convention error:** two numbers that differ only because of collar, overlap scoring, UEM, or pause-annotation rules. The scorer and the evaluation contract own this.

Lessons 7.1–7.2 cover activity, Lessons 7.3–7.4 identity, Lessons 7.5–7.6 the architectures that mix both, and Lesson 7.7 the scoring convention.

## 04 Lessons

### Lesson 7.1 — VAD as a Detector: Energy, Hysteresis, and Duration Rules

**Engineering Question:**
Why does a VAD with a "good threshold" still drop short words or merge two turns, and which parameter controls each failure?

**Concepts & Definitions:**

- **Frame decision:** a VAD scores each frame (a fixed hop of samples) with an energy or a speech probability $p_t$, then turns scores into segments. The scoring model and the segment rules are separate, and they fail separately.
- **Energy VAD:** scores frames by their log energy compared with a noise-floor estimate. It has no model of speech, so loud non-speech passes and quiet speech fails.
- **Hysteresis:** two thresholds, a higher $\theta_{\text{on}}$ to enter speech and a lower $\theta_{\text{off}}$ to leave it. Scores between the two keep the current state, which stops flicker around one threshold.
- **Minimum silence:** how long the score must stay below $\theta_{\text{off}}$ before a segment closes. It bridges short pauses.
- **Minimum speech:** a closed segment shorter than this is thrown away. It suppresses clicks, but it also deletes short words such as "yes".
- **Padding:** a fixed extension of each kept segment on both sides, so onsets and offsets are not clipped.
- **Detection error rate:** (false-alarm time + missed-speech time) / reference speech time. This is the VAD metric used for threshold selection in the pyannote segmentation paper, with no collar (**O**, CLM-017).

**Mechanism Explanation:**

At the pinned Silero commit, `get_speech_timestamps` and `get_speech_timestamps_from_probs` take these defaults (**O**, CLM-002):
- `threshold=0.5`;
- `neg_threshold=max(threshold - 0.15, 0.01)`;
- `min_speech_duration_ms=250`, `min_silence_duration_ms=100`, `speech_pad_ms=30`;
- frames of 512 samples at 16 kHz or 256 samples at 8 kHz.

The state machine works like this:
- Enter speech at the first frame with $p_t\ge\theta_{\text{on}}$.
- On the first frame with $p_t<\theta_{\text{off}}$, store a tentative end `temp_end`.
- If speech returns ($p_t\ge\theta_{\text{on}}$), clear `temp_end`. Scores between the thresholds neither clear nor set it.
- Close the segment at `temp_end` once the silence since `temp_end` is at least the minimum silence.
- Keep the segment only if it is longer than the minimum speech.
- Pad the kept segments.

Because `get_speech_timestamps_from_probs` exists separately, you can replay stored probabilities through different segment rules without re-running the model. LAB A uses this.

**Quantitative Model / Derivation:**

Frame log energy for frame $t$:

$$
E_t = 10\log_{10}\!\left(\frac{1}{L}\sum_{n=0}^{L-1} x_{tH+n}^2+\epsilon\right)
$$

where:

- $x_n$ is the waveform in full-scale units ($|x_n|\le1$), so $E_t$ is in dB relative to full scale (dBFS);
- $L$ is the frame length and $H$ the hop, both in samples;
- $\epsilon$ is a small floor that keeps the logarithm finite on digital silence.

*Step-by-step.*

1. A frame with RMS amplitude $r$ has mean square $r^2$, so $E_t=20\log_{10} r$. RMS 0.1 gives −20 dBFS and RMS 0.01 gives −40 dBFS. Each factor of 10 in amplitude is 20 dB.
2. An energy VAD declares speech when $E_t > \hat N + \Delta$, where $\hat N$ is a running noise-floor estimate and $\Delta$ a margin. No canonical $\Delta$ was found in the sources read; this module uses $\Delta=6$ dB as an exercise value only (TODO_VERIFY, CLM-031). WebRTC VAD, the common non-neural baseline, does not expose a dB margin at all: it takes an integer aggressiveness mode 0–3, where a higher mode is more restrictive about reporting speech (fewer false alarms, more misses), and accepts only 10, 20, or 30 ms frames at 8, 16, or 32 kHz (**O**, CLM-028).
3. At 0 dB SNR, speech and noise have equal power, so speech-plus-noise frames sit only about 3 dB above noise-only frames ($10\log_{10}2=3.01$). That is below a 6 dB margin: with $\hat N$ tracking the noise floor, the energy VAD misses those frames on average. Lowering $\hat N$ or $\Delta$ to catch them also passes noise-only frames, because the two populations are only 3 dB apart (**D**, CLM-003).
4. With hop $W$ samples at rate $f_s$, a duration rule of $D$ ms becomes a frame count. Silero closes a segment when silence $\ge$ `min_silence_samples` and keeps it when its length is $>$ `min_speech_samples`, so:

$$
N_{\text{sil}}=\left\lceil \frac{f_s D_{\text{sil}}/1000}{W}\right\rceil,\qquad
N_{\text{speech}}=\left\lfloor \frac{f_s D_{\text{speech}}/1000}{W}\right\rfloor+1
$$

where $N_{\text{sil}}$ is the number of sub-threshold frames needed to close a segment and $N_{\text{speech}}$ is the shortest kept segment in frames. With $f_s=16000$ and $W=512$:
- $N_{\text{sil}}=\lceil1600/512\rceil=\lceil3.125\rceil=4$ frames, so the nominal 100 ms is really 128 ms.
- $N_{\text{speech}}=\lfloor4000/512\rfloor+1=8$ frames, so the shortest kept segment is 256 ms, not 250 ms (**D**, CLM-003).

**Break cases:**
- a single threshold with no hysteresis flickers on breathy speech;
- a lowered `threshold=0.1` makes the exit threshold `max(-0.05, 0.01)=0.01`, so segments almost never close;
- 8 kHz telephony audio sent to the 16 kHz path;
- music or TV in the background passes an energy VAD;
- `min_speech_duration_ms` deletes one-word answers in call-center audio.

**Worked Example (synthetic probability track, 32 ms frames at 16 kHz):**

*Input.* Frames 0–2 have $p=0.1$; frames 3–12 have $0.9$; frames 13–14 have $0.4$; frames 15–17 have $0.2$; frames 18–22 have $0.9$; frames 23–28 have $0.1$; frames 29–35 have $0.9$; frames 36–41 have $0.1$. Silero defaults: $\theta_{\text{on}}=0.5$, $\theta_{\text{off}}=0.35$.

*Steps with hysteresis.*
- Frame 3 enters speech. Frames 13–14 (0.4) lie between the thresholds, so nothing changes.
- Frame 15 sets `temp_end` = frame 15. Frames 15–17 are only 3 frames (1536 samples < 1600), so the segment stays open. Frame 18 returns to speech and clears `temp_end`.
- Frame 23 sets `temp_end`; at frame 27 the silence reaches 4 frames (2048 ≥ 1600), so the segment closes at frame 23. Length: 20 frames = 640 ms, kept.
- Frames 29–35 are a 7-frame burst. It closes at frame 40 with end at frame 36. Length: 7 × 512 = 3584 samples, not more than 4000, so it is dropped.
- Padding: [1536, 11776] samples becomes [1056, 12256], that is 0.066–0.766 s.

*Steps with one threshold (θ_on = θ_off = 0.5).*
- Frames 13–17 are all below 0.5, so `temp_end` = 13 and the segment closes at frame 17 with end at frame 13: 10 frames, kept.
- Frames 18–22 form a 5-frame segment of 160 ms, which is dropped as too short.

*Result.* Without hysteresis the second half of the utterance disappears: 160 ms of real speech becomes missed speech. The arithmetic check in §06 reproduces both runs.

**Knowledge Check:** A call-center VAD drops "no" answers but never merges turns. Which single parameter do you change first, and what does the frame-quantization formula say its smallest effective step is?

**Guided Practice:** (a) Rerun the worked example with `min_silence_duration_ms=50` and with `speech_pad_ms=0`. List the segments in samples. (b) Plot $E_t$ for one noisy recording, mark the noise floor, and show at which SNR the energy VAD's miss rate rises sharply.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) With 50 ms: $N_{\text{sil}}=\lceil800/512\rceil=2$, so frames 15–17 (3 frames) now close the first segment at frame 15 (12 frames, kept). Frames 18–22 (5 frames, 160 ms) are dropped. With pad 0: [1536, 11776].
  - (b) A plot with the SNR at which the miss rate crosses 50%, close to the margin predicted by step 3.
- *Common Failure*: tuning `threshold` to fix a duration-rule problem, or treating 100 ms as exact when the hop is 32 ms.
- *Diagnostic Hint*: replay stored probabilities through `get_speech_timestamps_from_probs` before you retrain anything.
- *Concept to Revisit*: hysteresis; duration quantization.

**Learning Outcome:** Predict the segments a pinned VAD state machine emits from a probability track, and attribute each missed or merged region to one parameter.

*(Effort: 50m instruction, 30m practice)*

### Lesson 7.2 — Neural VAD Under Noise: Window Size, Metrics, and Domain

**Engineering Question:**
When two VADs are compared "in noise", which choices in the benchmark, rather than in the models, decide the winner?

**Concepts & Definitions:**

- **Neural VAD:** a small network that outputs a speech probability per frame. Silero VAD has no paper; this module cites the repository at its pin (**O**, CLM-002). TEN VAD and pyannote's segmentation model are other examples.
- **Native window:** the input size a streaming VAD was built for. Silero consumes 512-sample frames at 16 kHz (32 ms).
- **Threshold-free metric:** ROC AUC and average precision summarize all thresholds at once. F1 at a fixed threshold measures one operating point.
- **Silence-to-speech ratio (SSR):** the share of non-speech in an evaluation set. It controls how much a false-alarm-prone detector is penalized.
- **Annotation convention:** whether short pauses inside a turn count as speech ("turn-level" references) or as silence ("pause-level" references).

**Mechanism Explanation:**

A 2026 benchmark on LibriVAD-small test-clean compared TEN VAD, Silero VAD, and an RMS energy baseline frame by frame. It used 2,214 noisy utterances (about 7.1 h), nine noise families, and six SNRs from −5 to 20 dB (**O**, CLM-004). Author-reported:
- TEN VAD reaches ROC AUC 0.917 at a 16 ms hop and stays at 0.916–0.919 over 20–50 ms windows;
- RMS energy stays near 0.75–0.77;
- Silero matches TEN only near its native 32 ms input and drops to 0.63 at 20 ms;
- babble noise at low SNR stays close to chance for TEN.

The authors *hypothesize* that Silero's drop comes from their fixed-frame protocol (zero padding, sub-chunk averaging, model state not reset) and say they did not ablate it. That is a testable hypothesis, not a finding (**H**, CLM-030).

Two 2025–2026 lines change how to build VAD evaluation sets (**O**, CLM-006):
- **LibriVAD** releases data at 15 GB, 150 GB, and 1.5 TB, with control over SNR, SSR, and noise diversity. Its authors report that scaling the data improves out-of-distribution VAD performance.
- **ClusterVAD** clusters frozen self-supervised features, labels clusters by sonority, and fits a two-state HMM per recording, so it needs no threshold. Its authors report the lowest detection error on pause-level references and competitive results on turn-level references. They argue that supervised detectors inherit the annotation conventions of their training corpora.

**Quantitative Model / Derivation:**

Why fixed-threshold F1 can flatter a trivial detector: let $\pi$ be the fraction of frames that are speech. A detector that always says "speech" has recall $1$ and precision $\pi$:

$$
F_1^{\text{all-speech}}=\frac{2\cdot \pi\cdot 1}{\pi+1}=\frac{2\pi}{1+\pi},\qquad \pi=\frac{F_1}{2-F_1}
$$

where $F_1$ is the frame-level F1 with speech as the positive class and $\pi$ is the speech prior of the evaluation set.

*Step-by-step.*
1. Precision = true positives / predicted positives = speech frames / all frames = $\pi$.
2. Recall = 1, because no speech frame is missed.
3. Substitute into $F_1=2PR/(P+R)$ to get $2\pi/(1+\pi)$, and solve for $\pi$.
4. The benchmark's all-speech F1 of 0.854 implies $\pi = 0.854/1.146 = 0.745$: about three quarters of its frames are speech. On such data, F1 at 0.5 barely separates detectors, which is the authors' warning (**D**, CLM-005).

**Break cases:**
- a VAD benchmarked at a window it was not built for;
- an F1 reported on a speech-heavy test set;
- turn-level references used to score a pause-level detector, or the reverse;
- babble noise, where neural VADs also fail;
- one global threshold reused across domains with different SSR.

**Worked Example:**
*Input.* An evaluation set with 25% speech ($\pi=0.25$), and the same detector scored on a set with $\pi=0.745$.
*Steps.* All-speech F1 is $2(0.25)/1.25=0.40$ on the first set and $2(0.745)/1.745=0.854$ on the second.
*Result.* The same useless detector "improves" by 0.45 F1 when only the speech prior changes. Report AUC or a detection error rate at a declared operating point, together with $\pi$.

**Knowledge Check:** Why does AUC stay meaningful when $\pi$ changes, while F1 at 0.5 does not?

**Guided Practice:** Score Silero on one noisy set at 32 ms native frames and at 20 ms frames built by re-chunking. Report AUC, detection error rate at the default threshold, and $\pi$.

**Feedback Contract:**
- *Expected Evidence*: a table with window, AUC, detection error rate, $\pi$, and the all-speech F1 for the same set.
- *Common Failure*: quoting the 0.63 AUC as "Silero is bad at 20 ms" without the authors' protocol caveat.
- *Diagnostic Hint*: compare against the all-speech baseline before you claim any F1 gain.
- *Concept to Revisit*: native window; threshold-free metric.

**Learning Outcome:** Design a VAD comparison whose winner does not depend on window size, speech prior, or annotation convention.

*(Effort: 45m instruction, 30m practice)*

### Lesson 7.3 — Speaker Embeddings: x-vector, ECAPA-TDNN, and Margin Losses

**Engineering Question:**
What does a speaker embedding encode, how long a segment does it need, and what does a cosine score between two of them mean?

**Concepts & Definitions:**

- **Speaker embedding:** a fixed-size vector computed from a variable-length segment and trained so that segments of the same speaker are close.
- **TDNN frame layer:** a 1-D convolution over time with a dilation, so each layer widens the context. In the x-vector Table 1, frame1 sees $[t-2,t+2]$, frame2 sees $\{t-2,t,t+2\}$, and frame3 sees $\{t-3,t,t+3\}$, for a total context of 15 frames (**O**, CLM-007).
- **Statistics pooling:** the mean and standard deviation over all $T$ frames, which turns a sequence into one vector. In the x-vector, 1500-dimensional frame5 outputs pool to 3000 dimensions, and the embedding is read at segment6 (512-d) before the nonlinearity (**O**, CLM-007).
- **ECAPA-TDNN:** a TDNN with SE-Res2Net blocks, multi-layer feature aggregation, and channel-attentive statistics pooling (**O**, CLM-008).
- **AAM-softmax:** additive angular margin softmax. It adds a margin $m$ to the angle of the target class and scales logits by $s$.
- **Cosine scoring and EER:** verification compares $\cos(e_1,e_2)$ with a threshold. The equal error rate (EER) is the error where false accepts equal false rejects.

**Mechanism Explanation:**

ECAPA-TDNN as published (**O**, CLM-008):
- input: 80-dimensional MFCCs with a 25 ms window and 10 ms shift;
- training: random 2 s crops, no VAD, AAM-softmax with margin 0.2 and scale 30;
- architecture: $C=512$ or $1024$ channels, SE and attention bottleneck 128, Res2 scale 8, 192-dimensional final layer;
- author-reported VoxCeleb1 EER: 0.87% with $C=1024$ (14.7M parameters) and 1.01% with $C=512$ (6.2M).

SpeechBrain's `ECAPA_TDNN` at the pinned commit defaults to `channels=[512, 512, 512, 512, 1536]`, `kernel_sizes=[5, 3, 3, 3, 1]`, `dilations=[1, 2, 3, 4, 1]`, `attention_channels=128`, `res2net_scale=8`, `se_channels=128`, and `lin_neurons=192`. That is the paper's $C=512$ variant with a 1536-channel aggregation layer (**O**, CLM-008). pyannote-audio 3.1.1 used a SpeechBrain ECAPA VoxCeleb checkpoint as its default embedding (**O**, CLM-012). Lesson 7.3 is therefore not just history; it is the embedding stage inside the older production default.

**Quantitative Model / Derivation:**

AAM-softmax loss for one example with target class $y$:

$$
\mathcal{L}=-\log\frac{e^{s\cos(\theta_y+m)}}{e^{s\cos(\theta_y+m)}+\sum_{j\neq y}e^{s\cos\theta_j}}
$$

where:

- $\theta_j$ is the angle between the L2-normalized embedding and the L2-normalized weight vector of training speaker $j$;
- $m$ is the additive angular margin (0.2 rad in ECAPA) and $s$ the scale (30 in ECAPA);
- the sum runs over the other training speakers.

*Step-by-step.*
1. Normalizing both the embedding and the class weights turns every logit into $s\cos\theta_j$, so only angles matter. This is why cosine is the matching test-time score.
2. Adding $m$ to the target angle lowers the target logit during training. The network must make $\theta_y$ smaller by $m$ to win, which leaves a gap between speakers at test time.
3. Example: $\cos\theta_y=0.8$, so $\theta_y=0.6435$ rad. With $m=0.2$, $\cos(0.8435)=0.6649$ and the logit is $30\times0.6649=19.95$ instead of $24.0$ (**D**, CLM-009).
4. Segment length: a 2 s crop at a 10 ms shift is about 200 frames (198 with a 25 ms window and no padding). Statistics pooled over turns much shorter than the training crops are noisier. That is a mechanism for confusion on fast back-and-forth speech, stated here as a derivation rather than a measured threshold (**D**, CLM-009).

**Break cases:**
- turns shorter than one second;
- overlapped speech inside the segment, so the embedding mixes two speakers;
- channel change (headset to far-field) moving embeddings more than a speaker change does;
- comparing raw cosine scores across encoder versions;
- an 8 kHz telephone segment sent to a 16 kHz encoder.

**Worked Example (x-vector context and pooling sizes):**
*Input.* x-vector Table 1.
*Steps.* frame1 context 5 frames; frame2 adds $\pm2$, giving $5+4=9$; frame3 adds $\pm3$, giving $9+6=15$; frames 4–5 have context $\{t\}$, so 15 stays. Statistics pooling turns 1500-d frame outputs into mean ⊕ std = 3000-d.
*Result.* Each frame-level unit sees 15 frames (about 150 ms at a 10 ms hop). Speaker identity at the segment level comes from pooling, not from long receptive fields.

**Knowledge Check:** Why do normalized weights and AAM-softmax make cosine, rather than inner product, the right scoring function?

**Guided Practice:** Extract embeddings with a pinned ECAPA model for 20 same-speaker and 20 different-speaker pairs at 0.5 s, 1 s, 2 s, and 4 s. Plot cosine distributions and EER against segment length.

**Feedback Contract:**
- *Expected Evidence*: an EER-vs-duration curve, with model revision, sample rate, and pair list pinned.
- *Common Failure*: reporting EER without the duration distribution of the test pairs.
- *Diagnostic Hint*: when same-speaker cosines spread out at short durations, the clustering threshold of Lesson 7.4 will not transfer from long-turn data.
- *Concept to Revisit*: statistics pooling; angular margin.

**Learning Outcome:** Explain an embedding score in terms of training loss, pooling, and segment duration, and predict where it becomes unreliable.

*(Effort: 55m instruction, 30m practice)*

### Lesson 7.4 — Clustering Speaker Embeddings: Thresholds, AHC, and VBx

**Engineering Question:**
Is a speaker-confusion error caused by the embeddings or by the clustering threshold, and how do you tell?

**Concepts & Definitions:**

- **Unit-normalized Euclidean distance:** for unit vectors, $d^2=2-2\cos$. A distance threshold is a cosine threshold in disguise.
- **Agglomerative hierarchical clustering (AHC):** start with one cluster per embedding and merge the closest pair until the next merge distance exceeds a threshold. The *linkage* defines the distance between clusters (centroid, average, and so on).
- **VBx:** Bayesian HMM clustering of x-vector sequences. A variational Bayes model refines an initial clustering; its authors report it beat other approaches on CALLHOME, AMI, and DIHARD II (**O**, CLM-011).
- **Over-clustering / under-clustering:** one speaker split into two (threshold too low) versus two speakers merged (threshold too high). Both show up as confusion in DER.
- **Speaker-count constraint:** `num_speakers`, `min_speakers`, or `max_speakers` passed by the caller, which overrides the threshold.

**Mechanism Explanation:**

At the pinned pyannote-audio develop commit (**O**, CLM-011):
- `AgglomerativeClustering` exposes `threshold=Uniform(0.0, 2.0)` with the comment "assume unit-normalized embeddings", a `min_cluster_size` in [1, 20], and calls SciPy `fcluster(dendrogram, threshold, criterion="distance")`.
- `VBxClustering` L2-normalizes the training embeddings, runs AHC with `linkage(..., method="centroid", metric="euclidean")` and the distance threshold, projects the raw embeddings with a PLDA model, and calls `cluster_vbx(ahc_clusters, fea, plda.phi, Fa=..., Fb=..., maxIters=20)`.
- If the resulting count falls outside `min_clusters`/`max_clusters`, or differs from a requested `num_clusters`, it re-clusters with KMeans on the normalized embeddings.
- `default_parameters()` returns clustering `threshold=0.6`, `Fa=0.07`, `Fb=0.8`, and VBx tunes `threshold` in [0.5, 0.8].

`Fa` and `Fb` come from the VBx paper's modified evidence lower bound (eq. 13) (**O**, CLM-032):
- $F_A$ multiplies the expected log-likelihood of the x-vectors, $\mathbb{E}_{q(Y,Z)}[\ln p(X\mid Y,Z)]$, that is, the acoustic evidence;
- $F_B$ multiplies the speaker-model term $\mathbb{E}_{q(Y)}[\ln p(Y)/q(Y)] = -\mathrm{KL}(q(Y)\,\|\,p(Y))$;
- the third term, the KL divergence of the HMM state path $Z$, is left unscaled;
- the theoretically correct values are $F_A=F_B=1$.

The pyannote defaults `Fa=0.07`, `Fb=0.8` therefore weight the acoustic evidence at 7% of its nominal value relative to the speaker-model and transition terms. Both are tuned hyperparameters, and a value tuned with one embedding model does not transfer to another.

**Quantitative Model / Derivation:**

$$
\|u-v\|^2=\|u\|^2+\|v\|^2-2\,u\cdot v = 2-2\cos(u,v)\quad\Longrightarrow\quad \cos(u,v)=1-\frac{d^2}{2}
$$

where $u,v$ are unit-norm embeddings and $d=\|u-v\|$.

*Step-by-step.*
1. Expand the squared norm. Unit norms make the first two terms $1+1$.
2. With $d=0.6$: $\cos = 1-0.36/2=0.82$. The VBx tuning range $d\in[0.5,0.8]$ corresponds to $\cos\in[0.68,0.875]$ (**D**, CLM-010).
3. *Caveat.* Centroid linkage compares cluster means, and the mean of unit vectors is shorter than 1. After the first merge, the identity is only approximate: two clusters whose means each have norm $r<1$ and angle $\phi$ between them are $2r\sin(\phi/2)$ apart, not $2\sin(\phi/2)$. Merged clusters look closer than their members' directions suggest (**D**, CLM-010).

**Break cases:**
- a threshold tuned on two-speaker telephone calls applied to ten-person meetings;
- one speaker on two channels (phone and room) split into two clusters;
- siblings or similar voices merged;
- `num_speakers` forced to a wrong value, so KMeans splits a real speaker;
- very few embeddings in short files, where the minimum cluster size dominates.

**Worked Example (four embeddings, AHC with centroid linkage, threshold 0.6):**
*Input.* Unit vectors at angles 0°, 20° (speaker A) and 90°, 100° (speaker B).
*Steps.*
- Distance between unit vectors $\phi$ apart is $2\sin(\phi/2)$. Within A and within B: $2\sin10° = 0.347 < 0.6$, so each pair merges.
- The centroid of A is at 10° with norm $\cos10°=0.985$; the centroid of B is at 95° with the same norm. Their distance is $2(0.985)\sin42.5°=1.331 > 0.6$, so merging stops.
- Two clusters. Using unit centroids instead would give $2\sin42.5°=1.351$: the norm shrink changes the number slightly but not the decision here.
*Result.* Two speakers. Raising the threshold past 1.331 merges them into one, which shows up as confusion equal to all of B's speech time.

**Knowledge Check:** You lower the AHC threshold from 0.6 to 0.4 and DER confusion rises. Was the system over-clustering or under-clustering before the change?

**Guided Practice:** On one meeting, sweep the clustering threshold over [0.3, 1.0] with embeddings held fixed. Plot the estimated speaker count and the confusion component against threshold, and mark the oracle-count point.

**Feedback Contract:**
- *Expected Evidence*: a U-shaped confusion curve (or an explanation if it is not U-shaped), the oracle count, and the chosen threshold, with embedding and pipeline revisions pinned.
- *Common Failure*: treating the threshold as a cosine value while the code compares Euclidean distances.
- *Diagnostic Hint*: run with oracle `num_speakers`. If confusion stays high, the threshold is not the only problem: suspect the embeddings, and check whether a few outlier turns each take up a cluster.
- *Concept to Revisit*: unit-norm identity; linkage.

**Learning Outcome:** Convert between distance and cosine thresholds, and separate threshold error from embedding error with an oracle-count run.

*(Effort: 50m instruction, 30m practice)*

### Lesson 7.5 — End-to-End and Local Segmentation: PIT, Powerset, and Arrival-Time Sorting

**Engineering Question:**
How can one network output "who is active in this frame" when speaker labels are arbitrary, and what limit does that design put on the number of speakers?

**Concepts & Definitions:**

- **EEND:** a network that outputs per-frame activity for $K$ speaker slots directly. Diarization becomes multi-label classification, trained with a permutation-free objective, and overlap is handled natively (**O**, CLM-013).
- **Permutation-invariant training (PIT):** the loss is the minimum over all slot-to-speaker assignments, because "speaker 1" has no fixed meaning.
- **Encoder-decoder attractors (EDA):** a decoder that emits a variable number of attractor vectors, so EEND can estimate the speaker count (**O**, CLM-013).
- **TS-VAD:** target-speaker VAD. Given speaker vectors from an initial clustering, it predicts each speaker's activity per frame (**O**, CLM-013).
- **Local segmentation:** EEND applied only to short chunks (5 s in the 2021 pyannote paper, 16 ms frames), so $K_{\max}$ stays small. Chunks are then linked by clustering (**O**, CLM-017).
- **Powerset encoding:** instead of $K$ independent sigmoids, one softmax over every speaker set of size at most $m$. It removes the detection threshold (**O**, CLM-014).
- **Sort loss / arrival-time ordering:** Sortformer assigns output slots in the order speakers first speak, so a fixed sorted target replaces the permutation search (**O**, CLM-020).

**Mechanism Explanation:**

The EEND line moved through several steps (**O**, CLM-013):
- BLSTM-based EEND was introduced first.
- SA-EEND replaced the BLSTM with self-attention.
- EDA added a flexible speaker count.
- TS-VAD conditioned on per-speaker vectors.

The powerset paper lists three EEND limits (**O**, CLM-001): it struggles when test recordings have more speakers than training, it needs a lot of data (one conversation is one sample, so synthetic mixtures are common), and self-attention does not scale to long recordings. Local segmentation sidesteps all three by working on short chunks.

pyannote's segmentation task at the pinned develop commit has these defaults (**O**, CLM-016):
- `duration=10.0` s, although its docstring still says "Defaults to 2s";
- `max_speakers_per_frame=2`, which is $m$;
- `max_speakers_per_chunk=None`. When unset, `setup()` scans training windows with a 25% hop and sets $K_{\max}$ to the smallest speaker count covering more than 97% of windows, and never less than 2.

So $K_{\max}$ of a model you train depends on your training data. The value inside a pretrained checkpoint has to be read from that checkpoint's specs; for `pyannote/speaker-diarization-community-1` the config is gated and was not read (TODO_VERIFY, CLM-031). `Powerset(num_classes, max_set_size)` enumerates `combinations(range(num_classes), set_size)` for set sizes 0 to $m$, with the empty set first (**O**, CLM-014).

Sortformer (ICML 2025) trains with Sort Loss alone or together with PIL (**O**, CLM-020). In NeMo at the pin, `SortformerEncLabelModel` reads `ats_weight` (default 1.0) and `pil_weight` (default 0.0) and normalizes them to sum to 1, so the default is pure arrival-time sorting. The PIL targets come from `get_pil_targets_hungarian`. Published checkpoints are four-speaker models (`diar_sortformer_4spk-v1`, `diar_streaming_sortformer_4spk-v2`, `-v2.1`).

Streaming Sortformer keeps an Arrival-Order Speaker Cache of frame embeddings (**O**, CLM-021). A 2026 study shows the cost of a fixed slot count: above $N$ speakers, slots are reused for different people, so the extra error is confusion. The authors report that a training-free linker cut the 4-slot host's DER above its cap from 36.8% to 22.6% over 1418 sessions from eight corpora, without changing miss or false alarm (**O**, CLM-021).

**Quantitative Model / Derivation:**

PIT loss for $T$ frames and $K$ slots:

$$
\mathcal{L}_{\text{PIT}}=\min_{\pi\in\mathcal{P}_K}\frac{1}{TK}\sum_{t=1}^{T}\sum_{k=1}^{K}\mathrm{BCE}\big(y_{t,k},\,\hat p_{t,\pi(k)}\big)
$$

where $y_{t,k}\in\{0,1\}$ is reference activity of speaker $k$ in frame $t$, $\hat p_{t,j}$ is the predicted probability of slot $j$, $\mathcal{P}_K$ is the set of $K!$ permutations, and $\mathrm{BCE}(y,p)=-[y\log p+(1-y)\log(1-p)]$.

Powerset class count with $K_{\max}$ speakers and at most $m$ simultaneous:

$$
|\mathcal{C}|=\sum_{j=0}^{m}\binom{K_{\max}}{j}
$$

*Step-by-step.*
1. PIT searches $K!$ assignments: 2 for $K=2$, 6 for 3, 24 for 4, and 40320 for 8. Hungarian matching avoids the full search, and arrival-time sorting avoids the search entirely, because the target order is fixed by first onset.
2. Powerset with $K_{\max}=3, m=2$: $1+3+3=7$ classes (empty set, three singles, three pairs), so 7 softmax outputs replace 3 sigmoids, and an argmax replaces a threshold.
3. Growth: $K_{\max}=4$ gives 11 and $K_{\max}=16$ gives $1+16+120=137$ (**D**, CLM-015). The powerset paper calls a conservative $K_{\max}=16$ prohibitively high (**O**, CLM-014). The design depends on the local count being small.
4. The class count is fixed by $m$: a frame with three overlapping speakers has no class when $m=2$, and is always at least one speaker of miss.

**Break cases:**
- a 4-slot streaming model on a 10-person meeting (slot reuse, confusion);
- chunks with more than $K_{\max}$ speakers, where training keeps only the most talkative ones;
- three-way overlap with $m=2$;
- a model trained only on simulated mixtures and tested on real meetings;
- PIT with large $K$ trained without Hungarian matching.

**Worked Example (PIT with two speakers, three frames):**
*Input.* Reference $y_1=[1,1,0]$, $y_2=[0,1,1]$. Predictions: slot 1 $[0.1,0.2,0.9]$, slot 2 $[0.8,0.9,0.2]$.
*Steps.* Mean BCE with identity mapping is 1.590. With the swap (speaker 1 → slot 2) it is 0.395. PIT takes the minimum.
*Result.* Loss 0.395. The model learned the right activity under swapped labels, which PIT correctly does not penalize. Without PIT, the gradient would push both slots toward the wrong targets.

**Knowledge Check:** Why does powerset training remove the onset threshold that multi-label EEND needs, and what does it give up in exchange?

**Guided Practice:** (a) Compute the powerset classes and their order for $K_{\max}=4, m=2$, starting with the empty set as the code does. (b) For one meeting, count the frames with three or more reference speakers and compute the minimum miss a $m=2$ model must incur.

**Feedback Contract:**
- *Expected Evidence*: (a) 11 classes: ∅, {0}, {1}, {2}, {3}, then six pairs in `combinations` order. (b) Miss floor = $\sum_t \max(0, N_{\text{ref}}(t)-2)\cdot\Delta t$, reported in seconds and as a share of $T_{\text{ref}}$.
- *Common Failure*: treating $K_{\max}$ as a recording-level speaker limit; it is per chunk.
- *Diagnostic Hint*: split the error above and below the model's slot cap before you blame the model.
- *Concept to Revisit*: permutation invariance; powerset size.

**Learning Outcome:** Choose between multi-label, powerset, and sorted-slot designs from a recording's local speaker counts and overlap depth.

*(Effort: 60m instruction, 35m practice)*

### Lesson 7.6 — The Hybrid Pipeline in Production: pyannote, DiariZen, and Version Drift

**Engineering Question:**
Where does compute go in a hybrid diarization pipeline, and which default changes between versions can change your DER?

**Concepts & Definitions:**

- **Hybrid ("best of both worlds") pipeline:** split the recording into overlapping chunks, run local EEND segmentation on each, embed each (chunk, local speaker) pair, cluster those embeddings globally, and reconstruct a timeline (**O**, CLM-001).
- **Segmentation step:** the sliding-window hop as a fraction of the chunk length. A step of 0.1 means 90% overlap between consecutive windows (**O**, CLM-018).
- **Speaker count per frame:** the pipeline estimates the instantaneous number of speakers from aggregated segmentations, then keeps that many top-scoring clusters per frame.
- **Exclude-overlap embedding:** computing each local speaker's embedding only from frames where that speaker is alone.
- **Pipeline pin:** the exact library version *and* checkpoint. Defaults live in both.

**Mechanism Explanation:**

At the pinned develop commit, `SpeakerDiarization.apply` runs these stages, each exposed through a hook (**O**, CLM-018):
1. `get_segmentations` produces (chunks, frames, local speakers).
2. Binarization runs only for multi-label models. Powerset models skip it, and then only `min_duration_off` is tuned.
3. `speaker_count` estimates the number of speakers per frame.
4. `get_embeddings` produces (chunks, local speakers, dimension).
5. `clustering` produces hard clusters and centroids.
6. `reconstruct` and `to_annotation` build the output.

Its constructor defaults are `segmentation_step=0.1`, `embedding_exclude_overlap=False`, `clustering="VBxClustering"`, with segmentation, embedding, and PLDA from `pyannote/speaker-diarization-community-1`. That model card cites powerset segmentation (Plaquet and Bredin 2023), a WeSpeaker speaker embedding, and VBx clustering (**O**, CLM-033).

The pyannote-audio README benchmark (updated 2025-09) reports DER for the 3.1 legacy pipeline versus community-1 (author-reported; the collar and overlap settings are not stated there) (**O**, CLM-033):
- AMI IHM 18.8% → 17.0%, AMI SDM 22.7% → 19.9%;
- DIHARD III full 21.4% → 20.2%;
- VoxConverse v0.3 11.2% → 11.2%;
- REPERE 7.9% → 8.9%, the only one of the twelve benchmark sets where community-1 is worse.

The same table lists a paid `precision-2` model lower still. Treat these as a vendor's numbers under an unstated convention: they show direction, not a DER you should expect on your data.

The pyannote-audio 3.1.1 release tag is different (**O**, CLM-012). There `segmentation="pyannote/segmentation@2022.07"`, the embedding is a SpeechBrain ECAPA VoxCeleb checkpoint pinned by hash, and `clustering="AgglomerativeClustering"`. "Upgrading pyannote" can therefore change the clustering algorithm, the embedding model, and the segmentation model at once. A DER change after an upgrade cannot be attributed to any one of them without a one-factor replay. Pin the library version and the checkpoint revision separately.

DiariZen follows the same hybrid structure, but replaces the local model with a WavLM + Conformer EEND. Its authors report state-of-the-art results on AMI and AISHELL-4, and better robustness than filterbank features with little data (**O**, CLM-022). At the pinned DiariZen commit the inference CLI defaults to `--seg_duration 16`, `--segmentation_step 0.1`, and `--clustering_method VBxClustering`. In the BUT MLC-SLM 2025 challenge system, scored without a forgiveness collar, DiariZen reached 21.8% overall DER out of domain and 12.7% after fine-tuning, against 27.2% and 16.4% for the pyannote baseline (author-reported, Table 1) (**O**, CLM-022). The fine-tuned DiariZen error splits into miss 3.8%, FA 6.7%, and confusion 2.2% (Table 3). The authors caution that the gain may not come from diarization fine-tuning itself, and they report labeling problems in the challenge data, such as missing speech segments and wrong silence annotations, that distort DER.

**Quantitative Model / Derivation:**

Number of chunks for a recording of $T$ seconds, chunk length $D$, step fraction $s$:

$$
N_{\text{chunks}}=\left\lfloor\frac{T-D}{sD}\right\rfloor+1,\qquad \text{coverage}=\frac{D}{sD}=\frac1s,\qquad N_{\text{emb}}\le N_{\text{chunks}}\cdot K_{\max}
$$

where coverage is how many chunks see each interior frame and $N_{\text{emb}}$ is the number of embedding forward passes, one per active (chunk, local speaker) pair.

*Step-by-step.*
1. pyannote with a 10 s chunk (the task default; a checkpoint's own duration must be read from its specs) and $s=0.1$: hop 1 s, $N=\lfloor3590/1\rfloor+1=3591$ chunks for one hour, coverage 10.
2. DiariZen with $D=16$ s and $s=0.1$: hop 1.6 s, $N=\lfloor3584/1.6\rfloor+1=2241$ chunks, also coverage 10.
3. Embedding cost scales with $N_{\text{chunks}}\cdot K_{\max}$, not with the number of speakers in the recording. Doubling the step halves both segmentation and embedding work but halves the coverage that smooths chunk-boundary errors (**D**, CLM-019).

**Break cases:**
- upgrading the library without pinning the checkpoint;
- `num_speakers` passed from metadata that is wrong;
- long recordings where the embedding stage dominates latency;
- a fine-tuning set whose silence annotations disagree with the evaluation set's;
- `embedding_exclude_overlap` left at its default on overlap-heavy meetings without measuring it.

**Worked Example (cost budget for one hour):**
*Input.* pyannote-style pipeline, $D=10$ s, $s=0.1$, $K_{\max}=3$ assumed for the budget.
*Steps.* 3591 segmentation forward passes; at most $3591\times3=10773$ embedding passes; each interior frame aggregated from 10 chunk predictions.
*Result.* Raising $s$ to 0.2 gives $\lfloor3590/2\rfloor+1=1796$ chunks and coverage 5. Measure DER and time at both settings before you change the default.

**Knowledge Check:** After an upgrade, DER on your meeting set drops 2 points but confusion rises. Name three defaults that may have changed together.

**Guided Practice:** Run the pinned pipeline on one recording with hooks enabled. Save segmentation, count, embedding, and cluster outputs, and time each stage.

**Feedback Contract:**
- *Expected Evidence*: a stage-time table, array shapes for each hook, the library version, and the checkpoint revision.
- *Common Failure*: reporting "pyannote" without the version and checkpoint, or timing only the whole call.
- *Diagnostic Hint*: replay the old and new versions with one component swapped at a time (segmentation, embedding, clustering).
- *Concept to Revisit*: pipeline pin; sliding-window coverage.

**Learning Outcome:** Budget a hybrid pipeline's compute and attribute a version-change DER delta to a single component.

*(Effort: 50m instruction, 25m practice)*

### Lesson 7.7 — Measuring Diarization: DER, JER, Collars, and Overlap

**Engineering Question:**
Two systems report 15% and 11% DER. What must be true before you can say the second is better?

**Concepts & Definitions:**

- **DER:** (missed speaker-time + false-alarm speaker-time + confusion speaker-time) / total reference speaker-time, after an optimal one-to-one mapping between system and reference labels. DIHARD III uses this definition and scores without forgiveness collars and with overlapped speech (**O**, CLM-024).
- **Speaker-time:** time multiplied by the number of active speakers. Two people talking for 4 s is 8 s of reference speaker-time.
- **Collar:** a region around reference boundaries that is removed from scoring. The two common scorers define the number differently:
  - In pyannote.metrics at the pin, `collar` is the *total width* of a window centered on each reference segment start and end, that is $\pm c/2$ (**O**, CLM-025).
  - In NIST `md-eval.pl` (and dscore, which calls it), `-c` is *per side*: the no-score zone is $\pm c$ around each reference speaker boundary, a total width of $2c$, default 0 (**O**, CLM-029).
  - So pyannote `collar=0.5` equals md-eval `-c 0.25`.
- **skip_overlap:** removes reference overlap regions from scoring. The pyannote.metrics defaults are `collar=0.0` and `skip_overlap=False` (**O**, CLM-025).
- **JER:** Jaccard error rate. For each reference speaker, (FA + MISS) / union duration, then averaged over speakers, so every speaker counts equally whatever their talk time (**O**, CLM-024, CLM-025).
- **UEM:** the un-partitioned evaluation map, the regions of the file that are scored at all.

**Mechanism Explanation:**

Evaluation conventions differ across benchmarks. The 2021 pyannote segmentation paper scored resegmentation without a collar but with overlap, consistent with DIHARD III and AMI, and noted that VoxConverse rules use a 250 ms collar (**O**, CLM-017). DIHARD III reports 10.04% overlapped speech in the dev core set and 8.75% in the eval core set (**O**, CLM-024), so the skip-overlap choice alone moves several points of DER.

The collar width convention is a second trap. pyannote.metrics' `UEMSupportMixin.extrude` adds `Segment(t - 0.5 * collar, t + 0.5 * collar)` around every reference start and end (**O**, CLM-025). So `collar=0.25` there removes 0.25 s per boundary. SCTK `md-eval.pl` instead adds no-score events at `TBEG - collar` to `TBEG + collar` and at `TEND - collar` to `TEND + collar` (`add_collars_to_uem`), so `-c 0.25` removes 0.5 s per boundary (**O**, CLM-029). The same printed number, "0.25 s collar", means twice as much excluded time under md-eval as under pyannote.metrics. The equivalent settings are md-eval `-c 0.25` and pyannote `collar=0.5`. If the VoxConverse 250 ms collar above is applied with md-eval or dscore, it corresponds to pyannote `collar=0.5`. Write the scorer and the semantics, not just the number.

pyannote-audio's training metric uses a frame-wise speaker-count form (**O**, CLM-018): `detection_error = sum(hyp) - sum(target)`, `false_alarm = max(detection_error, 0)`, `missed_detection = max(-detection_error, 0)`, and `speaker_confusion = sum((hyp != target) * hyp) - false_alarm`, after a permutation search. It is a training monitor on chunks, not a replacement for the file-level scorer.

A 2026 preprint separates the DER caused by ambiguous pause annotation from a residual "core" error, exactly and overlap-aware, without changing DER itself. Both components vary monotonically with the pause threshold (**O**, CLM-027).

**Quantitative Model / Derivation:**

$$
\text{DER}=\frac{\sum_s d_s\big[\max(0,N_{\text{ref}}(s)-N_{\text{sys}}(s))+\max(0,N_{\text{sys}}(s)-N_{\text{ref}}(s))+\min(N_{\text{ref}}(s),N_{\text{sys}}(s))-N_{\text{corr}}(s)\big]}{\sum_s d_s\,N_{\text{ref}}(s)}
$$

where:

- the scored timeline (after UEM, collar, and optional overlap removal) is cut into segments $s$ of duration $d_s$ wherever any reference or system speaker starts or stops;
- $N_{\text{ref}}(s)$ and $N_{\text{sys}}(s)$ are the numbers of active reference and system speakers in $s$;
- $N_{\text{corr}}(s)$ is how many of them match under the optimal one-to-one label mapping;
- the three bracketed terms are miss, false alarm, and confusion.

$$
\text{JER}=\frac{1}{N}\sum_{i=1}^{N}\frac{\text{FA}_i+\text{MISS}_i}{\text{TOTAL}_i}
$$

where $N$ is the number of reference speakers and $\text{TOTAL}_i$ is the union of reference speaker $i$'s time and its mapped system speaker's time (all of $i$'s time if unmapped).

*Step-by-step.*
1. *Decomposition.* Miss 30 s, FA 18 s, confusion 42 s over 600 s of reference speaker-time gives $90/600=15\%$: miss 5%, FA 3%, confusion 7%. Confusion is the largest, so look at Lessons 7.3–7.4 first (**D**, CLM-023).
2. *Overlap.* A 4 s overlap of A and B where the system outputs only A adds 8 s to the denominator and 4 s of miss: 50% DER on that segment, although every second was labeled as speech.
3. *DER vs JER.* A speaks 540 s, B 60 s; the system gets A perfectly and misses B entirely. DER $=60/600=10\%$, but JER $=(0+1)/2=50\%$. DER hides a quiet speaker; JER exposes them (**D**, CLM-023).
4. *Collar budget.* With pyannote semantics, `collar` $=c$ removes at most $c$ seconds per reference boundary; with md-eval semantics, `-c` $c$ removes at most $2c$ (overlapping collars merge in both). For 100 boundaries in a 3600 s file, pyannote `collar=0.25` removes at most 25 s (0.69%), while md-eval `-c 0.25` removes up to 50 s (1.39%), the same as pyannote `collar=0.5`. The same printed number differs by a factor of 2 (**D**, CLM-026).

**Break cases:**
- comparing a no-collar DER with a 0.25 s-collar DER;
- comparing pyannote `collar=0.25` with md-eval `-c 0.25`, which excludes twice as much time;
- one scorer with `skip_overlap=True` and another with overlap scored;
- references with different pause-filling rules;
- a quiet participant invisible in DER;
- a UEM that silently excludes the hard parts of a file.

**Worked Example (frame-wise DER, the pyannote-audio training form):**
*Input.* Four frames. Reference: A active in frames 1–4, B active in frames 3–4. System (after mapping): A in frames 1–2, B in frames 2–4.
*Steps.* Per frame, (ref count, hyp count): (1,1), (1,2), (2,1), (2,1).
- Detection error $=$ hyp − ref: 0, +1, −1, −1, so FA $=1$ and miss $=2$.
- Confusion: frame 3 has hyp {B} with ref {A,B}; hyp ≠ target only for A, which is not hypothesized, so mismatched-and-hypothesized is 0. Frame 2 has hyp {A,B} with ref {A}: mismatched-and-hypothesized is 1 (B), minus FA 1, gives 0. Total confusion 0.
- DER $=(1+2+0)/6=0.5$.
*Result.* Every error here is activity error. A pipeline fix would target segmentation and overlap, not clustering.

**Knowledge Check:** Why can JER never exceed 100% while DER can exceed it greatly?

**Guided Practice:** Score one system output four ways: collar 0 or 0.5 in pyannote.metrics (total width, equal to md-eval `-c 0.25`) × overlap scored or skipped. Report DER, miss, FA, confusion, and JER for each. Then score the collar-0.5 row once more with md-eval `-c 0.25` (or dscore `--collar 0.25`) and confirm that the two scorers agree to rounding.

**Feedback Contract:**
- *Expected Evidence*: a 4-row table with the scorer, version, collar semantics, and UEM stated on every row, plus the boundary count used to bound the collar effect.
- *Common Failure*: a DER copied from a paper next to a DER computed with different conventions.
- *Diagnostic Hint*: put the scoring settings in the same table row as the number.
- *Concept to Revisit*: speaker-time; collar width.

**Learning Outcome:** Compute DER and JER from their definitions, and refuse a comparison whose collar, overlap, or UEM conventions differ.

*(Effort: 50m instruction, 30m practice)*

## 05 Literature & Production Source Map

**REFERENCE / BASELINE**

- [X-Vectors: Robust DNN Embeddings for Speaker Recognition](https://www.danielpovey.com/files/2018_icassp_xvectors.pdf) — Snyder, Garcia-Romero, Sell, Povey, Khudanpur (ICASSP 2018; no arXiv version; author-hosted PDF read 2026-11-30). Reading pointer: Table 1 (TDNN contexts and statistics pooling) (CLM-007).
- [ECAPA-TDNN](https://arxiv.org/abs/2005.07143) — Desplanques et al. (2020). Reading pointers: §4.1 (features, crops, AAM 0.2/30) and Table 1 (CLM-008).
- [End-to-End Neural Speaker Diarization with Permutation-Free Objectives](https://arxiv.org/abs/1909.05952) — Fujita et al. (Interspeech 2019); [SA-EEND](https://arxiv.org/abs/1909.06247) (ASRU 2019); [EEND-EDA](https://arxiv.org/abs/2005.09921) (Interspeech 2020); [TS-VAD](https://arxiv.org/abs/2005.07272) (Interspeech 2020). Abstract-level reading (CLM-013).
- [VBx](https://arxiv.org/abs/2012.14952) — Landini et al. (submitted to Computer Speech and Language). Reading pointers: abstract (CLM-011) and the VB-inference section, eq. 13 and footnote 3 (`Fa`/`Fb`, CLM-032).
- [pyannote.audio: neural building blocks for speaker diarization](https://arxiv.org/abs/1911.01255) — Bredin et al. (submitted to ICASSP 2020). Toolkit overview (CLM-018).
- [End-to-end speaker segmentation for overlap-aware resegmentation](https://arxiv.org/abs/2104.04045) — Bredin and Laurent (2021). Reading pointers: §2.1 (PIT over 5 s chunks) and the evaluation-protocol paragraph on collars (CLM-017).
- [Powerset multi-class cross entropy loss for neural speaker diarization](https://arxiv.org/abs/2310.13025) — Plaquet and Bredin (2023). Reading pointers: §1 (cascade and EEND limits) and §3 (powerset classes) (CLM-001, CLM-014).
- [The Third DIHARD Diarization Challenge](https://arxiv.org/abs/2012.01477) — Ryant et al. Reading pointers: §3 (DER, JER, no collar, overlap scored) and Table 1 (overlap %) (CLM-024).

**CURRENT DEFAULT** (the module's *recommended baseline*, derived from CLM-001, CLM-014, CLM-018, and CLM-024; not a survey of industry adoption):
- a hybrid pipeline (local powerset segmentation, embeddings, VBx or AHC clustering) pinned by library version *and* checkpoint;
- a neural VAD, or the segmentation model's own activity output, with hysteresis and duration rules stated;
- DER reported with miss/FA/confusion, collar semantics, overlap rule, and UEM, plus JER.

**WORKLOAD-DEPENDENT:**
- chunk length and step;
- clustering threshold and `Fa`/`Fb`;
- `embedding_exclude_overlap`;
- VAD thresholds and duration rules;
- whether to use a streaming slot model (Sortformer), a hybrid, or a WavLM-based local model (DiariZen);
- speaker-count constraints.

**FRONTIER / NEWER WORK** (2025–2026; author-reported, none a universal replacement):
- [Streaming Sortformer](https://arxiv.org/abs/2507.18446) — Medennikov et al. (Interspeech 2025): Arrival-Order Speaker Cache for online diarization (CLM-021). [Sortformer](https://arxiv.org/abs/2409.06656) — Park et al. (ICML 2025) is the offline base (CLM-020).
- [Pushing the Limits of End-to-End Diarization](https://arxiv.org/abs/2509.14737) — Broughton et al. (Interspeech 2025): EEND-TA, a single non-autoregressive model, 14.49% DER on DIHARD III with 8-speaker simulated pretraining. Author-reported (CLM-021).
- [Slots Are Not Speakers](https://arxiv.org/abs/2610.28053) — Menon et al. (submitted to ICASSP 2027): training-free speaker linking for frozen streaming diarizers; DER above the 4-slot cap 36.8% → 22.6% on 1418 sessions (CLM-021).
- [LibriConvo](https://arxiv.org/abs/2510.23320) — Gedeon et al. (TSD 2026): a 240.1 h synthetic conversational corpus (1,496 dialogues, 830 speakers); on its test split Sortformer 11.1% vs the pyannote pipeline 24.4% DER. Synthetic data, author-reported (CLM-021).
- [Leveraging Self-Supervised Learning for Speaker Diarization](https://arxiv.org/abs/2409.09408) — Han et al. (DiariZen) and [BUT System for the MLC-SLM Challenge](https://arxiv.org/abs/2506.13414) — Polok et al. (2025): Tables 1 and 3, DER without collar (CLM-022).
- [Window Size Matters](https://arxiv.org/abs/2610.14607) — Kumar et al. (2026): VAD benchmark in noise (CLM-004). [LibriVAD](https://arxiv.org/abs/2512.17281) — Stylianou et al. (Computer Speech & Language) and [ClusterVAD](https://arxiv.org/abs/2611.33059) — El Hajal et al. (2026) (CLM-006).
- [Diarization Error Decomposition Under Pause Annotation Ambiguity](https://arxiv.org/abs/2609.11007) — Horiguchi et al. (2026) (CLM-027).
- `TODO_VERIFY` (CLM-031): the community-1 checkpoint's chunk duration and `max_speakers_per_chunk` (gated config), and any canonical energy-VAD margin, were not read from a primary source. No result depends on them.

**LEGACY / INSUFFICIENT:**
- energy-only VAD on far-field or noisy audio;
- single-threshold VAD without hysteresis;
- clustering-only pipelines on overlap-heavy meetings;
- DER without collar/overlap/UEM settings;
- "pyannote" without a version and checkpoint;
- F1 at a fixed 0.5 threshold as the only VAD metric.

**PRODUCTION SOURCE TRACE** (static inspection only; nothing executed)

| Repository | Commit | Files / symbols | Read | Claims |
|---|---|---|---|---|
| `snakers4/silero-vad` | `446da2ad95fc90d67a3b12e12ea3f5410b9b3ec4` | `src/silero_vad/utils_vad.py`: `get_speech_timestamps`, `get_speech_timestamps_from_probs` | 2026-11-29, re-read 2026-11-30 | CLM-002 |
| `pyannote/pyannote-audio` (develop) | `1a22b0236c52fd3e20d41315e7b340cf5c623a52` | `src/pyannote/audio/pipelines/speaker_diarization.py`: `SpeakerDiarization`; `.../pipelines/clustering.py`: `AgglomerativeClustering`, `VBxClustering`; `.../tasks/segmentation/speaker_diarization.py`: `SpeakerDiarization.setup`; `.../utils/powerset.py`: `Powerset`; `.../torchmetrics/functional/audio/diarization_error_rate.py`: `_der_update` | 2026-11-29; task and metric re-read 2026-11-30 | CLM-011, CLM-014, CLM-016, CLM-018 |
| `pyannote/pyannote-audio` (tag 3.1.1) | `6a972c0c4e95de04637d7221208736c64c8b972a` | `pyannote/audio/pipelines/speaker_diarization.py`: `SpeakerDiarization.__init__` | 2026-11-30 | CLM-012 |
| `pyannote/pyannote-metrics` | `2b02d04586bad4dedb7ad05ea01a987c7021bf12` | `src/pyannote/metrics/diarization.py`: `DiarizationErrorRate`, `JaccardErrorRate`; `src/pyannote/metrics/utils.py`: `UEMSupportMixin.extrude` | 2026-11-29; `extrude` 2026-11-30 | CLM-025 |
| `speechbrain/speechbrain` | `c672b6607d195b1fd2bf6e66c4b1eb281798bc02` | `speechbrain/lobes/models/ECAPA_TDNN.py`: `ECAPA_TDNN.__init__` | 2026-11-29 | CLM-008 |
| `NVIDIA/NeMo` | `085f576a789000f2d0e4de5a71677080c46979f4` | `nemo/collections/asr/models/sortformer_diar_models.py`: `SortformerEncLabelModel` | 2026-11-29 | CLM-020 |
| `BUTSpeechFIT/DiariZen` | `844f5555b0a98acd0931511fc641a8c5b8ba92c7` | `diarizen/pipelines/inference.py`: CLI defaults, `DiariZenPipeline` | 2026-11-29 | CLM-022 |

Read at branch tip on 2026-12-01 without a pinned commit, so cited as documentation rather than pinned source: WebRTC `common_audio/vad/include/webrtc_vad.h` (`WebRtcVad_set_mode`, CLM-028), SCTK `src/md-eval/md-eval.pl` (usage text and `add_collars_to_uem`, CLM-029), and dscore `scorelib/metrics.py` (`der`, CLM-029).

Scope: these are branch-tip snapshots, not releases, except the 3.1.1 tag. Defaults can change at the next commit, which is the point of Incident 07.1.

### LAYER 2: ENGINEERING PRACTICE LAYER

## 06 Engineering Labs

All labs follow `PREDICT → BUILD → MEASURE → EXPLAIN → BREAK → IMPROVE → FALSIFY`.

### LAB A — VAD State Machine and Window-Size Replay

- **Hardware:** CPU.
- **Objective:** reimplement Silero's post-processing, verify it against `get_speech_timestamps_from_probs` on stored probabilities, and test the window-size hypothesis.
- **Pre-Registered Hypothesis:** Silero's AUC drop at 20 ms frames is a protocol artifact. Feeding native 512-sample windows with persistent model state, on the same audio, should restore AUC to within 0.02 of the 32 ms result (**H**, CLM-030).
- **Independent Variables:** frame construction (native, zero-padded, re-chunked), state reset policy, thresholds, duration rules, SNR, and noise family.
- **Dependent Variables:** segment lists (exact match with the reference implementation), AUC, detection error rate, all-speech F1, and $\pi$.
- **Break & Falsify:** babble at −5 dB, 8 kHz input, `threshold=0.1`, and a speech-heavy test set. Falsified if the native-window AUC stays more than 0.02 below.
- **Alignment:** Lessons 7.1 and 7.2.
- **Effort Estimate:** 3.5h.

### LAB B — Embeddings and the Clustering Threshold

- **Hardware:** CPU (embedding extraction on a small set); COLAB-GPU optional.
- **Objective:** separate embedding error from threshold error.
- **Pre-Registered Hypothesis:** with embeddings fixed, confusion is minimized near the oracle speaker count. Where the oracle-count run still shows high confusion, short turns or overlap inside segments explain most of it.
- **Independent Variables:** clustering algorithm (AHC, VBx), threshold, segment duration, `embedding_exclude_overlap`, and oracle vs estimated count.
- **Dependent Variables:** estimated count, confusion, EER per duration bin, and cosine distributions.
- **Break & Falsify:** similar voices, channel change, and forced wrong `num_speakers`.
- **Alignment:** Lessons 7.3 and 7.4.
- **Effort Estimate:** 3.5h.

### LAB C — Powerset Segmentation and the Slot Cap

- **Hardware:** COLAB-GPU for training a small segmentation model; CPU for the replay variant with supplied predictions.
- **Objective:** compare multi-label and powerset losses on the same chunks, and measure the miss floor from $m=2$.
- **Pre-Registered Hypothesis:** powerset training removes the threshold sensitivity seen in multi-label training on overlap frames, and the miss on frames with three or more speakers equals the computed floor within 10%.
- **Independent Variables:** loss (PIT multi-label, powerset), $K_{\max}$, $m$, chunk duration, and simulated vs real training data.
- **Dependent Variables:** frame DER by overlap depth, threshold sweep curve (multi-label only), and miss floor.
- **Break & Falsify:** chunks with more than $K_{\max}$ speakers and three-way overlaps.
- **Alignment:** Lesson 7.5.
- **Effort Estimate:** 4h.

### LAB D — Pinned Pipeline Trace and the Scoring Matrix

- **Hardware:** CPU (GPU optional for speed).
- **Objective:** run two pinned pipeline versions, trace every stage with hooks, and score both under four collar/overlap settings.
- **Pre-Registered Hypothesis:** at least one pairwise comparison between the two versions changes sign across the four scoring settings, or the confusion component moves in the opposite direction from total DER.
- **Independent Variables:** library version, checkpoint, clustering algorithm, step, collar, and skip_overlap.
- **Dependent Variables:** stage times, hook array shapes, DER components, JER, and boundary count.
- **Break & Falsify:** swap one component at a time between versions; a single collar convention across all rows. Score one row with pyannote `collar=0.5` and with md-eval `-c 0.25`; the collar equivalence of Lesson 7.7 is falsified if those two DERs differ by more than rounding.
- **Alignment:** Lessons 7.6, 7.7, and Incident 07.1.
- **Effort Estimate:** 4h.

### LAB E — Streaming Diarization Above the Slot Cap

- **Hardware:** CPU replay of supplied streaming outputs; COLAB-GPU optional for running a streaming Sortformer checkpoint.
- **Objective:** split DER above and below a streaming model's slot count, and test whether relabeling alone recovers confusion.
- **Pre-Registered Hypothesis:** above the cap, the DER increase is mostly confusion, and a relabel-only linker leaves miss and FA unchanged.
- **Independent Variables:** number of speakers per session, slot count, and linker on or off.
- **Dependent Variables:** DER components above and below the cap, and miss/FA equality before and after linking.
- **Break & Falsify:** sessions with many short-turn speakers. Falsified if miss or FA changes under a relabel-only linker.
- **Alignment:** Lesson 7.5; latency budgets are covered in Speech Module 11.
- **Effort Estimate:** 3h.

**Runnable arithmetic check (CPU, synthetic; not a quality experiment):**
```python
import math
from itertools import combinations, permutations

# Lesson 7.1: Silero-style post-processing (core path, no max_speech split)
def segments(probs, thr=0.5, neg=None, W=512, sr=16000, min_sil_ms=100, min_sp_ms=250):
    neg = max(thr - 0.15, 0.01) if neg is None else neg
    min_sil, min_sp = sr * min_sil_ms / 1000, sr * min_sp_ms / 1000
    trig, temp_end, cur, out = False, 0, {}, []
    for i, p in enumerate(probs):
        s = W * i
        if p >= thr and temp_end:
            temp_end = 0
        if p >= thr and not trig:
            trig, cur = True, {"start": s}
            continue
        if p < neg and trig:
            if not temp_end:
                temp_end = s
            if s - temp_end < min_sil:
                continue
            cur["end"] = temp_end
            if cur["end"] - cur["start"] > min_sp:
                out.append((cur["start"], cur["end"]))
            trig, temp_end, cur = False, 0, {}
    return out

track = [0.1]*3 + [0.9]*10 + [0.4]*2 + [0.2]*3 + [0.9]*5 + [0.1]*6 + [0.9]*7 + [0.1]*6
assert len(track) == 42
assert 512 / 16000 == 0.032 and 256 / 8000 == 0.032
assert math.isclose(max(0.5 - 0.15, 0.01), 0.35) and max(0.1 - 0.15, 0.01) == 0.01
assert math.ceil(1600 / 512) == 4 and 1600 / 512 == 3.125 and 1600 // 512 * 512 < 1600
assert 4000 // 512 + 1 == 8 and 7 * 512 == 3584 < 4000 < 8 * 512
assert segments(track) == [(1536, 11776)]
assert (11776 - 1536) / 512 == 20
pad = 16000 * 30 / 1000
assert pad == 480 and (1536 - pad, 11776 + pad) == (1056, 12256)
assert math.isclose(1056 / 16000, 0.066) and math.isclose(12256 / 16000, 0.766)
assert segments(track, thr=0.5, neg=0.5) == [(3 * 512, 13 * 512)]
assert 5 * 512 / 16 == 160
assert math.ceil(800 / 512) == 2 and segments(track, min_sil_ms=50) == [(1536, 15 * 512)]
assert math.isclose(20 * math.log10(0.1), -20) and math.isclose(20 * math.log10(0.01), -40)
assert math.isclose(10 * math.log10(2), 3.0103, abs_tol=1e-4) and 10 * math.log10(2) < 6

# Lesson 7.2: all-speech F1
f1 = lambda pi: 2 * pi / (1 + pi)
assert math.isclose(0.854 / (2 - 0.854), 0.7452, abs_tol=1e-4)
assert math.isclose(f1(0.745), 0.8539, abs_tol=1e-4) and math.isclose(f1(0.25), 0.40)

# Lesson 7.3: AAM margin, crop frames, x-vector context
th = math.acos(0.8)
assert math.isclose(th, 0.6435, abs_tol=1e-4)
assert math.isclose(math.cos(th + 0.2), 0.6649, abs_tol=1e-4)
assert math.isclose(30 * math.cos(th + 0.2), 19.95, abs_tol=0.01) and math.isclose(30 * 0.8, 24.0)
assert 2000 // 10 == 200 and (2000 - 25) // 10 + 1 == 198
ctx = 5; ctx += 2 * 2; assert ctx == 9; ctx += 2 * 3; assert ctx == 15
assert 2 * 1500 == 3000

# Lesson 7.4: unit-norm distance <-> cosine, AHC toy
cos_from_d = lambda d: 1 - d * d / 2
assert math.isclose(cos_from_d(0.6), 0.82) and math.isclose(cos_from_d(0.5), 0.875)
assert math.isclose(cos_from_d(0.8), 0.68)
r = math.radians
assert math.isclose(2 * math.sin(r(10)), 0.347, abs_tol=1e-3) and 2 * math.sin(r(10)) < 0.6
centroid_d = 2 * math.cos(r(10)) * math.sin(r(42.5))
assert math.isclose(centroid_d, 1.331, abs_tol=1e-3) and centroid_d > 0.6
assert math.isclose(2 * math.sin(r(42.5)), 1.351, abs_tol=1e-3)

# Lesson 7.5: PIT toy, permutations, powerset sizes
def bce(y, p):
    return -(y * math.log(p) + (1 - y) * math.log(1 - p))
Y = [[1, 1, 0], [0, 1, 1]]
P = [[0.1, 0.2, 0.9], [0.8, 0.9, 0.2]]
loss = {pi: sum(bce(Y[k][t], P[pi[k]][t]) for k in range(2) for t in range(3)) / 6
        for pi in permutations(range(2))}
assert math.isclose(loss[(0, 1)], 1.590, abs_tol=1e-3) and math.isclose(loss[(1, 0)], 0.395, abs_tol=1e-3)
assert min(loss.values()) == loss[(1, 0)]
assert [math.factorial(k) for k in (2, 3, 4, 8)] == [2, 6, 24, 40320]
size = lambda K, m=2: sum(math.comb(K, j) for j in range(m + 1))
assert [size(3), size(4), size(8), size(16)] == [7, 11, 37, 137]
classes = [c for j in range(3) for c in combinations(range(4), j)]
assert len(classes) == 11 and classes[0] == () and classes[5] == (0, 1)
assert math.isclose((36.8 - 22.6) / 36.8, 0.386, abs_tol=1e-3)

# Lesson 7.6: sliding-window cost
chunks = lambda T, D, s: math.floor((T - D) / (s * D)) + 1
assert chunks(3600, 10, 0.1) == 3591 and chunks(3600, 16, 0.1) == 2241
assert chunks(3600, 10, 0.2) == 1796 and 3591 * 3 == 10773
assert math.isclose(1 / 0.1, 10)

# Lesson 7.7: DER, overlap, JER, collar, frame-wise DER
assert (30 + 18 + 42) / 600 == 0.15 and 0.15 * 3600 == 540
assert 4 / 8 == 0.5
assert 60 / 600 == 0.10 and (0 + 60 / 60) / 2 == 0.5
assert 100 * 0.25 == 25 and math.isclose(25 / 3600, 0.0069, abs_tol=1e-4)
assert 100 * 0.5 == 50 and math.isclose(50 / 3600, 0.0139, abs_tol=1e-4)
per_side = lambda pyannote_collar: pyannote_collar / 2   # pyannote: total width
assert per_side(0.5) == 0.25                             # == md-eval -c 0.25
assert 100 * 2 * 0.25 == 100 * 0.5 == 50                  # md-eval -c 0.25 budget
ref = [{"A"}, {"A"}, {"A", "B"}, {"A", "B"}]
hyp = [{"A"}, {"A", "B"}, {"B"}, {"B"}]
fa = miss = conf = 0
for rf, hp in zip(ref, hyp):
    e = len(hp) - len(rf)
    f, m_ = max(e, 0), max(-e, 0)
    fa, miss = fa + f, miss + m_
    conf += len(hp - rf) - f
assert (fa, miss, conf) == (1, 2, 0)
assert (fa + miss + conf) / sum(len(x) for x in ref) == 0.5
print("all arithmetic checks passed")
```

## 07 Break / Incident Scenarios

### Incident 07.1 — DER Improved, Speaker Labels Got Worse

**Incident Symptoms:**
A meeting-transcription service upgrades its diarization dependency and, in the same release, switches its scoring script. The release dashboard shows DER falling from 18% to 15%. Within a week, customers report that quiet participants are merged into the host, and that summaries attribute action items to the wrong person. Long recordings also take noticeably longer to process.

**Diagnostic Protocol (Task):**
1. **Form Competing Hypotheses:**
   - the scoring change (collar width semantics, skip_overlap, UEM) lowered DER without any system change;
   - the library upgrade changed clustering (AHC to VBx), the embedding model, or the segmentation checkpoint;
   - a clustering threshold carried over from the old algorithm now means a different cosine;
   - a speaker-count constraint from metadata is wrong;
   - VAD duration rules changed;
   - the traffic mix shifted toward larger meetings, above a slot or $K_{\max}$ limit.
2. **Identify Missing Evidence:** old and new library versions and checkpoint revisions; scorer, version, collar semantics, and overlap setting for both dashboard numbers; DER components and JER; per-speaker talk time; stage hooks and times; and the session speaker-count distribution.
3. **Design Discriminating Measurements:**
   - rescore old and new outputs with one fixed scorer and convention;
   - swap segmentation, embedding, and clustering one at a time between versions;
   - run with oracle speaker count;
   - report JER and per-speaker miss for speakers below 10% of talk time.
4. **Rank Explanations:** a DER drop that disappears under one fixed scorer is a convention artifact. If confusion and JER rise under the fixed scorer while miss and FA fall, the clustering or embedding change is the cause. If the oracle-count run fixes it, the threshold or count estimate is the cause.
5. **Intervene:** pin the scorer and its semantics in the release gate; retune the clustering threshold for the new algorithm, or roll back the clustering component; add JER and quiet-speaker miss as guardrails.
6. **Remeasure:** DER components and JER under the fixed convention, per-speaker metrics by talk-time bin, stage latency on long recordings, and a canary before full rollout.

### LAYER 3: MASTERY / ASSESSMENT LAYER

## 08 Mastery Assessment

### Enterprise Transfer Problem — Speaker-Attributed Minutes for Hybrid Meetings

Design diarization for a meeting product: 2 to 15 participants, a mix of room microphones and laptop headsets, frequent overlap, a strict requirement that quiet participants be attributed correctly, and a processing budget per audio hour.

**Required Deliverables:**
1. an evaluation contract: references, UEM, collar semantics, overlap rule, pause convention, and the metrics (DER components, JER, quiet-speaker miss);
2. a VAD design with thresholds, hysteresis, duration rules, and their frame-quantized values, plus a noise/window evaluation that reports $\pi$;
3. an embedding choice with EER against segment duration on in-domain pairs;
4. a clustering design with threshold (as both distance and cosine), oracle-count comparison, and speaker-count policy;
5. an architecture decision (hybrid, EEND, streaming slots) justified by measured local speaker counts and overlap depth, including the miss floor from $m$;
6. a compute budget from the sliding-window formula and measured stage times;
7. a pinned source trace (library, checkpoint, scorer) with a statement of what the trace does not cover;
8. an incident diagnosis that separates activity, identity, and convention error.

## 09 Required Evidence & Rubric

### Required Artifact: Diarization Error-Attribution Report

Submit:
- version and checkpoint manifests;
- VAD segment replays;
- embedding EER curves;
- clustering sweeps with the oracle-count run;
- a stage trace with hook shapes and times;
- the four-setting scoring matrix with DER components and JER;
- a version-swap ablation;
- and a release or rollback decision.

### Rubric Dimensions

- **Mechanism:** *Insufficient* says "the model diarizes". *Competent* traces VAD, segmentation, embedding, clustering, and reconstruction. *Strong* links each DER component to the stage and parameter that owns it.
- **Mathematics:** *Insufficient* quotes the DER formula. *Competent* computes DER, JER, powerset size, chunk counts, and threshold conversions. *Strong* derives the miss floor, the collar budget, and the all-speech F1 baseline, and checks them against data.
- **Evaluation:** *Insufficient* reports one DER. *Competent* states collar, overlap, and UEM. *Strong* reports JER and per-speaker metrics and refuses comparisons that use different conventions.
- **Implementation:** *Insufficient* runs a pipeline. *Competent* pins versions and checkpoints. *Strong* replays components one at a time across versions with stage hooks.
- **Diagnosis:** *Insufficient* guesses. *Competent* uses oracle-count and fixed-scorer runs. *Strong* ranks competing causes from discriminating measurements.
- **Operations:** *Insufficient* ignores cost. *Competent* measures stage times. *Strong* budgets chunks and embeddings per audio hour and gates releases on JER and quiet-speaker guardrails.

## 10 Capability Traceability Matrix

| Capability | Taught | Practiced | Assessed | Evidence (artifact reviewers open) |
|---|---|---|---|---|
| VAD decisions and duration rules | 7.1 | 7.1 Guided Practice; LAB A | Mastery deliverable 2 | LAB A segment replay matching `get_speech_timestamps_from_probs` |
| VAD evaluation under noise | 7.2 | 7.2 Guided Practice; LAB A | Mastery deliverable 2 | AUC, detection error rate, $\pi$, and all-speech F1 table |
| Speaker embeddings | 7.3 | 7.3 Guided Practice; LAB B | Mastery deliverable 3 | EER-vs-duration curve with pinned encoder |
| Clustering threshold and count | 7.4 | 7.4 Guided Practice; LAB B | Mastery deliverable 4; Incident 07.1 steps 3–4 | threshold sweep with oracle-count run, threshold stated as distance and cosine |
| EEND, powerset, slots | 7.5 | 7.5 Guided Practice; LAB C; LAB E | Mastery deliverable 5 | miss floor by overlap depth; DER split above and below the slot cap |
| Hybrid pipeline and version pinning | 7.6 | 7.6 Guided Practice; LAB D | Mastery deliverables 6–7; Incident 07.1 steps 2–3 | stage trace with hook shapes and times; version-swap ablation |
| DER/JER scoring conventions | 7.7 | 7.7 Guided Practice; LAB D | Mastery deliverables 1, 8; Incident 07.1 steps 1, 4 | four-setting scoring matrix with collar semantics on every row |

## 11 Exit Criteria & Module Wrap-Up

### Exit Criteria

A learner passes when they can:
- predict a VAD's segments from its state machine and frame size;
- design a VAD comparison that reports $\pi$ and threshold-free metrics;
- explain embedding scores from the training loss and pooling;
- convert clustering thresholds between distance and cosine;
- choose a segmentation formulation from local speaker counts;
- budget and trace a pinned hybrid pipeline;
- and report DER and JER with every convention that changes them, rejecting comparisons whose conventions differ.

### Module Wrap-Up (Final Mental Model Reconstruction)

Diarization is activity detection plus identity linking plus a scoring contract. Miss and false alarm belong to activity; confusion belongs to identity; and the collar, overlap, UEM, and pause rules decide what counts at all. Pin every stage and the scorer, measure each component separately, and trust a DER delta only when one factor changed.

### Cost & Telemetry Hook

- [Lesson 22.1](../../advanced-ai-engineering/22-ai-economics/README.md): cost per audio hour includes $N_{\text{chunks}}$ segmentation passes and up to $N_{\text{chunks}}\cdot K_{\max}$ embedding passes; report it against the DER/JER target the hour must meet.
- [Lesson 23.1](../../advanced-ai-engineering/23-observability-reliability/README.md): emit library version, checkpoint revision, clustering algorithm and threshold, estimated speaker count, per-stage time, and VAD speech ratio per file, so a release that changes speaker counts is visible before customers report it.

## 12 Competency Targets

```yaml
competency:
  sfia: 5
  bloom: Evaluate -> Create
  solo: Relational -> Extended Abstract
  dreyfus: Competent
```
