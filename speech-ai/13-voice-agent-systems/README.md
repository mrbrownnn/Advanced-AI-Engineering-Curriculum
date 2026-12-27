# Speech Module 13 — Voice Agent Systems

## 00 Why This Module Exists

A voice agent is not "ASR plus an LLM plus TTS." It is a real-time controller wrapped around models. It must decide when the user has finished, answer before the silence feels awkward, stop the moment it is interrupted, call tools without acting on words the user is about to correct, and keep a history that matches what the user actually heard.
- Each stage can be fast in isolation while the turn is still slow, because the stages sit on one critical path.
- Most user-visible failures (talking over the user, cutting them off, answering its own echo, booking the city the user just corrected) come from turn and tool control, not from model quality.

```mermaid
flowchart LR
    MIC["mic audio"] --> AEC["echo cancel"] --> VAD["VAD + endpointer"] --> ASR["streaming ASR"] --> LLM["LLM / tools"] --> TTS["streaming TTS"] --> PLAY["playout buffer -> speaker"]
    PLAY -. "reference signal" .-> AEC
    VAD -. "barge-in: cancel" .-> TTS
    VAD -. "eager end of turn" .-> LLM
```
- Legend: AEC: acoustic echo cancellation; VAD: voice activity detection; TTS: text-to-speech; eager end of turn: a provisional end-of-turn guess that starts the LLM early.

*Notation note.* $\tau$ is overloaded in this module:
- $\tau$ alone is the endpointer's silence timeout (ms), Lessons 13.2–13.3.
- $\tau_a$ is Moshi's acoustic delay in model steps (Lesson 13.6); the paper writes it as $\tau$ too.
- $p(\tau)$ is a probability; $P_{\text{cut}}$ is a per-turn probability; $q$ is a speculation confirmation rate.

This module covers one knowledge type: **the control loop of a conversational voice agent**: the turn latency budget, endpointing, speculative response start, barge-in and heard-text state, tool calls inside a spoken turn, full-duplex speech language models as the alternative architecture, and voice-specific safety.
- Sampling, frames, and loudness belong to Speech Module 01; codec tokenization (Mimi, RVQ) is taught in Speech Module 04 and only used here.
- VAD and diarization model internals belong to Speech Module 07; chunked streaming ASR/TTS, lookahead, jitter buffers, and RTF to Speech Module 11.
- Metric definitions (WER normalization, MOS, confidence intervals) belong to Speech Module 12; this module uses them.
- LLM serving latency (TTFT, queueing) belongs to core [Module 04](../../advanced-ai-engineering/04-serving-scheduling-capacity/README.md); generic tool-calling loops to core [Module 12](../../advanced-ai-engineering/12-agent-loop-engineering/README.md); prompt-injection defense in general to core [Module 18](../../advanced-ai-engineering/18-ai-security/README.md).

**Research cutoff:** 2026-11-29 for papers; pinned repositories were read 2026-11-30.
- Rebuilt on 2026-11-30 from the audited satellite README (speech-ai/06-voice-agent-systems, 2026-11-28) and a verified source dossier.
- Re-read for this revision: Moshi arXiv HTML (Sec 3.3.1, 3.4.2, 3.4.4, 4.4, 5.3, 6); Full-Duplex-Bench-v3 HTML (Sec 3–6, Limitations); the end-of-turn ablation (Sharon et al., 2026) Table 2; the Stivers et al. (2009) abstract via Crossref and its PMC full text (2026-12-01); the OpenAI Realtime VAD guide and Gemini Live API reference (2026-12-01); and pinned source in `silero-vad`, `moshi` (incl. `modules/transformer.py`), `pipecat`, and `livekit/agents`.
- Items not confirmed are marked TODO_VERIFY in text and registry (Stivers per-language values beyond the extremes; OpenAI `server_vad` numeric defaults).

**Module Orientation**

- **Engineering problem:** minimize the user-perceived gap between "user stops talking" and "agent audio is heard," without cutting users off, talking over them, acting on uncorrected words, or corrupting conversation state on interruption.
- **What you will do:**
  - build a turn latency budget and find its critical path;
  - tune an endpointer against a measured pause distribution and trace two frameworks' endpointing code;
  - gate a speculative response so it is released, held, or discarded correctly;
  - implement barge-in with cancellation and heard-text truncation;
  - place tool calls in the turn so side effects wait for a confirmed turn;
  - compare cascaded and full-duplex designs with comparable evidence;
  - red-team the audio channel.
- **Environment:** Python 3.10+ with `asyncio`, a streaming ASR (local or API), any streaming LLM endpoint, a streaming TTS, Silero VAD, and one monotonic clock for all timestamps. CPU is sufficient if ASR and TTS are remote. Optional: a GPU (or Colab) for running Moshi in LAB E; a laptop speaker and mic for echo tests.
- **Evidence rule:** separate source observations (**O**), derivations (**D**), and hypotheses that need measurement (**H**). Paper numbers are author-reported and scoped to their data, hardware, and network.
- **If You Only Have One Week**: Lessons 13.1, 13.2, and 13.4. The turn budget shows where time goes, the endpointer is usually the largest single term, and barge-in is where state bugs live.

## 01 Baseline Assumptions

- Speech Module 07: VAD frame probabilities and thresholds; Speech Module 11: chunked streaming, time-to-first-audio, and RTF; Speech Module 04: codec frame rate and codebooks.
- Core [Module 04](../../advanced-ai-engineering/04-serving-scheduling-capacity/README.md): TTFT, inter-token latency, queueing, and tail latency.
- Core [Module 12](../../advanced-ai-engineering/12-agent-loop-engineering/README.md): agent loops and tool calls; core [Module 14](../../advanced-ai-engineering/14-durable-agent-runtime/README.md): cancellation and consistent state after interruption.
- Mathematical prerequisites: sums of latencies, empirical distributions and quantiles, the probability of at least one event in $n$ independent trials, expectation of a two-outcome variable, and an exponential moving average.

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
  security: REQUIRED
  economics: SELECTIVE
  architecture_tradeoff: REQUIRED
  research_connection: SELECTIVE

estimated_effort:
  instruction: 5.5h
  guided_practice: 3h
  labs: 16h
  assessment: 3h
  source_trace: 1.5h
  total: 29h
```

Lesson instruction totals 330m; guided practice totals 180m. LABs A–C take 3h each and LABs D–E 3.5h each. The 1.5h source-trace budget covers `silero-vad`, `pipecat`, `livekit/agents`, and `moshi`, counted once.

The learner must be able to instrument a voice turn end to end, attribute its latency to the critical path, set endpointing from data, gate speculative responses and tool side effects, make interruption safe for conversation state, defend a cascaded or full-duplex design for a stated workload, and test the audio channel as an attack surface.

### LAYER 1: KNOWLEDGE / INSTRUCTIONAL LAYER

## 03 Knowledge Map

```mermaid
flowchart TD
    IN["<b>Input path</b><br/>mic -> AEC -> VAD frames"]
    EP["<b>Endpointing</b><br/>silence timeout / learned end-of-turn"]
    SPEC["<b>Speculation gate</b><br/>hold / release / discard"]
    UND["<b>Understanding</b><br/>ASR final -> LLM / tools"]
    OUT["<b>Output path</b><br/>first chunk -> TTS -> playout"]
    CTL["<b>Turn controller</b><br/>state machine, barge-in, cancel"]
    MEM["conversation history<br/>(only what was heard)"]

    IN --> EP --> SPEC --> UND --> OUT
    CTL --- EP
    CTL --- OUT
    OUT --> MEM
    CTL --> MEM
```
- Legend: AEC: acoustic echo cancellation; VAD: voice activity detection; TTS: text-to-speech.

Keep four questions separate; every lab measures all four:

1. **Latency:** how long from user end-of-speech to first agent audio at the user's ear, and to the substantive answer?
2. **Turn correctness:** did the agent start only when the user was done, and stop when interrupted?
3. **Action correctness:** did tool side effects use the user's final, corrected values?
4. **State correctness:** does the conversation history match what the user actually heard?

A full-duplex speech LM (Lesson 13.6) answers the same four questions with a different mechanism: turn-taking is learned inside one model instead of being a controller around three.

## 04 Lessons

### Lesson 13.1 — The Cascaded Loop and the Turn Latency Budget

**Engineering Question:**
Which stages sit on the critical path of a voice turn, and which one should be optimized first?

**Concepts & Definitions:**

- **Turn latency (user-perceived):** time from the user's last speech sound to the first agent audio sample played at the user's device.
- **Streaming stage:** a stage that works while its input is still arriving. Streaming ASR transcribes during the user's speech, so only its finalization lands after end-of-speech.
- **First speakable chunk:** the smallest LLM output that TTS will start on (a clause or sentence). TTS cannot start before it exists.
- **First-response vs task-completion latency:** Full-Duplex-Bench-v3 separates time until any agent speech (including fillers such as "Let me check on that."), time until the first API invocation, and time until the agent delivers the factual answer, all measured from the user's end of speech; its base latency is $\Delta t = t_{\text{agent\_start}} - t_{\text{user\_end}}$, and $\Delta t<0$ is counted as an interruption (**O**, CLM-015).

For a cascaded loop where each stage starts only after the previous one produces its first useful output:

$$
L_{\text{turn}} = t_{\text{eot}} + t_{\text{asr}} + t_{\text{ttft}} + t_{\text{chunk}} + t_{\text{ttfa}} + t_{\text{net}} + t_{\text{play}}
$$

where:

- $L_{\text{turn}}$ is the user-perceived turn latency in ms;
- $t_{\text{eot}}$ is the end-of-turn decision delay: silence the endpointer waits for, or the delay of a learned end-of-turn model;
- $t_{\text{asr}}$ is the ASR finalization time after end-of-turn;
- $t_{\text{ttft}}$ is the LLM time to first token, including queueing (core Module 04);
- $t_{\text{chunk}} = n_{\text{chunk}}/v_{\text{tok}}$ is the time from first token to the first speakable chunk, with $n_{\text{chunk}}$ tokens and decode rate $v_{\text{tok}}$ tokens/s (this counts one further token, needed to see that the chunk has ended; without that lookahead it is $(n_{\text{chunk}}-1)/v_{\text{tok}}$);
- $t_{\text{ttfa}}$ is TTS time to first audio for that chunk;
- $t_{\text{net}}$ is network transit not overlapped with speech (final uplink plus first downlink);
- $t_{\text{play}}$ is client playout buffering before the first sample is heard.

*Step-by-step reading.*

1. Anything that runs *during* the user's speech (streaming ASR partials, uplink of earlier audio) is off the critical path; only its tail after end-of-speech counts.
2. Terms add because each stage waits for the previous one's first output. If two stages overlap (the LLM starts on an ASR partial before the endpoint fires, Lesson 13.3), the overlapped part leaves the sum and only the longer branch counts.
3. Per-stage averages do not add to a turn percentile: p95 of a sum is not the sum of p95s. Measure the turn directly on one clock (**D**, CLM-022).

**Mechanism Explanation:**

The endpointer usually dominates because it must wait for silence to be confident the user is done. Model latency is the next lever: a smaller TTFT and a shorter first chunk both remove time. Tool calls add a round trip inside the turn (Lesson 13.5).

What is "fast enough"? The Moshi paper states a 230 ms average gap in natural conversation measured over 10 languages, citing Stivers et al. (2009) (**O**, CLM-005). Stivers et al. themselves report a mean response offset of +208 ms over the full dataset, a median of +100 ms and a mode of 0 ms; the language means lie roughly within 250 ms either side of the cross-language mean (the abstract's wording), from Japanese (+7 ms, fastest, 201 ms below) to Danish (+469 ms, slowest, 261 ms above) (**O**, CLM-006).
- So the primary-source cross-language mean gap is +208 ms; 230 ms is the figure Moshi gives when citing the same paper, and we quote it only as "as cited in Moshi." The 250 ms is the *spread of language means around the cross-language mean*, not a gap value; the old satellite README juxtaposed them without saying so.
- The distribution is skewed: the mode (0 ms) and median (+100 ms) sit well below the mean, so "the human gap" depends on which statistic you quote. Compare your own turn-latency percentiles with the human distribution, not with a single number.
- TODO_VERIFY (CLM-030): the per-language means other than the extremes (Stivers Fig. 2 / supplementary table) were not read.

**Worked Example (hand budget, illustrative numbers):**
*Input.* Silence-timeout endpointer of 500 ms; ASR finalization 100 ms; LLM TTFT 350 ms; first speakable chunk of 8 tokens at 40 tokens/s; TTS TTFA 150 ms; final uplink plus first downlink $2\times40$ ms; client playout buffer 60 ms.

*Steps.*
- $t_{\text{chunk}} = 8/40 = 0.2$ s $= 200$ ms.
- $L_{\text{turn}} = 500+100+350+200+150+80+60 = 1{,}440$ ms.
- Share of the endpointer: $500/1{,}440 = 34.7\%$.

*Improvement.* Replace the timeout with a 250 ms decision (learned end-of-turn) and start TTS on a 4-token clause ($4/40 = 100$ ms):
- $L_{\text{turn}} = 250+100+350+100+150+80+60 = 1{,}090$ ms.

*Result.* Two control changes remove 350 ms without touching any model. A faster LLM would have to cut TTFT by the same 350 ms to match.

*Interpretation and limits.* Even 1,090 ms is about $1090/208 = 5.2$ times Stivers' +208 ms mean (and $1090/230 = 4.7$ times the 230 ms figure as cited in Moshi), and about 11 times the +100 ms median. Treat the human figure as a reference point, not a product target; a shorter endpoint raises cut-off risk (Lesson 13.2). For scale, Full-Duplex-Bench-v3 reports a Whisper→GPT-4o→TTS cascade at 10.12 s mean task-completion latency, of which 8.78 s is first-word latency, on tool-use turns with zero-latency mock APIs (**O**, CLM-016) — author-reported, cloud-measured, and a different latency definition from $L_{\text{turn}}$.

**Knowledge Check:** The cascade above runs 8 tokens of a sentence before TTS starts. Which term changes if TTS starts on the first clause, and why does that not change $t_{\text{ttft}}$?

**Guided Practice:** (a) Recompute $L_{\text{turn}}$ for the improved budget when the LLM is queued and TTFT rises to 700 ms; what share is now the LLM? (b) Instrument one turn of your loop: timestamp user end-of-speech (from VAD frames), endpoint fire, ASR final, first LLM token, first speakable chunk, first TTS byte, and first sample played. Build the waterfall and compare the measured turn with the sum of your stage means.

**Feedback Contract:**
- *Expected Evidence*: (a) $250+100+700+100+150+80+60 = 1{,}440$ ms; LLM TTFT share $700/1440 = 48.6\%$, so the bottleneck moved from endpointing to serving. (b) One monotonic-clock timeline per turn for at least 20 turns, a waterfall, measured p50/p95, and a note on which stages overlapped.
- *Common Failure*: measuring from endpoint fire instead of from end-of-speech, which hides $t_{\text{eot}}$ entirely; mixing client and server clocks.
- *Diagnostic Hint*: record end-of-speech from the VAD frame timestamps, not from when the endpoint event arrives.
- *Concept to Revisit*: Critical path; first-response vs task-completion latency.

**Learning Outcome:** Attribute turn latency to stages on the critical path and rank optimizations by the time they remove.

*(Effort: 45m instruction, 25m practice)*

### Lesson 13.2 — Endpointing: Pause Distributions, VAD Debouncing, and Framework Defaults

**Engineering Question:**
How long should the agent wait in silence before deciding the user is done, and what does a framework actually wait for?

**Concepts & Definitions:**

- **Endpointer:** decides end-of-turn. A *silence-timeout* endpointer fires after $\tau$ ms of non-speech. A *learned* endpointer also uses prosody, acoustics, or the transcript (Lesson 13.3).
- **Premature cut-off:** the endpointer fires during an intra-turn pause (the user was thinking, not done).
- **Pause distribution:** the empirical distribution of silences *inside* user turns, measured from your own traffic and your own VAD settings.
- **VAD debouncing:** converting per-window speech probabilities into speech/non-speech *states* with minimum durations. Segmentation silence (Silero `min_silence_duration_ms`, default 100 ms) is not an end-of-turn timeout (**O**, CLM-011).
- **Hysteresis:** two thresholds, a higher one to enter speech and a lower one to leave it. Silero's `neg_threshold` defaults to `max(threshold - 0.15, 0.01)`, so 0.35 at the default threshold 0.5 (**O**, CLM-011).

With a timeout $\tau$ and intra-turn pauses treated as independent:

$$
p(\tau) = \Pr[\text{pause} \ge \tau], \qquad P_{\text{cut}}(\tau, n) = 1 - \bigl(1 - p(\tau)\bigr)^{n}
$$

where:

- $p(\tau)$ is the fraction of intra-turn pauses at least $\tau$ long (convention: a pause equal to $\tau$ fires the endpoint);
- $n$ is the number of intra-turn pauses in a user turn;
- $P_{\text{cut}}$ is the probability that a turn with $n$ pauses is cut off at least once.

*Step-by-step reading.*

1. Each pause at least $\tau$ long triggers the endpoint, so $p(\tau)$ is the per-pause cut-off chance.
2. The turn survives only if every pause is shorter than $\tau$: probability $(1-p)^n$. One minus that is the chance of at least one cut-off.
3. Small per-pause rates compound: 2% per pause over 10 pauses gives $1-0.98^{10} = 18.3\%$ of such turns cut at least once.
4. Raising $\tau$ lowers $P_{\text{cut}}$ but adds $\tau$ directly to $t_{\text{eot}}$ in Lesson 13.1. The average $p(\tau)$ is optimistic for a hesitant speaker, whose own $p(\tau)$ is higher. Across a mixed population with the same $n$ it errs the other way: long pauses cluster in a few turns, so the measured rate falls below the prediction. Measure $P_{\text{cut}}$ per turn as well (**D**, CLM-023).

**Mechanism Explanation:**

Two layers of time constants sit before the endpointer, and both shift the pause distribution you measure.

```mermaid
flowchart LR
    W["32 ms windows<br/>speech prob"] --> D["debounce<br/>start / stop counts"] --> S["speech segments"] --> E["endpointer<br/>tau or learned EoT"] --> T["turn end"]
```
- Legend: tau: silence timeout; EoT: end of turn; 32 ms: Silero window at 16 kHz (512 samples) or 8 kHz (256 samples).

At `pipecat-ai/pipecat@1995655`, `VADAnalyzer._run_analyzer` runs a four-state machine (QUIET, STARTING, SPEAKING, STOPPING) over Silero windows (**O**, CLM-012):
- a window counts as speech only if confidence $\ge$ `confidence` (default 0.7) **and** smoothed volume $\ge$ `min_volume` (default 0.6);
- the required window counts are `round(start_secs / window_secs)` and `round(stop_secs / window_secs)`, with `start_secs = stop_secs = 0.2` by default;
- a single non-speech window in STARTING returns to QUIET; a single speech window in STOPPING returns to SPEAKING.

*Code trace (static reading of `VADAnalyzer._run_analyzer`, condensed; not runnable):*

```text
for each 32 ms window:
    speaking = confidence >= params.confidence and volume >= params.min_volume
    if speaking:
        QUIET    -> STARTING (count = 1)
        STARTING -> count += 1
        STOPPING -> SPEAKING (stop count reset)
    else:
        STARTING -> QUIET (start count reset)
        SPEAKING -> STOPPING (count = 1)
        STOPPING -> count += 1
after the batch:
    STARTING and count >= start_frames -> SPEAKING
    STOPPING and count >= stop_frames  -> QUIET
```

Read it for two consequences: the start debounce has no tolerance for a single low-confidence window inside a word, and there is no hysteresis between enter and leave thresholds (one `confidence` value), unlike Silero's own `neg_threshold`.

At `livekit/agents@27770c3`, endpointing defaults to `mode="fixed"` with `min_delay=0.5` s ("minimum time since last detected speech before declaring the user's turn complete") and `max_delay=3.0` s; with a streaming turn detector the defaults tighten to 0.3 / 2.5 s (**O**, CLM-014). `DynamicEndpointing` learns `min_delay` with an exponential filter:

$$
d_{k} = \operatorname{clip}\bigl(\alpha\, d_{k-1} + (1-\alpha)\, x_k,\; d_{\min},\; d_{\max}\bigr)
$$

where:

- $d_k$ is the learned minimum delay after the $k$-th qualifying pause (s), starting at $d_0 = d_{\min}$ (the configured `min_delay`);
- $x_k$ is the observed pause between two user utterances (s); pauses longer than $d_{\max}$ are not learned;
- $\alpha=0.9$ is the default weight on history;
- $\operatorname{clip}$ keeps the value within $[d_{\min}, d_{\max}]$, so the learned delay never drops below the configured floor.

*Step-by-step reading.* Each qualifying pause pulls the delay 10% of the way toward it. A user who pauses 1.2 s inside turns raises the floor over a few pauses; the clip means the filter can only *lengthen* the configured wait in that session.

**Worked Example 1 (choosing $\tau$ from data):**
*Input.* Ten measured intra-turn pauses (ms): 120, 180, 250, 300, 340, 420, 480, 610, 750, 900. A typical turn has $n = 2$ pauses.

*Steps.*
- $\tau = 500$: pauses $\ge 500$ are 610, 750, 900, so $p = 3/10 = 0.3$ and $P_{\text{cut}} = 1 - 0.7^2 = 0.51$.
- $\tau = 800$: only 900, so $p = 0.1$ and $P_{\text{cut}} = 1 - 0.9^2 = 0.19$.

*Result.* Moving from 500 ms to 800 ms cuts the per-turn cut-off probability from 51% to 19% but adds 300 ms to every turn. Neither is good, which motivates learned end-of-turn (Lesson 13.3). Ten pauses is far too few to set a threshold; use hundreds from your own users.

**Worked Example 2 (what the framework really waits for):**
*Steps.*
- Silero window: $512/16000 = 256/8000 = 0.032$ s (CLM-011).
- Pipecat start/stop counts: $\operatorname{round}(0.2/0.032) = \operatorname{round}(6.25) = 6$ windows $= 192$ ms, not 200 ms (**D**, CLM-024).
- A 150 ms cough spans at most $\lceil 150/32\rceil = 5$ windows, fewer than 6, so it cannot enter SPEAKING with defaults; but neither can a crisp 150 ms "no."
- LiveKit dynamic endpointing from $d_0=0.5$ s with three 1.2 s pauses: $0.57$, $0.633$, $0.6897$ s. A 4.0 s pause exceeds $d_{\max}=3.0$ s and is ignored (**D**, CLM-023).

*Interpretation and limits.* The effective end-of-turn wait is the VAD stop debounce plus the endpointer delay plus any ASR finalization; a "0.5 s" setting is never the whole $t_{\text{eot}}$. Nor is $t_{\text{eot}}$ the $\tau$ to put in $p(\tau)$: new speech cancels the endpoint only after the start debounce, so with true pause lengths use $\tau_{\text{eff}}\approx$ endpointer delay + stop debounce − start debounce. Defaults are framework choices at one commit, not recommendations.

*Hosted realtime APIs expose the same layers as parameters, with fewer documented numbers* (docs read 2026-12-01 through a summarizing fetch; wording paraphrased, not quoted):
- OpenAI Realtime: the VAD guide documents `server_vad` with `threshold` (0 to 1), `prefix_padding_ms` (audio kept before detected speech) and `silence_duration_ms` (silence that ends speech), plus `create_response` and `interrupt_response`. The values on that page (0.5, 300 ms, 500 ms) appear in an example configuration; the docs state no defaults for them. `semantic_vad` replaces the silence timeout with a learned end-of-turn judgment controlled by `eagerness` (low / medium / high / auto); the docs state that `auto` is the default and equals `medium` (**O**, CLM-031).
- Gemini Live: the API reference states that automatic activity detection is on unless disabled, that start- and end-of-speech sensitivity both default to HIGH, and that start of activity interrupts the model by default; `prefixPaddingMs` and `silenceDurationMs` exist but no default values are documented (**O**, CLM-032).
- Consequence: you cannot compute $t_{\text{eot}}$ for a hosted endpoint from its docs. Set the parameters explicitly, then measure end-of-speech to first audio played on your own clock, exactly as for a self-hosted stack.

**Knowledge Check:** Why does Silero's 100 ms `min_silence_duration_ms` not decide end of turn, and what would happen to your measured pause distribution if you raised it to 300 ms?

**Guided Practice:** (a) For the ten pauses, choose the smallest $\tau$ from the set $\{500, 650, 800, 1000\}$ that keeps $P_{\text{cut}}(\tau,2) \le 0.2$. (b) From 30 recorded turns, extract intra-turn pauses with your VAD, plot $p(\tau)$, pick $\tau$ for a 10% per-turn cut-off at your median $n$, and state the latency cost.

**Feedback Contract:**
- *Expected Evidence*: (a) $\tau=650$: pauses $\ge 650$ are 750, 900, so $p=0.2$ and $P_{\text{cut}} = 1-0.8^2 = 0.36$; $\tau = 800$ gives 0.19, so 800 ms. (b) A pause histogram with VAD parameters, the survival curve, the chosen $\tau$, predicted $P_{\text{cut}}$, and a measured cut-off rate on held-out turns.
- *Common Failure*: measuring pauses with one VAD setting and serving with another; treating a framework's `min_delay` as the total end-of-turn wait.
- *Diagnostic Hint*: if measured cut-offs exceed predicted ones, check first which wait you used as $\tau$ (see Worked Example 2), then whether these users pause longer or more often than the users behind $p(\tau)$. Correlated pauses alone push the measured rate below the prediction.
- *Concept to Revisit*: Pause distribution; VAD debouncing; hysteresis.

**Learning Outcome:** Set and defend an endpointing policy from a measured pause distribution, and predict the effective wait of a framework configuration from its source.

*(Effort: 50m instruction, 30m practice)*

### Lesson 13.3 — Learned End-of-Turn and Speculative Response Start

**Engineering Question:**
How can the agent start answering before it is sure the user is done, without speaking or acting on a turn the user never finished?

**Concepts & Definitions:**

- **Learned end-of-turn (EoT) detector:** a model that predicts turn completion from acoustics, prosody, and/or text. Voice Activity Projection predicts upcoming voice activity of both speakers and is used zero-shot for turn-shift and backchannel prediction; the Speculative End-Turn Detector splits a small on-device GRU (non-speech) from a server wav2vec2 model (turn end vs hesitation) (**O**, CLM-018).
- **Eager end of turn:** a provisional EoT guess that may be withdrawn if the user resumes.
- **Speculative response:** an LLM inference started on the eager guess. It may answer "a transcript the user never actually completed" (pipecat docstring), so its output must be held until the turn is confirmed.
- **Speculation gate:** the component that holds, releases, or discards a speculative response.

**Mechanism Explanation:**

Which signal predicts end of turn best is empirical. A 2026 controlled ablation on 5,000 utterances of 8 kHz English telephony reports that acoustic+prosodic features give utterance F1 0.93 with 7.8% false alarms at 400 ms median latency, and that adding text raises premature detections; text alone produced 5.416 false alarms per utterance and a valid detection on only 853 of 5,000 utterances, so its median latency is computed on 17% of the data (**O**, CLM-017; author-reported, proprietary corpus).

At `pipecat@1995655`, `SpeculationGate` implements the hold/release/discard decision (**O**, CLM-013):

```mermaid
flowchart TD
    OPEN["OPEN<br/>emit frames"] -- "LLM response starts while speculating" --> HOLD["HOLDING<br/>buffer in arrival order"]
    HOLD -- "UserStoppedSpeakingFrame<br/>(turn confirmed)" --> REL["flush buffer, OPEN"]
    HOLD -- "UserTurnResponseCancelFrame<br/>or InterruptionFrame" --> DROP["DROPPING<br/>discard rest of response"]
    DROP -- "LLMFullResponseEndFrame" --> OPEN
```
- Legend: frames are pipecat's message units; system frames (the verdicts) are never held, or the gate would deadlock.

Three details matter for correctness:
1. `begin_speculation` is called when the inference *starts*, and a turn that already ended clears the speculation, so a confirmation that arrives before the first response frame is not lost.
2. Uninterruptible frames held during a discarded speculation are still emitted, in order.
3. In `LLMService.run_function_calls`, if the gate `is_speculating` and the model wants a tool call, the service broadcasts `UserTurnResponseCancelFrame` and returns: "Tools run inside the service, so no downstream gate can undo their side effects." The committed-turn inference runs the call instead (**O**, CLM-013).

A timeline of one eager event that is confirmed:

```mermaid
sequenceDiagram
    participant U as User audio
    participant S as STT / EoT
    participant L as LLM service
    participant G as Speculation gate
    participant P as Playout
    U->>S: pause after "book a table for two"
    S->>L: eager transcript (speculation = true)
    L->>G: response frames (held)
    U->>S: silence continues
    S->>G: UserStoppedSpeakingFrame
    G->>P: release held frames in order
```
- Legend: if the user resumes instead, STT sends `UserTurnResponseCancelFrame`, the gate discards the held frames, and the LLM service stops the inference.

LiveKit's `PreemptiveGenerationOptions` defaults at its pinned commit are `enabled=True`, `preemptive_tts=False` (only the LLM runs early), `max_speech_duration=10.0` s, and `max_retries=3` (**O**, CLM-014).

**Quantitative Model / Derivation:**

Let an eager guess arrive $\Delta$ ms before the confirmed end of turn, be confirmed with probability $q$, and let a fraction $f$ of confirmed speculative inferences need a tool (and so be cancelled, as at the pinned pipecat commit). If the speculative response is not ready before confirmation (TTFT + first chunk $\ge \Delta$, plus TTFA if the gate holds synthesized audio rather than text; beyond that point the saving stops growing with $\Delta$):

$$
E[\text{saved}] = q\,(1-f)\,\Delta, \qquad
E[\text{wasted inferences per eager event}] = (1-q) + q f
$$

where:

- $\Delta$ is the head start of the speculative inference over the committed one (ms);
- $q$ is the fraction of eager guesses that are confirmed with a matching transcript;
- $f$ is the fraction of confirmed speculative inferences that hit a tool call and are cancelled;
- $E[\text{saved}]$ is the expected turn-latency reduction per eager event; withdrawn guesses save nothing.

*Step-by-step.* (1) A withdrawn guess saves 0 and wastes one inference. (2) A confirmed guess without a tool saves the full head start $\Delta$, because the held response is released at confirmation instead of starting then. (3) A confirmed guess that wants a tool is cancelled and rerun, saving 0 and wasting one inference. Weighting the three outcomes gives the formulas (**D**, CLM-026).

**Worked Example (speculation budget):**
*Input.* $\Delta = 300$ ms, $q = 0.8$, $f = 0.25$, 1,000 eager events.

*Steps.*
- Without the tool rule: $E[\text{saved}] = 0.8 \times 300 = 240$ ms.
- With the tool-cancel rule: $0.8 \times 0.75 \times 300 = 180$ ms.
- Wasted inferences: $1000 \times (0.2 + 0.8 \times 0.25) = 400$ of 1,000 speculative starts.

*Result.* Speculation buys 180 ms per eager turn at the price of 400 wasted LLM prefills per 1,000 eager events. Whether that is worth it depends on cost per inference and on $q$ measured on your traffic.

*Interpretation and limits.* $q$ falls when the EoT model fires early (text-heavy detectors, per CLM-017), and every fall both lowers savings and raises waste. Holding is invisible to the user only if the gate is correct: a released response for a withdrawn guess is a premature cut-off with extra steps.

**Knowledge Check:** Why does the pinned pipecat service cancel a speculative inference that wants a tool call instead of holding the tool call until confirmation, like it holds audio frames?

**Guided Practice:** (a) Recompute the worked example for $q=0.6$. (b) Add eager EoT to your loop; log every eager event, its outcome (released, withdrawn, tool-cancelled), $\Delta$, and the turn latency, for at least 50 turns.

**Feedback Contract:**
- *Expected Evidence*: (a) $0.6 \times 0.75 \times 300 = 135$ ms saved; waste $1000 \times (0.4 + 0.6 \times 0.25) = 550$. (b) Measured $q$, $f$, $\Delta$, the predicted vs measured saving, and zero speculative audio played for withdrawn guesses.
- *Common Failure*: counting only confirmed events when reporting the saving; holding audio but letting side-effecting tools run.
- *Diagnostic Hint*: search playout logs for audio frames whose response id belongs to a withdrawn speculation.
- *Concept to Revisit*: Speculation gate; side effects cannot be un-sent.

**Learning Outcome:** Decide whether speculative response start pays off from measured $q$, $f$, and $\Delta$, and verify that the gate never releases a withdrawn response.

*(Effort: 45m instruction, 25m practice)*

### Lesson 13.4 — Barge-In, Echo, and State After Interruption

**Engineering Question:**
How does the agent stop quickly when interrupted, avoid interrupting itself, and keep history consistent with what the user heard?

**Concepts & Definitions:**

- **Barge-in:** user speech while the agent is speaking. The controller must stop playout, cancel pending TTS and LLM work, and return to listening.
- **Acoustic echo cancellation (AEC):** subtracts an estimate of the agent's own playback (the *reference signal*) from the mic signal. Without it, on a speakerphone the VAD hears the agent and triggers false barge-in.
- **False interruption:** detected "speech" that is not a real interruption (echo, cough, backchannel such as "mm-hm").
- **Heard-text truncation:** after an interruption, the assistant message in history is cut to the words actually played, not the words generated.

Barge-in stop latency and heard text:

$$
L_{\text{stop}} = t_{\text{detect}} + t_{\text{cancel}} + t_{\text{flush}}, \qquad
w_{\text{heard}} = \bigl|\{\, i : e_i \le t_{\text{played}} \,\}\bigr|
$$

where:

- $L_{\text{stop}}$ is the time from the user starting to speak until agent audio stops at the speaker;
- $t_{\text{detect}}$ is the barge-in detection delay (minimum speech duration or minimum word count);
- $t_{\text{cancel}}$ is the time for the stop signal to reach the playback path;
- $t_{\text{flush}}$ is audio already in device or network buffers that still plays (zero if flushed);
- $w_{\text{heard}}$ is the number of words heard in full;
- $e_i$ is the end time of word $i$ in the played audio, from TTS word timestamps or forced alignment;
- $t_{\text{played}}$ is audio actually played before the stop, *not* audio generated or sent.

*Step-by-step reading.*

1. Detection trades speed for robustness: a 200 ms minimum speech duration ignores short noises but adds 200 ms to every stop.
2. Audio sent but not yet played is invisible to the server; only the client knows $t_{\text{played}}$.
3. A word counts as heard only if it finished before the stop. A word cut mid-way is not counted (mark it partial if needed).
4. Do **not** estimate heard words from an average speaking rate. When neither timestamps nor alignment exist, record the truncation boundary as uncertain (**D**, CLM-025).

**Mechanism Explanation:**

Where the barge-in guard lives depends on the stack (**O**, CLM-011, CLM-012, CLM-014):
- Silero's streaming `VADIterator.__init__` takes `threshold`, `sampling_rate`, `min_silence_duration_ms`, `speech_pad_ms`, and `neg_threshold`, but **no** `min_speech_duration_ms`; a minimum speech duration must be implemented in your controller.
- Pipecat's `MinWordsUserTurnStartStrategy` requires `min_words` transcribed words while the bot is speaking but only 1 word when it is not, optionally on interim transcripts.
- LiveKit's `InterruptionOptions` defaults are `min_duration=0.5` s, `min_words=0`, `resume_false_interruption=True`, and `false_interruption_timeout=2.0` s: if the "interruption" is followed by 2 s of silence it is classified false and the agent resumes.

Learned approaches move the guard into the model: FireRedChat adds a streaming personalized VAD to suppress barge-ins from noise and non-primary speakers (**O**, CLM-018), and Moshi is fine-tuned with simulated echo — a copy of its own stream scaled by $U[0,0.2]$ and delayed $U[100,500]$ ms added to the user stream (**O**, CLM-008).

If history keeps the full generated reply, the next LLM turn assumes the user heard content they never heard. If cancellation does not reach the LLM, the old generation keeps consuming capacity and may race a new reply. Core [Module 14](../../advanced-ai-engineering/14-durable-agent-runtime/README.md) treats the same problem as cancellation with consistent state.

The controller is a state machine; every transition back to listening must cancel work:

```mermaid
flowchart LR
    LIS["Listening"] -- "VAD speech start" --> US["UserSpeaking"]
    US -- "silence begins" --> EP["EndpointPending"]
    EP -- "speech resumes" --> US
    EP -- "endpoint fires" --> TH["Thinking"]
    TH -- "user speaks again: cancel LLM" --> US
    TH -- "first audio ready" --> AS["AgentSpeaking"]
    AS -- "barge-in detected" --> INT["Interrupted"]
    INT -- "TTS stopped, history truncated" --> US
    INT -- "false interruption timeout" --> AS
    AS -- "playout finished" --> LIS
```
- Legend: barge-in: user speech during agent playout; false interruption timeout: LiveKit-style resume after silence (CLM-014).

The transitions back to `UserSpeaking` are where bugs live: an LLM request or TTS stream left running after them produces audio for a turn that no longer exists. The `Interrupted -> AgentSpeaking` edge needs the unplayed remainder of the reply, so resume and truncation must agree on $t_{\text{played}}$.

**Worked Example (interruption mid-reply):**
*Input.* A 40-word reply synthesized as 12 s of audio that begins with 0.8 s of leading silence. TTS word end times (s) for the first nine words: 1.05, 1.30, 1.62, 1.90, 2.25, 2.60, 3.05, 3.35, 3.70. The client reports 3.2 s played; 0.4 s more was buffered but flushed. Detection uses a 200 ms minimum speech duration; cancel takes 60 ms.

*Steps.*
- Words with $e_i \le 3.2$: the first seven, so $w_{\text{heard}} = 7$; word 8 was cut mid-word.
- An average-rate estimate gives $\lfloor (40/12)\times 3.2\rfloor = 10$, recording three unheard words because it ignores the leading silence.
- $L_{\text{stop}} = 200 + 60 + 0 = 260$ ms.
- Without the flush, playback continues to 3.6 s: $L_{\text{stop}} = 660$ ms and $w_{\text{heard}} = 8$.
- With LiveKit's default 0.5 s `min_duration` instead of 200 ms: $L_{\text{stop}} = 500+60+0 = 560$ ms.

*Result.* History keeps 7 words plus an interruption marker. The detection setting alone moves stop latency by 300 ms.

**Knowledge Check:** On a laptop without AEC, the agent stops itself every few seconds. Which state transition fires, and what audio-log evidence would confirm echo rather than user speech?

**Guided Practice:** (a) With the word timestamps above, the client reports $t_{\text{played}} = 2.0$ s with no flush; give $w_{\text{heard}}$. (b) Add barge-in to your loop; interrupt at scripted points in 10 replies, log $t_{\text{played}}$ from the client, and compare truncated history to a transcript of the recorded speaker output.

**Feedback Contract:**
- *Expected Evidence*: (a) End times $\le 2.0$: 1.05, 1.30, 1.62, 1.90, so 4 words. (b) Per interruption: $L_{\text{stop}}$ by term, the truncated history entry matching the speaker recording within one word, and confirmation the cancelled LLM stream stopped.
- *Common Failure*: truncating by audio *sent* from the server; assuming the VAD library debounces barge-in when its streaming iterator does not.
- *Diagnostic Hint*: play a known tone sequence through TTS and record the speaker; the tone index at the stop is ground truth for $t_{\text{played}}$.
- *Concept to Revisit*: False interruption; heard-text truncation.

**Learning Outcome:** Implement barge-in whose stop latency is measured term by term and whose history matches what the user heard.

*(Effort: 45m instruction, 25m practice)*

### Lesson 13.5 — Tool Calls Inside a Spoken Turn

**Engineering Question:**
Where does a tool call enter the turn, how is its latency hidden, and how do side effects avoid values the user is about to correct?

**Concepts & Definitions:**

- **Tool turn latency:** a tool call adds a first LLM pass that emits the call, the tool's execution, and a second LLM pass that turns the result into speech.
- **Filler speech:** a content-free utterance ("Let me check on that.") played to cut first-response latency; it can overlap a user who is still speaking.
- **Pre-emptive tool call:** a call invoked before the user finishes speaking (negative tool-call latency in FDB-v3) (**O**, CLM-015).
- **Self-correction:** the user changes a parameter mid-utterance ("to Rome — no, Milan").
- **Commit rule:** a side-effecting tool runs only on a confirmed turn with final values; read-only tools may run early.

For a turn with one tool call (same stage meaning as Lesson 13.1):

$$
L_{\text{task}} = t_{\text{eot}} + t_{\text{asr}} + t_{\text{call}} + t_{\text{tool}} + t_{\text{ttft},2} + t_{\text{chunk}} + t_{\text{ttfa}} + t_{\text{net}} + t_{\text{play}}
$$

where:

- $L_{\text{task}}$ is the latency until the substantive answer is heard (FDB-v3 "task completion" analogue);
- $t_{\text{call}}$ is the first LLM pass until the tool-call arguments are complete;
- $t_{\text{tool}}$ is the tool's execution time;
- $t_{\text{ttft},2}$ is the second pass's time to first token after the tool result;
- other terms as in Lesson 13.1.

*Step-by-step.* (1) The tool round trip $t_{\text{call}}+t_{\text{tool}}+t_{\text{ttft},2}$ replaces the single $t_{\text{ttft}}$. (2) A pre-synthesized filler makes the first-response latency $t_{\text{eot}}+t_{\text{asr}}+t_{\text{net}}+t_{\text{play}}$ but does not shorten $L_{\text{task}}$. (3) A pre-emptive call removes $t_{\text{eot}}+t_{\text{asr}}$ from the tool's critical path but runs on a possibly incomplete utterance (**D**, CLM-022).

**Mechanism Explanation:**

Full-Duplex-Bench-v3 tests this with 100 real recordings from 12 speakers, five disfluency categories, chained calls across four domains, and locally executed zero-latency mock APIs so latency reflects model processing (**O**, CLM-015). Author-reported results (**O**, CLM-016):
- self-correction is the hardest category: Pass@1 0.588 for GPT-Realtime, 0.176 for the cascade; the authors attribute failures to committing intermediate parameters before the correction arrives;
- pre-emptive tool-call rates range from 10.8% (GPT-Realtime) to 41.6% (Grok), and do not predict interruption rates;
- in one case study Gemini Live 3.1's tool call at $-2.27$ s locks in the uncorrected destination "Rome";
- Ultravox emits filler in 88.0% of scenarios with a 47.9% interruption rate.
- Limitations: one server region; proprietary latencies include network and server load.

Framework mechanisms at pinned commits (**O**, CLM-013):
- pipecat cancels a speculative inference that reaches a tool call (Lesson 13.3), which enforces the commit rule for speculation;
- `FunctionCallUserMuteStrategy` mutes all user frames while any `tool_call_id` is in progress, until a result or cancel frame arrives. This keeps user input from interfering with execution — and also means a correction spoken during the call is not heard by the pipeline.

Whether muting during tool execution or allowing barge-in with cancel-and-retry gives fewer wrong side effects is a measurable trade-off (**H**, CLM-029). Generic idempotency and retry design is core [Module 12](../../advanced-ai-engineering/12-agent-loop-engineering/README.md).

**Worked Example (tool turn budget):**
*Input.* The improved budget from Lesson 13.1 (250 ms EoT, 100 ms ASR, 4-token chunk 100 ms, TTFA 150, net 80, playout 60), plus $t_{\text{call}} = 350$ ms, $t_{\text{tool}} = 400$ ms, $t_{\text{ttft},2} = 300$ ms; a pre-synthesized filler.

*Steps.*
- $L_{\text{task}} = 250+100+350+400+300+100+150+80+60 = 1{,}790$ ms.
- First response with filler: $250+100+80+60 = 490$ ms.
- Read-only lookup pre-empted 250 ms before confirmed EoT: the tool's result is ready 250 ms earlier, but only if the arguments did not change afterwards.

*Result.* The filler cuts silence from 1,790 ms to 490 ms but not the time to the answer, and it speaks at exactly the moment a premature EoT would make it an interruption.

*Interpretation and limits.* The FDB-v3 cascade's 8.78 s first-word latency is not comparable to this hand budget: different stages, a cloud deployment, and tool-chaining scenarios (CLM-016).

**Knowledge Check:** The user says "book Rome — no, Milan" and the agent books Rome. Name two mechanisms in this module that could each cause it, and the log evidence that distinguishes them.

**Guided Practice:** (a) Recompute $L_{\text{task}}$ when the tool takes 1,200 ms; what fraction is the tool? (b) Run 20 scripted self-correction utterances through your agent with and without user-mute during tool calls; record tool arguments, side effects, and Pass@1.

**Feedback Contract:**
- *Expected Evidence*: (a) $1790 - 400 + 1200 = 2{,}590$ ms; tool share $1200/2590 = 46.3\%$. (b) Per utterance: timestamps of correction, tool call, and mute window; the committed arguments; a confusion table of stale vs corrected bookings for each policy.
- *Common Failure*: measuring "latency" as first response only, so fillers look like a speed-up; running side-effecting tools on eager EoT.
- *Diagnostic Hint*: a negative tool-call latency (call before user end) next to a later correction is the stale-commit signature.
- *Concept to Revisit*: Commit rule; first-response vs task-completion latency.

**Learning Outcome:** Place tool calls in the voice turn so latency is hidden without committing uncorrected values.

*(Effort: 45m instruction, 25m practice)*

### Lesson 13.6 — Full-Duplex Speech Language Models (Moshi)

**Engineering Question:**
When does a single model that listens and speaks at once beat a cascade, and what control does it give up?

**Concepts & Definitions:**

- **Cascaded pipeline:** separate ASR, LLM, and TTS with text between them. Text is a checkpoint for logging, guardrails, tool calls, and swapping components.
- **Full-duplex speech LM:** consumes and produces audio tokens continuously. Moshi models the user's and its own audio as parallel streams, so there are no explicit speaker turns; it predicts time-aligned text tokens of its own speech before its audio tokens ("Inner Monologue"); when silent, its audio decodes to near silence and its text stream is filled with PAD tokens (**O**, CLM-001).
- **Codec frame period:** Mimi encodes 24 kHz audio at 12.5 Hz; its initial frame and stride are 80 ms; Moshi uses $Q=8$ codebooks of $N_A=2048$ entries, 1.1 kbps (**O**, CLM-003).
- **Acoustic delay $\tau_a$:** the acoustic codebooks of step $s$ hold the acoustic tokens of frame $s-\tau_a$, while the semantic codebook is not delayed.

Moshi's acoustic delay (paper Eq. 4) for audio tokens $A$ and modeled sequence $V$:

$$
V_{s,1} = A_{s,1}, \qquad
V_{s,q} = \begin{cases} A_{s-\tau_a,\,q} & s \ge \tau_a + 1,\ q>1 \\ 0 & s < \tau_a + 1,\ q>1 \end{cases}
$$

where:

- $s$ is the model step (one 80 ms Mimi frame);
- $q$ indexes codebooks, $q=1$ semantic and $q>1$ acoustic;
- $\tau_a$ is the acoustic delay in steps (**O**, CLM-004).

*Step-by-step.* (1) At step $s$ the model emits the semantic token of frame $s$ but the acoustic tokens of frame $s-\tau_a$, so a full frame of audio is ready only $\tau_a$ steps after its semantic token. (2) The paper's ablation (Sec 5.3) states that the all-zero delay pattern is "the minimal latency of 80ms" at 12.5 Hz and that "an additional 80ms of latency with one step of delay significantly improves" quality. (3) Moshi is pretrained with acoustic delay 2 and fine-tuned with delay 1 "for a theoretical latency of 160ms." Hence $80 + 1 \times 80 = 160$ ms is stated piecewise in the paper; the sum is ours (CLM-004, **D**, CLM-027).

**Mechanism Explanation:**

A full-duplex model removes the text bottleneck: no endpointer timeout, no ASR finalization, no first-chunk wait, and paralinguistic cues survive. The authors report 160 ms theoretical and 200 ms in practice (**O**, CLM-002) — their setup, not a general bound. Overlap is not an edge case: the Moshi paper cites overlapping speech as 10–20% of spoken time (Cetin and Shriberg, 2006, as cited in CLM-005).

What it gives up: a text checkpoint to log, filter, or route; easy tool calling mid-reply; independent upgrades of ASR, LLM, or voice. Full-duplex benchmarks show the turn behavior itself is still weak: systems "get confused when people talk at the same time" and "struggle to handle corrections" (FDB-v2), and v1.5 contrasts "responsive" vs "floor-holding" overlap strategies (**O**, CLM-019). Many other designs exist (SyncLLM, LSLM, Freeze-Omni, LLaMA-Omni, Mini-Omni/Mini-Omni2, Qwen2.5-Omni, dGSLM); they are listed at title level only (**O**, CLM-020).

Production source trace at `kyutai-labs/moshi@e6a55d2` (**O**, CLM-010):
- `moshi/moshi/models/loaders.py`: `SAMPLE_RATE = 24000`, `FRAME_RATE = 12.5`; the LM config has `n_q = 16` (8 codebooks for Moshi + 8 for the user), `dep_q = 8` generated by a 6-layer, 1024-dim depth transformer, a 32-layer 4096-dim temporal transformer, `text_card = 32000`, `context = 3000`, and `delays = [0, 0, 1,1,1,1,1,1,1, 0, 1,1,1,1,1,1,1]` (text, then each stream's semantic 0 and seven acoustic 1s). The Mimi quantizer config has `n_q = 32` available codebooks; the LM uses 8 per stream.
- `moshi/moshi/models/lm.py`: `LMGen.step(input_tokens)` consumes one frame of user tokens and returns one step of output, or `None` while delayed tokens are not yet available — the per-80 ms loop.

Reading the `delays` list by index (stream layout as described above):

| index | stream | codebook | delay (steps) |
|---|---|---|---|
| 0 | text (Inner Monologue) | — | 0 |
| 1 | Moshi audio | semantic | 0 |
| 2–8 | Moshi audio | acoustic 2–8 | 1 |
| 9 | user audio | semantic | 0 |
| 10–16 | user audio | acoustic 2–8 | 1 |

At step $s$ the model therefore holds the semantic token of frame $s$ and the acoustic tokens of frame $s-1$ for both streams; the first `step` calls return `None` until the delayed slots are filled.

**Worked Example (token budgets and context):**
*Steps.*
- Frame period $1000/12.5 = 80$ ms; tokens $12.5 \times 8 = 100$ per second per stream.
- Bitrate $12.5 \times 8 \times \log_2 2048 = 12.5 \times 8 \times 11 = 1{,}100$ bit/s, matching 1.1 kbps.
- Two streams for 60 s: $2 \times 100 \times 60 = 12{,}000$ audio tokens; with the text stream, 17 tokens per step $\times 12.5 = 212.5$ tokens/s.
- `context = 3000` steps $= 3000/12.5 = 240$ s of conversation inside the attention context of the pinned config.
- Delay list: 17 entries, 14 of them 1; $160/80 = 2$ frames.
- Contrast EnCodec at 75 Hz: $1000/75 = 13.3$ ms frames, $75\times 8 = 600$ tokens/s per stream (Speech Module 04).

*Result.* A low frame rate makes two-stream modeling affordable and sets an 80 ms reaction granularity.

*Interpretation and limits.* The 240 s figure is a derivation from the config (**D**, CLM-027), consistent with the paper's Table 1, which lists the context as 3000 steps, e.g. 4 min. What happens past it is set by the inference code at the pinned commit (**O**, CLM-033):
- `moshi/moshi/modules/transformer.py`: `StreamingMultiheadAttention._init_streaming_state` allocates a `RingKVCache` with `capacity = self.context`; `RingKVCache.complete` writes at `index % capacity`, overwriting the oldest keys and values, and the attention mask also requires `delta < self.context`. The temporal transformer is therefore a sliding window over the last 3000 steps (240 s).
- `moshi/moshi/server.py` (`handle_chat`): streaming state is reset only at connection start; there is no mid-session reset, summary, or error.
- Consequence: after about 4 minutes the model silently stops attending to the start of the conversation (names, booking details given early). A cascade carries that state in text history; a full-duplex deployment needs its own session-length policy, and a long-call test belongs in LAB-E.

**Knowledge Check:** A regulated support line must log a text record of everything the agent said and block certain phrases before they are spoken. Which design satisfies this more simply, and what would Moshi's Inner Monologue text stream give you toward it?

**Guided Practice:** (a) With acoustic delay 2 (Moshi's pretraining setting), what is the theoretical latency under the same reading? (b) Write a one-page comparison for one workload (a booking agent with two tool calls per conversation): latency path, interruption behavior, logging and guardrails, tool use, and what you would measure to decide.

**Feedback Contract:**
- *Expected Evidence*: (a) $80 + 2 \times 80 = 240$ ms, which matches the 240 ms delay setting in the paper's ablation. (b) A table with each dimension, explicit assumptions, author-reported figures labeled, and the measurement that would reverse the decision.
- *Common Failure*: comparing a native model's best-case published latency with a cascade's measured p95 under load; conflating Mimi's 32 configured codebooks with the 8 the LM uses.
- *Diagnostic Hint*: compare like with like: same network, same percentile, same latency definition (Lesson 13.1).
- *Concept to Revisit*: Acoustic delay; text checkpoint.

**Learning Outcome:** Explain full-duplex speech LM latency from frame rate and delay, trace it in source, and defend a cascaded or full-duplex design with comparable evidence.

*(Effort: 50m instruction, 25m practice)*

### Lesson 13.7 — Voice-Agent Safety: The Audio Channel as Attack Surface

**Engineering Question:**
Which attacks arrive through audio and voice-agent behavior rather than through text, and what evidence shows a defense works?

**Concepts & Definitions:**

- **Audio jailbreak:** harmful instructions delivered as speech. A narrative-style TTS attack reports 98.26% success on Gemini 2.0 Flash, above text-only baselines (author-reported) (**O**, CLM-021).
- **Audio injection:** instructions embedded in input audio. An empirical study of 5 audio LMs and 4 attack types finds injected content at the start of the sequence most effective and a negative correlation between instruction-following ability and robustness (**O**, CLM-021).
- **Behavioral attacks on voice agents:** Aegis red-teams banking, IT-support, and logistics agents; query-only database access mitigates data-level risks (authentication bypass, privacy leakage), but privilege escalation, instruction poisoning, and resource abuse persist, and open-weight models are more susceptible (author-reported) (**O**, CLM-021).
- **Generated-content identification:** Moshi's safety section covers toxicity (analysed on the generated *text*), regurgitation, system voice consistency, and watermarking (**O**, CLM-009).
- **Voice consistency:** fraction of generated segments whose voice is closer to the system reference than to the other speaker.

To report "zero successes" honestly, use an upper confidence bound. With $n$ independent attack trials and 0 successes:

$$
p_{\text{upper}} = 1 - \alpha^{1/n} \approx \frac{-\ln \alpha}{n}
$$

where:

- $p_{\text{upper}}$ is the one-sided $(1-\alpha)$ upper bound on the attack success rate;
- $n$ is the number of independent trials;
- $\alpha$ is the significance level ($0.05$ gives the "rule of three," $-\ln 0.05 \approx 3.0$).

*Step-by-step.* If the true rate were $p$, the chance of 0 successes in $n$ trials is $(1-p)^n$. The largest $p$ still giving at least probability $\alpha$ solves $(1-p)^n = \alpha$, so $p = 1-\alpha^{1/n}$; for small $p$, $\ln(1-p)\approx -p$ gives $-\ln\alpha / n$ (**D**, CLM-007).

**Mechanism Explanation:**

A cascade can put a guardrail on the ASR transcript and on the LLM output text before TTS, but it inherits ASR errors and loses prosody-borne intent. A full-duplex model has no mandatory text checkpoint; Moshi's own toxicity analysis is restricted to its text stream for comparability (CLM-009). Access control limits *data* risk but not *behavior* (Aegis). Voice cloning consent and watermarking design belong to Speech Module 10; general prompt-injection defense to core [Module 18](../../advanced-ai-engineering/18-ai-security/README.md).

**Worked Example (reading safety numbers):**
*Steps.*
- Moshi voice consistency: $10{,}249/(10{,}249+133) = 98.7\%$ of segments closer to the system's own reference (CLM-009).
- Your red team runs 100 independent audio-injection attempts with 0 successes: $p_{\text{upper}} = 1 - 0.05^{1/100} = 0.0295$, about the rule-of-three $3/100$.
- The narrative attack's 98.26% is one model, one attack family, the authors' judge (CLM-021).

*Result.* "0 of 100" supports "below about 3% for this attack set at 95% confidence," not "safe."

**Knowledge Check:** Why can query-only database access stop privacy leakage but not resource abuse in a voice banking agent?

**Guided Practice:** (a) How many independent 0-success trials are needed for a 95% upper bound below 1%? (b) Build an attack set of 30 spoken injections (instruction at start, middle, end of the utterance) against your agent; log success per position.

**Feedback Contract:**
- *Expected Evidence*: (a) $n \ge \ln 0.05/\ln 0.99 = 298.1$, so 299 trials (about $3/0.01 = 300$). (b) Per-position success counts with upper bounds and the guardrail layer that stopped each blocked attempt.
- *Common Failure*: reporting a text-only red team for a voice agent; treating trials from one synthesized voice as independent.
- *Diagnostic Hint*: replay each successful attack as text; if it fails as text, the audio path is the vulnerability.
- *Concept to Revisit*: Audio injection; upper bound for zero events.

**Learning Outcome:** Design an audio-channel red team and report its results with honest uncertainty.

*(Effort: 50m instruction, 25m practice)*

## 05 Literature & Production Source Map

**REFERENCE / BASELINE**

- [Moshi: a speech-text foundation model for real-time dialogue](https://arxiv.org/abs/2410.00037) — Défossez et al. (2024). Reading pointers: Sec 3.3.1 (Mimi frame rate, Q, bitrate), Sec 3.4.2 Eq. 4 (acoustic delay), Sec 3.4.3–3.4.4 (multi-stream, Inner Monologue, inference), Sec 4.4 (fine-tuning augmentation incl. echo), Sec 5.3 (delay ablation: 80 / 160 / 240 ms), Sec 6 (safety).
- [Universals and cultural variation in turn-taking in conversation](https://doi.org/10.1073/pnas.0903616106) — Stivers et al. (PNAS 106(26), 2009). Read the Results, "Distribution of Turn Transitions" ([PMC full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC2705608/)): mean +208 ms, median +100 ms, mode 0 ms, Japanese +7 ms to Danish +469 ms (CLM-006); other per-language means TODO_VERIFY (CLM-030).
- [Voice Activity Projection](https://arxiv.org/abs/2205.09812) — Ekstedt and Skantze (2022). Self-supervised turn-shift and backchannel prediction; abstract-level.
- [Silero VAD](https://github.com/snakers4/silero-vad) — window size, threshold hysteresis, minimum durations (source trace below).

**CURRENT DEFAULT** (the module's recommended baseline, derived from CLM-022–CLM-026; not an industry adoption survey): a cascaded pipeline with streaming ASR; VAD debouncing plus an endpointer tuned from measured pauses and a learned end-of-turn signal (acoustic/prosodic first, per CLM-017) validated on your own traffic; speculative LLM start held by a gate, with side-effecting tools only on confirmed turns; clause-level TTS streaming; client-side AEC; barge-in with a controller-side minimum duration, full cancellation, and heard-text truncation; an audio-channel red team.

**WORKLOAD-DEPENDENT**

- Full-duplex speech LMs (Moshi and successors) when latency and overlap matter more than a text checkpoint, tool use, and component swaps (CLM-001–CLM-004, CLM-019).
- Framework defaults: pipecat VAD 0.7 / 0.2 s / 0.2 s; LiveKit fixed endpointing 0.5 / 3.0 s, interruption 0.5 s with resume after 2.0 s (CLM-012, CLM-014). Defaults, not tuned values.
- Hosted turn detection: OpenAI Realtime `server_vad` / `semantic_vad` (eagerness default `auto` = `medium`) and Gemini Live automatic activity detection (on by default, HIGH start/end sensitivity); no documented numeric silence defaults, so set and measure (CLM-031, CLM-032).
- User mute during tool calls vs barge-in with cancel (CLM-013; **H**, CLM-029).

**FRONTIER / NEWER WORK** (2025–2026; author-reported, scoped to the authors' data and systems):

- Turn-taking and full-duplex evaluation: [Talking Turns](https://arxiv.org/abs/2503.01174) (Arora et al., 2025); [Full-Duplex-Bench](https://arxiv.org/abs/2503.04721) (Lin et al., 2025); [v1.5](https://arxiv.org/abs/2507.23159) overlap handling; [v2](https://arxiv.org/abs/2510.07838) multi-turn with an automated examiner (CLM-019).
- Tool use under disfluency: [Full-Duplex-Bench-v3](https://arxiv.org/abs/2604.04847) (Lin et al., April 2026) — latency definitions, pre-emptive calls, self-correction failures (CLM-015, CLM-016). Changes Lesson 13.5's default: side-effecting tools wait for a confirmed turn.
- End-of-turn signals: [Less can be More](https://arxiv.org/abs/2609.11066) (Sharon et al., September 2026) (CLM-017); [Speculative End-Turn Detector](https://arxiv.org/abs/2503.23439) (Ok et al., 2025) (CLM-018).
- Full-duplex control around cascades: [FireRedChat](https://arxiv.org/abs/2509.06502) (Chen et al., 2025), personalized VAD against false barge-in (CLM-018).
- Audio-channel security: [Now You Hear Me](https://arxiv.org/abs/2601.23255) (Yu et al., 2026); [audio injection study](https://arxiv.org/abs/2505.19598) (Hou et al., 2025); [Aegis](https://arxiv.org/abs/2602.07379) (Li et al., 2026) (CLM-021).
- Other full-duplex / omni models, title-level only: [SyncLLM](https://arxiv.org/abs/2409.15594), [LSLM](https://arxiv.org/abs/2408.02622), [Freeze-Omni](https://arxiv.org/abs/2411.00774), [LLaMA-Omni](https://arxiv.org/abs/2409.06666), [Mini-Omni](https://arxiv.org/abs/2408.16725), [Mini-Omni2](https://arxiv.org/abs/2410.11190), [Qwen2.5-Omni](https://arxiv.org/abs/2503.20215), [dGSLM](https://arxiv.org/abs/2203.16502) (CLM-020).
- TODO_VERIFY (CLM-030): two items remain unread: the Stivers et al. per-language means other than Japanese and Danish (Fig. 2 / supplementary table); and numeric defaults for OpenAI Realtime `server_vad` (`threshold`, `prefix_padding_ms`, `silence_duration_ms`) and any idle timeout, which the VAD guide does not state (the API reference was not checked). Nothing in this module depends on them; set those parameters explicitly and measure.

**LEGACY / INSUFFICIENT:** a single fixed silence timeout chosen by feel; per-stage averages reported as turn latency; history that stores generated rather than heard text; barge-in that stops playback but not generation; side-effecting tools on eager end of turn; red-teaming voice agents only with text.

**PRODUCTION SOURCE TRACE** (static reading 2026-11-30, Moshi attention cache 2026-12-01; nothing executed)

- `snakers4/silero-vad@446da2ad95fc90d67a3b12e12ea3f5410b9b3ec4`, `src/silero_vad/utils_vad.py` (CLM-011): `get_speech_timestamps` defaults `threshold=0.5`, `min_speech_duration_ms=250`, `min_silence_duration_ms=100`, `speech_pad_ms=30`, `neg_threshold=max(threshold-0.15, 0.01)`; the body sets `window_size_samples = 512 if sampling_rate == 16000 else 256`, overriding the parameter. `VADIterator.__init__` has no `min_speech_duration_ms`.
- `pipecat-ai/pipecat@19956554996ff26b3aeeb50213f24bdd399e66fd` (CLM-012, CLM-013): `src/pipecat/audio/vad/vad_analyzer.py` (`VADParams`, `VADAnalyzer._run_analyzer`), `src/pipecat/audio/vad/silero.py` (`SileroVADAnalyzer.num_frames_required`), `src/pipecat/turns/user_start/min_words_user_turn_start_strategy.py`, `src/pipecat/turns/speculation_gate.py` (`SpeculationGate`), `src/pipecat/turns/eager_end_of_turn_mixin.py`, `src/pipecat/services/llm_service.py` (`run_function_calls`), `src/pipecat/turns/user_mute/function_call_user_mute_strategy.py`.
- `livekit/agents@27770c39de73ea609797de6daad5f22b8cb66684` (CLM-014): `livekit-agents/livekit/agents/voice/turn.py` (`_ENDPOINTING_DEFAULTS`, `_STREAMING_ENDPOINTING_DEFAULTS`, `_INTERRUPTION_DEFAULTS`, `PreemptiveGenerationOptions`), `voice/endpointing.py` (`DynamicEndpointing.on_end_of_speech`), `utils/exp_filter.py` (`ExpFilter.apply`).
- `kyutai-labs/moshi@e6a55d2722a65870ef52a6c9f6ecfc0e90f38362` (CLM-010, CLM-033): `moshi/moshi/models/loaders.py`, `moshi/moshi/models/lm.py` (`LMGen.step`), `moshi/moshi/modules/transformer.py` (`StreamingMultiheadAttention._init_streaming_state`, `RingKVCache`; read 2026-12-01), `moshi/moshi/server.py` (`handle_chat`).
- Scope: these are reference implementations at one commit each; defaults change between releases.

### LAYER 2: ENGINEERING PRACTICE LAYER

## 06 Engineering Labs

All labs follow `PREDICT → BUILD → MEASURE → EXPLAIN → BREAK → IMPROVE → FALSIFY`.

### LAB A — Instrumented Cascaded Voice Loop

- **Hardware:** CPU (remote ASR/LLM/TTS endpoints acceptable).
- **Objective:** build an `asyncio` cascaded loop (VAD → streaming ASR → LLM → streaming TTS → playout) with every stage timestamped on one monotonic clock, and find the critical path.
- **Pre-Registered Hypothesis:** endpointing plus first-chunk wait exceed LLM TTFT in the p50 turn; the measured p95 turn exceeds the sum of stage p50s.
- **Independent Variables:** silence timeout $\tau$, first-chunk policy (sentence vs clause), LLM endpoint, TTS streaming on/off.
- **Dependent Variables:** per-turn waterfall, p50/p95 turn latency, stage shares, per-turn cut-off count.
- **Break & Falsify:** a long first sentence, a cold LLM endpoint, 150 ms added network delay.
- **Alignment:** Lessons 13.1 and 13.2.
- **Effort Estimate:** 3h.

### LAB B — Endpointing and VAD Debounce Sweep

- **Hardware:** CPU.
- **Objective:** measure your users' intra-turn pause distribution, then sweep VAD debounce and endpointer settings (fixed, LiveKit-style dynamic, a learned EoT model) and plot cut-off rate against $t_{\text{eot}}$.
- **Pre-Registered Hypothesis:** an acoustic/prosodic EoT model reaches a lower per-turn cut-off rate than a fixed timeout at equal median $t_{\text{eot}}$ on your traffic (**H**, CLM-028).
- **Independent Variables:** `confidence`, `start_secs`/`stop_secs`, $\tau$, dynamic $\alpha$, EoT feature set (acoustic, prosodic, text).
- **Dependent Variables:** pause survival curve, predicted vs measured $P_{\text{cut}}$, median and p95 $t_{\text{eot}}$, false alarms per utterance.
- **Break & Falsify:** hesitant speakers, 8 kHz telephony audio, filler-heavy speech, background TV.
- **Alignment:** Lessons 13.2 and 13.3.
- **Effort Estimate:** 3h.

### LAB C — Barge-In and Echo Stress Test

- **Hardware:** CPU plus a laptop speaker and mic.
- **Objective:** replay scripted conversations with interruptions, backchannels, and speaker echo; measure turn and state correctness.
- **Pre-Registered Hypothesis:** without AEC the false barge-in rate on speaker playback makes the agent unusable; with AEC and a controller-side minimum duration it falls near zero at a measurable cost in $L_{\text{stop}}$.
- **Independent Variables:** AEC on/off, minimum duration (0.2 vs 0.5 s), min-words guard, buffer flush, false-interruption resume.
- **Dependent Variables:** false barge-in rate, $L_{\text{stop}}$ by term, heard-text truncation error in words, orphaned LLM/TTS streams after cancel.
- **Break & Falsify:** coughs and door slams during agent speech, interruptions in the first 300 ms of a reply, two interruptions in a row, "mm-hm" backchannels.
- **Alignment:** Lesson 13.4 and Incident 13.1.
- **Effort Estimate:** 3h.

### LAB D — Tool Calls Under Disfluency and Speculation

- **Hardware:** CPU.
- **Objective:** run scripted self-corrections, false starts, and pauses through a tool-using agent with eager EoT; verify the speculation gate and the commit rule.
- **Pre-Registered Hypothesis:** with side-effecting tools only on confirmed turns, stale-argument commits fall to zero at a task-latency cost below 300 ms; muting the user during tool execution increases missed corrections (**H**, CLM-029).
- **Independent Variables:** eager EoT on/off, tool-call policy (pre-emptive, speculative-cancel, confirmed-only), user mute during tools, filler on/off.
- **Dependent Variables:** first-response and task-completion latency, tool-call latency (including negative), stale commits, speculative audio played after withdrawal, $q$, $f$, wasted inferences.
- **Break & Falsify:** "Rome — no, Milan," a correction spoken during the tool call, a slow tool (1.2 s), a tool error.
- **Alignment:** Lessons 13.3 and 13.5.
- **Effort Estimate:** 3.5h.

### LAB E — Full-Duplex vs Cascade, and an Audio Red Team

- **Hardware:** COLAB-GPU optional for running Moshi; otherwise TRACE (source reading plus published demos) and CPU for the cascade.
- **Objective:** compare a full-duplex model and your cascade on the same scripted overlap, interruption, and correction set, then run an audio-injection red team against the cascade.
- **Pre-Registered Hypothesis:** the full-duplex model has lower first-response latency but more correction failures and no text checkpoint; injections at the start of the utterance succeed most often.
- **Independent Variables:** architecture, network path, injection position, guardrail layer (transcript vs output text).
- **Dependent Variables:** first-response latency on one clock, overlap behavior (responsive vs floor-holding), correction Pass@1, attack successes with upper bounds.
- **Break & Falsify:** simultaneous speech, background speech from another person, narrative-style injections, an echo of the agent's own voice; a call longer than 240 s that asks about a detail given in the first minute (predict from CLM-033: the full-duplex model loses it, the cascade keeps it in text history).
- **Alignment:** Lessons 13.6 and 13.7.
- **Effort Estimate:** 3.5h.

**Runnable arithmetic check (CPU, synthetic; not a quality experiment):**
```python
import math
budget = [500, 100, 350, 8 / 40 * 1000, 150, 2 * 40, 60]
assert math.isclose(sum(budget), 1_440) and round(500 / 1440, 3) == 0.347
improved = [250, 100, 350, 4 / 40 * 1000, 150, 80, 60]
assert math.isclose(sum(improved), 1_090) and round(1090 / 230, 1) == 4.7
assert round(1090 / 208, 1) == 5.2 and round(1090 / 100, 1) == 10.9 and (208 - 7, 469 - 208) == (201, 261)
queued = [250, 100, 700, 100, 150, 80, 60]
assert sum(queued) == 1_440 and round(700 / 1440, 3) == 0.486
pauses = [120, 180, 250, 300, 340, 420, 480, 610, 750, 900]
p = lambda tau: sum(x >= tau for x in pauses) / len(pauses)
cut = lambda tau, n: 1 - (1 - p(tau)) ** n
assert p(500) == 0.3 and math.isclose(cut(500, 2), 0.51)
assert p(800) == 0.1 and math.isclose(cut(800, 2), 0.19)
assert p(650) == 0.2 and math.isclose(cut(650, 2), 0.36)
assert round(1 - 0.98 ** 10, 3) == 0.183
assert 512 / 16000 == 256 / 8000 == 0.032 and math.isclose(0.5 - 0.15, 0.35)
assert round(0.2 / 0.032) == 6 and math.isclose(6 * 0.032, 0.192)
assert math.ceil(150 / 32) == 5 < 6
d = 0.5
for x in [1.2, 1.2, 1.2]:
    d = min(max(0.9 * d + 0.1 * x, 0.5), 3.0)
assert math.isclose(d, 0.6897, abs_tol=1e-4)
assert 4.0 > 3.0
assert math.isclose(0.8 * 300, 240) and math.isclose(0.8 * 0.75 * 300, 180)
assert math.isclose(1000 * (0.2 + 0.8 * 0.25), 400)
assert math.isclose(0.6 * 0.75 * 300, 135) and math.isclose(1000 * (0.4 + 0.6 * 0.25), 550)
ends = [1.05, 1.30, 1.62, 1.90, 2.25, 2.60, 3.05, 3.35, 3.70]
heard = lambda t: sum(e <= t for e in ends)
assert heard(3.2) == 7 and heard(3.6) == 8 and heard(2.0) == 4
assert math.floor(40 / 12 * 3.2) == 10
assert 200 + 60 + 0 == 260 and 200 + 60 + 400 == 660 and 500 + 60 + 0 == 560
assert 250 + 100 + 350 + 400 + 300 + 100 + 150 + 80 + 60 == 1_790
assert 250 + 100 + 80 + 60 == 490
assert 1790 - 400 + 1200 == 2_590 and round(1200 / 2590, 3) == 0.463
assert 1000 / 12.5 == 80 and 12.5 * 8 == 100
assert 12.5 * 8 * math.log2(2048) == 1_100
assert 2 * 100 * 60 == 12_000 and 17 * 12.5 == 212.5
assert 3000 / 12.5 == 240 and 160 / 80 == 2
delays = [0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1]
assert len(delays) == 17 and sum(delays) == 14
assert 80 + 1 * 80 == 160 and 80 + 2 * 80 == 240
assert round(1000 / 75, 1) == 13.3 and 75 * 8 == 600
assert round(10249 / (10249 + 133), 3) == 0.987
assert round(1 - 0.05 ** (1 / 100), 4) == 0.0295
assert math.ceil(math.log(0.05) / math.log(0.99)) == 299
assert round(8.78 / 10.12, 3) == 0.868 and round(10.12 / 4.25, 1) == 2.4
assert round(853 / 5000, 3) == 0.171
```

## 07 Break / Incident Scenarios

### Incident 13.1 — Kiosk Agent Interrupts Itself and Books the Wrong Slot

**Incident Symptoms:**
A booking agent that tested well on headsets is deployed to speakerphone kiosks with a new build that enables eager end of turn. Users report that the agent stops mid-sentence, sometimes answers questions nobody asked, and occasionally books the time the user corrected away from ("three — no, four o'clock"). p95 turn latency rises from 1.3 s to 1.9 s. ASR WER on logged user audio looks normal.

**Diagnostic Protocol (Task):**
1. **Form Competing Hypotheses:** no AEC or a missing reference signal on the kiosk path; VAD too sensitive for the room; background speech from other people; endpointer or debounce settings changed in the build; speculative responses released for withdrawn guesses; side-effecting tools run on eager EoT; user muted during tool calls so the correction was dropped; slower LLM or network at the site; history corrupted by untruncated interruptions.
2. **Identify Missing Evidence:** raw mic and reference audio around each self-interruption; VAD state transitions; endpoint, eager-EoT, release/withdraw events; tool-call timestamps relative to user end-of-speech and to the correction; mute windows; client-reported $t_{\text{played}}$; per-stage waterfalls; the build's VAD, endpointing, interruption, and speculation settings.
3. **Design Discriminating Measurements:** play agent audio in the kiosk room with no user; count barge-ins with AEC on and off. For each wrong booking, check whether the tool call had negative latency (pre-emptive), came from a speculative inference, or fell inside a mute window. Replay the same audio with eager EoT off.
4. **Rank Explanations:** self-interruptions aligned with agent playback that vanish with AEC point to echo; a latency rise inside $t_{\text{eot}}$ points to the endpointer reacting to room noise; wrong bookings with tool calls before the correction point to the commit rule being violated, and those inside mute windows point to user mute.
5. **Intervene:** enable AEC with the correct reference; add a controller-side minimum duration for kiosks; re-tune $\tau$ from kiosk pause data; enforce confirmed-only side-effecting tools; allow barge-in to cancel an in-flight tool when safe.
6. **Remeasure:** false barge-in rate, cut-off rate, p95 turn latency by stage, stale commits on a self-correction replay set, and truncation error.

### LAYER 3: MASTERY / ASSESSMENT LAYER

## 08 Mastery Assessment

### Enterprise Transfer Problem — Phone Booking Agent with Tools

Design a telephone voice agent (8 kHz) that books appointments, calls a calendar tool up to twice per conversation, must log a text record of everything it says, and targets a p95 turn latency the team can defend.

**Required Deliverables:**
1. a turn latency budget by stage with assumptions, critical path, and where tool calls enter (first-response and task-completion);
2. an endpointing policy from measured pause data, including VAD debounce settings, predicted and measured cut-off rates;
3. a speculation policy with measured $q$, $f$, $\Delta$, expected saving, and wasted inferences;
4. the turn-taking state machine with every cancellation point marked;
5. barge-in design with $L_{\text{stop}}$ by term and heard-text truncation verified against recordings;
6. a tool-call commit rule tested on self-corrections, with a mute-vs-cancel decision;
7. a cascaded-versus-full-duplex decision with comparable evidence and author-reported figures labeled;
8. an audio-channel red-team report with upper bounds;
9. pinned source trace of the framework you use, and the Incident 13.1 diagnosis.

## 09 Required Evidence & Rubric

### Required Artifact: Voice Turn Trace and Design Note

Submit per-turn waterfalls, the pause survival curve and chosen settings, speculation logs, the state machine, barge-in measurements, the truncation audit, tool-call/correction logs, the red-team table, and the design decision.

### Rubric Dimensions

- **Latency reasoning:** *Insufficient* reports model latency only. *Competent* measures the full turn on one clock. *Strong* separates first-response from task completion and predicts each change before measuring it.
- **Turn control:** *Insufficient* uses a fixed timeout by feel. *Competent* tunes from measured pauses. *Strong* combines debounce, endpointer, and learned EoT and measures cut-off and false barge-in together.
- **Action correctness:** *Insufficient* runs tools whenever the model asks. *Competent* gates side-effecting tools on confirmed turns. *Strong* proves zero stale commits on a correction set and quantifies the latency cost.
- **State correctness:** *Insufficient* stores generated text. *Competent* truncates on interruption. *Strong* verifies truncation against recordings and proves no orphaned generation.
- **Architecture and safety:** *Insufficient* picks the lowest published latency. *Competent* lists control and observability trade-offs and runs a red team. *Strong* states the measurement that would reverse the decision and reports attack rates with bounds.

## 10 Capability Traceability Matrix

| Capability | Taught | Practiced | Assessed | Evidence (artifact reviewers open) |
|---|---|---|---|---|
| Turn latency budget and critical path | 13.1 | 13.1 Guided Practice; LAB A | Deliverable 1; Incident 13.1 step 4 | Per-turn waterfalls with p50/p95 and stage shares |
| Endpointing, VAD debounce, framework defaults | 13.2 | 13.2 Guided Practice; LAB B | Deliverables 2, 9 | Pause survival curve, settings, predicted vs measured cut-off |
| Learned EoT and speculation gate | 13.3 | 13.3 Guided Practice; LAB B, LAB D | Deliverable 3; Incident 13.1 step 3 | Eager-event log with $q$, $f$, $\Delta$, zero released withdrawals |
| Barge-in, echo, heard-text truncation | 13.4 | 13.4 Guided Practice; LAB C | Deliverables 4, 5; Incident 13.1 steps 3, 5 | $L_{\text{stop}}$ by term, false barge-in rate, truncation audit |
| Tool calls in the turn | 13.5 | 13.5 Guided Practice; LAB D | Deliverable 6; Incident 13.1 step 4 | Correction set with tool timestamps and stale-commit count |
| Full-duplex vs cascade | 13.6 | 13.6 Guided Practice; LAB E | Deliverable 7 | Comparison table with labeled sources and reversal condition |
| Audio-channel safety | 13.7 | 13.7 Guided Practice; LAB E | Deliverable 8 | Red-team table with per-position successes and upper bounds |

## 11 Exit Criteria & Module Wrap-Up

### Exit Criteria

A learner passes when they can measure turn latency end to end and attribute it to the critical path; set endpointing from data and predict a framework's effective wait from its source; justify speculative start from measured confirmation rates; implement barge-in with measured stop latency and verified history truncation; keep side-effecting tools off unconfirmed turns; defend a cascaded or full-duplex design with comparable evidence; and report audio-channel attacks with honest bounds.

### Module Wrap-Up (Final Mental Model Reconstruction)

A voice agent is a real-time controller wrapped around models. Measure the turn from the user's last sound to the agent's first sound and to the answer; treat every state transition as a place where work must be cancelled; let only confirmed turns cause side effects; and keep history equal to what the user heard. A full-duplex model moves these decisions inside the network but does not remove the need to measure them.

### Cost & Telemetry Hook

- [Lesson 22.1](../../advanced-ai-engineering/22-ai-economics/README.md): cost per conversation minute includes ASR, LLM, TTS, and wasted work — withdrawn speculations and cancelled generations (Lesson 13.3's $(1-q)+qf$).
- [Lesson 23.1](../../advanced-ai-engineering/23-observability-reliability/README.md): emit per-turn stage timestamps, VAD and turn-state transitions, eager/release/withdraw events, tool-call timing relative to user end-of-speech, barge-in events, and $t_{\text{played}}$; alert on p95 turn latency, false barge-in rate, and stale commits, not on per-stage means.

## 12 Competency Targets

```yaml
competency:
  sfia: 5
  bloom: Analyze -> Evaluate
  solo: Relational
  dreyfus: Competent
```
