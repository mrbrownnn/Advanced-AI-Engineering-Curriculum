# Speech Module 06 — Encoder-Decoder ASR (Whisper-Style AED)

## 00 Why This Module Exists

An attention encoder-decoder (AED) ASR model does not align frames to tokens. It reads a fixed audio window, then writes text one token at a time while it attends to any part of that window.
- That freedom lets it model language well, so it writes fluent text.
- The same freedom lets it repeat itself, skip words, or write text the audio does not contain.
- Whisper adds one more choice: task, language, timestamps, voice activity, and context are all tokens in the decoder prompt.
- As a result, most production Whisper incidents are prompt, window, or decoding-rule problems, not acoustic-model problems.

```mermaid
flowchart LR
    A["audio 16 kHz"] --> M["log-mel window<br/>30 s = 3000 frames"] --> E["encoder<br/>1500 positions"]
    P["prefix tokens<br/>prev text, SOT, lang, task"] --> D["autoregressive decoder<br/>cross-attention"]
    E --> D --> T["text + timestamp tokens"] --> S["seek / guards<br/>next window"]
    S --> M
```
- Legend: SOT: `<|startoftranscript|>`; seek: start of the next 30 s window, in mel frames.

This module covers one knowledge type: how a Whisper-style AED turns one 30 s window into tokens, and how a long-form loop turns many windows into a transcript.
- Log-mel features and extractor parity belong to Speech Module 02.
- CTC, RNN-T/TDT, beam search with LM fusion, and CTC word timestamps belong to Speech Module 05.
- VAD models and diarization belong to Speech Module 07.
- Streaming policies (LocalAgreement, SimulStreaming) belong to Speech Module 11.
- WER normalization and confidence intervals belong to Speech Module 12.

**Research cutoff:** 2026-11-29.
- Code read statically (nothing executed) at pinned commits: `openai/whisper` `86098128c0b4f24f0e2aa2994de830614b474227`, `huggingface/transformers` `518453161921c2e908a64913949dbaaafba64e3e`, `SYSTRAN/faster-whisper` `6cb639e70786aea42b9233006ae60eaf07190bdb`, `m-bain/whisperx` `8d8e43bf3698dd1df4b011c0f1a8dd1d468ae365`. The local copies were hash-checked against the GitHub contents API on 2026-11-30.
- Whisper paper text read: §2.1–2.3, §3.6 with Table 5, §4.5 with Table 7, §6.
- Frontier papers in §05 were read at abstract level; their numbers are author-reported.
- Verification pass 2026-12-02: official `.pt` checkpoint dims (CLM-030), issue-tracker state (CLM-031), and paper venues re-checked; no open verification items remain.

**Module Orientation**

- **Engineering problem:** run Whisper-style ASR on short clips and hour-long files so that missing, invented, repeated, mistimed, or wrong-language text is detected and attributed to a cause.
- **What you will do:**
  - derive window, position, timestamp, and token-id arithmetic by hand;
  - build and read decoder prompts;
  - trace `transcribe()` seek and guard decisions at a pinned commit;
  - measure hallucination suppression and speech deletion together;
  - compare runtimes whose parameters share names but not meanings;
  - check word timestamps at a tight tolerance.
- **Environment:** Python 3.10+, PyTorch, `openai-whisper`, `faster-whisper`, `transformers`, CPU or one small GPU. A clip set with clean speech, long silences, room tone, music, code-switched speech, and reference transcripts with word times.
- **Evidence rule:** separate source observations (**O**), derivations (**D**), and hypotheses that need measurement (**H**).
- **If You Only Have One Week**: Lessons 6.2, 6.5, and 6.6. They cover the prompt format, the long-form seek loop, and the guards behind most Whisper incidents.

## 01 Baseline Assumptions

- Speech Module 02: log-mel frames, 25 ms window, 10 ms hop.
- Speech Module 05: CTC alignment, conditional independence, beam search.
- Core [Module 01](../../advanced-ai-engineering/01-foundation-model-internals/README.md): autoregressive decoding, softmax, attention, KV cache.
- Core [Module 07](../../advanced-ai-engineering/07-model-behavior-uncertainty/README.md): log-probability as a weak confidence signal.
- Mathematical prerequisites: logarithms, softmax, log-sum-exp, dynamic programming.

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

Lesson instruction totals 360m; guided practice totals 210m. LABs A–E total 18h.

The learner must be able to derive Whisper's window and token arithmetic, build and audit prompts, explain language detection and timestamp constraints, trace the long-form loop at a pinned commit, predict which hallucinations each guard misses, and defend a mitigation with suppression and deletion measured together.

### LAYER 1: KNOWLEDGE / INSTRUCTIONAL LAYER

## 03 Knowledge Map

```mermaid
flowchart TD
    W["<b>Window</b><br/>30 s, 3000 frames, 1500 positions"]
    TOK["<b>Token space</b><br/>BPE + 1608 specials"]
    LID["language ID<br/>masked softmax, first window"]
    TS["timestamp rules<br/>pairs, monotone, initial 0-1 s"]
    WT["word times<br/>cross-attn heads + DTW"]
    LF["<b>Long-form loop</b><br/>seek, prompt, guards"]
    H["<b>Failures</b><br/>hallucination, loops, drift"]
    MIT["mitigation scored on<br/>suppression and deletion"]

    W --> TOK
    TOK --> LID --> LF
    TOK --> TS --> LF
    TS --> WT
    LF --> H --> MIT
```
- Legend: BPE: byte-pair encoding; DTW: dynamic time warping.

Keep three layers separate when a transcript is wrong:

1. **Window:** what audio the encoder saw (padding, seek position, VAD cut).
2. **Prompt and decoding:** which tokens were allowed or forced (language, task, timestamps, previous text, temperature).
3. **Loop control:** which windows were kept, retried, or skipped (guards, seek).

## 04 Lessons

### Lesson 6.1 — The AED Contract: 30 s Window, Conv Stem, and Cross-Attention

**Engineering Question:**
What does the model actually see for a 5 s clip and for a 60 min file, and what does that cost?

**Concepts & Definitions:**

- **Attention encoder-decoder (AED):** an encoder turns audio frames into hidden states; a decoder predicts each output token from all previous tokens and, through cross-attention, from all encoder states.
  - Listen, Attend and Spell introduced this for ASR. Its decoder makes no independence assumption between output characters, which it names as its key improvement over CTC (**O**, CLM-005).
- **Alignment freedom:** nothing forces the decoder to move left to right through the audio. Kim et al. report that pure attention models are "too flexible" to find proper alignments in noise and on long inputs, and add a CTC loss as a left-to-right constraint (**O**, CLM-005).
- **Whisper front end:** 16 kHz audio, 80-channel log-mel, 25 ms windows, 10 ms stride. Two width-3 convolutions follow, the second with stride 2. Then a Transformer encoder and decoder of equal width and depth (**O**, CLM-001).
  - large-v3 uses 128 mel bins, and its official config also reports `max_source_positions=1500` (**O**, CLM-008).
  - The dims stored in the official `.pt` files agree: `n_mels` is 80 for tiny and 128 for large-v3 and large-v3-turbo, and `n_audio_ctx` is 1,500 for all three (**O**, CLM-030).
- **Fixed window:** the reference code pads or trims every window to exactly 30 s (`pad_or_trim`, `N_SAMPLES=480000`) (**O**, CLM-002).
- **Encoder position:** one output step of the conv stem; 20 ms of audio.

Model sizes from paper Table 1 (**O**, CLM-001):

| model | layers | width | heads | parameters |
|---|---|---|---|---|
| Tiny | 4 | 384 | 6 | 39M |
| Base | 6 | 512 | 8 | 74M |
| Small | 12 | 768 | 12 | 244M |
| Medium | 24 | 1024 | 16 | 769M |
| Large | 32 | 1280 | 20 | 1550M |

**Mechanism Explanation:**

The decoder factorizes the transcript probability token by token:

$$
P(y \mid x) = \prod_{u=1}^{U} P\left(y_u \mid y_{<u},\, \mathrm{Enc}(x)\right)
$$

where:

- $x$ is one 30 s log-mel window and $\mathrm{Enc}(x)$ is its 1,500 encoder states;
- $y=(y_1,\dots,y_U)$ is the output token sequence, including timestamp tokens and the final end-of-text;
- $y_{<u}$ is the prefix (prompt tokens plus tokens already generated).

*Step-by-step reading.*

1. Each factor conditions on the full encoder output, so token $u$ can attend to any 20 ms position. Nothing stops it from attending to the same region twice (repetition) or never (skipped words).
2. Each factor also conditions on $y_{<u}$, so the decoder is a language model. With little acoustic evidence, the prefix dominates and the output can be fluent but unsupported.
3. CTC (Speech Module 05) instead emits one label or blank per frame, independently given the encoder. It cannot invent a sentence with no frames to carry it, but it also cannot use long text context.

Training explains why the decoder writes so fluently. Whisper trained on 680,000 h of weakly supervised audio: 117,000 h in 96 other languages and 125,000 h of X→English translation. Audio was cut into 30 s segments, and no-speech segments were kept with sub-sampled probability as voice-activity training data (**O**, CLM-004).

**Quantitative Model / Derivation:**

$$
N_{\text{frames}} = \frac{W \cdot f_s}{h}, \qquad N_{\text{pos}} = \frac{N_{\text{frames}}}{s}, \qquad \delta = \frac{W}{N_{\text{pos}}}
$$

where:

- $W$ is the window length in seconds (30);
- $f_s$ is the sample rate (16,000 Hz) and $h$ is the hop in samples (160, i.e. 10 ms);
- $s$ is the total stride of the conv stem (2);
- $N_{\text{frames}}$ is the number of mel frames and $N_{\text{pos}}$ is the number of encoder positions;
- $\delta$ is the time covered by one encoder position in seconds.

*Step-by-step.*

1. $30 \times 16{,}000 = 480{,}000$ samples, matching `N_SAMPLES` (**O**, CLM-002).
2. $480{,}000 / 160 = 3{,}000$ frames (`N_FRAMES`).
3. $3{,}000 / 2 = 1{,}500$ positions, so $\delta = 30/1{,}500 = 0.02$ s, and `TOKENS_PER_SECOND = 50` (**D**, CLM-003).
4. The encoder runs over all 1,500 positions whatever the clip length. For a clip of $d$ seconds, the padding fraction is $1 - d/W$.

**Break cases:**
- a 2 s voice command pays for a 30 s encoder pass;
- features computed at 8 kHz, or with 80 bins for a 128-bin checkpoint, fail silently or crash;
- a clip of exactly 30.01 s needs two windows;
- padding at the end of a short clip is silence, and silence is where the decoder invents text (Lesson 6.7).

**Worked Example (synthetic clip lengths):**
*Input.* A 5 s voice command and a 60 min meeting.

*Steps.*
- 5 s clip: $5/0.02 = 250$ real positions out of 1,500, so $1 - 250/1{,}500 = 83.3\%$ of encoder positions are padding (**D**, CLM-003).
- 60 min file: $3{,}600/30 = 120$ windows is the minimum for sequential decoding.
- If each window advances only to its last complete timestamp, say 27.34 s on average, then $\lceil 3{,}600/27.34 \rceil = \lceil 131.68 \rceil = 132$ windows, 10% more encoder passes than the minimum (**D**, CLM-003).

*Result.* Short clips waste encoder compute on padding; long files pay for overlap re-decoding.

*Interpretation and limits.* Decoder cost depends on how many tokens each window emits, so a window full of hallucinated text costs more than a silent one. Measure tokens per window, not only windows.

**Knowledge Check:** Why can an AED produce a fluent sentence over 10 s of silence while a CTC model with the same encoder usually produces blanks?

**Guided Practice:** (a) Compute the padding fraction and real-position count for a 12.6 s clip. (b) Load two checkpoints (one 80-bin, one 128-bin), print `model.dims`, and confirm the feature extractor bin count matches each.

**Feedback Contract:**
- *Expected Evidence*: (a) $12.6/0.02 = 630$ real positions; padding $1 - 630/1{,}500 = 0.58$. (b) A table of `n_mels`, `n_audio_ctx`, `n_text_ctx`, `n_vocab` per checkpoint, with the feature shape used for each: tiny gives (80, 1500, 448, 51865) and large-v3 or large-v3-turbo gives (128, 1500, 448, 51866) (CLM-030).
- *Common Failure*: Reusing cached 80-bin features for a 128-bin checkpoint, or assuming short clips are cheap.
- *Diagnostic Hint*: Print the mel tensor shape just before the encoder: it must be `(n_mels, 3000)`.
- *Concept to Revisit*: Fixed window; encoder position.

**Learning Outcome:** Derive the window geometry and its cost for any clip length, and explain why an AED can write text that no frame supports.

*(Effort: 45m instruction, 25m practice)*

### Lesson 6.2 — Tokenizer and the Special-Token Prefix

**Engineering Question:**
Which token ids make the decoder transcribe English with timestamps, and which of those ids change when the checkpoint changes?

**Concepts & Definitions:**

- **Byte-level BPE:** the multilingual tokenizer file has 50,257 ranks at the pinned commit (**O**, CLM-006).
- **Special tokens:** appended after the BPE ranks, in this order (**O**, CLM-006):
  1. `<|endoftext|>` (eot);
  2. `<|startoftranscript|>` (sot);
  3. language tokens, `num_languages` of them, taken in order from a 100-entry `LANGUAGES` dict that starts with `en`;
  4. `<|translate|>`, `<|transcribe|>`, `<|startoflm|>`, `<|startofprev|>`, `<|nospeech|>`, `<|notimestamps|>`;
  5. 1,501 timestamp tokens `<|0.00|>` … `<|30.00|>`.
- **Prefix (sot sequence):** `<|startoftranscript|>`, language, task, and optionally `<|notimestamps|>`. The paper defines the same order and adds that the model predicts `<|nospeech|>` when there is no speech (**O**, CLM-011).
- **Prompt:** previous text placed before the prefix, introduced by `<|startofprev|>`.
- **`timestamp_begin`:** the id of `<|0.00|>`. `Tokenizer.decode` drops every id at or above it, so timestamps never appear in decoded text (**O**, CLM-006).

**Mechanism Explanation:**

`DecodingTask` builds the initial tokens as `[sot_prev] + prompt[-(n_ctx//2 - 1):] + sot_sequence` (**O**, CLM-009). During sampling it suppresses the task tokens, `sot`, `sot_prev`, `sot_lm`, and `<|nospeech|>`, so these can never be generated. It reads `<|nospeech|>` only once, as a probability at the SOT position on the first step (**O**, CLM-009).

```mermaid
sequenceDiagram
    participant P as "Prompt"
    participant D as "Decoder"
    participant F as "Logit filters"
    P->>D: "startofprev, previous text, SOT, en, transcribe"
    D->>D: "step 0: read P(nospeech) at SOT position"
    loop "until EOT or n_ctx"
        D->>F: "logits for next token"
        F->>D: "masked logits (timestamps, suppressed ids)"
    end
```
- Legend: EOT: end of text; n_ctx: decoder context length (`n_text_ctx`, 448 in the official configs and `.pt` checkpoints).

**Quantitative Model / Derivation:**

$$
S = 2 + L + 6 + 1501, \qquad \text{id}(\ell_k) = \text{sot} + 1 + k, \qquad \text{id}(t) = \text{timestamp\_begin} + \frac{t}{0.02}
$$

where:

- $S$ is the number of special tokens;
- $L$ is the number of language tokens in the checkpoint (99 or 100);
- $k$ is the 0-based index of a language in `LANGUAGES` (`en` is 0);
- $t$ is a timestamp in seconds, a multiple of 0.02 between 0 and 30.

*Step-by-step for $L = 99$ (**D**, CLM-007).*

1. The BPE ranks take ids 0–50,256, so eot $= 50{,}257$ and sot $= 50{,}258$.
2. Languages take $50{,}259$ to $50{,}357$; `<|en|>` $= 50{,}259$.
3. `<|translate|>` $= 50{,}358$, `<|transcribe|>` $= 50{,}359$, `<|startoflm|>` $= 50{,}360$, `<|startofprev|>` $= 50{,}361$, `<|nospeech|>` $= 50{,}362$, `<|notimestamps|>` $= 50{,}363$.
4. `timestamp_begin` $= 50{,}364$; `<|30.00|>` $= 50{,}364 + 1{,}500 = 51{,}864$.
5. $S = 2 + 99 + 6 + 1{,}501 = 1{,}608$ and the vocabulary is $50{,}257 + 1{,}608 = 51{,}865$.

With $L = 100$ every id after the language block moves up by one: `timestamp_begin` $= 50{,}365$ and the vocabulary is $51{,}866$ (**D**, CLM-007). The official configs agree: large-v2 has `vocab_size` 51,865 and large-v3 has 51,866 (**O**, CLM-008). So do the `.pt` dims: `n_vocab` is 51,865 for tiny and 51,866 for large-v3 and large-v3-turbo (**O**, CLM-030).

*Context budget.* With `n_text_ctx` $= 448$ (Hugging Face configs and openai `.pt` dims, **O**, CLM-008, CLM-030):
- the prompt keeps at most $448/2 - 1 = 223$ previous tokens;
- `sample_len` is $448/2 = 224$;
- a full prompt makes the prefix $1 + 223 + 3 = 227$ tokens, and the loop stops when tokens exceed 448, i.e. after $448 - 227 + 1 = 222$ sampled tokens (**D**, CLM-007).

**Break cases:**
- code that hard-codes `50364` as the first timestamp works on v2 and mislabels every timestamp on v3;
- a prompt in the wrong language biases the language and spelling of the next window;
- passing `<|notimestamps|>` disables the timestamps that long-form seek needs (Lesson 6.5);
- a long `initial_prompt` uses up prompt budget that previous text would otherwise use.

**Worked Example (prefix and timestamp ids, $L = 99$):**
*Input.* A 12.6 s English clip, transcription with timestamps, no prompt.

*Steps.*
- Prefix ids: `[50258, 50259, 50359]` (sot, `<|en|>`, `<|transcribe|>`).
- Output: `<|0.00|> Turn left at the bridge. <|2.48|>` then eot.
- `<|2.48|>` is index $2.48/0.02 = 124$, id $50{,}364 + 124 = 50{,}488$, encoder position 124, mel frame 248.
- `decode()` keeps only ids below 50,364, so the text is "Turn left at the bridge."

*Result.* Task, language, and timestamp behavior are set entirely by prefix ids; there is no separate translation or VAD model.

*Interpretation and limits.* On a 100-language checkpoint the same timestamp is id 50,489. Always get ids from the tokenizer object of the loaded checkpoint.

**Knowledge Check:** Why is `<|nospeech|>` suppressed during sampling but still read on the first step?

**Guided Practice:** (a) For $L = 100$, give the ids of `<|transcribe|>`, `<|notimestamps|>`, and `<|2.48|>`. (b) Print `tokenizer.sot_sequence_including_notimestamps` and `timestamp_begin` for one v2 and one v3 checkpoint.

**Feedback Contract:**
- *Expected Evidence*: (a) 50,360, 50,364, and $50{,}365 + 124 = 50{,}489$. (b) Two printed tuples that differ by one in every id after the language block.
- *Common Failure*: Copying token ids from a blog post written for another checkpoint.
- *Diagnostic Hint*: Assert `tokenizer.decode([tokenizer.timestamp_begin]) == ""` and that `tokenizer.timestamp_begin - tokenizer.sot` equals $1 + L + 6$ for the loaded checkpoint.
- *Concept to Revisit*: Special-token order; prompt budget.

**Learning Outcome:** Build and parse Whisper prompts by id for any checkpoint and explain the context budget.

*(Effort: 50m instruction, 30m practice)*

### Lesson 6.3 — Language Identification as a Masked First Step

**Engineering Question:**
How does Whisper choose a language, and why can one choice break a whole file?

**Concepts & Definitions:**

- **Language ID in Whisper:** the token predicted right after `<|startoftranscript|>`. Language targets came from a VoxLingua107 model, and there are 99 language tokens in the paper (**O**, CLM-011).
- **`detect_language`:** one decoder step from SOT. Every non-language logit is masked to $-\infty$; the argmax is the language and a softmax over the masked logits gives per-language probabilities (**O**, CLM-010).
- **Detect-once:** when no language is given, `transcribe()` runs `detect_language` on the first 30 s only (`pad_or_trim(mel)`), then reuses that language for every later window (**O**, CLM-010).
- **Accuracy:** zero-shot Whisper reaches 64.5% on Fleurs language ID, against 71.4% (w2v-bert-51) and 77.7% (mSLAM-CTC) for supervised models. The paper notes 20 Fleurs languages had no Whisper training data (**O**, CLM-011).

**Mechanism Explanation:**

$$
p(\ell_k \mid x) = \frac{\exp(z_k)}{\sum_{j \in \mathcal{L}} \exp(z_j)}
$$

where:

- $z_k$ is the decoder logit of language token $\ell_k$ at the first step after SOT;
- $\mathcal{L}$ is the set of language tokens of the checkpoint;
- non-language tokens are excluded because their logits were set to $-\infty$, and $\exp(-\infty) = 0$.

*Step-by-step.*

1. The mask removes `<|nospeech|>` and text tokens from the competition, so a silent first window still returns some language with probabilities that sum to 1.
2. Renormalizing over $\mathcal{L}$ makes the probabilities look confident even when the model's total probability on language tokens was small.
3. The chosen id becomes position 2 of every later prefix (Lesson 6.2), so one early mistake changes the prompt of every window.

**Break cases:**
- a 40 s English introduction before a Spanish lecture;
- code-switching inside sentences;
- music or silence in the first 30 s;
- languages with little training data, or closely related languages.

**Worked Example (synthetic logits):**
*Input.* First-step language logits $z_{en} = 4.0$, $z_{de} = 3.0$, $z_{nl} = 2.5$; all others are much lower.

*Steps.*
- Subtract the maximum: $(0, -1, -1.5)$; exponentials $(1, 0.368, 0.223)$; sum $1.591$.
- Probabilities: en $0.629$, de $0.231$, nl $0.140$ (**D**, CLM-012).
- `transcribe()` sets `language="en"` and never re-checks it.

*Result.* If the rest of the file is Dutch, every window is decoded with `<|en|>` in the prefix (**D**, CLM-012).

*Interpretation and limits.* What the model writes under a wrong language token (English translation, transliteration, or deletion) depends on the checkpoint and must be measured.

**Knowledge Check:** Why does masking before the softmax make a silent first window look confidently English?

**Guided Practice:** (a) Recompute the probabilities if $z_{nl}$ rises to 4.0. (b) Build a file with 35 s of English followed by 3 min of another language; run with language auto-detected, then forced, then detected per window with your own loop.

**Feedback Contract:**
- *Expected Evidence*: (a) Exponentials $(1, 0.368, 1)$, sum $2.368$: en $0.422$, de $0.155$, nl $0.422$, a tie broken by argmax order. (b) A per-window table of detected language and WER for the three runs.
- *Common Failure*: Reporting overall WER without a language column per window.
- *Diagnostic Hint*: Log the detected language and its probability; check whether it came from the first window only.
- *Concept to Revisit*: Masked softmax; detect-once.

**Learning Outcome:** Explain and control Whisper language detection and design a per-window check for multilingual audio.

*(Effort: 35m instruction, 20m practice)*

### Lesson 6.4 — Timestamp Tokens, Constrained Decoding, and Word Times

**Engineering Question:**
Where do segment times and word times come from, and how wrong can they be before anything fails?

**Concepts & Definitions:**

- **Segment timestamps:** timestamp tokens the decoder writes between text, e.g. `<|0.00|> text <|2.48|>`. Times are relative to the window start and quantized to 20 ms (**O**, CLM-006).
- **`ApplyTimestampRules`:** a logit filter applied at every step of the reference decoder (**O**, CLM-013):
  - `<|notimestamps|>` is suppressed;
  - timestamps come in pairs, except directly before EOT;
  - timestamps may not decrease, and a segment must have nonzero length, a rule the code comments say exists "to prevent infinite looping";
  - at the first sampled position only timestamps are allowed, up to `max_initial_timestamp` (1.0 s by default);
  - if the summed probability of all timestamps beats the best single text token, text is masked.
- **Word timestamps:** not decoder output. `find_alignment` runs a second, teacher-forced pass, takes cross-attention weights from the checkpoint's `alignment_heads`, normalizes and median-filters them (`medfilt_width=7`), averages the heads, and runs DTW (**O**, CLM-014).
- **Alignment heads:** a per-checkpoint list of (layer, head) pairs whose cross-attention tracks the audio position of each token.

**Mechanism Explanation:**

*The timestamp-mass rule.* Let $\mathcal{T}$ be the set of timestamp ids and $\mathcal{V}$ the set of text ids:

$$
\text{mask text if}\quad \log \sum_{i \in \mathcal{T}} p_i \;>\; \max_{j \in \mathcal{V}} \log p_j
$$

where:

- $p_i$ is the probability of token $i$ after the earlier masks, from a log-softmax over the full vocabulary;
- the left side is the log-sum-exp of timestamp log-probabilities, i.e. the log of the total timestamp mass;
- the right side is the log-probability of the single most likely text token.

*Step-by-step.* Probability spread across many neighbouring timestamps (2.46, 2.48, 2.50 …) would otherwise lose to one text token at every step, and the segment would never close. Comparing total timestamp mass to the best single text token lets the decoder end a segment when it is unsure which exact 20 ms step to use.

*Word alignment by DTW.* For tokens $i$ and encoder positions $j$, with $x(i,j)$ the negated, normalized attention weight:

$$
C(i,j) = x(i,j) + \min\{C(i-1,j-1),\; C(i-1,j),\; C(i,j-1)\}, \qquad C(0,0)=0
$$

where:

- $C(i,j)$ is the cheapest cumulative cost of aligning the first $i$ tokens to the first $j$ positions;
- negating the weights turns "most attention" into "lowest cost";
- the three moves are diagonal (next token, next position), down (next token, same position), and right (same token, next position).

*Step-by-step.* Backtrace from the last cell; each time the token index changes, record the position $j$. Word start time is $j / 50$ s (`TOKENS_PER_SECOND`), so word times are quantized to 20 ms (**O**, CLM-014).

**Break cases:**
- a well-formed but wrong timestamp passes every rule;
- a first word before 1.0 s is fine, but speech starting at 1.5 s still gets an initial timestamp of at most 1.0 s;
- alignment heads defined for one checkpoint are used with a fine-tuned or distilled model;
- words in music or overlapping speech get plausible but wrong DTW times.

**Worked Example 1 (timestamp mass):**
*Input.* After earlier masks, three timestamp tokens have probabilities 0.15, 0.15, 0.10 and the best text token has 0.30.

*Steps.* $\log(0.15+0.15+0.10) = \log 0.40 = -0.916$; $\log 0.30 = -1.204$. Since $-0.916 > -1.204$, text is masked.

*Result.* The decoder writes a timestamp even though the single most likely token was text (0.30 > 0.15).

**Worked Example 2 (DTW on a 2-token, 4-position toy):**
*Input.* Attention of token 1 over four positions $(0.7, 0.6, 0.1, 0.0)$, token 2 $(0.1, 0.2, 0.8, 0.9)$. Normalizing each position across the two tokens gives $\pm 1$, so $x = -\text{norm}$ is token 1: $(-1,-1,+1,+1)$, token 2: $(+1,+1,-1,-1)$. The median filter is skipped on this 4-position toy.

*Steps.*
- Row 1: $C(1,1..4) = -1, -2, -1, 0$.
- Row 2: $C(2,1) = 1 + (-1) = 0$; $C(2,2) = 1 + \min(-1,-2,0) = -1$; $C(2,3) = -1 + \min(-2,-1,-1) = -3$; $C(2,4) = -1 + \min(-1,0,-3) = -4$.
- Backtrace path: (t1, p0), (t1, p1), (t2, p2), (t2, p3).
- Token 2 starts at position 2: $2/50 = 0.04$ s.

*Result.* The word boundary falls between positions 1 and 2, where attention switches.

*Interpretation and limits.* Real matrices are noisier and heads disagree, which is why the code averages several heads and median-filters. Yeh et al. report that only specific heads align well, that character-level teacher forcing beats wordpieces, and that prior work was usually evaluated at tolerances above 200 ms, while their method is better at 20–100 ms. CrisperWhisper reports gains from changing the tokenizer (**O**, CLM-015).

**Knowledge Check:** Why are word timestamps not affected by `max_initial_timestamp`, while segment timestamps are?

**Guided Practice:** (a) With timestamp probabilities 0.10, 0.10, 0.05 and best text 0.30, is text masked? (b) On 20 clips with reference word times, run `word_timestamps=True` and report the fraction of word starts within 20, 50, 100, and 200 ms.

**Feedback Contract:**
- *Expected Evidence*: (a) $\log 0.25 = -1.386 < -1.204$, so text is not masked. (b) A tolerance curve with counts per bin and the checkpoint's alignment-head list.
- *Common Failure*: Reporting accuracy at one loose tolerance only.
- *Diagnostic Hint*: Plot the averaged attention matrix for a bad word; check whether any head tracks the audio there.
- *Concept to Revisit*: Constrained decoding; DTW.

**Learning Outcome:** Explain how segment and word times are produced and measure them at a tolerance that matches the product need.

*(Effort: 55m instruction, 30m practice)*

### Lesson 6.5 — Long-Form Decoding: Seek, Previous Text, and the Table 7 Heuristics

**Engineering Question:**
How does a 30 s model transcribe an hour, and which audio does it decode twice or never?

**Concepts & Definitions:**

- **Sequential long-form decoding:** decode one window, move the window start (`seek`) forward, repeat. The paper relies on predicted timestamps to move the window (**O**, CLM-016).
- **Seek rule** in `transcribe()` (**O**, CLM-017):
  - if the output has two consecutive timestamp tokens, it is cut into segments at them;
  - unless the output ends with a single timestamp, the unfinished last segment is dropped and `seek += last_timestamp_pos * input_stride`;
  - otherwise the whole window is consumed: `seek += segment_size`.
- **Previous-text conditioning:** prior tokens are fed as the prompt. They are dropped when `condition_on_previous_text=False` or when the window was decoded at temperature above 0.5 (**O**, CLM-017). The paper says conditioning is used when the applied temperature is below 0.5 (**O**, CLM-016).
- **Paper heuristics (§4.5):** beam search with 5 beams; temperature fallback; VAD via `<|nospeech|>` plus log-probability; previous-text conditioning; initial timestamp constrained to 0.0–1.0 s (**O**, CLM-016).
- **Library defaults differ from the paper:** the Python `transcribe()` leaves `beam_size` and `best_of` unset (greedy at temperature 0), while the command line defaults to `--beam_size 5 --best_of 5` (**O**, CLM-017).
- **Segment-then-batch:** WhisperX cuts audio with VAD into chunks of at most 30 s, decodes them in parallel batches, and aligns words afterwards; its authors report a twelve-fold speedup from batching and less drift and repetition than sliding windows (**O**, CLM-019).

**Mechanism Explanation:**

```mermaid
flowchart TD
    S["window at seek"] --> D["decode with fallback"]
    D --> K{"skip window?<br/>no_speech high and logprob low"}
    K -- "yes" --> J["seek += 30 s"]
    K -- "no" --> C{"consecutive timestamps?"}
    C -- "no" --> J
    C -- "yes" --> E{"ends with single timestamp?"}
    E -- "yes" --> J
    E -- "no" --> L["seek += last timestamp"]
    J --> P["update prompt unless T > 0.5"]
    L --> P --> S
```
- Legend: T: temperature of the kept decode.

**Quantitative Model / Derivation:**

$$
\Delta_{\text{seek}} = 2\, k_{\text{last}} \ \text{mel frames}, \qquad O = W - 0.02\, k_{\text{last}}
$$

where:

- $k_{\text{last}}$ is the index of the last complete timestamp token (its id minus `timestamp_begin`);
- 2 is `input_stride`, mel frames per encoder position;
- $\Delta_{\text{seek}}$ is the seek advance in 10 ms mel frames;
- $O$ is the overlap in seconds: audio of this window that the next window decodes again.

*Step-by-step.* An error of $e$ seconds in the last timestamp moves the next window start by exactly $e$: too late skips $e$ seconds of the dropped unfinished segment, too early re-decodes $e$ seconds (**D**, CLM-018).

**Break cases:**
- one hallucinated window enters the prompt and biases the next windows;
- a too-late last timestamp skips the start of the next sentence;
- greedy decoding (Python default) loops more often than beam 5, the paper's choice to reduce repetition looping (**O**, CLM-016);
- batched VAD chunks lose cross-chunk context unless the runtime carries it.

**Worked Example (seek arithmetic and Table 7):**
*Input.* A window ends with segments `… <|25.10|> text <|27.34|>` followed by an unfinished segment.

*Steps.*
- $k_{\text{last}} = 27.34/0.02 = 1{,}367$.
- $\Delta_{\text{seek}} = 2 \times 1{,}367 = 2{,}734$ frames $= 27.34$ s.
- $O = 30 - 27.34 = 2.66$ s is decoded again in the next window (**D**, CLM-018).
- If the last completed segment truly ended at 26.74 s, the 0.60 s between 26.74 and 27.34 is never decoded.

Table 7 of the paper, average WER over seven long-form sets, each row adding one heuristic (**O**, CLM-016):

| configuration | average WER |
|---|---|
| greedy decoding only | 11.0 |
| + beam search | 10.6 |
| + temperature fallback | 10.6 |
| + voice activity detection | 10.2 |
| + previous text conditioning | 10.0 |
| + initial timestamp constraint | 10.0 |

*Result.* Beam search and VAD move the average most. Temperature fallback and the initial-timestamp constraint do not move the average at all, and several per-dataset columns get worse when a heuristic is added.

*Interpretation and limits.* An average over datasets hides where each heuristic helps. The fallback and initial-timestamp rules target specific failures (loops, missing first words) that average WER barely weights. Whisper-CD reports that errors are "amplified when the previous segment's transcription is used as decoding context" and proposes contrastive decoding instead (**O**, CLM-025).

**Knowledge Check:** Why does a window kept at temperature 0.6 not feed its text to the next window?

**Guided Practice:** (a) For a last timestamp of `<|29.98|>`, compute $\Delta_{\text{seek}}$ and $O$. (b) On one 20 min file, log seek, temperature, and prompt length per window for `condition_on_previous_text` True and False.

**Feedback Contract:**
- *Expected Evidence*: (a) $k = 1{,}499$, $\Delta = 2{,}998$ frames, $O = 0.02$ s. (b) A per-window table and the windows where the two runs diverge first.
- *Common Failure*: Comparing runs only by overall WER.
- *Diagnostic Hint*: Find the first divergent window; read its prompt.
- *Concept to Revisit*: Seek rule; prompt reset.

**Learning Outcome:** Trace how long-form decoding moves through a file and predict which audio is re-decoded or skipped.

*(Effort: 60m instruction, 35m practice)*

### Lesson 6.6 — Guards: Temperature Fallback, Compression Ratio, Log-Probability, No-Speech

**Engineering Question:**
Which bad windows do the default guards catch, which do they miss, and which do they delete?

**Concepts & Definitions:**

- **Compression ratio $\rho$:** UTF-8 bytes of the decoded text divided by the bytes after `zlib` compression. Repetitive text compresses well, so $\rho$ rises. Default threshold 2.4 (**O**, CLM-017).
- **Average log-probability:** sum of token log-probabilities divided by the number of tokens plus one (**O**, CLM-009). Default threshold −1.0.
- **No-speech probability:** probability of `<|nospeech|>` at the SOT position on the first step (**O**, CLM-009). Default threshold 0.6.
- **Temperature fallback:** decode at 0.0; if a check fails, retry at 0.2, 0.4, … up to 1.0; return the last decode tried (**O**, CLM-017).
- **Silence guard:** inside the fallback loop, if no-speech $> 0.6$ and average log-probability $< -1$, cancel the fallback (**O**, CLM-017).
- **Window skip:** in the main loop, skip the window (seek a full 30 s) if no-speech $> 0.6$, unless average log-probability $> -1$ (**O**, CLM-017).
- **Runtime parity:** the same parameter names in other libraries do not mean the same thing (**O**, CLM-022).

**Mechanism Explanation:**

$$
\rho = \frac{|b|}{|\mathrm{zlib}(b)|}, \qquad \bar{\ell} = \frac{1}{n+1}\sum_{u=1}^{n} \log p(y_u \mid y_{<u}, x)
$$

where:

- $b$ is the UTF-8 encoding of the decoded text and $|\cdot|$ is its length in bytes;
- $n$ is the number of sampled tokens and $p(y_u \mid \cdot)$ the probability of each;
- the $+1$ in the denominator is in the reference code, so $\bar\ell$ is slightly closer to zero than a plain mean.

The four decisions, with $\nu$ the no-speech probability:

1. fallback if $\rho > 2.4$ or $\bar\ell < -1$;
2. cancel fallback if $\nu > 0.6$ and $\bar\ell < -1$;
3. skip window if $\nu > 0.6$ and not $\bar\ell > -1$;
4. drop the prompt for the next window if the kept temperature $> 0.5$.

*Step-by-step on the guard interaction.* Condition 2 requires $\bar\ell < -1$, which makes "$\bar\ell > -1$" false, so condition 3 also holds. Whenever the silence guard cancels a retry, the main loop skips the window and discards its text (**D**, CLM-021).
- PR openai/whisper#2795, open and unmerged as of 2026-12-02, describes this guard as the cause of endless repetition loops (**O**, CLM-031). In the reference loop at the pinned commit, the repetitive text is discarded instead, and the visible cost is a whole 30 s window of deleted audio, including any real speech in it (**D**, CLM-021).
- The trace is static. LAB B must confirm it with logged per-window signals, and other runtimes may not pair the two conditions.

**Break cases:**
- a confident single phrase on silence ("Thank you.", $\bar\ell > -1$, $\rho < 2.4$) passes every check (**D**, CLM-021);
- three repeats of a short phrase stay under 2.4;
- after all temperatures fail, the decode at 1.0 is kept, and the next window gets no prompt;
- a window with quiet real speech and high $\nu$ is skipped whole.

**Worked Example (synthetic signals):**
*Input.* Four windows, default thresholds.

*Steps for $\rho$ and $\bar\ell$ (**D**, CLM-020).*
- "Thank you. " × 30: 330 bytes, 24 compressed, $\rho = 13.75$.
- An 80-byte ordinary sentence: $\rho = 1.05$. "Thank you. " × 3: $\rho = 1.5$. A single "Thank you.": $\rho = 0.56$.
- Logprobs $(-0.3, -2.5, -1.9, -0.2)$: sum $-4.9$; $\bar\ell = -4.9/5 = -0.98$, which passes. A plain mean, $-1.225$, would fail.

*Decision table.*

| window | $\rho$ | $\bar\ell$ | $\nu$ | fallback? | kept text |
|---|---|---|---|---|---|
| A: loop on silence | 13.75 | −1.3 | 0.7 | cancelled by guard | none: skipped, seek +30 s |
| B: loop on speech | 13.75 | −0.4 | 0.7 | yes | retried decode |
| C: loop, all temperatures fail | 13.75 | −0.4 | 0.1 | yes, to 1.0 | decode at T=1.0, prompt dropped |
| D: "Thank you." on silence | 0.56 | −0.3 | 0.8 | no | "Thank you." kept |

*Result.* The guards catch long loops (B, C) and silent garbage (A, by deletion) but pass a confident short hallucination (D).

*Interpretation and limits.* Thresholds are not portable between runtimes. `transformers` computes compression ratio on token-id bytes (2 bytes per id for a 51,865- or 51,866-token vocabulary), defaults every guard to `None`, and its docstring calls 1.35 a common threshold. faster-whisper keeps 2.4/−1.0/0.6, but its `BatchedInferencePipeline` defaults to `vad_filter=True` and `without_timestamps=True`, while `WhisperModel.transcribe` defaults to `False` for both (**O**, CLM-022). Users report quality drops in batched mode in faster-whisper issue #1179, which was closed in 2026-10 without a fix PR. Its root cause is still unresolved and disputed. Maintainers point to VAD segmentation and general Whisper behavior. One contributor says the missing text lies inside VAD segments. One user reports WER of about 22 batched versus about 18 sequential on 150 Spanish clips; that number is user-reported and has not been replicated (**O**, CLM-031). Whether these defaults explain the drop is a hypothesis for LAB C (**H**, CLM-029).

**Knowledge Check:** Why can lowering `no_speech_threshold` to 0.4 increase deleted speech without reducing confident short hallucinations?

**Guided Practice:** (a) Classify a window with $\rho = 2.6$, $\bar\ell = -0.9$, $\nu = 0.65$. (b) Patch a copy of `transcribe()` to log every decision above per window; run it on one file with long pauses.

**Feedback Contract:**
- *Expected Evidence*: (a) Fallback (since $\rho > 2.4$); no cancel (since $\bar\ell \ge -1$); no skip (since $\bar\ell > -1$). (b) A table of $\rho$, $\bar\ell$, $\nu$, temperature, skip, seek per window, with at least one skipped window and its reference text.
- *Common Failure*: Copying `compression_ratio_threshold=2.4` into a runtime that measures token bytes.
- *Diagnostic Hint*: For each skipped window, check the reference transcript for speech you lost.
- *Concept to Revisit*: Guard predicates and their implication.

**Learning Outcome:** Predict guard outcomes from per-window signals and port guard settings correctly between runtimes.

*(Effort: 60m instruction, 35m practice)*

### Lesson 6.7 — Hallucination: Evidence, Mitigation, and Suppression vs Deletion

**Engineering Question:**
How do you reduce invented text without deleting real speech, and how do you prove it?

**Concepts & Definitions:**

- **Hallucination:** fluent output with no basis in the audio. The paper lists "getting stuck in repeat loops, not transcribing the first or last few words … or complete hallucination" as remaining long-form failures (**O**, CLM-016).
- **Harm evidence:** Koenecke et al. report that roughly 1% of evaluated transcriptions contained entire hallucinated phrases or sentences, and that 38% of those included explicit harms (**O**, CLM-023).
- **Non-speech emission rate (HR):** clips of non-speech audio with any emitted word, divided by all such clips.
- **Speech deletion rate (DR):** reference utterances with no recovered words, divided by all reference utterances.
- **Mitigation layers:**
  - input: VAD pre-segmentation;
  - decoding: guards, `hallucination_silence_threshold` anomaly scoring (**O**, CLM-014), contrastive decoding (**O**, CLM-025);
  - model: head fine-tuning or activation projection;
  - output: phrase post-filters.

**Mechanism Explanation:**

The decoder learned `<|nospeech|>` from sub-sampled no-speech segments (**O**, CLM-004), and it is a language model over a prefix (Lesson 6.1). With little acoustic evidence it falls back to frequent phrases. 2025–2026 work, read at abstract level with author-reported numbers (**O**, CLM-024):
- non-speech sounds trigger a recurring set of phrases, usable as a bag-of-hallucinations post-filter (Barański et al.);
- in large-v3, 3 of the 20 decoder self-attention heads account for over 75% of non-speech hallucinations on UrbanSound; fine-tuning those heads gives over 80% reduction with under 0.1% WER change on LibriSpeech (Calm-Whisper);
- projecting decoder activations away from a low-rank "hallucination subspace" lowers non-speech HR from 31.31% to 2.44% (always on) or 3.74% (gated); gated projection costs 0.33–4.39 points of absolute WER on LibriSpeech;
- raising the null-token score suppresses fabrication but also deletes valid speech (Borodin et al.);
- large-v3 emits words on 61.9% of 42 room-tone clips, and the checkpoint best at staying quiet in one study deletes 58% of repeated speech (Zolkepli et al.);
- probing decoder states detects hallucinations better than text metrics or LLM judges (Jasiński et al.).

The common thread: every suppressor moves the same decision boundary that also governs quiet, short, or repeated real speech.

**Quantitative Model / Derivation:**

$$
\mathrm{HR} = \frac{|\{c \in \mathcal{N} : \text{words}(c) > 0\}|}{|\mathcal{N}|}, \qquad \mathrm{DR} = \frac{|\{u \in \mathcal{S} : \text{recovered}(u) = 0\}|}{|\mathcal{S}|}
$$

where:

- $\mathcal{N}$ is a labelled set of non-speech clips (silence, room tone, music, noise);
- $\mathcal{S}$ is a disjoint labelled set of short real utterances, including repeated phrases and quiet speech;
- $\text{words}(c)$ is the number of words emitted for clip $c$, and $\text{recovered}(u)$ the number of reference words of $u$ found in the output.

*Step-by-step.* Report both rates for the baseline and for each mitigation, with counts. A method is better only if HR falls and DR rises by less than the product can accept. WER on long speech-only sets sees neither term (**D**, CLM-027).

**Break cases:**
- evaluating a VAD or threshold change only on LibriSpeech-style speech;
- a post-filter phrase list that deletes a customer actually saying "thank you";
- a distilled student that looks quieter on silence because it was trained only where the teacher was right (argued by Zolkepli et al., **O**, CLM-024);
- harms concentrated in groups with longer pauses (**O**, CLM-023).

**Worked Example (synthetic counts):**
*Input.* 100 non-speech clips and 200 short real utterances. Baseline: 62 clips emit words, 3 utterances are lost. With VAD and gating: 9 clips emit words, 21 utterances are lost.

*Steps.*
- HR: $62/100 = 0.62 \to 9/100 = 0.09$; 53 clips fixed.
- DR: $3/200 = 0.015 \to 21/200 = 0.105$; 18 real utterances lost (**D**, CLM-027).

*Result.* The change removes most phantom text and deletes about one short utterance in ten.

*Interpretation and limits.* Whether that trade is acceptable depends on the product: captions for a hearing-impaired user and medical notes weight these errors differently. The hypothesis that VAD plus guards lowers silent-region insertions while raising short-utterance deletion with the VAD onset threshold is tested in LAB B and LAB D (**H**, CLM-028).

**Knowledge Check:** Why can a mitigation that improves WER on a standard test set still be unsafe to ship?

**Guided Practice:** (a) A second method gives HR 0.20 and DR 0.02. Compare it with the worked example. (b) Build $\mathcal{N}$ (at least 50 clips across four non-speech types) and $\mathcal{S}$ (at least 100 utterances under 1.5 s), and compute HR and DR for default settings.

**Feedback Contract:**
- *Expected Evidence*: (a) 42 clips fixed and 1 utterance lost versus 53 fixed and 18 lost; neither dominates, so the choice needs a stated cost per error. (b) Two rates with counts, per non-speech type, and the emitted phrases.
- *Common Failure*: Reporting HR only, or computing DR on long utterances where partial recovery hides deletions.
- *Diagnostic Hint*: List the 10 most frequent emitted phrases on $\mathcal{N}$; check whether each also occurs in $\mathcal{S}$ references.
- *Concept to Revisit*: Suppression vs deletion.

**Learning Outcome:** Choose and defend a hallucination mitigation using suppression and deletion measured together.

*(Effort: 55m instruction, 35m practice)*

## 05 Literature & Production Source Map

**REFERENCE / BASELINE**

- [Robust Speech Recognition via Large-Scale Weak Supervision (Whisper)](https://arxiv.org/abs/2212.04356) — Radford et al. (arXiv 2022-12). Reading pointers: §2.1 data and no-speech segments, §2.2 model and Table 1, §2.3 multitask format, §3.6 and Table 5 language ID, §4.5 and Table 7 long-form heuristics, §6 limitations (CLM-001, CLM-004, CLM-011, CLM-016). Published at ICML 2023 (PMLR 202).
- [Listen, Attend and Spell](https://arxiv.org/abs/1508.01211) — Chan et al. (2015) and [Joint CTC-Attention](https://arxiv.org/abs/1609.06773) — Kim et al. (2016): the AED idea and its alignment weakness (CLM-005).
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — Vaswani et al. (2017): the encoder-decoder Transformer with cross-attention that Whisper uses.

**CURRENT DEFAULT** (the module's recommended baseline, derived from CLM-016, CLM-017, CLM-022, and CLM-027; not a survey of industry use):
- pin runtime, checkpoint, and every decoding parameter explicitly, never relying on library defaults;
- for offline long-form audio, VAD pre-segmentation or the paper's heuristics with beam 5, guards on, and per-window logging;
- force the language when it is known, or detect per window for multilingual audio;
- gate releases on HR, DR, silent-region insertions, and WER together.

**WORKLOAD-DEPENDENT**
- Sequential seek versus segment-then-batch ([WhisperX](https://arxiv.org/abs/2303.00747), Bain et al., Interspeech 2023; CLM-019).
- `condition_on_previous_text`: consistency of names and style versus propagation of errors.
- Word timing method: cross-attention DTW (CLM-014), forced alignment with a CTC model (WhisperX), or the head-filtered character method of [Whisper Has an Internal Word Aligner](https://arxiv.org/abs/2509.09987) (Yeh et al., ASRU 2025) and [CrisperWhisper](https://arxiv.org/abs/2408.16589) (Wagner et al., Interspeech 2024) (CLM-015).
- Model choice, abstract-level and author-reported (CLM-026):
  - [Distil-Whisper](https://arxiv.org/abs/2311.00430) (Gandhi et al., arXiv 2023, no venue stated): 5.8× faster, 51% fewer parameters, within 1% WER out of distribution, less long-form hallucination;
  - [OWSM](https://arxiv.org/abs/2309.13876) (Peng et al., ASRU 2023) and [OWSM v3.1](https://arxiv.org/abs/2401.16658) (Peng et al., Interspeech 2024): open Whisper-style training on public data;
  - [OWSM-CTC](https://arxiv.org/abs/2402.12654) (Peng et al., ACL 2024): encoder-only CTC for ASR, translation, and LID; its authors describe it as more robust and 3–4× faster at inference than the encoder-decoder OWSM;
  - [Canary](https://arxiv.org/abs/2406.19674) (Puvvada et al., Interspeech 2024): FastConformer AED trained on an order of magnitude less data.

**FRONTIER / NEWER WORK** (abstract-level reading 2026-11-30, venues checked 2026-12-02; numbers are author-reported and scoped to the authors' data; none is a default)
- [Investigation of Whisper ASR Hallucinations Induced by Non-Speech Audio](https://arxiv.org/abs/2501.11378) — Barański et al. (2025-01, ICASSP 2025). Bag-of-hallucinations post-filter (CLM-024).
- [Calm-Whisper](https://arxiv.org/abs/2505.12969) — Wang et al. (2025-05, Interspeech 2025). 3 of 20 heads cause over 75% of non-speech hallucination; fine-tuning them (CLM-024). Changes Lesson 6.7: the failure is partly localized in the model, not only in decoding rules.
- [Whisper-CD](https://arxiv.org/abs/2603.06193) — Ahn et al. (2026-03, accepted to Interspeech 2026). Training-free multi-negative contrastive decoding; up to 24.3 points WER reduction on CORAAL and 48% faster token generation than beam search (CLM-025). A candidate replacement for temperature fallback in Lesson 6.5, at the cost of extra forward passes.
- [From Text Metrics to Model Internals](https://arxiv.org/abs/2606.23060) — Jasiński et al. (2026-06, Interspeech 2026). Decoder-state probes detect hallucination best (CLM-024).
- [The Null Token Knows](https://arxiv.org/abs/2608.15940) — Borodin et al. (2026-08, preprint submitted to AAAI-27, not accepted as of 2026-12-02). Null-token abstention suppresses fabrication but deletes valid speech (CLM-024).
- [Reducing Hallucinated Transcripts in Whisper via Hallucination Space Projection](https://arxiv.org/abs/2609.04561) — Abbasihafshejani et al. (2026-09, preprint). Gated projection: HR 31.31% → 3.74%, WER +0.33 to +4.39 points (CLM-024).
- [How to Reduce Whisper Hallucination](https://arxiv.org/abs/2609.32560) — Zolkepli et al. (2026-09, preprint). 61.9% of room-tone clips get words with large-v3; argues for a benchmark scoring suppression and recovery together (CLM-024). Changes Lesson 6.7's CURRENT DEFAULT: evaluate every mitigation with HR and DR.
- [Voxtral](https://arxiv.org/abs/2507.13264) — Liu et al. (2025-07, preprint). Audio chat model with a 32K context handling up to 40 min of audio, i.e. no 30 s window (CLM-026). The audio-LLM direction belongs to Speech Module 13 and core [Module 21](../../advanced-ai-engineering/21-multimodal-ai-systems/README.md).

**LEGACY / INSUFFICIENT:** long-form audio with all guards off; average log-probability treated as calibrated confidence; thresholds copied between runtimes; hard-coded token ids; detect-once language on multilingual files; WER-only evaluation of hallucination fixes; word timestamps checked only at tolerances above 200 ms.

**PRODUCTION SOURCE TRACE** (static reading; local copies hash-checked 2026-11-30)

- `openai/whisper` at `86098128c0b4f24f0e2aa2994de830614b474227`:
  - `whisper/audio.py`: `N_SAMPLES`, `N_FRAMES`, `TOKENS_PER_SECOND`, `pad_or_trim`, `mel_filters` (80 or 128) (CLM-002).
  - `whisper/tokenizer.py`: `get_encoding` special order, `sot_sequence`, `decode` (CLM-006).
  - `whisper/decoding.py`: `detect_language` (CLM-010); `DecodingTask._get_initial_tokens`, `_main_loop`, `run` (CLM-009); `ApplyTimestampRules.apply` (CLM-013).
  - `whisper/transcribe.py`: `transcribe`, `decode_with_fallback`, window skip, seek update, prompt reset, CLI defaults (CLM-017).
  - `whisper/timing.py`: `find_alignment`, `dtw_cpu`, `backtrace` (CLM-014).
- `huggingface/transformers` at `518453161921c2e908a64913949dbaaafba64e3e`: `generation_whisper.py` `WhisperGenerationMixin.generate`, `_retrieve_compression_ratio` (CLM-022).
- `SYSTRAN/faster-whisper` at `6cb639e70786aea42b9233006ae60eaf07190bdb`: `WhisperModel.transcribe`, `BatchedInferencePipeline.transcribe` (CLM-022).
- `m-bain/whisperx` at `8d8e43bf3698dd1df4b011c0f1a8dd1d468ae365`: `FasterWhisperPipeline.transcribe`, VAD `merge_chunks` (CLM-019).
- Hugging Face configs: `openai/whisper-large-v2` at `ae4642769ce2ad8fc292556ccea8e901f1530655` and `openai/whisper-large-v3` at `06f233fe06e710322aca913c1bc4249a0d71fce1` (CLM-008).
- openai `.pt` checkpoints (URLs from `_MODELS` at the same commit): `dims` of tiny, large-v3, and large-v3-turbo read from `archive/data.pkl` by HTTP range and pickle disassembly, without loading weights (CLM-030).
- Issue trackers, checked 2026-12-02: faster-whisper issue #1179 (closed, root cause unresolved) and openai/whisper PR #2795 (open, unmerged) (CLM-031).
- Scope: main-branch snapshots, not releases; re-pin before citing a later revision.

### LAYER 2: ENGINEERING PRACTICE LAYER

## 06 Engineering Labs

All labs follow `PREDICT → BUILD → MEASURE → EXPLAIN → BREAK → IMPROVE → FALSIFY`.

### LAB A — Window, Token, and Language Audit

- **Hardware:** CPU.
- **Objective:** verify window geometry, token ids, and language detection for two checkpoints (80-bin/99-language and 128-bin/100-language).
- **Pre-Registered Hypothesis:** every id after the language block differs by exactly one between the two checkpoints, and detect-once mislabels a file whose first 35 s are in a different language.
- **Independent Variables:** checkpoint, clip length (2, 5, 12.6, 30.01 s), language order in a two-language file, language forced or detected.
- **Dependent Variables:** mel shape, real positions and padding fraction, prefix ids, `timestamp_begin`, detected language and probability per window, WER per window.
- **Break & Falsify:** feed 80-bin features to the 128-bin model; hard-code 50,364 on the v3 tokenizer and parse timestamps.
- **Alignment:** Lessons 6.1–6.3.
- **Effort Estimate:** 3h.

### LAB B — Long-Form Seek and Guard Telemetry

- **Hardware:** CPU or one small GPU.
- **Objective:** log every seek and guard decision on long files and attribute transcript errors to window, prompt, or loop control.
- **Pre-Registered Hypothesis:** insertions concentrate in windows with high no-speech probability; VAD plus guards lowers silent-region insertions and raises short-utterance deletion (**H**, CLM-028); every window where the silence guard fires is also skipped (CLM-021).
- **Independent Variables:** beam 1 vs 5, guards on/off, `condition_on_previous_text`, VAD off/on at three onset values.
- **Dependent Variables:** per-window $\rho$, $\bar\ell$, $\nu$, temperature, skip, seek, overlap; silent-region insertions; repeated n-grams; deleted reference words in skipped windows; WER.
- **Break & Falsify:** splice 60 s of room tone and 30 s of music into a 20 min recording; replay the Table 7 ablation order on your data.
- **Alignment:** Lessons 6.5–6.6; Incident 06.1.
- **Effort Estimate:** 4h.

### LAB C — Runtime Parity Replay

- **Hardware:** CPU or one small GPU.
- **Objective:** run one checkpoint through `openai/whisper`, faster-whisper (sequential and batched), and `transformers`, first with defaults and then with parameters aligned explicitly.
- **Pre-Registered Hypothesis:** differences are large with defaults and shrink after aligning VAD, timestamps, beam size, temperatures, and the compression-ratio definition (**H**, CLM-029).
- **Independent Variables:** runtime, default vs aligned parameters, compression-ratio threshold (2.4 on text bytes vs 1.35 on token bytes).
- **Dependent Variables:** word-level diff, silent-region insertions, guard firings, WER, real-time factor.
- **Break & Falsify:** copy `compression_ratio_threshold=2.4` into `transformers`; switch faster-whisper to the batched pipeline without changing anything else, then turn its `vad_filter` and `without_timestamps` back to the sequential defaults one at a time to test whether they explain the gap reported in issue #1179 (CLM-031).
- **Alignment:** Lesson 6.6; Incident 06.1.
- **Effort Estimate:** 3.5h.

### LAB D — Hallucination Suppression vs Deletion

- **Hardware:** CPU or one small GPU.
- **Objective:** build $\mathcal{N}$ and $\mathcal{S}$ (Lesson 6.7) and score baseline, VAD gating, `hallucination_silence_threshold`, a phrase post-filter, and one frontier method if available.
- **Pre-Registered Hypothesis:** no method lowers HR by more than half without raising DR on short and repeated utterances (CLM-027).
- **Independent Variables:** mitigation, non-speech type (silence, room tone, music, noise), utterance length and repetition.
- **Dependent Variables:** HR and DR with counts and per-type breakdowns, top emitted phrases, WER on a speech-only set.
- **Break & Falsify:** include references that literally say "thank you" and "bye"; include quiet speech at −30 dBFS.
- **Alignment:** Lesson 6.7.
- **Effort Estimate:** 4h.

### LAB E — Word Timestamps at Tight Tolerance

- **Hardware:** CPU.
- **Objective:** compare cross-attention DTW word times with a forced-alignment baseline against reference word boundaries.
- **Pre-Registered Hypothesis:** the share of word starts within 50 ms is much lower than within 200 ms, and errors cluster after pauses and at window boundaries.
- **Independent Variables:** method, tolerance (20, 50, 100, 200 ms), `medfilt_width`, checkpoint.
- **Dependent Variables:** tolerance curve, error by position in window, error after pauses.
- **Break & Falsify:** use a fine-tuned checkpoint with the base model's alignment heads; add a 2 s pause mid-sentence.
- **Alignment:** Lesson 6.4.
- **Effort Estimate:** 3.5h.

**Runnable arithmetic check (CPU, synthetic; not a quality experiment):**
```python
import math, zlib

# Lesson 6.1: window geometry
assert 30 * 16000 == 480000 and 480000 // 160 == 3000 and 3000 // 2 == 1500
assert math.isclose(30 / 1500, 0.02) and 16000 // (160 * 2) == 50
assert round(5 / 0.02) == 250 and math.isclose(1 - 250 / 1500, 0.8333333333333334)
assert round(12.6 / 0.02) == 630 and math.isclose(1 - 630 / 1500, 0.58)
assert 3600 // 30 == 120 and math.ceil(3600 / 27.34) == 132

# Lesson 6.2: token ids
def ids(n_langs, n_bpe=50257):
    eot = n_bpe
    sot = eot + 1
    translate = sot + 1 + n_langs
    names = ["translate", "transcribe", "startoflm", "startofprev", "nospeech", "notimestamps"]
    t = {name: translate + i for i, name in enumerate(names)}
    t.update(eot=eot, sot=sot, en=sot + 1, ts_begin=translate + 6)
    t["vocab"] = t["ts_begin"] + 1501
    return t

v2, v3 = ids(99), ids(100)
assert (v2["eot"], v2["sot"], v2["en"]) == (50257, 50258, 50259)
assert (v2["translate"], v2["transcribe"], v2["startofprev"], v2["nospeech"], v2["notimestamps"]) == (50358, 50359, 50361, 50362, 50363)
assert v2["ts_begin"] == 50364 and v2["ts_begin"] + 1500 == 51864 and v2["vocab"] == 51865
assert 2 + 99 + 6 + 1501 == 1608 and v2["ts_begin"] - v2["sot"] == 1 + 99 + 6
assert v3["ts_begin"] == 50365 and v3["vocab"] == 51866
assert (v3["transcribe"], v3["notimestamps"]) == (50360, 50364)
assert round(2.48 / 0.02) == 124 and v2["ts_begin"] + 124 == 50488 and v3["ts_begin"] + 124 == 50489
assert 448 // 2 - 1 == 223 and 448 // 2 == 224 and 1 + 223 + 3 == 227 and 448 - 227 + 1 == 222

# Lesson 6.3: masked softmax
def softmax(z):
    m = max(z)
    e = [math.exp(v - m) for v in z]
    return [v / sum(e) for v in e]

p = softmax([4.0, 3.0, 2.5])
assert [round(v, 3) for v in p] == [0.629, 0.231, 0.140]
p = softmax([4.0, 3.0, 4.0])
assert [round(v, 3) for v in p] == [0.422, 0.155, 0.422]

# Lesson 6.4: timestamp mass rule and DTW toy
assert math.log(0.40) > math.log(0.30) and round(math.log(0.40), 3) == -0.916
assert round(math.log(0.30), 3) == -1.204
assert math.log(0.25) < math.log(0.30) and round(math.log(0.25), 3) == -1.386
assert round(1.0 / 0.02) == 50

def dtw(x):
    n, m = len(x), len(x[0])
    inf = float("inf")
    cost = [[inf] * (m + 1) for _ in range(n + 1)]
    trace = [[-1] * (m + 1) for _ in range(n + 1)]
    cost[0][0] = 0
    for j in range(1, m + 1):
        for i in range(1, n + 1):
            c0, c1, c2 = cost[i - 1][j - 1], cost[i - 1][j], cost[i][j - 1]
            if c0 < c1 and c0 < c2:
                c, t = c0, 0
            elif c1 < c0 and c1 < c2:
                c, t = c1, 1
            else:
                c, t = c2, 2
            cost[i][j] = x[i - 1][j - 1] + c
            trace[i][j] = t
    for i in range(n + 1):
        trace[i][0] = 1
    for j in range(m + 1):
        trace[0][j] = 2
    i, j, path = n, m, []
    while i > 0 or j > 0:
        path.append((i - 1, j - 1))
        t = trace[i][j]
        if t == 0:
            i, j = i - 1, j - 1
        elif t == 1:
            i -= 1
        else:
            j -= 1
    return cost, path[::-1]

cost, path = dtw([[-1, -1, 1, 1], [1, 1, -1, -1]])
assert cost[1][1:] == [-1, -2, -1, 0] and cost[2][1:] == [0, -1, -3, -4]
assert path == [(0, 0), (0, 1), (1, 2), (1, 3)]
starts = [path[k][1] for k in range(len(path)) if k == 0 or path[k][0] != path[k - 1][0]]
assert starts == [0, 2] and math.isclose(starts[1] / 50, 0.04)

# Lesson 6.5: seek arithmetic
k = round(27.34 / 0.02)
assert k == 1367 and 2 * k == 2734 and math.isclose(2734 * 0.01, 27.34) and math.isclose(30 - 27.34, 2.66)
k = round(29.98 / 0.02)
assert k == 1499 and 2 * k == 2998 and math.isclose(30 - 29.98, 0.02, abs_tol=1e-9)

# Lesson 6.6: guard signals and decisions
def rho(text):
    b = text.encode("utf-8")
    return len(b) / len(zlib.compress(b))

loop = "Thank you. " * 30
assert len(loop.encode()) == 330 and len(zlib.compress(loop.encode())) == 24 and rho(loop) == 13.75
sentence = "The quarterly budget review moved to Thursday because the auditors arrived late."
assert len(sentence) == 80 and round(rho(sentence), 2) == 1.05
assert rho("Thank you. " * 3) == 1.5 and round(rho("Thank you."), 2) == 0.56
lp = [-0.3, -2.5, -1.9, -0.2]
assert math.isclose(sum(lp) / (len(lp) + 1), -0.98) and math.isclose(sum(lp) / len(lp), -1.225)
assert int(math.log2(51865) / 8) + 1 == 2 and int(math.log2(51866) / 8) + 1 == 2

def decide(r, avg, nsp):
    fallback = r > 2.4 or avg < -1.0
    if nsp > 0.6 and avg < -1.0:
        fallback = False
    skip = nsp > 0.6 and not avg > -1.0
    return fallback, skip

assert decide(13.75, -1.3, 0.7) == (False, True)
assert decide(13.75, -0.4, 0.7) == (True, False)
assert decide(13.75, -0.4, 0.1) == (True, False)
assert decide(0.56, -0.3, 0.8) == (False, False)
assert decide(2.6, -0.9, 0.65) == (True, False)
for r in (0.5, 2.0, 3.0, 13.75):                # guard firing implies skip (CLM-021)
    for avg in (-3.0, -1.5, -1.0, -0.99, -0.2):
        for nsp in (0.1, 0.6, 0.61, 0.9):
            if nsp > 0.6 and avg < -1.0:
                assert decide(r, avg, nsp)[1]

# Lesson 6.7: suppression vs deletion
assert (62 - 9, 21 - 3) == (53, 18)
assert math.isclose(3 / 200, 0.015) and math.isclose(21 / 200, 0.105)
assert (62 - 20, 4 - 3) == (42, 1) and math.isclose(4 / 200, 0.02)
```

## 07 Break / Incident Scenarios

### Incident 06.1 — Phantom "Thank You" After a Runtime Migration

**Incident Symptoms:**
A call-analytics team moves from `openai/whisper` `transcribe()` to a `transformers` pipeline to batch on GPUs. They copy `compression_ratio_threshold=2.4`, `no_speech_threshold=0.6`, and `logprob_threshold=-1.0` but not the temperature tuple. Within a week:
- hold-music segments show "Thank you for watching." and similar phrases;
- one Spanish call is transcribed entirely in English;
- word timestamps for redaction miss the first word after long pauses;
- overall WER on the regression set moves by less than half a point.

**Diagnostic Protocol (Task):**
1. **Form Competing Hypotheses:** guards inactive without a temperature tuple, compression ratio measured on token bytes so 2.4 can miss loops that it catches on text (short ones above all), VAD removed, detect-once language from an English IVR prompt, checkpoint swap (80 vs 128 bins, 99 vs 100 languages), timestamps disabled, or a frontend change (Speech Module 02).
2. **Identify Missing Evidence:** pinned runtime versions and full parameter sets, per-window $\rho$, $\bar\ell$, $\nu$, temperature, skip decisions, detected language per window, checkpoint config, and reference word times for the redaction set.
3. **Design Discriminating Measurements:** replay the same calls through old and new paths; align one parameter at a time (temperature tuple, compression definition and threshold, VAD, language, timestamps); compute HR on hold-music segments and DR on short utterances, not overall WER.
4. **Rank Explanations:** a cause that exists only in the new path and whose alignment removes most phantom phrases ranks first; check runtime defaults (CLM-022) before model changes; treat an unexplained residual as the parity hypothesis (**H**, CLM-029).
5. **Intervene:** set every guard explicitly with thresholds valid for that runtime, restore VAD or segment-then-batch, force or per-window-detect language, and re-enable timestamps where redaction needs them.
6. **Remeasure:** HR and DR on the LAB D sets, silent-region insertions, per-language WER, word-start accuracy at 50 ms, and a canary of hour-long calls.

### LAYER 3: MASTERY / ASSESSMENT LAYER

## 08 Mastery Assessment

### Enterprise Transfer Problem — Multilingual Clinic Visit Notes

Design offline transcription for recorded clinic visits: 10–60 min, two or three speakers, long silences during examinations, English and Spanish with code-switching, and word timestamps used to redact patient names. A phantom sentence in a medical note is a safety incident.

**Required Deliverables:**
1. window and cost model: windows per hour, overlap, padding, tokens per window;
2. checkpoint manifest with `n_mels`, language count, vocabulary, and token ids used by your code;
3. language strategy (forced, per-window detection, or segmentation) with a per-window evaluation;
4. long-form design (sequential seek or segment-then-batch) with all decoding parameters pinned;
5. guard analysis: which failures each guard catches, misses, or turns into deletion, traced at the pinned commit;
6. hallucination evaluation with HR, DR, silent-region insertions, and WER, per non-speech type;
7. word-timestamp accuracy at the tolerance redaction needs;
8. runtime-parity replay if more than one runtime is used;
9. an incident diagnosis following Incident 06.1's protocol.

## 09 Required Evidence & Rubric

### Required Artifact: AED Transcription Decision and Error-Attribution Report

Submit manifests, per-window logs, the seek/guard trace, HR/DR and WER tables with counts, language-per-window results, word-timing tolerance curves, parity diffs, and the release or no-change decision.

### Rubric Dimensions

- **Mechanism:** *Insufficient* says "Whisper transcribes 30 s chunks." *Competent* explains prefix tokens, timestamps, and seek. *Strong* traces each transcript error to window, prompt, or loop control.
- **Mathematics:** *Insufficient* quotes constants. *Competent* derives positions, ids, seek, and guard values. *Strong* predicts guard outcomes and timestamp effects before running.
- **Evaluation:** *Insufficient* reports WER only. *Competent* adds silent-region insertions. *Strong* reports HR and DR with counts and slices and states the error-cost trade.
- **Implementation:** *Insufficient* uses library defaults. *Competent* pins parameters. *Strong* proves parity across runtimes and checkpoints.
- **Diagnosis:** *Insufficient* changes thresholds by trial. *Competent* toggles one factor at a time. *Strong* uses per-window telemetry and code traces to rank causes.

## 10 Capability Traceability Matrix

| Capability | Taught | Practiced | Assessed | Evidence (artifact reviewers open) |
|---|---|---|---|---|
| Window geometry and cost | 6.1 | 6.1 Guided Practice; LAB A | Mastery deliverable 1 | LAB A mel shapes, padding fractions, window counts |
| Token ids and prompts | 6.2 | 6.2 Guided Practice; LAB A | Mastery deliverable 2; Incident 06.1 step 1 | Checkpoint manifest with printed ids for two checkpoints |
| Language ID | 6.3 | 6.3 Guided Practice; LAB A | Mastery deliverable 3; Incident 06.1 step 3 | Per-window language and WER table |
| Timestamps and word times | 6.4 | 6.4 Guided Practice; LAB E | Mastery deliverable 7 | Tolerance curve at 20/50/100/200 ms |
| Long-form seek | 6.5 | 6.5 Guided Practice; LAB B | Mastery deliverable 4 | Per-window seek/overlap log |
| Guards and parity | 6.6 | 6.6 Guided Practice; LABs B–C | Mastery deliverables 5, 8; Incident 06.1 steps 2–5 | Guard decision log, skipped-window speech audit, parity diff |
| Hallucination mitigation | 6.7 | 6.7 Guided Practice; LAB D | Mastery deliverable 6; Incident 06.1 step 6 | HR/DR tables with counts per non-speech type |

## 11 Exit Criteria & Module Wrap-Up

### Exit Criteria

A learner passes when they can derive window, position, timestamp, and token-id arithmetic for any checkpoint; build prompts by id; explain detect-once language failure; trace seek and guard decisions at a pinned commit; predict which hallucinations the guards miss or turn into deletion; port settings between runtimes; and defend a mitigation with HR, DR, and WER measured together.

### Module Wrap-Up (Final Mental Model Reconstruction)

A Whisper-style AED is a language model that listens to one 30 s window at a time. Everything else is tokens and loop rules: language, task, timestamps, and context are prefix tokens; long-form audio is a seek loop driven by predicted timestamps; and the guards are heuristics on compression, log-probability, and one no-speech probability. Fluency without evidence is the core failure, so measure what was invented and what was deleted.

### Cost & Telemetry Hook

- [Lesson 22.1](../../advanced-ai-engineering/22-ai-economics/README.md): cost per audio hour that meets the declared HR/DR/WER targets, including padding, overlap, and fallback re-decodes.
- [Lesson 23.1](../../advanced-ai-engineering/23-observability-reliability/README.md): emit runtime, checkpoint, parameters, and per-window $\rho$, $\bar\ell$, $\nu$, temperature, skip, seek, and language; alert on skip rate and on emitted text in VAD-silent spans.

## 12 Competency Targets

```yaml
competency:
  sfia: 5
  bloom: Evaluate -> Create
  solo: Relational -> Extended Abstract
  dreyfus: Competent
```
