# Speech Module 12 — Speech Evaluation

## 00 Why This Module Exists

A speech metric is a measurement procedure, not a number. "WER 8.1%" means nothing until you know five things: the reference transcripts, the text normalizer, the aggregation rule, the slices, and the uncertainty.

Two teams can report different WERs for the same transcripts, and both can be arithmetically correct. A TTS score from an automatic predictor can rank systems differently from human listeners. A throughput figure can look excellent while single requests are slow.

```mermaid
flowchart LR
    A["audio + references"] --> S["system under test"] --> N["normalize text /<br/>embed / rate"] --> M["item metric<br/>(errors, rating, cosine, ms)"] --> G["aggregation rule<br/>(pooled, mean, percentile)"] --> U["uncertainty<br/>(bootstrap, t-interval)"] --> D["release decision"]
```
- Legend: item metric: the value measured for one utterance or one rating; aggregation rule: how item values become one number.

*Notation note.* Some letters mean different things in different lessons:
- $N$ is the number of reference words (or characters, for CER). $n$ is a sample size: ratings, utterances, or listeners.
- $S$, $D$, $I$ are substitutions, deletions, and insertions; $s$ is a sample standard deviation.
- $t$ is a Student-$t$ quantile, not time.

This module teaches one knowledge type: **how speech outputs become defensible numbers.** It covers:
- WER, CER, and MER as edit-distance metrics;
- text normalization as part of the metric;
- aggregation rules and bootstrap or paired intervals;
- listening tests (ACR MOS and MUSHRA) with $t$-intervals;
- predicted MOS and audio-LLM judges;
- speaker similarity and ASR-based intelligibility for TTS;
- RTF, RTFx, and latency percentiles.

Scope boundaries:
- How ASR systems produce transcripts belongs to Speech Modules 05 (CTC/transducer) and 06 (encoder–decoder ASR).
- How TTS systems produce audio belongs to Speech Modules 08–10.
- DER and JER for diarization belong to [Speech Module 07](../07-vad-diarization/README.md).
- Streaming latency mechanics (lookahead, chunking, first-token time) belong to Speech Module 11.
- End-to-end turn latency and endpointing targets belong to Speech Module 13.
- General evaluation design (judge validity, offline–online mismatch) belongs to core [Module 15](../../advanced-ai-engineering/15-evaluation-engineering/README.md).

**Research cutoff:** 2026-11-29. Sources were read from the module dossier (2026-11-29) and in revisions on 2026-11-30 and 2026-12-01:
- Pinned code was read statically: `openai/whisper`, `jitsi/jiwer`, `usnistgov/SCTK` (including the `sc_stats` test list), `BytedanceSpeech/seed-tts-eval`, `sarulab-speech/UTMOS22`, and the UTMOS Hugging Face Space at a pinned revision (`score.py` and `lightning_module.py`).
- The Whisper normalizers were **executed** at the pinned commit on 2026-11-30 (Lesson 12.2).
- Full texts read: ITU-R BS.1534-3 (MUSHRA), ITU-T P.800 and P.808 (scale and crowdsourcing screening), and ITU-T G.114 §4 (one-way delay).
- UTMOSv2 (T05), TTSDS, and Audiobox Aesthetics were read at abstract level only.
- Still `TODO_VERIFY`: the content of Bisani and Ney (2004), P.808 vote-count thresholds, and Audiobox Aesthetics' axis names and results.

**Module Orientation**

- **Engineering problem:** decide whether system B is better than system A, on which slices, by how much, and with what uncertainty. Refuse any decision that rests on an undeclared normalizer or aggregation rule.
- **What you will do:**
  - compute WER, CER, and MER by hand and against `jiwer`;
  - run the Whisper normalizer and find what it does *not* fix;
  - show how three real aggregation rules disagree;
  - attach utterance, speaker, and paired bootstrap intervals;
  - design an ACR MOS or MUSHRA test with post-screening;
  - check a pinned UTMOS predictor against listeners;
  - score TTS speaker similarity and intelligibility with named models;
  - report RTFx and latency as percentiles.
- **Environment:** Python 3.10+, `jiwer` and/or NIST `sclite`, the pinned Whisper normalizer, one ASR and one TTS model, and a labelled set of at least 200 utterances with speaker metadata. Most work runs on a CPU; UTMOS and the speaker embedders run on a CPU slowly or on a small GPU.
- **Evidence rule:** source observations (**O**), derivations (**D**), and hypotheses that need measurement (**H**) are tagged against the registry. `TODO_VERIFY` marks anything not confirmed from a primary source.
- **If You Only Have One Week**: Lessons 12.1–12.3. A correct, normalized, uncertainty-aware WER is the measurement every other speech decision in this track depends on.

## 01 Baseline Assumptions

- Core [Module 00](../../advanced-ai-engineering/00-scientific-ai-engineering/README.md): experimental units, paired comparisons, confidence intervals, and the observation/derivation/hypothesis split.
- Core [Module 15](../../advanced-ai-engineering/15-evaluation-engineering/README.md): evaluation sets, slices, judge validity.
- Speech Module 06: Whisper-style decoding and its tokenizer, which explain why Whisper's normalizer exists.
- Speech Modules 08–10: what a TTS system outputs and what "zero-shot voice cloning" means.
- Mathematical prerequisites: dynamic programming (edit distance), sample mean and standard deviation, Student's $t$ distribution, percentiles, and cosine similarity.

## 02 Target Mastery

```yaml
depth_contract:
  conceptual: REQUIRED
  mechanistic: REQUIRED
  mathematical: REQUIRED
  quantitative: REQUIRED
  implementation: REQUIRED
  source_code: REQUIRED
  instrumentation: SELECTIVE
  experimental: REQUIRED
  statistical: REQUIRED
  production_reasoning: REQUIRED
  failure_analysis: REQUIRED
  falsification: REQUIRED
  security: NOT_APPLICABLE
  economics: SELECTIVE
  architecture_tradeoff: SELECTIVE
  research_connection: SELECTIVE

estimated_effort:
  instruction: 6h
  guided_practice: 3.5h
  labs: 16h
  assessment: 2.5h
  source_trace: 1.5h
  total: 29.5h
```

Lesson instruction totals 360m and guided practice totals 210m. LABs A–D take 4h each. The source-trace budget covers the five pinned repositories and the UTMOS Space.

The learner must be able to do five things:
- reproduce a speech metric from its definition and from a pinned tool;
- state every choice that moves the number;
- attach an interval with the right resampling unit;
- validate an automatic metric against listeners on the systems in question;
- refuse a release decision built on an undeclared normalizer, aggregation rule, or embedder.

### LAYER 1: KNOWLEDGE / INSTRUCTIONAL LAYER

## 03 Knowledge Map

```mermaid
flowchart TD
    ED["<b>Edit distance</b><br/>S, D, I alignment"]
    NORM["<b>Normalizer</b><br/>case, punctuation, numbers, script"]
    WER["WER / CER / MER"]
    AGG["<b>Aggregation rule</b><br/>pooled, per-utterance mean, per-dataset mean"]
    UNC["<b>Uncertainty</b><br/>bootstrap, paired, t-interval"]
    LIS["<b>Listening tests</b><br/>ACR MOS, MUSHRA"]
    PRED["<b>Automatic judges</b><br/>UTMOS, audio-LLM judges"]
    TTS["<b>TTS panel</b><br/>SIM (embedder), ASR-WER (ASR model)"]
    PERF["<b>Speed</b><br/>RTF, RTFx, percentiles"]
    DEC["release decision"]

    NORM --> ED --> WER --> AGG --> UNC --> DEC
    LIS --> UNC
    LIS -- "validates" --> PRED
    PRED --> DEC
    TTS --> AGG
    PERF --> DEC
```
- Legend: SIM: speaker similarity; MOS: mean opinion score; MUSHRA: multi-stimulus test with hidden reference and anchor; RTF: real-time factor; RTFx: inverse real-time factor.

Every reported number has three layers. A report must state all three:

1. **Item metric:** what is measured for one item: errors after a named normalizer, one listener's rating, one cosine under a named embedder, or one latency.
2. **Aggregation rule:** how items become one number: pooled, mean of per-utterance values, mean of per-dataset values, or a percentile.
3. **Uncertainty and comparison:** how much the number would move with a different sample, and whether a difference survives that movement when both systems saw the same items.

## 04 Lessons

### Lesson 12.1 — WER, CER, and MER as Edit Distance

**Engineering Question:**
Which transcript differences count as errors, and how does the tool count them?

**Concepts & Definitions:**

- **Alignment:** the minimum-cost sequence of matches (hits $H$), substitutions $S$, deletions $D$, and insertions $I$ that turns the reference into the hypothesis, with unit costs. A deletion is a reference word missing from the hypothesis; an insertion is an extra hypothesis word.
- **Word error rate (WER):** the error count divided by the reference length.
- **Match error rate (MER):** the same error count divided by a denominator that also includes insertions.
- **Character error rate (CER):** WER computed over characters. At the pinned `jiwer` commit:
  - `cer` calls `process_words` on character lists;
  - its default transform `cer_default` only strips the ends and splits into characters;
  - so **interior spaces count as characters** (**O**, CLM-002).

$$
\mathrm{WER}=\frac{S+D+I}{N}=\frac{S+D+I}{H+S+D},\qquad
\mathrm{MER}=\frac{S+D+I}{H+S+D+I}
$$

where:
- $H$: reference tokens matched exactly (count);
- $S$, $D$, $I$: substitutions, deletions, insertions of one minimum-cost alignment (counts);
- $N=H+S+D$: number of reference tokens (words for WER, characters for CER);
- WER is dimensionless, $\ge 0$, and can exceed 1. MER lies in $[0,1]$.

*Step-by-step reading.*

1. Every reference token is either a hit, a substitution, or a deletion, so $N=H+S+D$. Insertions are extra hypothesis tokens and do not appear in $N$.
2. $S+D+I$ is the Levenshtein distance between the two token sequences. It is computed by dynamic programming over an $(N+1)\times(M+1)$ table, where $M$ is the hypothesis length.
3. The WER numerator has no upper bound (a model can insert indefinitely), but the denominator is fixed. So WER $>1$ is possible.
4. MER adds $I$ to the denominator, so MER $\le 1$ and MER $\le$ WER.
5. The total $S+D+I$ is unique; the split into $S$, $D$, $I$ is not.
   - One substitution (cost 1) never ties with a deletion plus an insertion (cost 2).
   - Two substitutions can tie with one deletion plus one insertion. Reference `a b` against hypothesis `b a` is either $S=2$ or $D=1,I=1$.
   - So tools can agree on WER and disagree on the breakdown.
6. **Empty reference.** If the whole reference set has $N=0$, WER is undefined.
   - At the pinned commit, `jiwer.process_words` returns the insertion count as "WER" in that case (**O**, CLM-001).
   - Keep no-speech items as a separate slice with an insertion count. Never silently drop them and never mix them into a pooled WER.

At the pinned commit, `process_words` aligns each reference/hypothesis pair with `rapidfuzz.distance.Levenshtein.opcodes`, sums hits, substitutions, deletions, and insertions **over all sentences**, and only then divides. A list input therefore yields a pooled corpus WER (**O**, CLM-001).

**Mechanism Explanation:**

```mermaid
flowchart LR
    R["reference string(s)"] --> T1["reference_transform"]
    Hy["hypothesis string(s)"] --> T2["hypothesis_transform"]
    T1 --> L["Levenshtein.opcodes<br/>per sentence pair"]
    T2 --> L
    L --> C["sum H, S, D, I<br/>over all sentences"]
    C --> W["WER = (S+D+I)/(H+S+D)<br/>or insertions if N = 0"]
```
- Legend: transform: the tokenizer/normalizer `jiwer` applies before alignment; H, S, D, I: hits, substitutions, deletions, insertions.

The transform is the hidden half of the metric. `jiwer`'s `wer_default` collapses repeated spaces, strips the ends, and splits on spaces. It does **not** lowercase or remove punctuation (**O**, CLM-002). `wer_standardize` adds lowercasing, English contraction expansion, Kaldi non-word removal, and whitespace normalization. Neither one is Whisper's normalizer (Lesson 12.2).

**Break cases:**
- a no-speech clip on which a model emits a phrase (insertions with $N=0$);
- a CER computed with spaces on one side and without on the other;
- comparing WER from one tool with MER from another;
- tokenizing the reference and hypothesis with different splitters.

**Worked Example (alignment, WER, MER):**
*Input.* Reference `set a timer for ten minutes` ($N=6$). Hypothesis `set the timer for ten minute please`.

*Steps.*
- `set`, `timer`, `for`, `ten` match: $H=4$.
- `a`→`the` and `minutes`→`minute` are substitutions: $S=2$, $D=0$.
- `please` has no reference word: $I=1$.
- WER $=(2+0+1)/6=0.50$. MER $=3/(4+2+0+1)=3/7=0.4286$ (**D**, CLM-011).

*More cases.*
- Reference `yes`, hypothesis `yes yes yes`: $I=2$, $N=1$, WER $=2.0$. MER $=2/3$.
- Reference `ten`, hypothesis `tan`: CER $=1/3$.
- Reference `a b`, hypothesis `ab`: with `cer_default` the reference has three characters (`a`, space, `b`), so CER $=1/3$. With spaces removed on both sides, CER $=0$.
- Empty reference, hypothesis `uh huh`: `jiwer` reports 2, which is an insertion count, not a rate.

*Result.* Unit-cost edit distance is exact. Every number above changes only if a declared choice changes: the denominator (WER or MER), the token unit, or the space rule.

**Knowledge Check:** Why does a hallucinating model on silent clips look perfect if utterances with $N=0$ are dropped, and look absurd if they are pooled through `jiwer`'s $N=0$ rule?

**Guided Practice:** (a) For reference `please call stella` and hypothesis `please call bella now`, compute $H,S,D,I$, WER, and MER. (b) Implement word-level edit distance that returns $H,S,D,I$ and check it against `jiwer.process_words` on 20 utterances, including one empty reference.

**Feedback Contract:**
- *Expected Evidence*: (a) $H=2$, $S=1$, $D=0$, $I=1$; WER $=2/3=0.667$; MER $=2/4=0.5$. (b) Identical totals on all 20 items, and a separate row for the empty-reference item showing its insertion count.
- *Common Failure*: Dividing by the hypothesis length; averaging WER and MER from different tools; dropping empty references without a count.
- *Diagnostic Hint*: Print the opcodes for the worst five utterances; if $H+S+D\neq N$, your tokenizer differs between the count and the denominator.
- *Concept to Revisit*: Alignment; Empty reference.

**Learning Outcome:** Compute WER, MER, and CER exactly, and state the token unit, the space rule, and the empty-reference policy.

*(Effort: 45m instruction, 25m practice)*

### Lesson 12.2 — Text Normalization Is Part of the Metric

**Engineering Question:**
What does a "standard" normalizer actually change, and what does it leave as errors?

**Concepts & Definitions:**

- **Text normalizer:** a function applied to **both** reference and hypothesis before tokenization. It can do case folding, punctuation and symbol removal, filler removal, contraction expansion, number standardization, and spelling standardization.
- **`EnglishTextNormalizer` (Whisper):** the normalizer the Whisper paper used to report results. At the pinned commit, `__call__` runs these steps in order (**O**, CLM-003):
  1. lowercase;
  2. delete `[...]`/`<...>` spans and `(...)` spans;
  3. delete fillers matching `\b(hmm|mm|mhm|mmm|uh|um)\b`;
  4. apply contraction and title replacers (`'s`→` is`, `mr`→`mister`, ...);
  5. remove commas between digits and periods not followed by digits;
  6. `remove_symbols_and_diacritics(s, keep=".%$¢€£")`;
  7. `standardize_numbers`, then `standardize_spellings`;
  8. strip leftover currency or percent symbols and collapse whitespace.
- **Number direction:** `standardize_numbers` turns spelled numbers into **digits** (`five`→`5`, `twenty dollars`→`$20`), not digits into words (**O**, CLM-004).
- **`BasicTextNormalizer`:** the non-English path. It lowercases, deletes bracketed and parenthesized spans, and calls `remove_symbols` (diacritics kept by default). Neither normalizer is language-neutral: both replace Unicode categories M, S, and P with spaces (**O**, CLM-005).

**Mechanism Explanation:**

The normalizer encodes a judgement about which differences a reader would not count as errors. Three consequences follow.

1. **It can favour the system it was tuned with.**
   - The Whisper paper states the risk that its normalizer is overfitted to Whisper's peculiarities.
   - It reports that its normalizer lowered Whisper's WER notably more than an independent normalizer on WSJ, CallHome, and Switchboard, where contractions and numerals are frequent (**O**, CLM-006).
2. **Benchmarks adopt it to remove formatting noise.** The Open ASR Leaderboard computes WER after removing punctuation and casing and applying a Whisper-style pipeline: number normalization, spelling, and filler removal (**O**, CLM-008).
3. **It is English-centric at the Unicode level.**
   - `remove_symbols_and_diacritics` deletes category `Mn` (non-spacing marks) and turns every other mark, symbol, or punctuation character into a space.
   - Devanagari vowel signs are often category `Mc` (spacing marks), so they become **spaces** and split one word into several tokens.
   - Manohar et al. report that common normalizers are fundamentally flawed for Indic scripts and artificially lower error rates (**O**, CLM-007). The pinned run below shows the mechanism (**O**, CLM-005).

**Worked Example (executed at the pinned Whisper commit, 2026-11-30):**
*Setup.* The `openai/whisper` normalizer files were taken at `86098128c0b4f24f0e2aa2994de830614b474227` and run with Python 3.9, `regex` 2026.1.15, and `more_itertools`. Outputs are copied verbatim below and asserted in the §06 runnable check (**O**, CLM-004).

| input | `EnglishTextNormalizer` output |
|---|---|
| `it's 5 pm.` | `it is 5 pm` |
| `It's 5 PM.` | `it is 5 pm` |
| `it is five p m` | `it is 5 p m` |
| `it's five p.m.` | `it is 5 p m` |
| `um I paid $20 [noise]` | `i paid $20` |
| `I paid twenty dollars` | `i paid $20` |
| `zero` | `0` |
| `o k` | `0 k` |
| `two thousand and five` | `2005` |
| `mr smith` | `mister smith` |
| `colour` | `color` |
| `set the timer for ten minute please` | `set the timer for 10 minute please` |

*Steps for the headline pair* `it's 5 pm.` vs `it is five p m`:
- Raw whitespace tokens give 3 reference tokens and 5 hypothesis tokens with no match: $S=3$, $I=2$, WER $=5/3=1.667$.
- After the normalizer: `it is 5 pm` vs `it is 5 p m`. `it`, `is`, `5` match; `pm`→`p` is a substitution; `m` is an insertion. WER $=2/4=0.50$, **not 0**.
- The normalizer fixed the contraction, the case, the period, and the number. It did **not** join the spelled-out letters `p m`, and it turns `p.m.` into `p m` as well.

*Other rows.*
- `um I paid $20 [noise]` vs `I paid twenty dollars` gives WER 0: the filler is deleted, the bracketed tag is deleted, and `twenty dollars` becomes `$20`.
- `o k` becomes `0 k`, because the letter `o` is read as the number zero: a normalizer can *create* a token that never existed.
- The timer example stays at WER $3/6=0.5$; normalization changed `ten` to `10` on both sides and nothing else.

*Devanagari rows (same run).*

| input | `EnglishTextNormalizer` | `BasicTextNormalizer` |
|---|---|---|
| `कम` (less) | `कम` | `कम` |
| `काम` (work) | `क म` | `क म` |
| `दिन` (day) | `द न` | `द न` |
| `नमस्ते दुनिया` | `नमसत दन य` | `नमस त द न य ` |

- `काम` has a spacing vowel sign (`Mc`) between two consonants. The sign becomes a space, so one word becomes two tokens.
- `दिन` and `दान` (donation) differ only in their vowel sign. Both normalize to `द न`, so a wrong word scores as correct.
  - The `दान` row is derived from the same Unicode rule, which the §06 check re-implements with `unicodedata` and asserts against the executed rows; it was not itself in the executed run (**D**, CLM-011).
- `नमस्ते` also loses its virama (`Mn`, deleted) under the English path, while the basic path turns it into a space. The two normalizers therefore disagree on the token count.

*Interpretation and limits.* "Whisper-normalized WER" is a well-defined number only together with the commit. A team that believes `it is five p m` scores 0 will misdiagnose 0.5 as model error. Non-Latin scripts need a normalizer validated for that script, or CER on unnormalized text with a declared space rule.

**Break cases:**
- normalizing only the hypothesis;
- running a different normalizer version in two evaluation runs;
- using the English normalizer on Hindi;
- trusting `jiwer` defaults to lowercase;
- spelled-out letters (`p m`, `a i`) and the `o`→`0` rewrite.

**Knowledge Check:** The normalizer turns spelled-out numbers into digits. Why does that choice not bias WER toward digit-emitting or word-emitting models, while not joining `p m` does bias it?

**Guided Practice:** (a) Predict the `EnglishTextNormalizer` output and WER for reference `it's 5 pm.` vs hypothesis `it is five pm`, then run it at the pin. (b) Score one ASR system's transcripts on 200 utterances under four transforms: none, `wer_default`, `wer_standardize`, and Whisper English. Tabulate WER and the five largest per-utterance changes.

**Feedback Contract:**
- *Expected Evidence*: (a) both sides become `it is 5 pm`, WER $=0$ (this exact pair was in the executed run). (b) A four-row table with commit hashes, plus examples that show which edits each transform removed.
- *Common Failure*: Reporting "normalized WER" without naming the function and commit; assuming a normalizer joins letters or handles non-Latin scripts.
- *Diagnostic Hint*: Print normalized reference and hypothesis side by side; count the tokens before and after normalization per language.
- *Concept to Revisit*: Normalizer as part of the metric; Unicode categories Mn and Mc.

**Learning Outcome:** Run, read, and version a normalizer, and predict which differences it does and does not remove.

*(Effort: 55m instruction, 30m practice)*

### Lesson 12.3 — Aggregation Rules, Bootstrap Intervals, and Paired Comparison

**Engineering Question:**
Which averaging rule produced this number, and how large must a difference be before you believe it?

**Concepts & Definitions:**

$$
\mathrm{WER}_{\text{pool}}=\frac{\sum_{u}E_u}{\sum_{u}N_u},\qquad
\mathrm{WER}_{\text{mean}}=\frac{1}{|U|}\sum_{u}\frac{E_u}{N_u},\qquad
\mathrm{WER}_{\text{dataset-avg}}=\frac{1}{|K|}\sum_{k\in K}\mathrm{WER}_{\text{pool},k}
$$

where:
- $u$ indexes utterances in the evaluation set $U$, and $|U|$ is their count;
- $E_u=S_u+D_u+I_u$ is utterance $u$'s error count, and $N_u>0$ is its reference length (words);
- $k$ indexes datasets in a benchmark $K$, and $\mathrm{WER}_{\text{pool},k}$ is the pooled WER on dataset $k$;
- all three are dimensionless.

Each rule is used by a real tool:
- **Pooled:** `jiwer` with list inputs, and `sclite`'s "Sum/Avg" row (**O**, CLM-001, CLM-009).
- **Mean of per-unit rates:**
  - `sclite`'s "Mean" row averages per-**speaker** rates. Its documented example shows Err 12.0 (Sum/Avg) versus 12.3 (Mean) (**O**, CLM-009).
  - `seed-tts-eval`'s `average_wer.py` reports `np.mean(wers)*100`, the mean of per-**utterance** WER. It also reports a `wers_below50` variant that drops utterances with WER $>0.5$ and counts them as `n_higher_than_50` (**O**, CLM-010).
- **Per-dataset average:** the Open ASR Leaderboard ranks models by the average WER across the datasets of a task, which weights each dataset equally whatever its size (**O**, CLM-008).

*Step-by-step.*
1. Pooled WER weights every reference word equally. The mean of per-utterance WER weights every utterance equally, so short utterances dominate it.
2. The two agree when all $N_u$ are equal, or when $E_u/N_u$ is the same for every utterance.
3. A filter such as "drop WER $>0.5$" removes exactly the catastrophic items (hallucinations, truncations) that a release must see. Report it next to the unfiltered number and the drop count, never instead of it.

- **Utterance bootstrap:** resample utterances with replacement $B$ times, recompute the pooled WER on each resample, and take the 2.5th and 97.5th percentiles of the replicates as a 95% interval.
- **Speaker (cluster) bootstrap:** resample speakers, carrying all their utterances.
- **Paired bootstrap:** draw one set of resampled indices and apply it to **both** systems. Compute the interval of $\mathrm{WER}_B-\mathrm{WER}_A$.

*Choosing the resampling unit (a derivation, not a citation).* The percentile bootstrap assumes the resampled units are independent draws from the population. Errors within an utterance, and utterances within a speaker, are correlated, so words are not independent samples. Resampling a unit finer than the unit of dependence treats correlated items as independent and understates the variance. It follows that the unit should be the coarsest one across which items can be assumed independent: the utterance when each speaker contributes one utterance, the speaker when speakers repeat (**D**, CLM-012; Lab B tests the prediction, CLM-029).

Two sources sit next to this practice:
- Bisani and Ney (ICASSP 2004) are the usual citation for bootstrap confidence intervals in ASR; their BootLog tool page shows sentence-wise and speaker-wise result files. The paper itself was not read, so no recommendation in this lesson is attributed to it (`TODO_VERIFY`, CLM-031).
- SCTK's `sc_stats` "statistically compares the performance of two or more ASR systems which have been run on identical test data". At the pin its `-t` option selects `mcn`, `mapsswe`, `sign`, `wilc`, `anovar`, or `std4` (**O**, CLM-013):
  - `mcn`: McNemar test on sentence errors;
  - `mapsswe`: Matched Pair Sentence Segment (Word Error), a matched-pair test on word errors per segment;
  - `sign` and `wilc`: the sign test and the Wilcoxon signed-rank test on paired scores;
  - `anovar`: analysis of variance across systems;
  - `std4`: the default group, McNemar + MAPSSWE + sign + Wilcoxon.
  - All of them are paired: they need both systems on identical test data, the same requirement as the paired bootstrap below.

**Mechanism Explanation:**

```mermaid
flowchart TD
    IDX["draw resampled indices once<br/>(utterances or speakers)"] --> A["System A:<br/>pooled WER on resample"]
    IDX --> B["System B:<br/>pooled WER on resample"]
    A --> DIFF["difference B - A"]
    B --> DIFF
    DIFF --> REP["repeat B times;<br/>2.5th / 97.5th percentiles"]
```
- Legend: B (in "repeat B times"): number of bootstrap replicates; pooled WER: total errors over total reference words of the resample.

Pairing removes each utterance's shared difficulty: a noisy clip is hard for both systems. Two unpaired intervals can therefore overlap while the paired interval of the difference excludes zero. A slice with 15 utterances can rarely support a strong claim. Give every slice its own interval and count.

**Break cases:** a headline built from per-utterance mean WER; a filtered mean reported as "WER"; bootstrapping words; independent resamples for the two systems; one speaker contributing most errors in a test set resampled by utterance.

**Worked Example 1 (three rules, same transcripts):**
*Input.* Utterance 1: reference `no thanks`, hypothesis `go thanks okay`, so $E_1=2$, $N_1=2$. Utterance 2: $E_2=0$, $N_2=18$.

*Steps.* Per-utterance rates are $1.0$ and $0$. Mean $=0.50$. Pooled $=2/20=0.10$.

*Result.* The same transcripts give 50% or 10%, a 5× gap, depending on the rule (**D**, CLM-011).

**Worked Example 2 (the `seed-tts-eval` filter):**
*Input.* Four TTS utterances with $E=(0,1,0,4)$ and $N=(10,10,10,2)$.

*Steps.*
- Per-utterance WER $=(0,0.1,0,2.0)$, mean $=0.525$.
- `wers_below50` drops the 2.0 item: mean $=0.1/3=0.0333$, with `n_higher_than_50` $=1$.
- Pooled $=5/32=0.15625$.

*Result.* 52.5%, 3.3%, or 15.6% from one set of outputs. The filtered number hides the one catastrophic utterance (**D**, CLM-011).

**Worked Example 3 (utterance bootstrap, synthetic):**
*Input.* 100 utterances of 10 words; utterances 1–8 have one error each, the rest none. Pooled WER $=8/1000=0.008$.

*Steps.* Use 1,000 utterance resamples with `random.Random(0)`, and take the 25th and 975th sorted replicates.

*Result.* The 95% interval is $[0.003,0.014]$. It is wide relative to 0.008 because only eight utterances carry errors. Another seed moves the endpoints slightly. The interval illustrates the method; it is not a quality result (**D**, CLM-012).

**Knowledge Check:** Why can two unpaired 95% intervals overlap while the paired interval of the difference excludes zero? When is a speaker bootstrap required instead of an utterance bootstrap?

**Guided Practice:** (a) For $E=(1,1,6)$ and $N=(5,5,30)$, compute pooled and per-utterance mean WER. (b) On your set, compute pooled WER with an utterance bootstrap and a speaker bootstrap for one system, and a paired interval for two systems, all with stored seeds and indices.

**Feedback Contract:**
- *Expected Evidence*: (a) pooled $=8/40=0.20$; mean $=(0.2+0.2+0.2)/3=0.20$. The rules agree here because every utterance has the same rate. (b) Three intervals with replicate count and seed, and the resampled indices saved and reused for both systems.
- *Common Failure*: Resampling the two systems independently; comparing a `seed-tts-eval` number with a `jiwer` corpus number.
- *Diagnostic Hint*: If the paired and unpaired intervals have the same width, check whether the paired code actually reuses the indices.
- *Concept to Revisit*: Aggregation rule; resampling unit.

**Learning Outcome:** Name the aggregation rule behind any WER, convert between rules from raw counts, and decide comparisons with paired intervals.

*(Effort: 55m instruction, 35m practice)*

### Lesson 12.4 — Listening Tests: ACR MOS and MUSHRA with Honest Intervals

**Engineering Question:**
How should listeners rate speech, and how many ratings separate two systems?

**Concepts & Definitions:**

- **ACR MOS:** listeners rate each stimulus on its own on a five-category scale, and the mean opinion score (MOS) is the mean rating (**O**, CLM-014).
  - **ITU-T P.800 (08/96), laboratory tests:** the opinion scale is scored Excellent = 5, Good = 4, Fair = 3, Poor = 2, Bad = 1, and the mean of the scores is the MOS. A note warns that older 4..0 codings must be raised by one before comparison. Annex B specifies Absolute Category Rating (ACR).
  - **ITU-T P.808 (06/21), crowdsourced ACR:** a test is split into Qualification, Training, and Rating jobs.
    - Each rating job should contain gold-standard and trapping questions, whose answers are known to or expected by the experimenter; a trapping question asks the worker to select a specific answer. The Recommendation suggests one of each per 10 stimuli (§6.3.8).
    - Two-eared headphones are recommended and checked at the start of each rating job; the listening level is set to a comfortable level (§6.3.4).
    - Listeners without normal hearing, or who misuse the system, are excluded.
    - Minimum votes per stimulus and rater-count thresholds were not found in this reading: `TODO_VERIFY`.
- **MUSHRA (ITU-R BS.1534-3, 2015-10):** a "double-blind multi-stimulus test method with hidden reference and hidden anchors" for intermediate audio quality (**O**, CLM-015). From the full text:
  - **Scale (§5.4):** a continuous quality scale divided into five equal intervals labelled Excellent, Good, Fair, Poor, Bad. Scores are normalized to 0–100, where 0 is the bottom of "bad" (§9).
  - **Stimuli (§5.1):** an open reference, a hidden reference, and at least two anchors. The standard anchor is the original low-pass filtered at 3.5 kHz; the mid anchor is filtered at 7 kHz.
  - **Trial size (§5.3):** no more than 12 signals per trial, for example 9 systems, 2 anchors, and 1 hidden reference.
  - **Post-screening (§4.1.2):** exclude an assessor who rates the hidden reference below 90 on more than 15% of items, or the mid anchor above 90 on more than 15% of items. If more than 25% of assessors rate the mid anchor above 90 on an item, do not exclude anyone on that item.
  - **Panel size (§4.2):** with tight control, "no more than 20 assessors are often sufficient".
- **Comparison MOS (CMOS):** a paired preference rating between two stimuli. Seed-TTS uses CMOS for subjective comparison (**O**, CLM-023).

$$
\mathrm{CI}_{95}=\bar x\pm t_{0.975,\,n-1}\,\frac{s}{\sqrt n}
$$

where:
- $\bar x$: mean of $n$ ratings (scale units: 1–5 for ACR, 0–100 for MUSHRA);
- $s$: sample standard deviation of the ratings (same units);
- $n$: number of ratings treated as independent;
- $t_{0.975,\,n-1}$: the 97.5th percentile of Student's $t$ with $n-1$ degrees of freedom (dimensionless).

*Step-by-step.*
1. $s/\sqrt n$ is the standard error of the mean. The $t$ quantile widens the interval for small $n$, because $s$ is itself estimated.
2. The quantiles used here are **computed**, not copied from a table. The §06 check evaluates the regularized incomplete beta function with a standard-library continued fraction and inverts the CDF by bisection. This gives $t_{0.975,4}=2.7764$, $t_{0.975,9}=2.2622$, $t_{0.975,19}=2.0930$, and $t_{0.975,99}=1.9842$ (**D**, CLM-016).
3. The formula assumes independent ratings. Ratings by one listener, or of one sentence, are correlated, so the honest $n$ lies between the number of listeners and the number of ratings. A bootstrap over listeners and items (Lesson 12.3) respects this structure.
4. BS.1534-3 §10.5 asks reports to state significance levels and suggests confidence intervals or error bars. It notes that 0.05 is "traditionally chosen"; there is no "correct" level (**O**, CLM-015).

**Mechanism Explanation:**

ACR judges each stimulus in isolation, so listeners' scale use (some never give 5) adds variance. MUSHRA shows all conditions side by side against an open reference, which gives "a high degree of resolution". The cost is that grades are relative to the reference and anchors in the trial: change the anchors and the numbers move (BS.1534-3 recitals and §5.1; **O**, CLM-015). MUSHRA was designed for intermediate-quality audio systems (codecs, bandwidth-limited channels). For TTS it needs a meaningful reference, such as natural speech of the same text and speaker. Zero-shot synthesis often has no such reference, which is why CMOS and ACR dominate TTS papers.

**Break cases:**
- MOS from five listeners reported without an interval;
- intervals computed as if 200 ratings from 8 listeners were 200 independent draws;
- "MUSHRA" run without a hidden reference or anchors (the Recommendation itself says the name is often misused);
- crowd raters with no headphone check, gold-standard, or trapping questions (P.808).

**Worked Example 1 (ACR interval):**
*Input.* Five ratings 4, 5, 3, 4, 4.

*Steps.*
- $\bar x=4.0$.
- Squared deviations sum to 2, so $s=\sqrt{2/4}=0.7071$.
- Standard error $=0.7071/\sqrt5=0.3162$.
- Half-width $=2.7764\times0.3162=0.878$.

*Result.* $4.0\pm0.88$, spanning about 3.1 to 4.9 (**D**, CLM-016).

**Worked Example 2 (sample size):**
*Input.* $s=1.4$.

*Steps.*
- $n=10$: half-width $=2.2622\times1.4/\sqrt{10}=1.0015$.
- $n=100$: half-width $=1.9842\times1.4/10=0.2778$.

*Result.* Ten times more independent ratings shrink the half-width by about 3.6×. That is more than $\sqrt{10}=3.16$ because the $t$ quantile also falls (**D**, CLM-016).

**Worked Example 3 (MUSHRA post-screening):**
*Input.* An assessor grades 12 items.

*Steps.*
- If they rate the hidden reference below 90 on 2 items, that is $2/12=16.7\%>15\%$: exclude them.
- With 1 item, $8.3\%$: keep them.
- If 6 of 20 assessors (30% $>25\%$) rate the mid anchor above 90 on item 7, item 7's mid-anchor scores cannot be used to exclude anyone.

*Result.* Post-screening is a counted rule applied before aggregation, and it is reported with the number of excluded assessors (**O**, CLM-015).

**Worked Example 4 (P.808 screening load):**
*Input.* A crowdsourced rating job presents 40 stimuli.

*Steps.* At one gold-standard and one trapping question per 10 stimuli, the job adds $2\times40/10=8$ screening items, so a worker answers 48 items and $8/48=16.7\%$ of their time goes to screening.

*Result.* Screening is a budgeted cost, and the excluded-worker count belongs in the report next to the MOS (**D** from CLM-014).

**Knowledge Check:** Why does MUSHRA require a hidden reference *and* anchors, and what does each one detect? What does a P.808 trapping question detect that a gold-standard question does not?

**Guided Practice:** (a) Compute the 95% half-width for 20 ratings with $s=12$ on the MUSHRA scale. (b) Run a 12-item, 3-system ACR test with at least 8 listeners. Report MOS with a $t$-interval that treats ratings as independent and with a listener-and-item bootstrap.

**Feedback Contract:**
- *Expected Evidence*: (a) $2.0930\times12/\sqrt{20}=5.616$ points. (b) Both intervals, listener and item counts, and a sentence on why the bootstrap is wider (if it is).
- *Common Failure*: Using $z=1.96$ for small $n$; calling a single-stimulus slider test "MUSHRA"; skipping post-screening.
- *Diagnostic Hint*: Plot per-listener means; a listener whose mean is two points below the others dominates a small panel.
- *Concept to Revisit*: Unit of independence; hidden reference.

**Learning Outcome:** Design an ACR or MUSHRA test with screening, and report an interval whose $n$ matches its independence structure.

*(Effort: 55m instruction, 30m practice)*

### Lesson 12.5 — Predicted MOS and Automatic Judges

**Engineering Question:**
When can a learned predictor or an audio-LLM judge stand in for listeners?

**Concepts & Definitions:**

- **Predicted MOS:** a model that maps audio to an estimated MOS, trained on human ratings. Learned MOS predictors began with MOSNet (2019); DNSMOS and NISQA target enhancement and telephony quality.
- **UTMOS (VoiceMOS Challenge 2022):** an ensemble of **strong** and **weak** learners (**O**, CLM-017).
  - Strong learners fine-tune SSL models, adding contrastive learning, listener-dependent prediction, and phoneme encoding (with ASR output as auxiliary input) in the paper's system.
  - Weak learners fit non-neural regressors on SSL features.
  - Final predictions **stack** the two.
  - Listener dependence: training adds a "mean listener" whose target is the average score. At inference the mean-listener embedding is used, because the real listener is unknown.
- **The runnable UTMOS predictor is not in the paper repo.**
  - The `sarulab-speech/UTMOS22` README points quick prediction to the Hugging Face Space `sarulab-speech/UTMOS-demo` (`predict.py --mode predict_file`).
  - At Space revision `47212055c2ecfb02d40cec2395233b83295d3d30`, `score.py::Score.score` does the following (**O**, CLM-018):
    - loads one checkpoint, which its docstring calls the "UTMOS strong learner";
    - resamples input to 16 kHz;
    - sets `domains = 0` and `judge_id = 288` for every clip;
    - returns `output.mean(dim=1) * 2 + 3`.
  - `lightning_module.py::construct_model` at the same revision builds only an SSL feature extractor (`wav2vec_small.pt`) and a `DomainEmbedding(3, 128)`. `PhonemeEncoder` is imported but not instantiated, and the scoring batch holds only `wav`, `domains`, and `judge_id`. **The demo uses no phoneme input** (**O**, CLM-018).
  - The listener-dependent head is `LDConditioner(judge_dim=128, num_judges=3000)`; `judge_id = 288` selects one fixed row of that judge-embedding table. Nothing in the Space says that row is the paper's mean listener, so treat 288 as an arbitrary but fixed index, not as "the mean listener".
  - So the demo is a single strong learner without phoneme encoding, not the paper's stacked ensemble.
- **Evaluation of predictors:** the VoiceMOS Challenge 2022 reports MSE, LCC, and SRCC at the utterance and system levels. It notes that for ranking synthesis systems, SRCC is the metric of most interest (**O**, CLM-019).
- **Audio-LLM judges:** large audio-language models prompted or fine-tuned to rate or compare speech.
  - SpeechJudge reports that the best model it tested, Gemini-2.5-Flash, agreed with human naturalness preferences less than 70% of the time.
  - Beyond Naturalness probes 4 MOS predictors and 4 audio-LLM judges on 860 utterances rated by trained linguists. MOS predictors track acoustic and prosodic properties, while judges catch mainly word-level errors depending on the prompt.
  - Beyond Naturalness's own Limitations note that its controlled synthetic errors give an upper bound on detection (**O**, CLM-020; all author-reported).

$$
\hat y = 2\,\bar o + 3,\qquad \bar o=\frac{1}{F}\sum_{f=1}^{F}o_f
$$

where:
- $o_f$: the strong learner's frame-level output at frame $f$ (dimensionless);
- $F$: number of output frames for the clip;
- $\bar o$: mean over frames;
- $\hat y$: predicted MOS on the 1–5 scale when $\bar o\in[-1,1]$. The code does not clip, so values outside 1–5 are possible if $\bar o$ leaves that range.

*Step-by-step.* The affine map sends $\bar o=-1\to1$, $0\to3$, $0.5\to4$, and $1\to5$. The model is trained in a normalized space, and the Space converts back. Any change of checkpoint, judge ID, or domain ID changes the number, so all three are part of the predictor's identity (**O**, CLM-018).

**Mechanism Explanation:**

A predictor learns the rating distribution of its training listeners, systems, and domains. UTMOS adds data-domain and listener-dependent learning precisely because test sets differ from training sets (**O**, CLM-017). Out of domain (new languages, codec artefacts, expressive or long-form speech), its ranking can diverge from listeners'. The 2025 AudioMOS Challenge extends automatic MOS prediction to synthetic speech, music, and general audio (**O**, CLM-021), which is evidence that domain coverage is still an open problem. A predictor can replace listeners only after it has reproduced the listener **ranking** (SRCC at the system level) on the systems in question (**H**, CLM-030).

**Break cases:**
- predicted MOS reported as "MOS";
- the demo strong learner described as "UTMOS" with the paper's ensemble numbers, or as using phonemes or the mean listener;
- comparing UTMOS across revisions or sample rates;
- using an audio-LLM judge on fine naturalness differences;
- ranking systems by utterance-level LCC instead of system-level SRCC.

**Worked Example (system-level agreement):**
*Input.* Three systems. Listener MOS: A 3.6, B 3.9, C 4.1. Predicted: A 3.8, B 4.0, C 3.9.

*Steps.* Listener ranks are (3, 2, 1); predicted ranks are (3, 1, 2). The rank differences are $(0,1,1)$, so $\sum d^2=2$ and SRCC $=1-6\cdot2/(3\cdot8)=0.5$.

*Result.* The predictor swaps the top two systems. With three systems, SRCC can only take the values $\{-1,-0.5,0.5,1\}$, so a one-swap error already costs half the scale. Ranking validation needs more systems or a paired listener test on the top two (**D**, CLM-011).

**Knowledge Check:** Why is system-level SRCC the right check for a release ranking, and why is three systems too few to estimate it?

**Guided Practice:** (a) With listener MOS (3.1, 3.4, 3.9, 4.2) and predicted (3.3, 3.2, 4.0, 4.1), compute SRCC. (b) Pin the UTMOS Space revision and score two TTS systems' outputs at their native sample rate and after resampling to 16 kHz. Record any change.

**Feedback Contract:**
- *Expected Evidence*: (a) Listener ranks (4, 3, 2, 1) and predicted ranks (3, 4, 2, 1); $\sum d^2=2$; SRCC $=1-12/60=0.8$. (b) Space revision, checkpoint name, judge and domain IDs, and per-system means at both rates.
- *Common Failure*: Treating a correlation from the challenge paper as proof of validity on your systems.
- *Diagnostic Hint*: Listen to the items with the largest predictor–listener gap before trusting either.
- *Concept to Revisit*: Domain shift of learned metrics; ranking versus calibration.

**Learning Outcome:** Pin, run, and validate a MOS predictor, and state when it may and may not replace a listening test.

*(Effort: 55m instruction, 30m practice)*

### Lesson 12.6 — TTS Speaker Similarity and Intelligibility

**Engineering Question:**
What do "SIM 0.66" and "WER 2.1%" on synthesized speech measure, and with which models?

**Concepts & Definitions:**

- **Speaker similarity (SIM):** cosine similarity between speaker embeddings of the prompt (reference) audio and the synthesized audio.
  - Seed-TTS computes SIM as the cosine of embeddings from WavLM-large fine-tuned for speaker verification (**O**, CLM-023).
  - At the pinned `seed-tts-eval` commit, `cal_sim.sh` runs UniSpeech's `verification_pair_list_v2.py --model_name wavlm_large`, then averages the cosines (**O**, CLM-010).
- **Embedder dependence:**
  - Voicebox measures similarity with a WavLM-TDCNN embedder (as VALL-E does) and also with ECAPA-TDNN.
  - It reports that the ranking of two vocoder configurations (EnCodec vs HiFi-GAN resynthesis) depends on the embedder used (**O**, CLM-024).
  - SIM is a model-relative cosine, not a percentage of "same voice" (**D**, CLM-025).
- **Intelligibility as ASR-WER:** transcribe the synthesized audio with a fixed ASR model and compute WER against the input text.
  - Seed-TTS uses Whisper-large-v3 for English and Paraformer-zh for Chinese (**O**, CLM-023).
  - At the pinned commit, `run_wer.py::process_one` removes punctuation except the apostrophe, lowercases English (or splits Chinese into characters), and calls `jiwer.compute_measures`. It does **not** apply Whisper's `EnglishTextNormalizer`, so `5` vs `five` remains an error (**O**, CLM-010).

$$
\mathrm{SIM}(a,b)=\frac{e(a)\cdot e(b)}{\lVert e(a)\rVert\,\lVert e(b)\rVert}
$$

where:
- $a$: prompt (reference speaker) audio; $b$: synthesized audio;
- $e(\cdot)\in\mathbb{R}^m$: speaker embedding from one named, pinned model; $m$ is its dimension;
- SIM $\in[-1,1]$ is dimensionless.

*Step-by-step.* For unit vectors SIM $=\cos\theta$, where $\theta$ is the angle between embeddings. Two embeddings 30° apart give SIM $=0.866$. The same pair of audios gives a different $\theta$ under a different $e(\cdot)$, because each model's geometry is learned separately. Absolute SIM values, and sometimes rankings, are therefore comparable only under the same embedder (**D**, CLM-025).

**Mechanism Explanation:**

```mermaid
flowchart LR
    TXT["input text"] --> TTS["TTS system"]
    PR["prompt audio"] --> TTS
    TTS --> WAV["synthesized audio"]
    WAV --> ASR["fixed ASR<br/>(Whisper-large-v3 / Paraformer-zh)"] --> NW["normalize + WER<br/>vs input text"]
    WAV --> EMB["speaker embedder<br/>(WavLM-large SV)"]
    PR --> EMB
    EMB --> COS["cosine SIM"]
```
- Legend: SV: speaker-verification fine-tuned; WER here measures ASR-judged intelligibility, so it inherits the ASR model's own errors and biases.

ASR-WER on TTS output measures what one ASR model can recover, not what listeners understand. Three things push it around:
- an ASR model that is strong on clean read speech can hide TTS mispronunciations through its language model;
- an ASR model with a different normalizer can inflate number errors;
- a TTS system that copies the prompt's noise can lower ASR accuracy.

The three seed-tts-eval choices (ASR model, text cleanup, mean-of-utterance aggregation) together define the benchmark's numbers (**O**, CLM-010).

**Break cases:**
- comparing SIM from WavLM-large with SIM from ECAPA;
- computing SIM against a resynthesized prompt in one paper and the raw prompt in another;
- ASR-WER with a different ASR model or normalizer;
- intelligibility reported from a mean of per-utterance WER without the filter count.

**Worked Example:**
*Input.* Synthesized text `pay 5 dollars`, input text `pay five dollars`; the ASR outputs the digit.

*Steps.*
- Under `seed-tts-eval` cleanup: tokens `pay 5 dollars` vs `pay five dollars`, so $S=1$ and WER $=1/3$.
- Under Whisper's normalizer, both become `pay $5`, so WER $=0$.
- SIM: embeddings at 30° give 0.866 under embedder X; the same pair may sit at a different angle under embedder Y.

*Result.* The same audio is "33% WER" or "0% WER" depending on the text cleanup. This is a normalizer effect from Lesson 12.2, now inside a TTS benchmark (**D**, CLM-011).

**Knowledge Check:** Why can a TTS system's ASR-WER improve when the evaluation ASR model is upgraded, with no change to the TTS system?

**Guided Practice:** (a) Two unit embeddings have dot product 0.5. What is the angle, and what SIM would be reported? (b) Score two TTS systems with two speaker embedders and two ASR models, and report whether either ranking flips.

**Feedback Contract:**
- *Expected Evidence*: (a) 60°, SIM $=0.5$. (b) A 2×2 table per metric with model names, revisions, and the aggregation rule.
- *Common Failure*: Copying a paper's SIM to compare with your own embedder's SIM.
- *Diagnostic Hint*: Compute SIM between two natural recordings of the same speaker first; that gives the ceiling for that embedder.
- *Concept to Revisit*: Embedder-relative metrics; ASR as a measuring instrument.

**Learning Outcome:** Report SIM and ASR-WER with the embedder, ASR model, normalizer, and aggregation rule, and test whether a ranking survives a change of instrument.

*(Effort: 50m instruction, 30m practice)*

### Lesson 12.7 — Throughput and Latency Metrics: RTF, RTFx, and Percentiles

**Engineering Question:**
Is the system fast enough for every request, and does the reported speed metric measure that?

**Concepts & Definitions:**

$$
\mathrm{RTF}=\frac{T_{\text{proc}}}{T_{\text{audio}}},\qquad
\mathrm{RTFx}=\frac{T_{\text{audio}}}{T_{\text{proc}}}=\frac{1}{\mathrm{RTF}},\qquad
P(\text{at least one tail event in }k)=1-q^{k}
$$

where:
- $T_{\text{audio}}$: total duration of the audio processed (s);
- $T_{\text{proc}}$: wall-clock processing time for it (s);
- RTF $<1$ means faster than real time; RTFx is its inverse, so higher is better. The Open ASR Leaderboard reports RTFx as total audio duration over transcription time (Eq. 1) (**O**, CLM-008);
- $q$: probability that one request is below the latency percentile considered (for p99, $q=0.99$);
- $k$: independent requests (or turns) in a session.

*Step-by-step.*
1. RTF and RTFx are throughput ratios. A batched measurement can have huge RTFx while a single request still waits a long time. Neither says when the first word arrives; that is a streaming metric (Speech Module 11).
2. **Nearest-rank percentile:** sort $n$ latencies; $p_q$ is the value at rank $\lceil q\,n\rceil$.
3. Tail exposure compounds. If each turn independently exceeds p99 with probability 0.01, a 30-turn session sees at least one such turn with probability $1-0.99^{30}=0.260$, and a 100-turn session with probability $0.634$. Real sessions are not independent (load is shared), so this is an illustration of compounding, not a forecast (**D**, CLM-026).
4. **Sourced delay values and their scope.** ITU-T G.114 (05/2003) §4 says that below 150 ms one-way delay most applications experience "essentially transparent interactivity", and recommends not exceeding 400 ms one-way for general network planning; highly interactive tasks can be affected by much lower delays (**O**, CLM-027).
   - These are **network one-way (mouth-to-ear) transmission** planning values. They are not an ASR latency target, a TTS first-audio target, or a voice-agent turn budget.
   - A conversational turn adds endpointing, recognition, response generation, and synthesis on top of transmission. Using 150 ms or 400 ms as a pass/fail line for an ASR or TTS model misapplies the Recommendation.
   - Product turn budgets are requirements that Speech Module 13 owns; this module sourced none.

**Mechanism Explanation:**

The Open ASR Leaderboard reports two findings (**O**, CLM-008):
- Conformer-encoder plus Transformer-decoder systems had the best average WER;
- CTC and TDT decoders had the best RTFx.

So accuracy and throughput trade off across architectures. Report a speed number with hardware, batch size, precision, and whether audio loading is timed; for latency, add the request count, percentile method, and offered load.

**Break cases:**
- RTFx from batch 64 used to promise single-user latency;
- p99 from 20 requests;
- mean latency only;
- excluding timed-out requests from the latency distribution;
- quoting G.114's 150 ms or 400 ms as an ASR or TTS model budget.

**Worked Example 1 (RTF and RTFx):**
*Input.* 3,600 s of audio transcribed in 90 s.

*Steps.* RTFx $=3600/90=40$. RTF $=90/3600=0.025$.

*Result.* 40× faster than real time on this batch configuration (**D**, CLM-026).

**Worked Example 2 (percentiles):**
*Input.* 20 sorted latencies (ms): 180, 185, 190, 190, 195, 200, 200, 205, 210, 210, 215, 220, 225, 230, 240, 250, 260, 300, 650, 1400.

*Steps.*
- Mean $=5955/20=297.75$ ms.
- Median (ranks 10 and 11) $=212.5$ ms.
- p95 is at rank $\lceil0.95\times20\rceil=19$, so p95 $=650$ ms.

*Result.* The mean hides a tail more than twice its size. With 20 samples, p99 is simply the maximum and cannot be estimated meaningfully (**D**, CLM-026).

**Knowledge Check:** Why is RTFx not a latency metric, and which measurement would you add to make a latency claim?

**Guided Practice:** (a) A 600 s file is processed in 48 s: compute RTF and RTFx. (b) Measure p50/p95/p99 over at least 1,000 single requests at two offered loads, and report RTFx at batch 1 and at your production batch size.

**Feedback Contract:**
- *Expected Evidence*: (a) RTF $=0.08$, RTFx $=12.5$. (b) A table with request counts, percentile method, offered load, hardware, and timeout count.
- *Common Failure*: Quoting a leaderboard RTFx as your latency.
- *Diagnostic Hint*: Plot the latency CDF; a step near the timeout means requests are being truncated, not served.
- *Concept to Revisit*: Throughput vs latency; tail compounding.

**Learning Outcome:** Report speed as a throughput ratio and a latency distribution with their conditions, and refuse latency targets without a source whose scope matches the measured path.

*(Effort: 45m instruction, 30m practice)*

## 05 Literature & Production Source Map

**REFERENCE / BASELINE**

- [Robust Speech Recognition via Large-Scale Weak Supervision (Whisper)](https://arxiv.org/abs/2212.04356) — Radford et al. (ICML 2023). Reading pointer: §4.4 "Text Normalization" and Fig. 10, the overfitting risk and the WSJ/CallHome/Switchboard comparison (CLM-006).
- [Bootstrap Estimates for Confidence Intervals in ASR Performance Evaluation](https://doi.org/10.1109/ICASSP.2004.1326009) — Bisani and Ney (ICASSP 2004, vol. 1, pp. 409–412). Citation and the authors' BootLog tool page verified; paper content `TODO_VERIFY` (CLM-031).
- ITU-R BS.1534-3 (10/2015), *Method for the subjective assessment of intermediate quality level of audio systems* (MUSHRA). Full text read 2026-11-30. Reading pointers: §4.1.2 (post-screening), §4.2 (panel size), §5.1 (anchors), §5.3–5.4 (presentation and grading scale), §9 (0–100 normalization), §10.5 (significance) (CLM-015).
- ITU-T [P.800](https://www.itu.int/rec/T-REC-P.800-199608-I) (08/96) and [P.808](https://www.itu.int/rec/T-REC-P.808) (06/21): ACR and crowdsourced ACR. Reading pointers: P.800 opinion-scale scoring and Annex B; P.808 §6 (Qualification, Training, Rating jobs), §6.3.4 (headphones, level), §6.3.8 (gold-standard and trapping questions) (CLM-014).
- ITU-T [G.114](https://www.itu.int/rec/T-REC-G.114-200305-I) (05/2003), *One-way transmission time*: §4, the 150 ms and 400 ms one-way network planning values. Scope: transmission delay, not model or turn latency (CLM-027).
- [The VoiceMOS Challenge 2022](https://arxiv.org/abs/2203.11389) — Huang et al. (Interspeech 2022): utterance- and system-level MSE, LCC, and SRCC (CLM-019).
- [UTMOS](https://arxiv.org/abs/2204.02152) — Saeki et al. (2022): §3, strong/weak learners, listener dependence, mean listener, stacking (CLM-017).
- [WavLM](https://arxiv.org/abs/2110.13900) — Chen et al. (2021) and [ECAPA-TDNN](https://arxiv.org/abs/2005.07143) — Desplanques et al. (2020): the speaker-embedding backbones behind SIM. Cited for identity, not results.
- Origins of learned quality predictors, cited for lineage only (not re-read): [MOSNet](https://arxiv.org/abs/1904.08352) (2019), [DNSMOS](https://arxiv.org/abs/2010.15258) (2020), [NISQA](https://arxiv.org/abs/2104.09494) (2021).

**CURRENT DEFAULT** (the module's recommended baseline, derived from CLM-001, CLM-003, CLM-008, CLM-012, CLM-015, and CLM-019; not an adoption survey):
- pooled WER after a named, versioned normalizer, with utterance or speaker bootstrap intervals and per-slice results;
- paired comparison for decisions;
- for TTS: a listening test (ACR, CMOS, or MUSHRA with reference and anchors) with listener-aware intervals, plus SIM and ASR-WER with named models and the aggregation rule;
- speed as RTFx with its conditions, plus latency percentiles with $n$.

**WORKLOAD-DEPENDENT:** the normalizer for each language; CER vs WER; resampling unit; listening-test design (ACR vs CMOS vs MUSHRA); MOS predictor (only after system-level validation); speaker embedder; ASR model for intelligibility.

**FRONTIER / NEWER WORK (2025–2026; author-reported, scoped to the authors' data):**
- [Open ASR Leaderboard](https://arxiv.org/abs/2510.06961) — Srivastav et al. (arXiv, Oct 2025; v4). §2.3: Whisper-style normalization, ranking by per-dataset average WER, RTFx Eq. 1; 86 systems and 12 datasets (CLM-008). It changes the CURRENT DEFAULT in one way: report RTFx alongside WER, and state the cross-dataset averaging rule. No leaderboard numbers are imported, because they change between versions.
- [The AudioMOS Challenge 2025](https://arxiv.org/abs/2509.01336) — Huang et al. (arXiv, Sep 2025): automatic MOS prediction extended to synthetic speech, music, and audio (CLM-021).
- [SpeechJudge](https://arxiv.org/abs/2511.07931) — Zhang et al. (arXiv, Nov 2025): best tested model under 70% agreement with human naturalness preferences; trains a generative reward model, SpeechJudge-GRM (CLM-020).
- [Beyond Naturalness](https://arxiv.org/abs/2608.09930) — Bamgbose et al. (arXiv, Aug 2026; v2): MOS predictors and audio-LLM judges cover different error types; controlled errors give an upper bound on detection (CLM-020).
- [Meta Audiobox Aesthetics](https://arxiv.org/abs/2502.05139) — Tjandra et al. (Feb 2025), abstract level: a no-reference, per-item predictor whose annotation guidelines split perception into four axes; reported comparable or superior to human-MOS-based baselines. Axis names and numbers `TODO_VERIFY` (CLM-022).
- Older but not yet in the default:
  - [SpeechBERTScore](https://arxiv.org/abs/2401.16812) (2024): abstract reports better correlation with human ratings than MCD and a MOS predictor (CLM-021).
  - [TTSDS](https://arxiv.org/abs/2407.12707) — Minixhofer et al. (SLT 2024), abstract level: per-factor (prosody, speaker identity, intelligibility, ...) distribution distances to real speech and noise, averaged unweighted; reported to correlate strongly with human evaluation over 35 systems from 2008–2024 (CLM-022).
  - [T05](https://arxiv.org/abs/2409.09305), the UTMOSv2 lineage — Baba et al. (SLT 2024), abstract level: SSL features fused with a pretrained image classifier on spectrograms; first on 7 of 16 VoiceMOS 2024 Track 1 metrics and second on the other 9 (CLM-022).
- [What is lost in Normalization?](https://arxiv.org/abs/2409.02449) — Manohar et al. (2024): Indic-script normalization pitfalls (CLM-007).

These strengthen rather than replace the default: listeners remain the reference, and every automatic judge needs validation on the systems being compared.

**LEGACY / INSUFFICIENT:** WER without its normalizer and commit; per-utterance mean or filtered mean reported as "WER"; dropped no-speech items; MOS without an interval or listener count; "MUSHRA" without hidden reference and anchors; predicted MOS called MOS; SIM without the embedder; RTFx presented as latency; mean latency only; network-delay planning values used as model budgets.

**PRODUCTION SOURCE TRACE** (static reading unless marked executed)

- `openai/whisper@86098128c0b4f24f0e2aa2994de830614b474227` (CLM-003, CLM-004, CLM-005):
  - `whisper/normalizers/english.py::EnglishTextNormalizer.__call__` (about line 528): lowercase → bracket and parenthesis removal → `ignore_patterns` fillers → replacers → `remove_symbols_and_diacritics(keep=".%$¢€£")` → `standardize_numbers` → `standardize_spellings` → whitespace collapse.
  - `whisper/normalizers/basic.py::remove_symbols_and_diacritics` (NFKD; `Mn`→"", other `M`/`S`/`P`→" ") and `remove_symbols` (NFKC; all `M`/`S`/`P`→" ").
  - **Executed** 2026-11-30 (Lesson 12.2 tables).
- `jitsi/jiwer@2227002889f20f3fb19d523eeb322732cb67b431` (CLM-001, CLM-002):
  - `src/jiwer/process.py::process_words`: per-pair `Levenshtein.opcodes`, pooled sums, `if num_rf_words == 0: wer = num_insertions`, WER and MER denominators.
  - `process_characters`: same path over characters; `cer=result.wer`.
  - `src/jiwer/transformations.py`: `wer_default`, `wer_standardize`, `cer_default`.
  - `src/jiwer/measures.py::cer`.
- `usnistgov/SCTK@9688a26882a688132a5e414cadcb4c19b6fffaba` (CLM-009, CLM-013):
  - `doc/outputs.htm`: Sum/Avg row `| 51 1406 | 89.8 9.3 0.9 1.8 12.0 74.5 |` vs Mean row `| 17.0 468.7 | 89.7 9.5 0.8 1.9 12.3 76.8 |`.
  - `src/sclite/sc_stats.c` usage string `-t [ mcn | mapsswe | sign | wilc | anovar | std4 ]` and `doc/sc_stats.htm` (CLM-013).
- `BytedanceSpeech/seed-tts-eval@752f4297f090c46bb1a55a1f7439e5944ddefe8d` (CLM-010):
  - `run_wer.py::process_one`: punctuation strip, lowercase or character split, `jiwer.compute_measures`.
  - `average_wer.py`: `np.mean(wers)` and `wers_below50`.
  - `cal_sim.sh`: UniSpeech `wavlm_large` cosine, then mean.
- `sarulab-speech/UTMOS22@2d6d612cdf5bc610fde1a1b913c2d6c6fac8e063`: `README.md` points inference to the Space; the repo holds the training and stacking code (CLM-018).
- Hugging Face Space `sarulab-speech/UTMOS-demo@47212055c2ecfb02d40cec2395233b83295d3d30` (last modified 2023-12-19), `score.py::Score.score`:
  - resample to 16 kHz;
  - `domains=0`, `judge_id=288`;
  - `output.mean(dim=1)*2+3`;
  - checkpoint `epoch=3-step=7459.ckpt`;
  - `lightning_module.py::construct_model`: SSL extractor plus `DomainEmbedding(3,128)` only, no `PhonemeEncoder`; `LDConditioner(judge_dim=128, num_judges=3000)` (CLM-018).
- Scope: these are reference tools, not the only valid implementations. A number is reproducible only with the tool, its commit, and its configuration.

### LAYER 2: ENGINEERING PRACTICE LAYER

## 06 Engineering Labs

All labs follow `PREDICT → BUILD → MEASURE → EXPLAIN → BREAK → IMPROVE → FALSIFY`.

### LAB A — A Versioned WER Harness and Normalizer Sensitivity

- **Hardware:** CPU.
- **Objective:** build a harness that reports $H,S,D,I$, pooled WER, MER, and CER with a declared, pinned normalizer. Show how far the normalizer alone moves the number.
- **Pre-Registered Hypothesis:** on conversational or numeric audio, switching between `wer_default`, `wer_standardize`, and Whisper English moves pooled WER by more than the paired bootstrap interval between two adjacent model sizes (**H**, CLM-028).
- **Independent Variables:** normalizer and its commit, token unit (word or character), space rule, empty-reference policy, language/script.
- **Dependent Variables:** pooled WER, MER, and CER; the $S/D/I$ split; the per-utterance change caused by each normalizer; insertion counts on no-speech items; token-count change per script.
- **Break & Falsify:** include `p m`/`o k` style strings, a Hindi slice under the English normalizer, and empty references. Falsify the hypothesis if every normalizer change is inside the model-size interval.
- **Alignment:** Lessons 12.1, 12.2; Incident 12.1.
- **Effort Estimate:** 4h.

### LAB B — Aggregation Rules and Paired Intervals

- **Hardware:** CPU.
- **Objective:** compute the same system outputs under pooled, per-utterance mean, filtered mean, per-speaker mean, and per-dataset average rules. Attach utterance, speaker, and paired bootstrap intervals.
- **Pre-Registered Hypothesis:** when speakers repeat, the speaker-bootstrap interval for pooled WER is wider than the utterance-bootstrap interval (**H**, CLM-029).
- **Independent Variables:** aggregation rule, resampling unit, replicate count, seed, slice.
- **Dependent Variables:** each aggregate; interval endpoints and widths; the paired difference interval; filter drop counts.
- **Break & Falsify:** add one speaker who contributes most of the errors; resample the two systems independently and compare with the paired result.
- **Alignment:** Lesson 12.3; Incident 12.1.
- **Effort Estimate:** 4h.

### LAB C — Listening Test vs Pinned UTMOS

- **Hardware:** CPU for analysis; a CPU or small GPU for the UTMOS Space code.
- **Objective:** run an ACR or MUSHRA test with screening on 3–5 TTS systems, then test whether the pinned UTMOS strong learner reproduces the listener ranking.
- **Pre-Registered Hypothesis:** predicted MOS reproduces the listener system ranking (system-level SRCC $\ge$ a declared threshold) only where listener intervals do not overlap and the systems resemble the predictor's training domain (**H**, CLM-030).
- **Independent Variables:** test method (ACR or MUSHRA), listener pool, system set, input sample rate, predictor revision.
- **Dependent Variables:** MOS or MUSHRA means with $t$-intervals and bootstrap intervals; excluded-assessor (or excluded-worker) counts; predicted MOS; system-level SRCC; per-item predictor–listener gaps.
- **Break & Falsify:** add an out-of-domain system (other language or a codec artefact); score after a resampling change; replace judge index 288 with a few other indices and report whether the system ranking changes.
- **Alignment:** Lessons 12.4, 12.5.
- **Effort Estimate:** 4h.

### LAB D — TTS Panel and Speed Report

- **Hardware:** CPU, or a small GPU for the ASR and embedders.
- **Objective:** produce a TTS evaluation table with SIM under two embedders, ASR-WER under two ASR models and two text cleanups, and RTFx and latency percentiles under stated conditions.
- **Pre-Registered Hypothesis:** at least one of the SIM or ASR-WER rankings between two TTS systems changes when the measuring model changes (**D** expectation from CLM-024 and CLM-025; reject if no ranking changes across all four instrument swaps).
- **Independent Variables:** embedder, ASR model, normalizer, aggregation rule, batch size, offered load.
- **Dependent Variables:** SIM, ASR-WER (pooled and mean), RTFx, p50/p95/p99 latency with $n$, and timeout counts.
- **Break & Falsify:** compare SIM against a raw prompt and against a resynthesized prompt; measure RTFx at batch 1 and batch 32.
- **Alignment:** Lessons 12.6, 12.7.
- **Effort Estimate:** 4h.

**Runnable arithmetic check (CPU, synthetic; not a quality experiment):**
```python
import math, random, unicodedata

def align(ref, hyp):
    """Unit-cost alignment; returns (H, S, D, I) for token lists."""
    n, m = len(ref), len(hyp)
    d = [[None] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = (i, 0, 0, i, 0)        # cost, H, S, D, I
    for j in range(m + 1):
        d[0][j] = (j, 0, 0, 0, j)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            c, h, s, de, ins = d[i - 1][j - 1]
            diag = (c, h + 1, s, de, ins) if ref[i - 1] == hyp[j - 1] else (c + 1, h, s + 1, de, ins)
            c, h, s, de, ins = d[i - 1][j]
            dele = (c + 1, h, s, de + 1, ins)
            c, h, s, de, ins = d[i][j - 1]
            inse = (c + 1, h, s, de, ins + 1)
            d[i][j] = min(diag, dele, inse, key=lambda t: t[0])
    return d[n][m][1:]

def wer(r, h):
    H, S, D, I = align(r.split(), h.split())
    return (S + D + I) / (H + S + D)

# Lesson 12.1
H, S, D, I = align("set a timer for ten minutes".split(), "set the timer for ten minute please".split())
assert (H, S, D, I) == (4, 2, 0, 1)
assert (S + D + I) / 6 == 0.5 and math.isclose((S + D + I) / (H + S + D + I), 3 / 7)
assert wer("yes", "yes yes yes") == 2.0
assert align(list("ten"), list("tan"))[1] == 1
assert align(list("a b"), list("ab")) == (2, 0, 1, 0)              # space counts (cer_default)
H, S, D, I = align("please call stella".split(), "please call bella now".split())
assert (H, S, D, I) == (2, 1, 0, 1) and math.isclose(wer("please call stella", "please call bella now"), 2 / 3)
assert (S + D + I) / (H + S + D + I) == 0.5

# Lesson 12.2: outputs recorded from EnglishTextNormalizer at whisper@86098128 (executed 2026-11-30)
assert math.isclose(wer("it's 5 pm.", "it is five p m"), 5 / 3)    # raw tokens
assert wer("it is 5 pm", "it is 5 p m") == 0.5                      # after normalizer: not 0
assert wer("it is 5 pm", "it is 5 pm") == 0.0                       # "it is five pm" case
assert wer("i paid $20", "i paid $20") == 0.0
assert wer("set a timer for 10 minutes", "set the timer for 10 minute please") == 0.5

def remove_symbols_and_diacritics(s, keep=""):                       # stdlib re-implementation (no extra map)
    return "".join(c if c in keep else "" if unicodedata.category(c) == "Mn"
                   else " " if unicodedata.category(c)[0] in "MSP" else c
                   for c in unicodedata.normalize("NFKD", s))
assert remove_symbols_and_diacritics("कम") == "कम"
assert remove_symbols_and_diacritics("काम") == "क म"                 # matches executed row
assert remove_symbols_and_diacritics("दिन") == "द न"                 # matches executed row
assert remove_symbols_and_diacritics("दान") == "द न"                 # derived collision: day vs donation
assert remove_symbols_and_diacritics("café") == "cafe"

# Lesson 12.3
E, N = [2, 0], [2, 18]
assert sum(E) / sum(N) == 0.1 and sum(e / n for e, n in zip(E, N)) / 2 == 0.5
E, N = [0, 1, 0, 4], [10, 10, 10, 2]
w = [e / n for e, n in zip(E, N)]
assert math.isclose(sum(w) / 4, 0.525) and sum(E) / sum(N) == 0.15625
kept = [x for x in w if x <= 0.5]
assert math.isclose(sum(kept) / len(kept), 0.1 / 3) and len(w) - len(kept) == 1
E, N = [1, 1, 6], [5, 5, 30]
assert sum(E) / sum(N) == 0.2 and math.isclose(sum(e / n for e, n in zip(E, N)) / 3, 0.2)
E, N = [1] * 8 + [0] * 92, [10] * 100
rng = random.Random(0)
reps = []
for _ in range(1000):
    idx = [rng.randrange(100) for _ in range(100)]
    reps.append(sum(E[i] for i in idx) / sum(N[i] for i in idx))
reps.sort()
assert sum(E) / sum(N) == 0.008 and (reps[24], reps[974]) == (0.003, 0.014)

# Lesson 12.4: Student-t quantiles computed here, not copied from a table
def _cf(a, b, x):
    qab, qap, qam, c, d = a + b, a + 1, a - 1, 1.0, 1 - (a + b) * x / (a + 1)
    d = 1 / d; h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2)); d = 1 / (1 + aa * d); c = 1 + aa / c; h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2)); d = 1 / (1 + aa * d); c = 1 + aa / c
        h *= d * c
        if abs(d * c - 1) < 1e-15:
            break
    return h

def ibeta(a, b, x):
    lb = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    return math.exp(lb) * _cf(a, b, x) / a if x < (a + 1) / (a + b + 2) else 1 - math.exp(lb) * _cf(b, a, 1 - x) / b

def t_quantile(p, v):
    lo, hi = 0.0, 50.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if 1 - 0.5 * ibeta(v / 2, 0.5, v / (v + mid * mid)) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2

t4, t9, t19, t99 = (t_quantile(0.975, v) for v in (4, 9, 19, 99))
assert round(t4, 4) == 2.7764 and round(t9, 4) == 2.2622 and round(t19, 4) == 2.0930 and round(t99, 4) == 1.9842
r = [4, 5, 3, 4, 4]
m = sum(r) / 5
s = math.sqrt(sum((x - m) ** 2 for x in r) / 4)
assert m == 4.0 and math.isclose(s, 0.7071, abs_tol=1e-4) and math.isclose(t4 * s / math.sqrt(5), 0.878, abs_tol=1e-3)
assert math.isclose(t9 * 1.4 / math.sqrt(10), 1.0015, abs_tol=1e-4)
assert math.isclose(t99 * 1.4 / 10, 0.2778, abs_tol=1e-4)
assert math.isclose(t19 * 12 / math.sqrt(20), 5.616, abs_tol=1e-3)
assert 2 / 12 > 0.15 and 1 / 12 <= 0.15 and 6 / 20 > 0.25       # BS.1534-3 post-screening
screen = 2 * 40 // 10                                              # P.808: 1 gold + 1 trap per 10 stimuli
assert screen == 8 and math.isclose(screen / (40 + screen), 1 / 6)

# Lesson 12.5: UTMOS Space affine map and SRCC
assert [2 * o + 3 for o in (-1, 0, 0.5, 1)] == [1, 3, 4.0, 5]
def srcc(a, b):
    ra = {v: i + 1 for i, v in enumerate(sorted(a, reverse=True))}
    rb = {v: i + 1 for i, v in enumerate(sorted(b, reverse=True))}
    n = len(a)
    return 1 - 6 * sum((ra[x] - rb[y]) ** 2 for x, y in zip(a, b)) / (n * (n * n - 1))
assert srcc([3.6, 3.9, 4.1], [3.8, 4.0, 3.9]) == 0.5
assert srcc([3.1, 3.4, 3.9, 4.2], [3.3, 3.2, 4.0, 4.1]) == 0.8

# Lesson 12.6
assert math.isclose(math.cos(math.radians(30)), 0.866, abs_tol=1e-3)
assert math.isclose(math.degrees(math.acos(0.5)), 60.0)
assert math.isclose(wer("pay five dollars", "pay 5 dollars"), 1 / 3)

# Lesson 12.7
assert 3600 / 90 == 40 and 90 / 3600 == 0.025
assert 48 / 600 == 0.08 and 600 / 48 == 12.5
lat = sorted([180, 185, 190, 190, 195, 200, 200, 205, 210, 210,
              215, 220, 225, 230, 240, 250, 260, 300, 650, 1400])
assert sum(lat) / 20 == 297.75 and (lat[9] + lat[10]) / 2 == 212.5
assert lat[math.ceil(0.95 * len(lat)) - 1] == 650
assert math.isclose(1 - 0.99 ** 30, 0.2603, abs_tol=1e-4) and math.isclose(1 - 0.99 ** 100, 0.6340, abs_tol=1e-4)
print("all module 12 checks passed")
```

## 07 Break / Incident Scenarios

### Incident 12.1 — The New ASR Model Wins the Benchmark, Complaints Rise

**Incident Symptoms:**
A new ASR model reports WER 7.2% against 9.0% for the current model and is released. Within a week, support tickets about wrong transcripts rise. Most come from users dictating times and prices, and from a Hindi-speaking group whose transcripts are scored on a mixed-language test set. Two other changes shipped in the same release:
- the evaluation script was updated to use Whisper's `EnglishTextNormalizer` on all languages;
- its summary was switched from `jiwer` pooled WER to a per-utterance mean with WER $>0.5$ items filtered out.

**Diagnostic Protocol (Task):**
1. **Form Competing Hypotheses:**
   - the normalizer change removed real errors (numbers, filler tags);
   - the English normalizer split or merged Hindi tokens;
   - the filtered per-utterance mean hid catastrophic items;
   - no-speech items were dropped;
   - the benchmark overlaps the new model's training data;
   - a real slice regression is hidden in the pooled number;
   - timeouts were reported as wrong transcripts.
2. **Identify Missing Evidence:** both script versions and the normalizer commit; per-item $H,S,D,I$ before and after normalization; filter drop counts; empty-reference counts and insertions; per-language token counts; training-data provenance; p95/p99 latency with timeout counts.
3. **Design Discriminating Measurements:**
   - rescore both models' saved transcripts under the old and new scripts (2×2);
   - split the summary into pooled, mean, and filtered-mean rows with counts;
   - rescore the Hindi slice with CER on unnormalized text;
   - compute paired slice intervals;
   - replay failing production audio through both models.
4. **Rank Explanations:**
   - If the gain disappears under one fixed script, the metric changed, not the model.
   - If `n_higher_than_50` rose for the new model, the filter hid failures.
   - If the Hindi slice's paired CER interval excludes zero in the wrong direction, a real regression was masked.
5. **Intervene:**
   - version the evaluation script, normalizer commit, and aggregation rule as one artifact;
   - use per-script normalizers or CER;
   - restore pooled WER with drop counts reported;
   - gate the release on the regressed slices;
   - roll back if a slice regression is confirmed.
6. **Remeasure:** report both models under the pinned harness with paired slice intervals, filter and empty-reference counts, and latency percentiles.

### LAYER 3: MASTERY / ASSESSMENT LAYER

## 08 Mastery Assessment

### Enterprise Transfer Problem — Release Gate for a Multilingual Voice Product

A product team will swap its ASR model and its zero-shot TTS voice next quarter, for English and Hindi users. Design the evaluation that decides whether each swap ships.

**Required Deliverables:**
1. ASR metric definition: normalizer per language with its commit, token unit and space rule, empty-reference policy, aggregation rule, and slices;
2. a sample-size argument from a bootstrap on existing data: utterances and speakers needed to detect a 1-point pooled WER change on the main slice;
3. LAB A and LAB B evidence: normalizer sensitivity table and paired intervals;
4. TTS listening protocol (ACR, CMOS, or MUSHRA with BS.1534-3 anchors and post-screening), with listener-aware intervals;
5. LAB C evidence of whether the pinned UTMOS predictor can stand in for listeners on these systems (system-level SRCC);
6. LAB D TTS panel: SIM and ASR-WER with named instruments and aggregation, plus the instrument-swap check;
7. speed report: RTFx with conditions and latency percentiles with $n$. No latency target without a sourced product requirement;
8. the Incident 12.1 diagnosis and the guard you added.

## 09 Required Evidence & Rubric

### Required Artifact: Versioned Speech Evaluation Report

Submit harness and normalizer commits; per-item raw counts; every aggregate with its rule and counts; bootstrap seeds and indices; the listening-test protocol and screening log; predictor and embedder revisions; speed conditions; and the release-gate thresholds with their source.

### Rubric Dimensions

- **Measurement:** *Insufficient* reports "WER 8%." *Competent* names normalizer, aggregation, and data. *Strong* shows how much each choice moves the number, with executed normalizer outputs.
- **Statistics:** *Insufficient* compares point estimates. *Competent* uses bootstrap or $t$-intervals with the right unit. *Strong* uses paired differences, listener-aware intervals, and a sample-size argument.
- **Validity:** *Insufficient* trusts any automatic score. *Competent* names each metric's instrument and scope. *Strong* validates predictors and judges against listeners at the system level and runs instrument swaps.
- **Source reading:** *Insufficient* cites tools by name. *Competent* pins commits. *Strong* traces the exact functions that define each number and flags what was not read.
- **Production:** *Insufficient* reports mean latency or RTFx alone. *Competent* reports percentiles. *Strong* links tails, slices, and filters to user-visible failures.

## 10 Capability Traceability Matrix

| Capability | Taught | Practiced | Assessed | Evidence (artifact reviewers open) |
|---|---|---|---|---|
| Edit-distance metrics (WER, MER, CER) | 12.1 | 12.1 Guided Practice; LAB A | Deliverable 1; Incident 12.1 step 2 | Per-item $H,S,D,I$ matching `jiwer`; empty-reference row |
| Normalization as part of the metric | 12.2 | 12.2 Guided Practice; LAB A | Deliverables 1, 3; Incident 12.1 steps 3–4 | Executed normalizer outputs with commit; four-transform table; script token counts |
| Aggregation and intervals | 12.3 | 12.3 Guided Practice; LAB B | Deliverables 2, 3; Incident 12.1 step 4 | Pooled/mean/filtered rows with counts; utterance, speaker, and paired bootstrap with seeds |
| Listening tests | 12.4 | 12.4 Guided Practice; LAB C | Deliverable 4 | Protocol, screening log, $t$ and bootstrap intervals |
| Automatic judges | 12.5 | 12.5 Guided Practice; LAB C | Deliverable 5 | Space revision, judge/domain IDs, system-level SRCC, gap items |
| TTS similarity and intelligibility | 12.6 | 12.6 Guided Practice; LAB D | Deliverable 6 | 2×2 instrument-swap tables with model names |
| Speed metrics | 12.7 | 12.7 Guided Practice; LAB D | Deliverable 7; Incident 12.1 step 2 | RTFx with conditions; percentile table with $n$, load, timeouts |

## 11 Exit Criteria & Module Wrap-Up

### Exit Criteria

A learner passes when they can compute WER, MER, and CER exactly; predict and verify what a pinned normalizer changes (including the `p m` and Devanagari cases); convert between aggregation rules; attach and interpret paired and listener-aware intervals; design a screened listening test; validate a pinned predictor at the system level; report TTS metrics with their instruments; and separate throughput from latency.

### Module Wrap-Up (Final Mental Model Reconstruction)

Every speech number is item metric × aggregation rule × uncertainty, and each factor hides a tool choice: normalizer commit, averaging rule, resampling unit, embedder, ASR model, predictor checkpoint. Pin them, show how much each moves the number, compare systems on the same items, and trust an automatic score only after it has agreed with people on your systems.

### Cost & Telemetry Hook

- [Lesson 22.1](../../advanced-ai-engineering/22-ai-economics/README.md): price listener studies and evaluation compute per release; the sample-size argument decides how much evaluation a decision needs.
- [Lesson 23.1](../../advanced-ai-engineering/23-observability-reliability/README.md): emit per-request latency, audio duration, language/script, and the evaluation-harness version, so production percentiles and slice regressions are visible without a new study.

## 12 Competency Targets

```yaml
competency:
  sfia: 5
  bloom: Analyze -> Evaluate
  solo: Relational -> Extended Abstract
  dreyfus: Competent
```
