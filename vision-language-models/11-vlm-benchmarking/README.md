# Vision-Language Module 11 — VLM Benchmarking: Scoring Contracts, Statistics, Contamination and Judges

## 00 Why This Module Exists

A VLM benchmark number is the output of a measurement pipeline, not a property of the model. The pipeline has seven stages: item set and split, prompt template and image preprocessing, decoding, answer extraction, per-item metric, aggregation, and uncertainty.
- Each stage has a default in some harness, and the defaults differ between harnesses and between versions of one harness.
- Two scores are comparable only when every stage matches. A leaderboard row rarely states all seven.
- Many VLM benchmark items can be answered without the image, and some items may have been seen in training. A higher score is then weak evidence of better perception.

```mermaid
flowchart LR
    D["item set + split"] --> P["prompt + preprocessing"] --> M["VLM decode"] --> X["answer extraction<br/>rule -> LLM -> fallback"] --> S["per-item metric<br/>accuracy, ANLS, relaxed"] --> A["aggregate<br/>micro / macro / circular"] --> U["interval + paired test"]
    D --> B["blind / perturbed copy"] --> M
    X --> J["LLM judge<br/>(open-ended items)"] --> S
```
- Legend: blind copy: the same question with no usable image; perturbed copy: options shuffled or text masked to probe memorization; ANLS: Average Normalized Levenshtein Similarity.

*Notation note.*
- $n$ is the number of scored items unless stated; $n_{\text{opt}}$ is the number of answer options of a multiple-choice item.
- $\hat p$ is an observed accuracy; $p$ the quantity it estimates.
- $k$ in Lesson 11.2 is the share of items a model "knows"; it is unrelated to any top-$k$.
- $\kappa$ is Cohen's kappa (Lesson 11.7). $\Delta$ in Lesson 11.6 is the contamination drop $PCR - CR$, not a model delta, which is written $\hat p_A - \hat p_B$.
- $\tau$ is the ANLS threshold (0.5).

Scope boundaries:
- Object hallucination, CHAIR and POPE belong to Vision-Language Module 10. This module keeps only the blind baseline and the paired with-image/without-image table, because they are needed to read any benchmark.
- DocVQA, ChartQA and OCRBench as tasks (pixel budgets, OCR pipelines, layout) belong to Vision-Language Module 09. Here only their scoring rules (ANLS, relaxed accuracy) are taught.
- Image-text retrieval metrics (Recall@K for dual encoders) belong to Vision-Language Module 04. Grounding IoU/AP belongs to Vision-Language Module 08.
- Evaluation cost at serving time and visual-token budgets belong to Vision-Language Module 12.
- General evaluation design, offline-online mismatch and judge programs for text LLMs belong to core [Module 15](../../advanced-ai-engineering/15-evaluation-engineering/README.md).

**Research cutoff:** 2026-12-23.
- Benchmark and statistics papers were read through their arXiv HTML at the sections named in the registry (MMMU, MMMU-Pro, MMBench, MME, MMStar, MathVista, ST-VQA, Miller 2411.00640, Bowyer 2503.01747, Song 2411.03823, Brown 2511.04655, Ye 2607.10240). Three papers (2511.03774, 2605.22903, 2609.06190) were read at abstract level only; the registry says which.
- Source files of VLMEvalKit, lmms-eval, the official MMMU repository and the official MathVista repository were read statically at pinned commits on 2026-12-22. In a verification pass on 2026-12-23, VLMEvalKit's ANLS functions and `can_infer` were executed on the worked-example strings; no model or full harness was run.
- The design effect, McNemar statistic, Cohen's kappa and Wilson interval are standard statistics. No primary source for them was opened in this revision, so they are taught as derivations (**D**) with the derivation shown.
- No source-verification item remains open (the two hypotheses, CLM-031 and CLM-032, are for the labs). The gpt-4o / gpt-4o-mini shutdown date was confirmed on OpenAI's deprecations page and the MMStar venue in the NeurIPS 2024 proceedings, both on 2026-12-23 (CLM-029, CLM-030).

**Module Orientation**

- **Engineering problem:** decide whether one VLM is better than another on a stated capability, with a score whose contract is pinned, whose uncertainty is stated, and whose image-free and contaminated share is measured.
- **What you will do:**
  - write the full scoring contract of MMMU, MMBench, MME, MathVista and an ANLS task, and find each harness's fallback path in source;
  - compute guessing floors for single-pass, circular and paired scoring;
  - measure how much a score moves when only the answer extractor changes;
  - compute ANLS by the paper's rule and by a harness's rule and find where they differ;
  - attach naive, clustered and small-$n$ intervals, run a paired comparison and size a benchmark for a target effect;
  - measure multi-modal gain and leakage, run blind and option-shuffle probes, and read a contamination statistic;
  - calibrate an LLM judge against human labels and pin its identity.
- **Environment:** Python 3.10+, one small open VLM that runs on a single GPU or Colab, `VLMEvalKit` or `lmms-eval` at the pinned commits (§05), saved raw model outputs for a few hundred items per benchmark, and an LLM extractor/judge (an open model is enough for the labs). The arithmetic check runs on CPU with the standard library.
- **Evidence rule:** separate source observations (**O**), derivations (**D**) and telemetry-dependent hypotheses (**H**). Paper numbers are author-reported and scoped to their models, data and harness.
- **If You Only Have One Week**: Lessons 11.1, 11.3 and 11.5. They cover what a score is made of, how answer extraction changes it with no model change, and how large a difference must be before it means anything. Circular scoring, ANLS, contamination and judges refine those three.

## 01 Baseline Assumptions

- Core [Module 00](../../advanced-ai-engineering/00-scientific-ai-engineering/README.md): experimental units, paired comparisons, uncertainty and causal diagnosis.
- Core [Module 15](../../advanced-ai-engineering/15-evaluation-engineering/README.md): evaluation taxonomy and LLM-as-judge for text models.
- Vision-Language Module 05: the encoder-projector-LM data path, so that "the image was ignored" has a mechanism.
- Vision-Language Module 10: the blind baseline as a hallucination probe (reused here for benchmarks).
- Mathematical prerequisites: binomial proportions, variance and covariance, the normal approximation, chi-square with one degree of freedom, edit distance, and conditional probability.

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
  research_connection: REQUIRED

estimated_effort:
  instruction: 7h
  guided_practice: 3.5h
  labs: 15h
  assessment: 3h
  source_trace: 2h
  total: 30.5h
```

Lesson instruction totals 420m (seven lessons at 60m); guided practice totals 210m (seven at 30m). LABs A–E total 15h (3h + 2h + 3h + 4h + 3h). The 2h source-trace budget covers VLMEvalKit, lmms-eval, the MMMU repository and the MathVista repository together.

The learner must be able to state any VLM benchmark's full scoring contract, find the harness's fallback behaviour in source, compute guessing floors and extraction effects, attach the right interval to a score and a paired interval to a difference, measure how much of a score needs no image or may come from leakage, and use an LLM judge only after measuring its agreement with humans.

### LAYER 1: KNOWLEDGE / INSTRUCTIONAL LAYER

## 03 Knowledge Map

```mermaid
flowchart TD
    C["scoring contract<br/>split, prompt, decode, extract, metric, aggregate"] --> MC["multiple choice<br/>single pass, CircularEval, accuracy+"]
    C --> EX["answer extraction<br/>rules, LLM extractor, fallback"]
    C --> OE["open-ended metrics<br/>ANLS, relaxed accuracy, judge"]
    MC --> FL["guessing floors"]
    EX --> FL
    OE --> JU["LLM judge calibration<br/>kappa, bias, pinning"]
    FL --> ST["statistics<br/>SE, clustered SE, Wilson, paired, power"]
    JU --> ST
    C --> IF["image-free share<br/>blind baseline, MG / ML"]
    C --> CT["contamination<br/>option shuffle, slot guessing"]
    IF --> DEC["decision: real, noise, or artefact"]
    CT --> DEC
    ST --> DEC
```

Keep four loss boundaries separate:

1. **Contract loss:** the two numbers were not produced by the same pipeline (split, prompt, extractor, metric, aggregation or judge differ).
2. **Measurement loss:** the pipeline credits answers that are wrong or rejects answers that are right (fallbacks, regex errors, metric boundary rules, judge errors).
3. **Sampling loss:** the difference is inside the noise of $n$ items, often clustered, often tested many times.
4. **Validity loss:** the items do not need the image, or the model has seen them, so the score measures prior knowledge or memory, not perception.

The learner should be able to name which boundary a claimed improvement crosses before re-running any model.

## 04 Lessons

### Lesson 11.1 — The Scoring Contract: What a Benchmark Number Is Made Of

**Engineering Question:** When a paper, a harness and your own script report three different MMMU numbers for the same checkpoint, which stage of the pipeline produced each difference?

**Concepts & Definitions:**
- **Scoring contract:** the full specification that turns raw model output into a number: item set and split, prompt template, image preprocessing, decoding parameters, answer extraction, per-item metric, aggregation rule, and (if used) the judge model and its prompt.
- **Split:** MMMU has 11.5K questions over 30 subjects with a small dev set (5 per subject), a validation set of about 900 questions and a test set of about 10.5K (**O**, CLM-001). Validation numbers and test numbers are different measurements.
- **Micro-averaged accuracy:** total correct over total items. MMMU states "We adopt micro-averaged accuracy" (**O**, CLM-001), and the official code weights each subject's accuracy by its item count (`calculate_ins_level_acc`) (**O**, CLM-002).
- **Macro-averaged accuracy:** the mean of per-subject accuracies. It weights a 20-item subject like a 100-item subject.
- **Parse rate:** the share of outputs that the extractor maps to a valid answer without a fallback.
- **Fallback policy:** what the scorer does with an unparseable output. MMMU's official parser picks `random.choice(all_choices)` with `random.seed(42)` set at import (**O**, CLM-002).
- **Reference baselines:** MMMU reports Random Choice and Frequent Choice rows so that a score can be read against what needs no model at all (**O**, CLM-001).

**Mechanism Explanation:**
- A VLM writes free text. The benchmark's gold answer is a letter, a number or a short string. Something must map one to the other, and that mapping is part of the measurement.
- MMMU's official `parse_multi_choice_response` tries, in order: a bracketed letter such as `(B)`, a bare letter surrounded by spaces, and, if the response is longer than 5 tokens, the text of an option. If several candidates match it returns the **last** occurrence. If none match, it returns a random option (**O**, CLM-002).
- So the official MMMU score of a model that often refuses or rambles includes chance credit for those items. The seed makes the credit reproducible, not meaningful.
- Open questions in MMMU go through `eval_open`, which matches whole tokens, and `normalize_str`, which rounds numbers to 2 decimals (**O**, CLM-002).
- MMMU-Pro rebuilt the contract: it removed questions that text-only LLMs could answer, expanded options from 4 to 10, and added a vision-only setting with the question inside the image. The authors report drops "ranging from 16.8% to 26.9%" against MMMU (author-reported) (**O**, CLM-003). Its evaluator keeps the random fallback and reseeds per file "so the score does not depend on the other files" (**O**, CLM-002).
- Any harness (VLMEvalKit, lmms-eval) re-implements these stages with its own defaults. Lesson 11.3 traces where they differ.

**Quantitative Model / Derivation:**

$$
\hat p_{\text{micro}} = \frac{\sum_{s} c_s}{\sum_{s} n_s}, \qquad \hat p_{\text{macro}} = \frac{1}{S}\sum_{s} \frac{c_s}{n_s}, \qquad \mathbb{E}[\hat p_{\text{fb}}] = \frac{c_{\text{parsed}} + n_{\text{un}}\, q}{n}
$$

where:
- $c_s, n_s$ are correct and total items in subject $s$, and $S$ is the number of subjects;
- $c_{\text{parsed}}$ is the number of parsed items that are correct, and $n_{\text{un}}$ the number of unparseable items;
- $q$ is the probability that the fallback hits the gold answer: $1/n_{\text{opt}}$ for a uniform random option, $0$ for "score as wrong", and $1/(n_{\text{opt}}+1)$ when the fallback draws from the options plus an extra invalid label (Lesson 11.2);
- $n$ is the total number of items.

Step by step:
1. Count parsed-correct, parsed-wrong and unparseable items separately. Never let a harness merge them before you see them.
2. Compute the strict score ($q = 0$) and the fallback score. The gap is pure measurement policy.
3. Aggregate micro or macro as the benchmark specifies, and report which.

**Break cases:**
- A model update that changes answer style (for example, adds a reasoning preamble) lowers the parse rate. Under a random fallback the score moves toward chance even if the model's knowledge is unchanged.
- Validation-set numbers compared with test-server numbers.
- Macro-averaged numbers compared with micro-averaged ones; on MMMU the subjects differ in size, so the two can differ by several points.
- A harness that turns MMMU's open questions into multiple choice. In VLMEvalKit `mcq_vanilla_eval` at the pinned commit, `MMMU_preproc` (L62) runs at evaluation time, after inference. For every item whose option A is empty it sets A to the gold answer text and B to `"Other Answers"`. `answer_map` (L485) then maps the non-letter gold to `'A'`, which points at that same text, so the gold itself is preserved. What changes is the per-item metric. An open question is scored as a 2-option item whose gold is always A. The gold text is given to the rule matcher and to the LLM extractor. A short response that contains the gold as a substring earns credit (`can_infer_text`). With a judge configured, the last-resort fallback draws from $\{A, B, Z\}$, so it hits with probability $1/3$. None of this is the official `eval_open` rule (**O**, CLM-005).

**Worked Example (synthetic):**
- Aggregation: subject A has 100 items with 80 correct; subject B has 20 items with 8 correct. Micro: $88/120 = 0.7333$. Macro: $(0.80 + 0.40)/2 = 0.60$ (**D**, CLM-008).
- Fallback policy: 1,000 four-option items; 900 parse, of which 540 are correct; 100 are unparseable.
  - Strict ($q=0$): $540/1000 = 0.540$.
  - MMMU-style random option ($q = 1/4$): expected $(540 + 25)/1000 = 0.565$.
  - Options plus an invalid label ($q = 1/5$): expected $(540 + 20)/1000 = 0.560$.
  - The fallback credit itself is binomial: standard deviation $\sqrt{100 \cdot 0.25 \cdot 0.75} = 4.33$ items, 0.43 points, on top of model noise (**D**, CLM-008).
- Option count: going from 4 to 10 options (MMMU-Pro) moves the random baseline from 0.25 to 0.10.
- Open MMMU question under VLMEvalKit's rewrite: gold `5`, response `15 m`. The options become A = `5`, B = `Other Answers`. `can_infer_option` finds no letter. `can_infer_text` checks the length limit ($4 \le 2 \cdot (1 + 13) = 28$ characters) and finds `5` inside `15 m`, so it returns A = gold and the item is credited. The official `eval_open` matches whole tokens, so `15` is not `5` and the item is wrong there (**O**, CLM-002, CLM-005). If no rule matches and all three extractor tries fail, the fallback credits $1/3$ of such items in expectation, against 0 under the official scorer (**D**, CLM-008).

**Knowledge Check:** Why can two harnesses give different MMMU numbers for the same saved outputs? Name three stages that could differ. Why does a fixed random seed not make a random fallback acceptable?

**Guided Practice:** (a) A checkpoint keeps 0.60 accuracy on parsed items, but its parse rate falls from 95% to 80% on 1,000 four-option items. Compute strict and random-fallback scores before and after. (b) Take 200 saved MMMU-val outputs and score them with the official `parse_multi_choice_response` and with your harness. List every item whose credit differs and classify why.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) Before: strict $0.95 \cdot 0.60 = 0.570$, fallback $0.570 + 0.05 \cdot 0.25 = 0.5825$. After: strict $0.480$, fallback $0.480 + 0.20 \cdot 0.25 = 0.530$. The strict score falls 9 points; the fallback score falls 5.25, so the fallback hides 3.75 points of the drop.
  - (b) A per-item table: official prediction, harness prediction, gold, and the stage that caused the difference (extraction rule, fallback, open-question rewrite).
- *Common Failure*: Reporting only the final number, so a parse-rate drop looks like a capability drop (or the reverse).
- *Diagnostic Hint*: Log parse rate and fallback count beside every score; if they move, the score moved for a measurement reason first.
- *Concept to Revisit*: Fallback policy; micro-averaged accuracy.

**Learning Outcome:** Write a benchmark's full scoring contract and decompose a score into parsed-correct, fallback credit and aggregation choice.

*(Effort: 60m instruction, 30m practice)*

### Lesson 11.2 — Multiple-Choice Robustness: Guessing Floors, CircularEval and Paired Yes/No

**Engineering Question:** How much of a multiple-choice score can be earned by guessing or by always picking the same position, and how do circular and paired scoring remove that credit?

**Concepts & Definitions:**
- **Guessing floor:** the expected score of a policy that uses no information about the item, for example $1/n_{\text{opt}}$ for uniform guessing.
- **CircularEval:** MMBench asks an $n_{\text{opt}}$-option question $n_{\text{opt}}$ times with the options circularly shifted, and counts it correct only if every pass is correct (**O**, CLM-004).
- **Position bias:** a preference for an option slot regardless of content. A model that always answers "A" scores the share of gold "A" items in a single pass and 0 under CircularEval.
- **MME accuracy+:** each MME image has two yes/no questions; accuracy+ counts an image only when both are right, and a subtask score is accuracy plus accuracy+ (maximum 200 in percentage points) (**O**, CLM-007).
- **Circular group:** VLMEvalKit stores each rotation as its own row and groups rows by `g_index = index mod 10^6` (`mcq_circular_eval`) (**O**, CLM-005).

**Mechanism Explanation:**
- A rotation moves the gold answer to a new slot. A model that knows the answer follows it. A guess or a slot preference does not, so the chance of surviving all rotations falls geometrically.
- VLMEvalKit's `eval_circular_group` first tries rule matching on every rotation; it returns `hit=0` at the first rotation whose matched option differs from the gold, and `hit=1` only if all match. lmms-eval's `MMBench_Evaluator.eval_sub_data` does the same: return 0 at the first wrong rotation, 1 if none is wrong (**O**, CLM-005, CLM-006).
- Cost: the rotated copies are separate rows, so the VLM answers every copy ($n_{\text{opt}}$-fold inference). The early return saves only extractor calls. The MMBench paper notes the extra cost is at most $n_{\text{opt}}$-fold (**O**, CLM-004).
- Fallbacks interact with rotations. At the pinned VLMEvalKit commit, when the rule matcher and three LLM retries fail, `extract_answer_from_item` returns `rd.choice(options)` where `options = list(choices) + ['Z']`. The invalid label `Z` is in the draw, so the fallback hits the gold with probability $1/(n_{\text{opt}}+1)$, not $1/n_{\text{opt}}$. lmms-eval's MMBench fallback appends `"E"` for the same effect and seeds with `rd.seed(2680)` (**O**, CLM-005, CLM-006).
- MME's paired questions do for yes/no what rotations do for options: a "yes" bias earns 50% accuracy but 0% accuracy+.

**Quantitative Model / Derivation:**

Model a scorer's credit on an item as: with probability $k$ the model knows the answer and is right on every pass; otherwise it guesses uniformly and independently on each pass.

$$
\mathbb{E}[\text{single}] = k + \frac{1-k}{n_{\text{opt}}}, \qquad \mathbb{E}[\text{circular}] = k + \frac{1-k}{n_{\text{opt}}^{\,n_{\text{opt}}}}, \qquad \mathbb{E}[\text{MME}] = 100\Big(\tfrac{1}{2}\Big) + 100\Big(\tfrac{1}{4}\Big) = 75 \ \text{(random guesser)}
$$

where:
- $k$ is the share of items the model knows (a modelling assumption, not an observable);
- $n_{\text{opt}}$ is the number of options and also the number of rotations;
- independence of guesses across rotations is assumed; a position-biased model violates it (its guesses are perfectly correlated with the slot).

Step by step:
1. A guess survives one rotation with probability $1/n_{\text{opt}}$.
2. Independent guesses survive all $n_{\text{opt}}$ rotations with probability $(1/n_{\text{opt}})^{n_{\text{opt}}}$.
3. A known item survives all rotations.
4. The single-to-circular drop therefore estimates $(1-k)(1/n_{\text{opt}} - 1/n_{\text{opt}}^{n_{\text{opt}}})$ under this model; a larger drop than the model allows means the "known" items are not stable under rotation (position bias or fragile knowledge).

**Break cases:**
- A model with a strong slot preference: high single-pass score on a benchmark whose gold answers are unbalanced across slots; 0 on those items under CircularEval.
- Comparing a circular score with a single-pass score in one table.
- A harness whose `can_infer_text` asserts options are in `"ABCD"` (lmms-eval MMBench) applied to a dataset with more options (**O**, CLM-006).
- A fallback that is counted as a guess in single pass but makes the circular group fail: the two modes then penalize unparseable output differently.

**Worked Example:**
- Uniform guessing, $n_{\text{opt}}=4$: single $0.25$, circular $0.25^4 = 0.0039$. With $n_{\text{opt}}=10$: single $0.1$, circular $10^{-10}$ (**D**, CLM-008).
- Always-"A" policy on slot-balanced 4-option items: single $0.25$, circular $0$.
- Known share $k=0.5$, $n_{\text{opt}}=4$: single $0.5 + 0.5/4 = 0.625$; circular $0.5 + 0.5/256 = 0.5020$. CircularEval removes 12.3 points of guess credit.
- VLMEvalKit-style fallback on an item that is unparseable in all 4 rotations: $(1/5)^4 = 0.0016$ chance of credit, against $0.0039$ for a true uniform guess.
- MME always-"yes": accuracy 50, accuracy+ 0, score 50 of 200; a random guesser expects 75 (**D**, CLM-008).

**Knowledge Check:** Why does a circular score fall below the single-pass score even for a model with no position bias? What does it mean when the drop is larger than $(1-k)(1/n_{\text{opt}} - 1/n_{\text{opt}}^{n_{\text{opt}}})$ for any plausible $k$?

**Guided Practice:** (a) For $k = 0.3$ and $n_{\text{opt}} = 4$, compute expected single and circular scores. (b) Score 300 MMBench-dev items single-pass and circular with the same saved outputs; for every item that is right single-pass and wrong circular, record which rotation failed and the slot the model chose.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) Single $0.3 + 0.7/4 = 0.475$; circular $0.3 + 0.7/256 = 0.3027$.
  - (b) A slot histogram for the failing rotations; a peak at one slot means position bias, a flat histogram means fragile knowledge.
- *Common Failure*: Treating the circular-minus-single gap as "reasoning failure" without the slot histogram.
- *Diagnostic Hint*: Count fallback-path hits per rotation; a rotation that often reaches the fallback is an extraction problem, not a model one.
- *Concept to Revisit*: Guessing floor; CircularEval.

**Learning Outcome:** Compute guessing floors for single, circular and paired scoring, and separate position bias from knowledge with rotation-level evidence.

*(Effort: 60m instruction, 30m practice)*

### Lesson 11.3 — Answer Extraction: Rules, LLM Extractors and Fallbacks

**Engineering Question:** How much can a score change when only the code that reads the model's answer changes, and how do you measure that before trusting a comparison?

**Concepts & Definitions:**
- **Rule extractor:** regular expressions or string heuristics that look for a letter, an option text or a number.
- **LLM extractor:** a second model prompted with the question, options and response to return one option. MMBench adopts `gpt-4-0125` as its default extractor (**O**, CLM-004). VLMEvalKit's `build_judge` maps that alias to `gpt-4-0125-preview`, which OpenAI shut down on 2026-03-26, so the published default can no longer be called on the OpenAI API (**O**, CLM-029; Lesson 11.7).
- **Extractor alignment:** agreement of the extractor with human reading. MMBench reports 91.5% GPT-4 alignment with humans on about 420 hard cases, and a lowest heuristic match rate of 65% (VisualGLM outputs) (author-reported) (**O**, CLM-004). MathVista reports GPT-4 extraction above 99.5% accuracy on 200 examples (author-reported) (**O**, CLM-009).
- **Reject list:** VLMEvalKit's `can_infer_option` returns `'Z'` (scored wrong) when the answer contains one of a few refusal strings, before any letter matching (**O**, CLM-005).
- **Nearest-option mapping:** MathVista's `normalize_extracted_answer` maps a multiple-choice extraction that matches no option to the option with the smallest Levenshtein distance (`get_most_similar`); `is_non_answer` is applied only with `--ignore_empty_extractions`, which is off by default (**O**, CLM-010).
- **Extraction error rates:** $e_{\text{miss}}$, the share of truly correct answers the extractor fails to credit; $e_{\text{false}}$, the share of truly wrong answers it credits.

**Mechanism Explanation:**
- The pinned VLMEvalKit path is: `can_infer` rules → if no match and a judge model is configured, up to 3 LLM tries → random option from choices plus `'Z'`. With no judge model it returns `'Z'` (**O**, CLM-005).
- MMMU's official parser has no LLM stage: rules → random option, and the last bracketed letter wins (**O**, CLM-002).
- MathVista's path is generate → LLM extract (`extract_answer`) → normalize → score, and for multiple choice the normalize step makes every response map to some option (**O**, CLM-009, CLM-010).
- So three official or de-facto scorers give three different meanings to "unparseable": wrong, random, or nearest option.
- Rules fail on natural language in known ways, each reported against a pinned harness (reporters' reproductions, not rerun here) (**O**, CLM-012):
  - negation scored as a choice: "The answer is not C." → C (VLMEvalKit #1911, open);
  - an API failure string scored as option "A", because an `[ABCD]` scan hits "API" (VLMEvalKit #1914, open);
  - reply-in-gold match direction gives credit to empty or short replies (VLMEvalKit #1920, open);
  - "The correct answer is (B)" parsed as "T" by a BLINK regex (lmms-eval #1434, closed).
- xFinder studies the same problem for text LLMs and reports that regex extraction fails often enough to change rankings (**O**, CLM-011). Use it as an analogy: it is not a VLM study.

```mermaid
sequenceDiagram
    participant R as "raw response"
    participant Rule as "rule matcher"
    participant L as "LLM extractor"
    participant F as "fallback"
    R->>Rule: "can_infer / regex"
    Rule-->>R: "letter (done) or none"
    R->>L: "up to 3 tries, if a judge is configured"
    L-->>R: "letter (done) or none"
    R->>F: "random from options + Z (VLMEvalKit); random option (MMMU); nearest option (MathVista)"
```

**Quantitative Model / Derivation:**

$$
\mathbb{E}[\hat p_{\text{obs}}] = p\,(1 - e_{\text{miss}}) + (1 - p)\, e_{\text{false}}, \qquad \mathbb{E}[\hat p_{A,\text{obs}} - \hat p_{B,\text{obs}}] = (p_A - p_B) - \big(p_A e_{A,\text{miss}} - p_B e_{B,\text{miss}}\big) + \big((1-p_A) e_{A,\text{false}} - (1-p_B) e_{B,\text{false}}\big)
$$

where:
- $p$ is the true accuracy (as a careful human would score it);
- $e_{\text{miss}}$ and $e_{\text{false}}$ are the extractor's error rates on this model's outputs; they depend on the model's answer style, so they differ between models.

Step by step:
1. The observed score loses $p\,e_{\text{miss}}$ of true credit and gains $(1-p)\,e_{\text{false}}$ of false credit.
2. For a comparison, the error terms cancel only if both models have the same error rates. They usually do not: a terse model and a verbose model stress different rules.
3. Estimate $e_{\text{miss}}$ and $e_{\text{false}}$ per model by hand-labelling a sample of outputs (Guided Practice (b)).

**Break cases:**
- An extractor model swapped or deprecated between two runs (Lesson 11.7 for judge identity).
- A rule extractor's reject list that matches part of a correct answer.
- MathVista's nearest-option mapping turns an empty extraction into a real option, so the "unparseable" count is always 0 and cannot be monitored unless the flag is set.
- Scoring with "last occurrence wins" on a response that states the answer first and then discusses distractors.

**Worked Example (synthetic):**
- Model A (terse): $p = 0.60$, $e_{\text{miss}} = 0.05$, $e_{\text{false}} = 0.03$. Observed $0.60 \cdot 0.95 + 0.40 \cdot 0.03 = 0.582$.
- Model B (verbose): $p = 0.62$, $e_{\text{miss}} = 0.12$, $e_{\text{false}} = 0.01$. Observed $0.62 \cdot 0.88 + 0.38 \cdot 0.01 = 0.5494$.
- B is 2 points better and scores 3.3 points worse: the observed gap is $-0.0326$ against a true $+0.02$ (**D**, CLM-008).
- MMMU parser traces: `(B)` → B; "I first thought (A), but the answer is (C)" → candidates A and C, last occurrence → C; "Cannot say" (2 tokens, no letter) → random.

Hypothesis for LAB A: on saved outputs from two models with different answer styles, changing only the extractor (rule-only, LLM, harness default) moves at least one model's score by more than its 95% interval and can reverse their order (**H**, CLM-031).

**Knowledge Check:** Why does "the extractor is 95% accurate" not settle whether a two-point comparison is valid? Which of the three fallback policies (wrong, random, nearest) makes a falling parse rate least visible in the score?

**Guided Practice:** (a) Find the $e_{B,\text{miss}}$ at which models A and B of the worked example tie in observed score, holding the other rates fixed. (b) Hand-label 100 saved outputs per model as correct/incorrect, then compute each extractor's $e_{\text{miss}}$ and $e_{\text{false}}$ per model.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) $0.62(1 - e) + 0.0038 = 0.582$ gives $e = 0.0674$.
  - (b) A 2×2 table per model and extractor, with the error rates and the corrected score $(\hat p_{\text{obs}} - e_{\text{false}})/(1 - e_{\text{miss}} - e_{\text{false}})$.
- *Common Failure*: Estimating extractor accuracy on one model and applying it to another.
- *Diagnostic Hint*: Diff the extractions of two extractors on the same outputs; read every disagreement before reading any score.
- *Concept to Revisit*: Fallback policy (Lesson 11.1); extraction error rates.

**Learning Outcome:** Trace a harness's extraction path in source, estimate its error rates per model, and decide whether a comparison survives an extractor change.

*(Effort: 60m instruction, 30m practice)*

### Lesson 11.4 — Open-Ended String and Numeric Metrics: ANLS and Relaxed Accuracy

**Engineering Question:** For short-answer document and chart questions, what exactly earns partial credit, and where do the paper's rule and a harness's code disagree?

**Concepts & Definitions:**
- **ANLS:** introduced with ST-VQA. Per gold answer, $s = 1 - \text{NL}$ if $\text{NL} < \tau$ and $s = 0$ if $\text{NL} \ge \tau$, with $\tau = 0.5$; the question score is the maximum over golds, and ANLS is the mean over questions (**O**, CLM-013).
- **Normalized Levenshtein distance (NL):** edit distance divided by the longer string's length.
- **VLMEvalKit ANLS:** `anls_compute` lower-cases and collapses whitespace before the edit distance, but divides by `max(len(groundtruth.upper()), len(prediction.upper()))` on the **unstripped** strings; `hit_calculate` keeps the similarity unless `1 - min(NL) < anls_threshold` (**O**, CLM-014).
- **Relaxed accuracy:** for chart QA, a numeric answer is correct if within 5% relative change of the gold (`relaxed_correctness`, `max_relative_change = 0.05`); a gold of 0 needs an exact 0; non-numeric answers need a case-insensitive exact match (**O**, CLM-014).

**Mechanism Explanation:**
- ANLS gives partial credit for near-miss strings so that OCR-like slips are not scored as total failures. The threshold stops credit for answers that share little with the gold.
- The paper thresholds the distance with "credit if $\text{NL} < 0.5$". VLMEvalKit thresholds the similarity with "zero if $1 - \text{NL} < 0.5$". These agree except at the boundary: at $\text{NL} = 0.5$ exactly, the paper gives 0 and VLMEvalKit gives 0.5 (**D**, CLM-015).
- The boundary is not rare for short answers. Any gold of even length $2m$ and a prediction that keeps $m$ characters sits on it ("ABCD" vs "AB", "ACME LTD" vs "ACME").
- The length denominator uses raw strings, so leading, trailing or repeated spaces in the prediction lengthen the denominator without adding distance. Padding raises the similarity (**D**, CLM-015).
- Relaxed accuracy parses `"12%"` as 0.12. Against a gold of `"12"` it is wrong by 99% relative change. Unit conventions are part of the contract.
- MMMU's open questions round to 2 decimals before matching (**O**, CLM-002); a gold of 3.14159 and a prediction of 3.14 match there and fail an exact-match scorer.

**Quantitative Model / Derivation:**

$$
\text{NL}(a, g) = \frac{\text{lev}(a, g)}{\max(|a|, |g|)}, \qquad s_{\text{paper}} = \begin{cases} 1 - \text{NL} & \text{NL} < \tau \\ 0 & \text{NL} \ge \tau \end{cases}, \qquad s_{\text{VLMEvalKit}} = \begin{cases} 0 & 1 - \text{NL}' < \tau \\ 1 - \text{NL}' & \text{otherwise} \end{cases}, \qquad \text{NL}' = \frac{\text{lev}(\bar a, \bar g)}{\max(|a_{\text{raw}}|, |g_{\text{raw}}|)}
$$

$$
\text{relaxed}(a, g) = \mathbb{1}\Big[\tfrac{|a - g|}{|g|} \le 0.05\Big] \ (g \ne 0), \qquad \text{ANLS} = \frac{1}{N}\sum_{q=1}^{N} \max_{g \in G_q} s(a_q, g)
$$

where:
- $a$ is the prediction and $g$ one gold answer; $G_q$ is the gold set of question $q$, and $N$ the number of questions;
- $\bar a, \bar g$ are the lower-cased, whitespace-collapsed strings; $a_{\text{raw}}, g_{\text{raw}}$ the raw ones;
- $\text{lev}$ is the Levenshtein distance and $\tau = 0.5$.

Step by step:
1. Normalize both strings as the scorer does (and record how).
2. Compute the edit distance and the denominator the scorer uses.
3. Apply the threshold with the scorer's comparison direction (`<` on distance or `<` on similarity).
4. Take the max over golds, then the mean over questions.

**Break cases:**
- A prediction of exactly half the gold's characters: 0 under the paper, 0.5 under VLMEvalKit.
- Whitespace-padded predictions from a model that emits trailing newlines or spaces: inflated VLMEvalKit ANLS.
- ANLS used as a release metric for identifiers: `INV-209` for gold `INV-20931` earns 0.778 but is useless to an invoice lookup. Task-side consequences belong to Vision-Language Module 09.
- Percent and unit mismatches under relaxed accuracy.

**Worked Example:**
- Gold `INV-20931` (9 characters):
  - `INV-2093l` (one substitution): $1 - 1/9 = 0.889$;
  - `20931` (four deletions): $1 - 4/9 = 0.556$;
  - `INV-209` (two deletions): $1 - 2/9 = 0.778$;
  - `INV` (six deletions): $\text{NL} = 6/9 \ge 0.5$, so 0 under both rules (**D**, CLM-015).
- Boundary: gold `ABCD`, prediction `AB`: distance 2, length 4, $\text{NL} = 0.5$. Paper: 0. VLMEvalKit: $1 - 0.5 = 0.5$ is not below 0.5, so 0.5.
- Padding: prediction `AB` followed by four spaces (6 raw characters): the distance on normalized strings is still 2, the raw denominator is 6, similarity $1 - 2/6 = 0.667$ in VLMEvalKit; the paper, on trimmed strings, gives 0.
- Relaxed accuracy, gold 43: prediction 41.0 has relative change $2/43 = 0.0465$ (correct); 40.8 has $2.2/43 = 0.0512$ (wrong).

**Knowledge Check:** Why do the paper's rule and VLMEvalKit's rule agree everywhere except at one similarity value? Why does the raw-length denominator matter more for short golds?

**Guided Practice:** (a) Gold `ACME LTD`: compute paper and VLMEvalKit ANLS for predictions `ACME` and `acme ltd.`. (b) Re-score 200 saved DocVQA-val outputs with the paper's rule (trimmed, `<` on distance) and with VLMEvalKit's rule; count items on the boundary and items with leading/trailing whitespace, and report both means.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) `ACME`: distance 4, length 8, $\text{NL} = 0.5$: paper 0, VLMEvalKit 0.5. `acme ltd.`: distance 1, length 9, both rules $1 - 1/9 = 0.889$.
  - (b) Two means, the count of boundary and whitespace items, and the difference they explain.
- *Common Failure*: Copying a DocVQA ANLS number from a harness into a comparison with a paper's number without checking the threshold direction.
- *Diagnostic Hint*: Print items with similarity in $[0.45, 0.55]$ and their raw string lengths.
- *Concept to Revisit*: Scoring contract (Lesson 11.1); normalized Levenshtein distance.

**Learning Outcome:** Compute ANLS and relaxed accuracy by hand under two implementations, and state which implementation a reported number used.

*(Effort: 60m instruction, 30m practice)*

### Lesson 11.5 — Statistics for Benchmark Comparisons: Clustered Errors, Small Samples, Paired Tests and Power

**Engineering Question:** Is a 2-point gain on a 900-item benchmark real, and how many items would you need to detect a 3-point gain reliably?

**Concepts & Definitions:**
- **Standard error (CLT):** $\sqrt{\hat p(1-\hat p)/n}$ for $n$ independent binary items; a 95% interval is $\hat p \pm 1.96\,\text{SE}$ (Miller Eq. 3 states the general form) (**O**, CLM-016).
- **Clustered standard error:** when questions share an image or passage, Miller's Eq. 4 adds the within-cluster cross terms: $\text{SE}^2_{\text{clustered}} = \text{SE}^2_{\text{CLT}} + \frac{1}{n^2}\sum_c\sum_i\sum_{j \ne i}(s_{i,c} - \bar s)(s_{j,c} - \bar s)$. On DROP the paper reports 1.34 clustered against 0.44 naive (author-reported) (**O**, CLM-016).
- **Design effect (DE):** $1 + (m-1)\rho$ for clusters of size $m$ with intra-cluster correlation $\rho$; a planning shortcut when cluster data is not yet available (**D**, CLM-018).
- **Wilson interval:** a score interval that stays inside $[0,1]$ and does not collapse at 0 or 1. Bowyer et al. report that CLT intervals under-cover at small $n$ and that Bayesian credible intervals and Wilson intervals come closest to nominal coverage (author-reported) (**O**, CLM-017). The formula is taught as a derivation (**D**, CLM-018).
- **Paired analysis:** infer on per-question differences between two models on the same items (Miller §4.2) (**O**, CLM-016). McNemar's test is the binary special case (**D**, CLM-018).
- **Minimum detectable effect (MDE) and sample size:** Miller §5 gives $n = (z_{\alpha/2} + z_\beta)^2(\omega^2 + \sigma_A^2/K_A + \sigma_B^2/K_B)/\delta^2$ (**O**, CLM-016).
- **Multiple comparisons:** testing many slices or benchmarks at level $\alpha$ each raises the chance of at least one false "win" (**D**, CLM-019).

**Mechanism Explanation:**
- A benchmark is a sample of the questions it could have contained. The score's noise comes from which items were sampled, and (for stochastic decoding) from the model's answer to each item.
- VLM benchmarks often ask several questions per image. Those answers are correlated (the same unreadable image fails all of them), so the effective sample size is smaller than the item count. Eq. 4 measures this from data: it is $\frac{1}{n^2}\sum_c(\sum_i u_{i,c})^2$ with $u = s - \bar s$ (Miller Appendix A) (**O**, CLM-016).
- Two models on the same items share item difficulty. Pairing removes that shared variance; only items where the models disagree carry information about the difference.
- At small $n$ (slices, rare categories), the CLT interval is too narrow and becomes $[1, 1]$ at a perfect score.
- Every extra slice you test is another chance to find noise. Pre-register the primary comparison and correct the rest.

**Quantitative Model / Derivation:**

$$
\text{SE}^2_{\text{clustered}} = \frac{1}{n^2}\sum_{c}\Big(\sum_{i \in c} (s_{i,c} - \bar s)\Big)^2, \qquad \text{DE} = 1 + (m-1)\rho, \qquad \text{SE}_{\text{DE}} = \text{SE}_{\text{CLT}}\sqrt{\text{DE}}
$$

$$
\text{Wilson: } \frac{\hat p + \frac{z^2}{2n}}{1 + \frac{z^2}{n}} \pm \frac{z}{1 + \frac{z^2}{n}}\sqrt{\frac{\hat p(1-\hat p)}{n} + \frac{z^2}{4n^2}}, \qquad \chi^2_{\text{McNemar}} = \frac{(|b - c| - 1)^2}{b + c}
$$

$$
n = \frac{(z_{\alpha/2} + z_\beta)^2\,\big(\omega^2 + \sigma_A^2/K_A + \sigma_B^2/K_B\big)}{\delta^2}, \qquad \delta_{\text{MDE}} = (z_{\alpha/2} + z_\beta)\sqrt{\frac{\omega^2 + \sigma_A^2/K_A + \sigma_B^2/K_B}{n}}, \qquad \alpha_{\text{per test}} = \frac{\alpha}{T}
$$

where:
- $s_{i,c}$ is the score of question $i$ in cluster $c$ and $\bar s$ the overall mean; the squared cluster sum expands to the CLT term plus Miller's cross terms;
- $m$ is cluster size and $\rho$ the intra-cluster correlation;
- $z = 1.96$ for 95%; $z_{\alpha/2} = 1.959964$ and $z_\beta = 0.841621$ for $\alpha = 0.05$ and 80% power;
- $b$ is the count of items A gets right and B wrong, $c$ the reverse;
- $\omega^2$ is the variance of the per-question true difference, $\sigma^2_A, \sigma^2_B$ the per-answer sampling variances and $K_A, K_B$ the samples per question (0 variance for greedy decoding);
- $T$ is the number of tests (Bonferroni).

Derivations (shown because these four are taught as **D**):
1. *Design effect:* for $m$ equally correlated items per cluster, $\text{Var}(\sum_i s_i) = m\sigma^2 + m(m-1)\rho\sigma^2$, so the variance of the mean is $\frac{\sigma^2}{n}(1 + (m-1)\rho)$.
2. *Wilson:* solve $|\hat p - p| = z\sqrt{p(1-p)/n}$ for $p$; the quadratic $(1 + z^2/n)p^2 - (2\hat p + z^2/n)p + \hat p^2 = 0$ has the two roots above.
3. *McNemar:* under no difference, each discordant item is A-favourable with probability 1/2, so $b \sim \text{Binomial}(b + c, 1/2)$; the normal approximation with a continuity correction squared gives the statistic, compared with 3.84 (5%, one degree of freedom).
4. *Bonferroni:* $P(\text{any false positive}) \le \sum_t P(\text{false positive}_t) = T\alpha_{\text{per test}}$; for independent tests the exact familywise rate is $1 - (1-\alpha)^T$.

**Break cases:**
- Naive SE on a benchmark with several questions per image: interval too narrow by the square root of the design effect.
- Two unpaired intervals that overlap, read as "no difference", although the paired test is significant (or the reverse).
- A perfect score on a 20-item slice reported as "100%, no errors".
- Ten slices tested at 5% each, one "significant" slice reported.
- Leaderboard leads inside the noise with one-decimal scores that block a reader's check: VLMEvalKit #1615 (open) raises this; the "under 1.2 sigma" figure there is the reporter's (**O**, CLM-028).

**Worked Example:**
- $\hat p = 0.825$, $n = 600$: $\text{SE} = 0.01551$, interval $\pm 0.0304$. With 6 questions per image and $\rho = 0.2$: $\text{DE} = 2.0$, $\text{SE} = 0.02194$, interval $\pm 0.043$ (**D**, CLM-018).
- Clustered SE from data (synthetic, 4 images × 3 questions): scores $[1,1,1], [1,1,1], [0,0,0], [1,0,1]$; $\bar s = 8/12$. Naive $\text{SE} = \sqrt{(2/9)/12} = 0.1361$. Cluster sums of $u$: $1, 1, -2, 0$, so $\text{SE}_{\text{clustered}} = \sqrt{6}/12 = 0.2041$, 1.5× the naive value.
- MMMU-val-sized $n = 900$ at $\hat p = 0.5$: $\pm 1.96\sqrt{0.25/900} = \pm 0.033$. A 2-point gain between two unpaired runs is inside the noise of either one.
- A 164-item slice at $\hat p = 0.836$: $\text{SE} = 0.0289$, $\pm 0.057$.
- Wilson for 20 of 20: $(0.839, 1.000)$. Wald gives $[1, 1]$.
- Paired: $b = 40$, $c = 22$: $\chi^2 = 17^2/62 = 4.661 > 3.84$. Significant if items are independent; repeat with an image-level paired bootstrap before claiming it.
- Sample size: $\omega^2 = 1/9$, greedy decoding ($\sigma^2 = 0$), $\delta = 0.03$: $n = (1.959964 + 0.841621)^2 (1/9)/0.03^2 = 969$ (Miller's own example; the paper calls its parameters fictional) (**D**, CLM-019).
- Ten independent slice tests at 5%: familywise false-positive chance $1 - 0.95^{10} = 0.401$; Bonferroni per-test level $0.005$.

**Knowledge Check:** Why does pairing shrink the interval of a difference even when each model's own interval is unchanged? Why can a clustered SE be smaller than the naive one?

**Guided Practice:** (a) With $\omega^2 = 1/9$, greedy decoding, $\alpha = 0.05$ and 80% power, what is the MDE on a 900-item validation set? (b) For two checkpoints on one benchmark, compute naive, clustered (by image) and paired-clustered intervals of the difference from saved per-item scores, and a paired image-level bootstrap.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) $\delta = 2.801585 \cdot \sqrt{(1/9)/900} = 0.0311$: about 3.1 points.
  - (b) Four intervals in one table, with cluster sizes and the number of discordant items.
- *Common Failure*: Reporting overlapping per-model intervals as the test of a difference.
- *Diagnostic Hint*: If clustered SE is much larger than naive, list the clusters with the largest $|\sum_i u_{i,c}|$; they are often one image type.
- *Concept to Revisit*: Paired analysis; clustered SE.

**Learning Outcome:** Attach the right interval to a score and a difference, choose Wilson or Bayesian intervals at small $n$, and size a benchmark for a target effect before running it.

*(Effort: 60m instruction, 30m practice)*

### Lesson 11.6 — Image-Free Solvability and Contamination

**Engineering Question:** How much of a VLM's benchmark score needs no image, how much may come from having seen the items, and how do you measure both?

**Concepts & Definitions:**
- **Blind baseline:** the same items with no image (or a blank image); its accuracy is what the language prior and memory can reach.
- **Multi-modal gain (MG) and leakage (ML):** MMStar defines $MG = S_v - S_{wv}$ and $ML = \max(0, S_{wv} - S_t)$, where $S_v$ and $S_{wv}$ are the VLM's scores with and without the image and $S_t$ is the score of its LLM base without multimodal training; MMStar itself is 1,500 human-reviewed items (**O**, CLM-020). It was published in the NeurIPS 2024 main track (**O**, CLM-030).
- **Text-only filter:** MMMU-Pro removed a question when at least 3 of 4 text-only LLMs answered it correctly in more than 5 of 10 trials (**O**, CLM-003).
- **Test-set stress test:** Brown et al. cross-validate a blind model on a benchmark's own test text to find learnable non-visual shortcuts; they also report that GPT-4o answers 52.3% of MMMU's multiple-choice questions without the image (v2 numbers, author-reported) (**O**, CLM-021).
- **MM-Detect statistics:** Song et al. perturb items (Option Order Sensitivity Test for multiple choice, Slot Guessing for captions) and define $CR = N/|D|$, $PCR = N'/|D|$, $\Delta = PCR - CR$ for dataset-level leakage, and $\Phi = X/|D|$ for instance-level leakage, where $X$ counts items right before and wrong after perturbation (**O**, CLM-022).
- **Detector failure:** Park et al. report that existing contamination detectors "fail outright or exhibit inconsistent behavior" on deliberately contaminated VLMs (author-reported) (**O**, CLM-023).

**Mechanism Explanation:**
- A VLM inherits an LLM. Science and knowledge questions are often answerable from the text, and option sets leak the answer through plausibility. A blind score far above chance is the usual case, not an anomaly.
- MG asks "what does the image add for this model on this benchmark"; ML asks "how much more does the VLM know without the image than its own text base", which points to multimodal training data that contained the benchmark's text.
- Aggregates hide item-level structure: an image can fix some answers and break others. The paired with-image/blind table (both right, image-only right, blind-only right, both wrong) is the unit of analysis.
- Contamination detection by perturbation assumes a memorized item breaks when its surface changes. A position-biased but clean model also changes answers when options are shuffled, so $\Delta$ must be read against a clean control or against CircularEval behaviour (Lesson 11.2).
- Image reliance is not a property of a benchmark alone. Madaan et al. report that modality reliance varies across 23 VQA benchmarks and models; Lan et al. report that a prediction can stay unchanged while internal support for it weakens; Khanbayov et al. argue that $n$ inputs need at least $n$ independent perturbations to identify which are used, and that a policy that reads nothing scores above zero (abstract-level for the last two; author-reported) (**O**, CLM-024).

**Quantitative Model / Derivation:**

$$
MG = S_v - S_{wv}, \qquad ML = \max(0,\ S_{wv} - S_t), \qquad \Delta = PCR - CR = \frac{N' - N}{|D|}, \qquad \Phi = \frac{X}{|D|}
$$

$$
S_v - S_{wv} = \frac{n_{\text{img-only}} - n_{\text{blind-only}}}{n}
$$

where:
- $S_v, S_{wv}, S_t$ are accuracies on the same items (with image, without image, text base);
- $N, N'$ are correct counts before and after perturbation on dataset $D$, and $X$ the count right before and wrong after;
- $n_{\text{img-only}}$ and $n_{\text{blind-only}}$ are paired item counts.

Step by step:
1. Run the same items three ways (image, blind, text base) with one scoring contract.
2. Build the paired item table and check that its margins reproduce $S_v$ and $S_{wv}$.
3. Run one perturbation (option shuffle) and compute $CR$, $PCR$, $\Delta$, $\Phi$; run the same on a model trained before the benchmark existed as a control.
4. Report blind accuracy and MG next to every headline score.

**Break cases:**
- Blank image versus no image: some models behave differently with a white image token block than with no image; state which.
- Option shuffling on a model with position bias: $\Delta < 0$ without contamination.
- A single perturbation with an unchanged answer, read as proof of grounding.
- Trusting one detector's "clean" verdict.

**Worked Example (synthetic):**
- 100 four-option items. Paired table: both right 40, image-only right 22, blind-only right 8, both wrong 30. $S_v = 0.62$, $S_{wv} = 0.48$, $MG = 0.14 = (22 - 8)/100$. The image breaks 8 answers the prior got right.
- Text base $S_t = 0.41$: $ML = \max(0, 0.48 - 0.41) = 0.07$. Blind accuracy above chance: $0.48 - 0.25 = 0.23$.
- Option shuffle on 500 items: $N = 360$, $N' = 330$; $CR = 0.72$, $PCR = 0.66$, $\Delta = -0.06$. 45 items flip right→wrong, so $\Phi = 0.09$; 315 stay right and 15 flip wrong→right (**D**, CLM-008).

**Knowledge Check:** A model's MG on a benchmark is near 0 but its with-image score is high. List two explanations and the measurement that separates them. Why must $\Delta$ be compared with a control model?

**Guided Practice:** (a) $S_v = 0.55$, $S_{wv} = 0.50$, $S_t = 0.52$: compute MG and ML and interpret. (b) For 300 items of a public benchmark, run image, blind and option-shuffled conditions on one VLM and on an older control VLM; report the paired table, MG, $\Delta$ and $\Phi$ for both.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) $MG = 0.05$, $ML = \max(0, -0.02) = 0$: the image adds little, and the VLM knows less blind than its text base (no leakage signal; possibly multimodal training cost text skill, Vision-Language Module 07).
  - (b) Two paired tables, MG with an interval, $\Delta$ and $\Phi$ for both models, and a statement of whether the target's $\Delta$ exceeds the control's.
- *Common Failure*: Reporting blind accuracy without the paired table, or $\Delta$ without a control.
- *Diagnostic Hint*: Sort blind-only-right items by subject; clusters there are where the image misleads the model.
- *Concept to Revisit*: Blind baseline; paired analysis (Lesson 11.5).

**Learning Outcome:** Measure image-free solvability and leakage per benchmark and model, and read contamination statistics with controls and caveats.

*(Effort: 60m instruction, 30m practice)*

### Lesson 11.7 — LLM and MLLM Judges: Calibration, Bias and Pinning

**Engineering Question:** When an open-ended VLM answer is graded by another model, how do you know the grade measures correctness, and how do you keep it stable across runs and months?

**Concepts & Definitions:**
- **Judge:** a model that grades a response (binary, score or pairwise). A text-only judge sees question, reference and response, not the image.
- **MLLM-as-a-Judge findings:** Chen et al. report that multimodal judges agree with humans better on pair comparison than on scoring or batch ranking, and show egocentric, position and length biases (§4.6, author-reported) (**O**, CLM-025).
- **Judge audit:** Ye et al. validate a text-only semantic judge on 570 human-reviewed items at 97.6% precision, 95.5% recall and $\kappa = 0.917$, find that on text-rich benchmarks up to half of official errors are semantically acceptable answers, and report that benign prompt rewrites flip 6–23% of item-level outcomes (author-reported) (**O**, CLM-026).
- **Cohen's kappa:** $\kappa = (p_o - p_e)/(1 - p_e)$, agreement corrected for chance (**D**, CLM-027).
- **Judge identity:** in lmms-eval's MMBench task the judge model is `os.getenv("MODEL_VERSION", "gpt-4o-2024-11-20")`; an environment variable decides which model grades (**O**, CLM-006).
- **Position-swap flip rate:** in pairwise judging, the share of pairs whose verdict changes when the two answers swap places.

**Mechanism Explanation:**
- A judge is a second measurement instrument with its own error rates. The algebra of Lesson 11.3 applies: replace extractor error rates with judge false-negative and false-positive rates.
- A judge's errors depend on the answer style it grades, so they are not constant across the models being compared. A judge that prefers longer answers favours verbose models.
- A judge that cannot see the image can only grade agreement with the reference text. That suits short-answer semantic matching (Ye et al.'s use) and fails for free-form descriptions where the reference is incomplete.
- Judge pipelines fail silently. lmms-eval #1799 (closed) reports a judge path that never received the question and answers and so scored 0; #1953 (open) reports that a judge outage crashes scoring (**O**, CLM-028).
- Hosted judges are retired, and their aliases resolve to retired snapshots. OpenAI's deprecations page (https://developers.openai.com/api/docs/deprecations, checked 2026-12-23) lists `gpt-4o`, `gpt-4o-2024-08-06`, `gpt-4o-2024-11-20`, `gpt-4o-mini` and `gpt-4o-mini-2024-07-18` for shutdown on 2027-01-14, with `gpt-6-luna` as the replacement (announced 2026-10-14). That list includes lmms-eval's MMBench default `gpt-4o-2024-11-20`. At the pinned VLMEvalKit commit, `build_judge` maps the alias `gpt-4o` to `gpt-4o-2024-05-13`, which was shut down on 2026-10-23, and `gpt-4-0125` to `gpt-4-0125-preview`, shut down on 2026-03-26. Its `warn_judge_model_retirement` says default judges "will be replaced with gpt-6-luna after the shutdown; evaluation scores may change" (**O**, CLM-029). VLMEvalKit #1858 (open) asks for that replacement (**O**, CLM-028). A score graded by a model that no longer exists cannot be reproduced, and a score from its replacement is a new measurement that needs a fresh judge validation.

**Quantitative Model / Derivation:**

$$
\kappa = \frac{p_o - p_e}{1 - p_e}, \qquad p_e = \sum_{k} p_{H,k}\, p_{J,k}, \qquad \mathbb{E}[\hat p_{\text{judge}}] = p\,R_J + (1 - p)\,\text{FPR}_J, \qquad f_{\text{swap}} = \frac{\#\{\text{verdict}(A,B) \ne \text{verdict}(B,A)\}}{\#\text{pairs}}
$$

where:
- $p_o$ is observed agreement between human ($H$) and judge ($J$), $p_{H,k}$ and $p_{J,k}$ their label rates for label $k$;
- $R_J$ is the judge's recall on truly correct answers and $\text{FPR}_J$ its false-positive rate on truly wrong ones;
- $f_{\text{swap}}$ is the position-swap flip rate.

Derivation of $\kappa$ (taught as **D**): if the two raters labelled independently at their own marginal rates, they would agree on label $k$ with probability $p_{H,k}p_{J,k}$, so chance agreement is $p_e$. $\kappa$ rescales observed agreement so that chance is 0 and perfect agreement is 1.

Step by step:
1. Sample items stratified by model and slice; collect human labels blind to the model.
2. Compute $p_o$, $p_e$, $\kappa$, recall and FPR per model and slice.
3. Run pairwise judging both ways and compute $f_{\text{swap}}$; keep only order-consistent verdicts or average both orders.
4. Pin judge model id, prompt, temperature and parsing; store raw judge outputs.

**Break cases:**
- A judge model alias that silently points to a newer snapshot, or to an older one that has been shut down (VLMEvalKit `gpt-4o` → `gpt-4o-2024-05-13`).
- An environment variable unset in CI, so the default judge grades one run and a different one grades another.
- High raw agreement with very unbalanced labels: $\kappa$ can be low even when $p_o$ is 0.9.
- Using a text-only judge on items whose correctness depends on the image.

**Worked Example (synthetic):**
- 100 answers, human vs judge: both correct 40, both incorrect 35, human correct/judge incorrect 15, human incorrect/judge correct 10. $p_o = 0.75$; human correct rate 0.55, judge 0.50; $p_e = 0.55 \cdot 0.50 + 0.45 \cdot 0.50 = 0.50$; $\kappa = 0.50$ (**D**, CLM-027).
- Judge effect on a score: true accuracy 0.60, $R_J = 0.955$, $\text{FPR}_J = 0.03$: judged $0.573 + 0.012 = 0.585$.
- Pairwise: 200 pairs, 34 verdicts flip on swap: $f_{\text{swap}} = 0.17$; 166 pairs are order-consistent.

Hypothesis for LAB E: on your own VLM outputs, rewording the judge prompt without changing its criteria flips at least 5% of item-level verdicts, and the flip rate is higher on long free-form answers than on short answers (**H**, CLM-032).

**Knowledge Check:** Why does $\kappa$ fall when one label dominates even if raw agreement stays high? Why must judge error rates be estimated per compared model?

**Guided Practice:** (a) Human vs judge: both correct 50, both incorrect 30, human correct/judge incorrect 5, human incorrect/judge correct 15. Compute $p_o$, $p_e$ and $\kappa$. (b) Grade 100 open-ended outputs of two VLMs with the same judge under two prompt wordings and both answer orders; report $\kappa$ against your labels per model, the prompt flip rate and $f_{\text{swap}}$.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) $p_o = 0.80$; human correct 0.55, judge correct 0.65; $p_e = 0.3575 + 0.1575 = 0.515$; $\kappa = 0.285/0.485 = 0.588$.
  - (b) A table per model: $\kappa$, recall, FPR, prompt flip rate, $f_{\text{swap}}$, with judge id, prompt hash and temperature.
- *Common Failure*: Validating the judge on one model's outputs and using it to compare two.
- *Diagnostic Hint*: If one model's judged score rises more than its human-labelled score, check its mean answer length first.
- *Concept to Revisit*: Extraction error rates (Lesson 11.3); Cohen's kappa.

**Learning Outcome:** Validate an LLM or MLLM judge against human labels per model and slice, measure its order and prompt sensitivity, and pin it so the score can be reproduced.

*(Effort: 60m instruction, 30m practice)*

## 05 Literature & Production Source Map

**REFERENCE / BASELINE**
- [MMMU: A Massive Multi-discipline Multimodal Understanding and Reasoning Benchmark for Expert AGI](https://arxiv.org/abs/2311.16502) — Yue et al., CVPR 2024. Reading pointers: §2 splits, §3 setup (micro-averaged accuracy, Random/Frequent Choice) (**O**, CLM-001).
- [MMBench: Is Your Multi-modal Model an All-around Player?](https://arxiv.org/abs/2307.06281) — Liu et al., ECCV 2024. Reading pointers: §4.1 extraction, §4.2 extractor alignment, §4.3 CircularEval (**O**, CLM-004).
- [MME: A Comprehensive Evaluation Benchmark for Multimodal Large Language Models](https://arxiv.org/abs/2306.13394) — Fu et al., NeurIPS 2025 Datasets & Benchmarks (per arXiv comment). Reading pointer: metric section, accuracy and accuracy+ (**O**, CLM-007).
- [MathVista: Evaluating Mathematical Reasoning of Foundation Models in Visual Contexts](https://arxiv.org/abs/2310.02255) — Lu et al., ICLR 2024. Reading pointer: evaluation section, three-stage scoring; 6,141 items, testmini 1,000 (**O**, CLM-009).
- [Scene Text Visual Question Answering](https://arxiv.org/abs/1905.13648) — Biten et al., ICCV 2019. Reading pointer: Eq. 1 (ANLS, $\tau = 0.5$) (**O**, CLM-013).
- [Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations](https://arxiv.org/abs/2411.00640) — Miller (2024). Reading pointers: Eq. 3–4, Table 4, §4.2, §5, Appendix A (**O**, CLM-016).
- [Position: Don't Use the CLT in LLM Evals With Fewer Than a Few Hundred Datapoints](https://arxiv.org/abs/2503.01747) — Bowyer et al., ICML 2025 position track. Reading pointer: coverage results (**O**, CLM-017).
- [Are We on the Right Way for Evaluating Large Vision-Language Models?](https://arxiv.org/abs/2403.20330) — Chen et al. (MMStar), NeurIPS 2024 (main track). Reading pointer: §4.3 Eq. 1–2 (MG, ML) (**O**, CLM-020, CLM-030).
- [MLLM-as-a-Judge: Assessing Multimodal LLM-as-a-Judge with Vision-Language Benchmark](https://arxiv.org/abs/2402.04788) — Chen et al., ICML 2024. Reading pointer: §4.6 biases (**O**, CLM-025).
- [VLMEvalKit: An Open-Source Toolkit for Evaluating Large Multi-Modality Models](https://arxiv.org/abs/2407.11691) — Duan et al. (2024, updated 2026). The toolkit traced below; its paper describes exact matching followed by an LLM extractor and an optional circular mode (**O**, CLM-005).

**CURRENT DEFAULT** (the module's recommended practice, derived from CLM-002, CLM-004, CLM-005, CLM-016, CLM-017, CLM-020 and CLM-026; not a survey of industry adoption): every reported number carries its full scoring contract with harness commit, extractor and judge ids; parse rate and fallback count are reported beside the score, and the strict ($q=0$) score beside any fallback score; multiple choice is scored circularly (or paired for yes/no) where the benchmark supports it; differences are reported as paired, image-clustered intervals with a pre-registered primary comparison; small slices use Wilson or Bayesian intervals; blind accuracy and MG are reported next to each headline score, with an option-shuffle probe against a control model; judges are validated against human labels per compared model, run both orders, and pinned.

**WORKLOAD-DEPENDENT:**
- rule-only versus LLM extraction: rule-only is reproducible and cheap but brittle on verbose models; LLM extraction is robust but adds a model dependency (CLM-004, CLM-011);
- ANLS implementation: keep the paper's rule when comparing with papers; the harness rule when comparing with that harness's leaderboard (CLM-013, CLM-014);
- number of samples per item $K$ for stochastic decoding, traded against benchmark size (CLM-016);
- text-only judges for short-answer semantic matching versus multimodal judges for free-form descriptions (CLM-025, CLM-026).

**FRONTIER / NEWER WORK** (2025–2026, author-reported; none replaces a measured baseline):
- [MMMU-Pro: A More Robust Multi-discipline Multimodal Understanding Benchmark](https://arxiv.org/abs/2409.02813) — Yue et al., ACL 2025: text-only filtering, 10 options, vision-only input (**O**, CLM-003). This changes the CURRENT DEFAULT for MMMU-style claims: report MMMU-Pro beside MMMU.
- [Benchmark Designers Should "Train on the Test Set" to Expose Exploitable Non-Visual Shortcuts](https://arxiv.org/abs/2511.04655) — Brown et al., COLM 2026: test-set stress test; GPT-4o answers 52.3% of MMMU multiple choice blind (v2) (**O**, CLM-021).
- [Both Text and Images Leaked! A Systematic Analysis of Data Contamination in Multimodal LLM](https://arxiv.org/abs/2411.03823) — Song et al., EMNLP 2025 Findings: MM-Detect, $\Delta$ and $\Phi$ (**O**, CLM-022).
- [Contamination Detection for VLMs using Multi-Modal Semantic Perturbation](https://arxiv.org/abs/2511.03774) — Park et al., ICLR 2026: existing detectors fail on deliberately contaminated VLMs (abstract level) (**O**, CLM-023).
- [Multi-modal Data Spectrum: Multi-modal Datasets are Multi-dimensional](https://arxiv.org/abs/2509.23499) — Madaan et al., ICLR 2026; [Seeing without Looking: Do Vision-Language Benchmarks Really Test Vision?](https://arxiv.org/abs/2605.22903) — Lan et al., CVPR 2026 workshop; [One Perturbation Is Not Enough: Identifiability and Blind Baselines for Behavioral AI Evaluation](https://arxiv.org/abs/2609.06190) — Khanbayov et al. (2026) (**O**, CLM-024).
- [What Does Your Short-Answer VQA Score Actually Measure? Evaluator-Dependent Instability in Multimodal Short-Answer Benchmarks](https://arxiv.org/abs/2607.10240) — Ye et al. (2026): judge audit and prompt-rewrite flips (**O**, CLM-026). This changes the CURRENT DEFAULT for short-answer VQA: add a semantic audit and report flip rates.
- [xFinder: Large Language Models as Automated Evaluators for Reliable Evaluation](https://arxiv.org/abs/2405.11874) — Yu et al., ICLR 2025 (text LLMs; analogy only) (**O**, CLM-011).
- Not covered and not cited: downloaded but unread items in the dossier folder (2407.12772, 2410.12329) are outside this revision.

**LEGACY / INSUFFICIENT:**
- a single headline score with no contract, parse rate or interval;
- numbers copied from papers into one table with harness numbers;
- single-pass multiple choice reported without the guessing floor;
- an unparseable output scored by a random option without reporting how many;
- overlapping per-model intervals used as the test of a difference;
- a CLT interval on a 20-item slice;
- a blind baseline reported only in aggregate;
- one contamination detector's "clean" verdict;
- an LLM judge accepted on raw agreement, or selected by an environment variable default.

**PRODUCTION SOURCE TRACE**

| Repository @ commit | File | Symbol | What to observe |
|---|---|---|---|
| open-compass/VLMEvalKit @ `3af744d122d4fff02dbd3edd663b34ca78957e7a` | `vlmeval/dataset/utils/multiple_choice.py` | `extract_answer_from_item` (L361), `eval_circular_group` (L443), `mcq_circular_eval` (L513) | rules → 3 LLM tries → `rd.choice(list(choices) + ['Z'])`; `'Z'` with no model; early return at first wrong rotation; `g_index = index mod 1e6` (**O**, CLM-005) |
| open-compass/VLMEvalKit @ same | `vlmeval/dataset/utils/multiple_choice.py` | `MMMU_preproc` (L62), `mcq_vanilla_eval` `answer_map` (L485) | open MMMU items rewritten at evaluation time as A = gold text, B = `"Other Answers"`, gold `'A'` (**O**, CLM-005) |
| open-compass/VLMEvalKit @ same | `vlmeval/dataset/utils/judge_util.py` | `warn_judge_model_retirement` (L9), `build_judge` alias map (L66–73) | `gpt-4o` → `gpt-4o-2024-05-13`; `gpt-4-0125` → `gpt-4-0125-preview`; shutdown warning for 2027-01-14 (**O**, CLM-029) |
| open-compass/VLMEvalKit @ same | `vlmeval/utils/matching_util.py` | `can_infer_option` (L45) | reject list → `'Z'` before letter matching (**O**, CLM-005) |
| open-compass/VLMEvalKit @ same | `vlmeval/dataset/utils/vqa_eval.py` | `hit_calculate` (L163), `relaxed_correctness` (L175), `anls_compute` (L235) | threshold on similarity (0.5 kept); raw-length denominator; 5% relative change (**O**, CLM-014) |
| EvolvingLMMs-Lab/lmms-eval @ `b328f2b282eca509fe9f78a15b29748cf48a404a` | `lmms_eval/tasks/mmbench/mmbench_evals.py` | `MMBench_Evaluator.eval_sub_data` (L208), fallback (L202–204), `rd.seed(2680)` (L255) | 0 at first wrong rotation; random over options plus `"E"` (**O**, CLM-006) |
| EvolvingLMMs-Lab/lmms-eval @ same | `lmms_eval/tasks/mmbench/en_utils.py` | `GPT_EVAL_MODEL_NAME` (L23) | judge id from `MODEL_VERSION`, default `gpt-4o-2024-11-20` (**O**, CLM-006) |
| MMMU-Benchmark/MMMU @ `e68841074635dfc9817be17059d747c095427fb7` | `mmmu/utils/eval_utils.py` | `parse_multi_choice_response` (L10), random fallback (L40), `calculate_ins_level_acc` | last occurrence wins; `random.seed(42)` at import; micro weighting (**O**, CLM-002) |
| MMMU-Benchmark/MMMU @ same | `mmmu-pro/evaluate.py` | random fallback (L277–278), per-file seed (L465) | same fallback; seed reset per file (**O**, CLM-002) |
| lupantech/MathVista @ `6d11ee18e98ee92e83763df7d6b1aad2e54c4de7` | `evaluation/calculate_score.py`; `evaluation/extract_answer.py` | `get_most_similar` (L43), `normalize_extracted_answer` (L53), `--ignore_empty_extractions` (L157); `extract_answer` (L29) | unmatched multiple-choice extraction → nearest option; non-answer filter off by default (**O**, CLM-010) |

Scope statement: all traces are static readings at the listed commits, which were the default-branch heads on 2026-12-22. The older pins in the previous module revision (VLMEvalKit `68f427…`, lmms-eval `f95f68…`) are superseded. These are harness and author scorers, not ground truth; record the commit you run and re-read the fallback path after every upgrade.

### LAYER 2: ENGINEERING PRACTICE LAYER

## 06 Engineering Labs

All labs follow `PREDICT → BUILD → MEASURE → EXPLAIN → BREAK → IMPROVE → FALSIFY`.

### LAB A — One Set of Outputs, Three Extractors

- **Objective:** generate raw outputs once for two VLMs with different answer styles on 300 MMMU-val and 300 MMBench-dev items, then score the same outputs with rule-only extraction, an LLM extractor and each harness's default, and with strict versus fallback policies.
- **Pre-Registered Hypothesis:** changing only the extractor moves at least one model's score by more than its 95% interval and can reverse the two models' order (**H**, CLM-031).
- **Independent Variables:** extractor (rule-only, LLM, harness default), fallback policy (strict, random, options plus invalid label), model answer style (terse vs reasoning preamble).
- **Dependent Variables:** score per cell, parse rate, fallback count, per-model $e_{\text{miss}}$ and $e_{\text{false}}$ from 100 hand-labelled outputs, rank order.
- **Break & Falsify:** append "The answer is not C." style negations to 20 outputs; inject an API-failure string into 10 outputs; change the fallback seed and record the score spread.
- **Alignment:** Lessons 11.1 and 11.3.
- **Effort Estimate:** 3h.

### LAB B — Guessing Floors and CircularEval

- **Objective:** score one VLM on MMBench-dev single-pass and circular, plus three synthetic policies (uniform guess, always-"A", known-share $k$ mix), and compare each with its derived floor.
- **Pre-Registered Hypothesis:** synthetic policies match their derived floors within binomial error; the real model's single-to-circular drop exceeds the drop implied by any $k$ consistent with its circular score only if it has position bias.
- **Independent Variables:** scoring mode, policy, number of options (4 vs 10 by padding with distractors), fallback policy.
- **Dependent Variables:** single and circular scores, per-rotation failure slot histogram, fallback hits per rotation, inference and extractor call counts.
- **Break & Falsify:** unbalance gold slots in a subset; switch to a harness whose MMBench parser asserts `"ABCD"` and feed 5-option items.
- **Alignment:** Lesson 11.2.
- **Effort Estimate:** 2h.

### LAB C — Intervals, Pairing and Power on Real Per-Item Scores

- **Objective:** for two checkpoints on one multi-question-per-image benchmark, compute naive, DE-based and Eq. 4 clustered intervals, the paired-clustered interval of the difference, McNemar, an image-level paired bootstrap, and the MDE for the benchmark size.
- **Pre-Registered Hypothesis:** the clustered SE exceeds the naive SE; the paired interval of the difference is narrower than the unpaired one; a difference below the computed MDE is not reproduced on a second seed or subset.
- **Independent Variables:** clustering unit (none, image), pairing (unpaired, paired), $n$ (subsample 100, 300, full), number of slices tested.
- **Dependent Variables:** SEs, interval widths, discordant counts, bootstrap interval, MDE, familywise false-positive rate across slices.
- **Break & Falsify:** test 10 random slices and count "significant" ones; shuffle model labels within items (a null comparison) and check interval coverage of 0.
- **Alignment:** Lesson 11.5.
- **Effort Estimate:** 3h.

### LAB D — Blind Baselines, MG/ML and Option-Shuffle Contamination Probes

- **Objective:** on 300 items each from two benchmarks, run image, blind and text-base conditions to compute the paired table, MG and ML; run an option-shuffle probe on the target model and a control model trained before the benchmark's release.
- **Pre-Registered Hypothesis:** blind accuracy exceeds chance on both benchmarks; MG differs between the benchmarks by more than its interval; the target's $\Delta$ is not distinguishable from the control's unless $\Phi$ concentrates in identifiable items.
- **Independent Variables:** image condition, benchmark, model (target, control, text base), perturbation.
- **Dependent Variables:** $S_v$, $S_{wv}$, $S_t$, MG, ML, paired item counts, $CR$, $PCR$, $\Delta$, $\Phi$, per-subject blind-only counts.
- **Break & Falsify:** replace the blank image with a random natural image; apply option shuffle to a model with known position bias (from LAB B) and show $\Delta < 0$ without contamination.
- **Alignment:** Lesson 11.6.
- **Effort Estimate:** 4h.

### LAB E — Calibrate, Stress and Pin a Judge

- **Objective:** grade 100 open-ended outputs from each of two VLMs with a pinned judge, against your own blind human labels; measure $\kappa$, recall and FPR per model, prompt-rewrite flips and position-swap flips.
- **Pre-Registered Hypothesis:** benign prompt rewording flips at least 5% of verdicts, more on long answers (**H**, CLM-032); judge FPR differs between the two models.
- **Independent Variables:** judge prompt wording, answer order, judge model (two), answer length bin, judge input (text-only vs image).
- **Dependent Variables:** $\kappa$, recall, FPR, prompt flip rate, $f_{\text{swap}}$, judged versus human-labelled score per model.
- **Break & Falsify:** unset the judge environment variable and record which model grades; feed the judge an empty question field (the lmms-eval #1799 failure) and check that your pipeline fails loudly.
- **Alignment:** Lesson 11.7.
- **Effort Estimate:** 3h.

**Runnable arithmetic check (CPU, synthetic; not a quality experiment):**
```python
import math

def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]

def anls_paper(a, g, tau=0.5):
    a, g = " ".join(a.strip().lower().split()), " ".join(g.strip().lower().split())
    nl = lev(a, g) / max(len(a), len(g))
    return 1 - nl if nl < tau else 0.0

def anls_vlmevalkit(a, g, tau=0.5):
    dist = lev(" ".join(g.strip().lower().split()), " ".join(a.strip().lower().split()))
    nl = dist / max(len(g.upper()), len(a.upper()))
    return 0.0 if 1 - nl < tau else 1 - nl

def relaxed(a, g):
    return abs(a - g) / abs(g) <= 0.05 if g != 0 else a == 0

def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z / d * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return centre - half, min(1.0, centre + half)

# Lesson 11.1: aggregation and fallback policy
assert round(88 / 120, 4) == 0.7333 and math.isclose((0.80 + 0.40) / 2, 0.60)
assert math.isclose(540 / 1000, 0.540)
assert math.isclose((540 + 100 / 4) / 1000, 0.565) and math.isclose((540 + 100 / 5) / 1000, 0.560)
assert round(math.sqrt(100 * 0.25 * 0.75), 2) == 4.33
assert math.isclose(0.95 * 0.60, 0.570) and math.isclose(0.570 + 0.05 * 0.25, 0.5825)
assert math.isclose(0.80 * 0.60, 0.480) and math.isclose(0.480 + 0.20 * 0.25, 0.530)
assert math.isclose((0.570 - 0.480) - (0.5825 - 0.530), 0.0375)   # 9-point drop shows as 5.25
gold, resp = "5", "15 m"                                           # VLMEvalKit MMMU open-question rewrite
opts = {"A": gold, "B": "Other Answers"}
assert len(resp) <= 2 * sum(len(v) for v in opts.values()) == 28     # can_infer_text length limit
assert [k for k, v in opts.items() if v.lower() in resp.lower()] == ["A"]   # substring hit -> gold 'A'
assert gold not in resp.split()                                     # whole-token rule: wrong
assert math.isclose(1 / len(list(opts) + ["Z"]), 1 / 3)             # fallback over {A, B, Z}

# Lesson 11.2: guessing floors, circular, MME
def single(k, n):
    return k + (1 - k) / n
def circular(k, n):
    return k + (1 - k) / n ** n
assert math.isclose(single(0, 4), 0.25) and round(circular(0, 4), 4) == 0.0039
assert math.isclose(single(0, 10), 0.1) and math.isclose(circular(0, 10), 1e-10)
assert math.isclose(single(0.5, 4), 0.625) and round(circular(0.5, 4), 4) == 0.5020
assert round(single(0.5, 4) - circular(0.5, 4), 3) == 0.123
assert math.isclose((1 / 5) ** 4, 0.0016)
assert 100 * 0.5 + 100 * 0.0 == 50 and 100 * 0.5 + 100 * 0.25 == 75
assert math.isclose(single(0.3, 4), 0.475) and round(circular(0.3, 4), 4) == 0.3027

# Lesson 11.3: extraction error model
def observed(p, miss, false):
    return p * (1 - miss) + (1 - p) * false
oa, ob = observed(0.60, 0.05, 0.03), observed(0.62, 0.12, 0.01)
assert math.isclose(oa, 0.582) and math.isclose(ob, 0.5494)
assert round(ob - oa, 4) == -0.0326
e_tie = 1 - (oa - 0.38 * 0.01) / 0.62
assert round(e_tie, 4) == 0.0674 and math.isclose(observed(0.62, e_tie, 0.01), oa)

# Lesson 11.4: ANLS (paper vs VLMEvalKit) and relaxed accuracy
assert round(anls_paper("INV-2093l", "INV-20931"), 3) == 0.889
assert round(anls_paper("20931", "INV-20931"), 3) == 0.556
assert round(anls_paper("INV-209", "INV-20931"), 3) == 0.778
assert anls_paper("INV", "INV-20931") == 0.0 and anls_vlmevalkit("INV", "INV-20931") == 0.0
assert anls_paper("AB", "ABCD") == 0.0 and anls_vlmevalkit("AB", "ABCD") == 0.5
assert anls_paper("AB    ", "ABCD") == 0.0 and round(anls_vlmevalkit("AB    ", "ABCD"), 3) == 0.667
assert anls_paper("ACME", "ACME LTD") == 0.0 and anls_vlmevalkit("ACME", "ACME LTD") == 0.5
assert round(anls_paper("acme ltd.", "ACME LTD"), 3) == 0.889 == round(anls_vlmevalkit("acme ltd.", "ACME LTD"), 3)
assert relaxed(41.0, 43) and not relaxed(40.8, 43)
assert round(2 / 43, 4) == 0.0465 and round(2.2 / 43, 4) == 0.0512
assert not relaxed(0.12, 12)                                       # "12%" parsed as 0.12

# Lesson 11.5: intervals, clustering, pairing, power, multiplicity
se = math.sqrt(0.825 * 0.175 / 600)
assert round(se, 5) == 0.01551 and round(1.96 * se, 4) == 0.0304
de = 1 + (6 - 1) * 0.2
assert de == 2.0 and round(se * math.sqrt(de), 5) == 0.02194 and round(1.96 * se * math.sqrt(de), 3) == 0.043
clusters = [[1, 1, 1], [1, 1, 1], [0, 0, 0], [1, 0, 1]]
flat = [s for c in clusters for s in c]
n, mean = len(flat), sum(flat) / len(flat)
naive = math.sqrt(sum((s - mean) ** 2 for s in flat)) / n
sums = [sum(s - mean for s in c) for c in clusters]
clustered = math.sqrt(sum(u * u for u in sums)) / n
cross = sum((c[i] - mean) * (c[j] - mean) for c in clusters for i in range(3) for j in range(3) if i != j)
assert math.isclose(clustered ** 2, naive ** 2 + cross / n ** 2)    # Miller Eq. 4 = Appendix A form
assert [round(u, 6) for u in sums] == [1, 1, -2, 0]
assert round(naive, 4) == 0.1361 and round(clustered, 4) == 0.2041 and round(clustered / naive, 2) == 1.5
assert round(1.96 * math.sqrt(0.25 / 900), 3) == 0.033
assert round(math.sqrt(0.836 * 0.164 / 164), 4) == 0.0289 and round(1.96 * 0.0289, 3) == 0.057
lo, hi = wilson(20, 20)
assert round(lo, 3) == 0.839 and math.isclose(hi, 1.0)
assert round((abs(40 - 22) - 1) ** 2 / (40 + 22), 3) == 4.661 and 4.661 > 3.84
z = 1.959964 + 0.841621
assert round(z ** 2 * (1 / 9) / 0.03 ** 2, 1) == 969.0
assert round(z * math.sqrt((1 / 9) / 900), 4) == 0.0311
assert round(1 - 0.95 ** 10, 3) == 0.401 and math.isclose(0.05 / 10, 0.005)

# Lesson 11.6: paired blind table, MG/ML, contamination statistics
both, img_only, blind_only, neither = 40, 22, 8, 30
assert both + img_only + blind_only + neither == 100
s_v, s_wv, s_t = (both + img_only) / 100, (both + blind_only) / 100, 0.41
assert math.isclose(s_v, 0.62) and math.isclose(s_wv, 0.48)
assert math.isclose(s_v - s_wv, (img_only - blind_only) / 100) and math.isclose(s_v - s_wv, 0.14)
assert math.isclose(max(0, s_wv - s_t), 0.07) and math.isclose(s_wv - 0.25, 0.23)
D, N, Np, X = 500, 360, 330, 45
assert math.isclose(N / D, 0.72) and math.isclose(Np / D, 0.66) and math.isclose(Np / D - N / D, -0.06)
assert math.isclose(X / D, 0.09) and N - X == 315 and Np - (N - X) == 15
assert math.isclose(0.55 - 0.50, 0.05) and max(0, 0.50 - 0.52) == 0

# Lesson 11.7: kappa, judge effect, swap flips
def kappa(both_c, both_i, h_only, j_only):
    tot = both_c + both_i + h_only + j_only
    po = (both_c + both_i) / tot
    h, j = (both_c + h_only) / tot, (both_c + j_only) / tot
    pe = h * j + (1 - h) * (1 - j)
    return po, pe, (po - pe) / (1 - pe)
po, pe, k = kappa(40, 35, 15, 10)
assert math.isclose(po, 0.75) and math.isclose(pe, 0.50) and math.isclose(k, 0.50)
po, pe, k = kappa(50, 30, 5, 15)
assert math.isclose(po, 0.80) and math.isclose(pe, 0.515) and round(k, 3) == 0.588
assert math.isclose(0.60 * 0.955 + 0.40 * 0.03, 0.585)
assert math.isclose(34 / 200, 0.17) and 200 - 34 == 166
print("OK")
```

## 07 Break / Incident Scenarios

### Incident 11.1 — A Leaderboard Win That Did Not Survive Re-Scoring

**Incident Symptoms:**
A team reports that checkpoint B beats the production checkpoint A by 2.1 points on MMMU-val and 3.4 points on MMBench-dev (circular), and B is promoted for a document-and-photo assistant. In the same week the evaluation harness was upgraded and the CI image changed. Two weeks later, an internal open-ended QA set graded by an LLM judge shows B ahead by 6 points, but user ratings are flat and support tickets about wrong chart readings rise. A re-run of A on the new harness gives a lower score than the number on record. B's outputs now start with a reasoning preamble; A's were single letters. Logs show a burst of "Failed to obtain answer via API" messages during the B run.

**Diagnostic Protocol (Task):**
1. **Form Competing Hypotheses:** harness upgrade changed extraction or fallback (contract loss); B's preamble lowered parse rate and the random fallback or last-occurrence rule changed its credit (measurement loss); API failures were scored as option "A" or as random options (measurement loss, VLMEvalKit #1914 pattern); the judge model changed because `MODEL_VERSION` was unset in the new CI image (contract loss); the judge prefers B's longer answers (measurement loss); the 2.1-point MMMU gain is inside the noise for $n \approx 900$ (sampling loss); B's gain is in blind-solvable items or in leaked items (validity loss); real perception change.
2. **Identify Missing Evidence:** harness commits for both runs; parse rate, fallback count and strict score per model; extractor and judge ids actually used; raw outputs for both models; per-item scores for a paired analysis; blind and option-shuffled runs; human labels for a sample of judged items; answer lengths.
3. **Design Discriminating Measurements:** re-score saved outputs of A and B under both harness commits and with a strict policy, without re-running the models; grep raw outputs for API failure strings and count their credit; compute the paired, image-clustered interval of B − A and the MDE for MMMU-val; run the blind condition and compute MG for both; label 100 judged items by hand per model and compute $\kappa$, recall, FPR and mean length.
4. **Rank Explanations:** order by which measurement first changes the sign or significance of B − A; a gain that vanishes under the old harness or the strict policy is measurement, not capability; a gain located in blind-only-right items is validity loss.
5. **Intervene:** pin harness commit, extractor and judge ids in the evaluation config; fail the run when the judge or extractor errors instead of falling back; report strict score, parse rate and fallback count beside every number; require a paired clustered interval and MG in the promotion gate; roll back B if no gain survives.
6. **Remeasure:** A and B under the pinned contract with strict and fallback scores, paired intervals, blind accuracy, judge $\kappa$ per model, and the chart-reading slice with Wilson intervals.

### LAYER 3: MASTERY / ASSESSMENT LAYER

## 08 Mastery Assessment

### Enterprise Transfer Problem — Selecting a VLM for Insurance Claims Triage

An insurer must choose among three VLMs (two hosted, one open-weight) for claims triage: reading damage photos, extracting fields from scanned forms, and answering adjusters' free-text questions. Vendors quote public benchmark numbers. The decision must be defensible to an internal model-risk committee, re-runnable in a year, and must not reward models for answering from priors when the photo disagrees.

**Required Deliverables:**
1. the full scoring contract for each public benchmark used and for the private evaluation set, including harness commit, extractor, fallback policy, metric implementation and judge id;
2. vendor numbers reconciled with your own re-scoring of saved outputs, with each difference attributed to a pipeline stage;
3. guessing floors and circular or paired scoring for every multiple-choice or yes/no component;
4. extractor error rates per model from hand-labelled samples, and the corrected scores;
5. ANLS or relaxed-accuracy results under the stated implementation, with the boundary and whitespace counts;
6. paired, image-clustered intervals for each pairwise difference, the MDE of each set, and a multiplicity plan for slices;
7. blind accuracy, MG and an option-shuffle probe with a control model for each public benchmark used in the decision;
8. a judge validation table per model ($\kappa$, recall, FPR, swap and prompt flip rates) and a pinning plan for when the hosted judge is retired;
9. an incident diagnosis that separates contract, measurement, sampling and validity loss.

## 09 Required Evidence & Rubric

### Required Artifact: VLM Benchmark Decision Report

Submit scoring contracts, raw per-item outputs, re-scoring tables, extractor and judge audits, interval and power calculations, blind/MG/contamination tables, the source trace of every fallback path used, and the promotion or rollback decision.

### Rubric Dimensions

- **Contract:** *Insufficient* reports headline numbers. *Competent* states harness, prompt, extractor and metric. *Strong* reconciles numbers across harnesses stage by stage from saved outputs.
- **Measurement:** *Insufficient* trusts the extractor. *Competent* reports parse rate and fallback count. *Strong* estimates extractor and judge error rates per model and shows whether the decision survives them.
- **Statistics:** *Insufficient* compares point estimates. *Competent* reports paired intervals. *Strong* clusters by image, sizes the set by MDE, uses Wilson or Bayesian intervals on small slices, and controls multiplicity.
- **Validity:** *Insufficient* ignores priors. *Competent* reports blind accuracy. *Strong* reports the paired blind table, MG/ML and a controlled contamination probe, and weighs them in the decision.
- **Judging:** *Insufficient* uses a default judge. *Competent* measures $\kappa$. *Strong* measures per model and slice, tests order and prompt sensitivity, and pins or replaces the judge with a re-validation plan.
- **Source:** *Insufficient* cites the harness name. *Competent* pins commits. *Strong* quotes the fallback and threshold lines that affect the numbers.

## 10 Capability Traceability Matrix

| Capability | Taught | Practiced | Assessed | Evidence (artifact reviewers open) |
|---|---|---|---|---|
| Scoring contract and aggregation | 11.1 | 11.1 Guided Practice (a) parse-rate shift, (b) official vs harness; LAB A | Mastery deliverables 1–2; Incident 11.1 step 3 | LAB A per-item re-scoring table |
| Guessing floors and circular/paired scoring | 11.2 | 11.2 Guided Practice; LAB B | Mastery deliverable 3 | LAB B floors vs observed and slot histogram |
| Answer extraction audit | 11.3 | 11.3 Guided Practice (a) tie rate, (b) error rates; LAB A | Mastery deliverable 4; Incident 11.1 steps 1–3 | LAB A extractor × policy grid with $e_{\text{miss}}$, $e_{\text{false}}$ |
| ANLS and relaxed accuracy | 11.4 | 11.4 Guided Practice (a) boundary, (b) re-score; LAB A | Mastery deliverable 5 | Two-implementation ANLS table with boundary and whitespace counts |
| Intervals, pairing and power | 11.5 | 11.5 Guided Practice (a) MDE, (b) four intervals; LAB C | Mastery deliverable 6; Incident 11.1 step 3 | LAB C interval table, bootstrap, MDE and multiplicity count |
| Image-free solvability and contamination | 11.6 | 11.6 Guided Practice; LAB D | Mastery deliverable 7; Incident 11.1 step 4 | LAB D paired blind table, MG/ML, $\Delta$/$\Phi$ with control |
| Judge calibration and pinning | 11.7 | 11.7 Guided Practice; LAB E | Mastery deliverable 8; Incident 11.1 step 5 | LAB E judge table per model with flip rates and pinned ids |
| Pinned source trace | 11.1–11.4, 11.7; §05 Production Source Trace | LABs A, B, E source reading | Mastery deliverable 1; rubric "Source" | Fallback, threshold and judge-id lines at the pinned commits |

## 11 Exit Criteria & Module Wrap-Up

### Exit Criteria

A learner passes when they can write any VLM benchmark's full scoring contract, find its fallback path in source, compute guessing floors and extraction effects, compute ANLS under two implementations, report a difference with a paired clustered interval and an MDE, measure blind accuracy, MG and a controlled contamination signal, and validate and pin a judge per compared model.

### Module Wrap-Up (Final Mental Model Reconstruction)

A VLM benchmark score is a measurement pipeline's output. Before believing a difference, check four things in order: the two numbers share a contract; the extractor, metric and judge credit the right answers for both models; the difference is larger than its paired, clustered noise; and the credited items need the image and were not seen in training. Only then is it a statement about the model.

### Cost & Telemetry Hook

- [Lesson 22.1](../../advanced-ai-engineering/22-ai-economics/README.md): evaluation cost per release gate includes $n_{\text{opt}}$-fold circular inference, extractor and judge calls, blind and perturbed copies, and human labels; size the set by MDE rather than by habit.
- [Lesson 23.1](../../advanced-ai-engineering/23-observability-reliability/README.md) and [Lesson 23.4](../../advanced-ai-engineering/23-observability-reliability/README.md): emit harness commit, extractor and judge ids, parse rate, fallback count, judge error count and mean answer length with every evaluation run; alert when any of them moves, before reading the score.

## 12 Competency Targets

```yaml
competency:
  sfia: 5
  bloom: Analyze -> Evaluate
  solo: Relational -> Extended Abstract
  dreyfus: Competent
```
