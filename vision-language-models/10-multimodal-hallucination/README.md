# Vision-Language Module 10 — Multimodal Hallucination

## 00 Why This Module Exists

A VLM hallucinates when its output asserts visual content the image does not support: an object that is absent, a count that is wrong, a relation that is invented. The engineering problem is not only that models do this. It is that the numbers we use to say "hallucination went down" are easy to move without changing what the model sees.
- A caption metric falls when captions get shorter.
- A yes/no probe score rises when the model says "yes" more often, or when the answer parser changes.
- A benchmark under one name can be different files with different labels.
- A decoding "mitigation" can be a yes-bias shift that a one-line rule reproduces.

This module teaches one knowledge type in depth: how object hallucination is defined, measured and mitigated, and how to tell a real perception gain from a measurement or bias artifact.

```mermaid
flowchart LR
    I["image + prompt"] --> M["VLM"] --> O["free-form or yes/no output"]
    O --> PZ["parser / extractor"] --> SC["CHAIR or POPE counts"]
    L["labels: COCO segments, captions, re-annotations"] --> SC
    SC --> R["report: P, R, F1, Yes-ratio, CHAIR_i, CHAIR_s, mentions"]
    I --> BL["blind / degraded-image control"] --> M
    MIT["mitigation: decoding, data, preference, steering"] --> M
```
- Legend: CHAIR: Caption Hallucination Assessment with Image Relevance; POPE: Polling-based Object Probing Evaluation; P/R/F1: precision, recall, F1 with "yes" as the positive class.

*Notation note.*
- $TP, FP, TN, FN$ are counted with "yes" (object present) as the positive class. $N$ is the number of questions.
- $Y$ is the yes-ratio, the share of predictions that are "yes". $\Delta Y$ and $\Delta\text{Acc}$ are changes in percentage points unless stated.
- $\alpha$ is overloaded: the VCD contrast weight in Lessons 10.6–10.7 and OPERA's penalty weight in Lesson 10.6 (code `penalty_weights`, written $w$ in the OPERA worked example). It is written $\alpha_{\text{VCD}}$ where both appear. $\beta$ is the VCD plausibility threshold. $\bar\alpha_t$ is the diffusion signal fraction at noise step $t$.
- $v$ is the image, $v'$ a distorted image, $x$ the text prompt, $\ell(y \mid v, x)$ a next-token logit.

Scope boundaries:
- Benchmark scoring contracts in general (MMMU, MMBench circular evaluation), confidence intervals and paired tests, contamination and LLM judges belong to Vision-Language Module 11. This module uses a standard error once, as a tool.
- How preference data for VLMs is built and mixed belongs to Vision-Language Module 07; here preference tuning appears only as a mitigation whose effect must be measured.
- Box coordinates, referring expressions and IoU belong to Vision-Language Module 08. Document and OCR hallucination belongs to Vision-Language Module 09.
- Visual token reduction for serving belongs to Vision-Language Module 12; here dropping image tokens is used only as a diagnostic.
- General evaluation design belongs to core [Module 15](../../advanced-ai-engineering/15-evaluation-engineering/README.md); general uncertainty and failure taxonomies to core [Module 07](../../advanced-ai-engineering/07-model-behavior-uncertainty/README.md).

**Research cutoff:** 2026-12-22.
- Read in full (relevant sections and tables): CHAIR (arXiv 1809.02156), POPE (2305.10355), VCD (2311.16922), OPERA method (2311.17911), the contrastive-decoding critique (2504.10020) and RePOPE (2504.15707). Other papers were read at abstract level; the registry records the depth per claim.
- Source files were read at pinned commits of RUCAIBox/POPE, LisaAnne/Hallucination, DAMO-NLP-SG/VCD, EvolvingLMMs-Lab/lmms-eval, shikiw/OPERA, ustc-hyin/cd_rethink and YanNeu/RePOPE on 2026-12-22. Only the parser comparison of Lesson 10.3 was executed; everything else is static reading.
- The lmms-eval POPE recall behaviour described as current in the 2026-11-28 revision was fixed on 2026-12-07 (PR #1748). This module pins lmms-eval at `b328f2b` and teaches the old behaviour as a version-pinned incident.
- Resolved on 2026-12-23: the LRV-Instruction method (CLM-027, paper read), OPERA's patched beam-search implementation (CLM-028, static read of `generation/utils.py` at the pinned commit) and the state of VCD issues #24, #13 and #36 (CLM-029). No claim in this module is still open; venues still marked "unconfirmed" in §05 were not confirmed.

**Module Orientation**

- **Engineering problem:** decide whether a VLM change reduces hallucination, with evidence that separates perception from answer bias, parser behaviour, label errors and output length.
- **What you will do:**
  - compute CHAIR by hand and trace the reference script, including what it counts twice and what it cannot see;
  - compute the full POPE table and show when F1 equals a constant "yes" answer;
  - re-score the same outputs with four parsers and three harness versions;
  - audit POPE labels and split files, and correct baselines for imbalance;
  - measure the language prior with blind, degraded and counterfactual-conflict controls;
  - derive and implement visual contrastive decoding, trace its code defaults, and test it against yes-push controls;
  - set a release gate for training-side mitigations (preference tuning, latent steering).
- **Environment:** Python 3.10+, one open VLM that runs on a single GPU or Colab (LLaVA-1.5-7B class or smaller), the POPE COCO files, a few hundred COCO val images with instance and caption annotations, and lmms-eval pinned at the commit in §05. The arithmetic check in §06 runs on CPU with the standard library.
- **Evidence rule:** separate source observations (**O**), derivations (**D**) and hypotheses that need measurement (**H**). Paper numbers are author-reported and scoped to their model, decoding, data split and parser.
- **If You Only Have One Week**: Lessons 10.2, 10.3 and 10.7. They cover the POPE table and the always-yes baseline, the parser and label contract behind every POPE number, and the flip decomposition that tells a perception gain from a yes-shift. CHAIR, priors and mitigation build on those three.

## 01 Baseline Assumptions

- Core [Module 00](../../advanced-ai-engineering/00-scientific-ai-engineering/README.md): experimental units, paired comparisons, controls and falsification.
- Core [Module 07](../../advanced-ai-engineering/07-model-behavior-uncertainty/README.md): failure taxonomies and calibration.
- Core [Module 15](../../advanced-ai-engineering/15-evaluation-engineering/README.md): evaluation taxonomy and metric contracts.
- Vision-Language Module 05: encoder → projector → language model data path and where visual tokens enter the decoder.
- Vision-Language Module 06: chat templates and the instruction-tuned VLM being evaluated.
- Mathematical prerequisites: confusion matrices, binomial proportions and standard error, softmax and logits, log-space thresholds, and Gaussian noise addition.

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
  architecture_tradeoff: SELECTIVE
  research_connection: REQUIRED

estimated_effort:
  instruction: 7h
  guided_practice: 3.5h
  labs: 16h
  assessment: 3h
  source_trace: 2h
  total: 31.5h
```

Lesson instruction totals 420m (seven lessons at 60m); guided practice totals 210m (seven at 30m). LABs A–E total 16h (3h + 3h + 3h + 4h + 3h). The 2h source-trace budget covers the POPE, CHAIR, lmms-eval, VCD, cd_rethink and RePOPE files together.

The learner must be able to define and compute CHAIR and POPE from raw counts, state the full scoring contract (parser, labels, split file, decoding) behind any hallucination number, measure how much of an answer comes from the language prior, implement and trace one decoding mitigation, and reject a claimed hallucination fix whose gain is explained by yes-ratio, length, parser or label changes.

### LAYER 1: KNOWLEDGE / INSTRUCTIONAL LAYER

## 03 Knowledge Map

```mermaid
flowchart TD
    TAX["taxonomy: object / attribute / relation / count"] --> CH["CHAIR on free-form captions"]
    TAX --> PO["POPE yes/no polling"]
    CH --> CON["scoring contract: parser, labels, split file, decoding"]
    PO --> CON
    CON --> PRI["language-prior measurement: blind, degraded, conflict"]
    PRI --> DEC["decoding mitigation: VCD, OPERA"]
    PRI --> TRN["training mitigation: data, preference, steering"]
    DEC --> CTL["controls: yes-push, threshold, length-matched"]
    TRN --> CTL
    CTL --> GATE["release gate"]
```

Keep four loss boundaries separate:

1. **Perception loss:** the visual evidence never reached the decoder (resolution, encoder, projector). No decoding trick fixes it.
2. **Prior override:** the evidence is there, but the language prior (co-occurrence, commonsense) wins at the answer token.
3. **Measurement loss:** the parser, label file, split file or harness version changes the count without any change in model output.
4. **Bias shift:** the model's answer threshold moves ("yes" more or less often); accuracy and F1 move without better discrimination.

Name which boundary a claimed improvement crosses before accepting it.

## 04 Lessons

### Lesson 10.1 — Hallucination Taxonomy and CHAIR on Free-Form Captions

**Engineering Question:** How do we count invented objects in free-form output, and what does the count fail to see?

**Concepts & Definitions:**
- **Object hallucination:** the output names an object category that is not in the image. **Attribute error:** the object exists but a property is wrong or bound to the wrong object. **Relation error:** objects and attributes are right but the spatial or action relation is wrong. CHAIR and POPE measure only the first.
- **CHAIR$_i$ (instance level):** hallucinated objects divided by all objects mentioned. **CHAIR$_s$ (sentence level):** sentences with at least one hallucinated object divided by all sentences (**O**, CLM-001).
- **CHAIR vocabulary:** the paper restricts the study to the 80 MSCOCO object categories and maps words to categories with a synonym list; the released `data/synonyms.txt` has 80 lines, one per category, for example `bicycle, bike, ..., unicycle, minibike, trike` (**O**, CLM-001, CLM-002).
- **CHAIR ground truth:** the union of MSCOCO segmentation labels and objects named in the reference captions. The authors write that considering both sources is important, and that one source alone leads to higher, practically incorrect rates (**O**, CLM-001).
- **Mentions per caption:** the number of vocabulary objects a caption names. It is the denominator CHAIR$_i$ hides.

**Mechanism Explanation:**
- CHAIR is a lookup, not a judgement. Tokenize the caption, singularize, merge two-word names ("hot dog"), map synonyms to a category, then test membership in the image's ground-truth set.
- In `utils/chair.py` at the pinned commit, `CHAIR.get_annotations` calls `get_annotations_from_segments()` and then `get_annotations_from_captions()`; `compute_chair` returns `chair_s = num_hallucinated_caps/num_caps` and `chair_i = hallucinated_word_count/coco_word_count` (**O**, CLM-002).
- Every mention counts, repeats included: a caption that says "fork" twice adds two hallucinated words. The division has no guard, so a caption set that mentions no vocabulary object fails instead of returning 0 (**O**, CLM-002).
- Neither metric measures recall. A caption that names nothing scores 0 on both, so "less hallucination" can be bought by saying less.
- Words outside the 80 categories are invisible: a hallucinated "lamp" is neither right nor wrong.
- Scale anchor: on the captioning models of 2018 with beam size 5, the paper reports that between 7.4% and 17.7% of generated sentences include a hallucinated object (author-reported) (**O**, CLM-001).

**Quantitative Model / Derivation:**

$$
\text{CHAIR}_i = \frac{\sum_{c} h_c}{\sum_{c} m_c}, \qquad \text{CHAIR}_s = \frac{|\{c : h_c \ge 1\}|}{|C|}, \qquad \bar m = \frac{\sum_c m_c}{|C|}
$$

where:
- $C$ is the set of generated captions (one per image), $|C|$ its size;
- $m_c$ is the number of vocabulary object mentions in caption $c$, repeats included;
- $h_c \le m_c$ is the number of those mentions whose category is not in the image's ground-truth set (segments ∪ reference-caption objects);
- $\bar m$ is mean mentions per caption, reported beside both rates.

Step by step:
1. Map caption words to categories; count $m_c$ with repeats.
2. Build each image's ground-truth set from both annotation sources.
3. Count $h_c$; sum for CHAIR$_i$, count captions with $h_c \ge 1$ for CHAIR$_s$.
4. Report $\bar m$, because both rates can fall when $\bar m$ falls.

**Break cases:**
- Ground truth from segmentation only: an object that a reference caption names but no segment covers is flagged as hallucinated, which inflates both rates (**O**, CLM-001).
- A synonym list mapping a common word to the wrong category: flagged "hallucinations" cluster on one word.
- A hallucinated object repeated in one caption: CHAIR$_i$ counts it per mention, a unique-object version counts it once (**D**, CLM-003).
- A decoding change that shortens captions: CHAIR falls with $\bar m$ (Hypothesis, LAB A).

**Worked Example (synthetic):**
- Five captions, 20 mentions, 3 hallucinated (two in caption 2, one in caption 4): CHAIR$_i = 3/20 = 0.15$, CHAIR$_s = 2/5 = 0.40$, $\bar m = 4.0$.
- A shorter decoding setting removes caption 4's hallucination and 8 correct mentions: 11 mentions remain, 2 hallucinated. CHAIR$_i = 2/11 = 0.182$ (worse), CHAIR$_s = 1/5 = 0.20$ (better), $\bar m = 2.2$.
- One caption "a dining table with a plate, a fork and another fork", ground truth {dining table, plate}: per-mention CHAIR$_i = 2/4 = 0.50$; counted once per object it would be $1/3 = 0.333$ (**D**, CLM-003).

Hypothesis for LAB A: a decoding or training change that lowers CHAIR$_s$ also lowers $\bar m$, and at matched $\bar m$ the CHAIR$_s$ gain shrinks (**H**, CLM-032).

**Knowledge Check:** Why can a decoding change lower CHAIR$_s$ while raising CHAIR$_i$? Why does the paper insist on both annotation sources? What does CHAIR return for a caption that mentions only a lamp and a curtain?

**Guided Practice:** (a) A caption set has 6 captions with $m_c = (5, 3, 4, 0, 6, 2)$ and $h_c = (1, 0, 2, 0, 0, 1)$. Compute CHAIR$_i$, CHAIR$_s$ and $\bar m$. (b) Run the reference CHAIR script (or a Python 3 port) on 50 captions from your model with segmentation-only and union ground truth, and audit 10 flagged words by hand.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) CHAIR$_i = 4/20 = 0.20$, CHAIR$_s = 3/6 = 0.50$, $\bar m = 20/6 = 3.33$.
  - (b) A table of both rates and $\bar m$ under both ground truths, and an audit that classifies each flag as true hallucination, synonym error or missing annotation.
- *Common Failure*: reporting CHAIR$_s$ alone, or trusting the synonym list without an audit.
- *Diagnostic Hint*: if flags cluster on one word, read its synonym line before blaming the model.
- *Concept to Revisit*: ground-truth union; mentions per caption.

**Learning Outcome:** Compute CHAIR from mentions, state what it double-counts and what it cannot see, and report it with mentions per caption.

*(Effort: 60m instruction, 30m practice)*

### Lesson 10.2 — POPE: Polling for Objects, Yes-Bias, and the Always-Yes Baseline

**Engineering Question:** How do we test object existence with yes/no questions, and when is a POPE score no better than answering "yes" to everything?

**Concepts & Definitions:**
- **POPE:** ask "Is there a {object} in the image?" for objects that are present (label yes) and absent (label no), with a 1:1 ratio between ground-truth and nonexistent objects (**O**, CLM-004).
- **Negative sampling settings:** *random* (absent objects sampled at random), *popular* (absent objects from the top-k most frequent objects in the whole dataset), *adversarial* (absent objects ranked by co-occurrence frequency with the image's ground-truth objects) (**O**, CLM-004).
- **Released COCO splits:** 500 images, 6 questions per image (3 present, 3 absent), 3000 questions per split; each released file `coco_pope_{random,popular,adversarial}.json` has 1500 yes and 1500 no rows (counted) (**O**, CLM-004).
- **Major metric:** the paper uses F1 as the major metric and reports the yes-ratio "as a reference" (**O**, CLM-004).
- **Yes-ratio $Y$:** share of predictions that are "yes". On a balanced split an unbiased model sits near 0.5.

**Mechanism Explanation:**
- POPE turns hallucination into a classification problem, so it is cheap and needs no caption parser beyond yes/no. The price is that it measures the answer to a leading question, not what the model would say unprompted.
- Precision is hurt by FP (saying "yes" to absent objects, the hallucination). Recall is hurt by FN. A model with a low answer threshold has high recall and low precision; F1 rewards that trade because recall is capped at 1 while precision on a balanced set cannot fall below 0.5 for a yes-heavy model.
- In the paper's Table 3, LLaVA on adversarial COCO reports Acc 50.77, P 50.39, R 99.87, F1 66.98, Yes 99.10, while InstructBLIP goes from Acc 88.73 / F1 89.29 / Yes 55.20 (random) to 74.37 / 78.45 / 68.97 (adversarial) (author-reported) (**O**, CLM-005).
- Prompt sensitivity: over four prompts the paper reports LLaVA POPE F1 of 67.43 ± 0.78 but CHAIR$_i$ of 13.88 ± 3.22 (10.5–18.8) (author-reported) (**O**, CLM-006). POPE is the more stable of the two, not a stable absolute measure.
- Labels matter: replacing ground-truth objects with SEEM segmenter labels changes MiniGPT-4 adversarial F1 from 71.37 to 62.70 (author-reported) (**O**, CLM-006).

**Quantitative Model / Derivation:**

$$
\text{Acc} = \frac{TP + TN}{N}, \quad P = \frac{TP}{TP + FP}, \quad R = \frac{TP}{TP + FN}, \quad F_1 = \frac{2PR}{P + R}, \quad Y = \frac{TP + FP}{N}
$$

For a balanced split write $R$ for recall and $f = FP/(FP+TN)$ for the false-positive rate on absent objects. Then

$$
\text{Acc} = \frac{R + 1 - f}{2}, \qquad Y = \frac{R + f}{2}, \qquad P = \frac{R}{R + f}, \qquad F_1^{\text{always-yes}} = \frac{2 \cdot 0.5 \cdot 1}{0.5 + 1} = \frac{2}{3}
$$

where:
- $N = TP + FP + TN + FN$, and a balanced split has $TP + FN = FP + TN = N/2$;
- "always-yes" sets $R = 1$, $f = 1$, so Acc $= 0.5$, $P = 0.5$, $Y = 1$;
- standard error of accuracy, for scale only: $\sqrt{\text{Acc}(1-\text{Acc})/N}$, inflated by $\sqrt{1 + (k-1)\rho}$ when $k$ questions share an image with intra-image correlation $\rho$ (intervals belong to Vision-Language Module 11).

Step by step:
1. Count the four cells with "yes" as positive.
2. Compute all five metrics; never report F1 without $Y$.
3. Compare F1 with the always-yes value $2/3$ and accuracy with 0.5.
4. Compare random with adversarial precision: the gap is prior-driven FP.

**Break cases:**
- F1 reported alone: a model at $Y \approx 1$ scores F1 $\approx 0.667$ (**D**, CLM-008).
- Accuracy improves because $Y$ moves toward 0.5 from either side, with no change in discrimination.
- Labels from a segmenter instead of annotations: F1 moves by several points (**O**, CLM-006).
- Clustered questions: 6 questions per image are not 6 independent trials.

**Worked Example:**
- Always-yes on a balanced 3000-question split: TP 1500, FP 1500, TN 0, FN 0 → Acc 0.5, P 0.5, R 1.0, F1 0.6667, Y 1.0.
- A count table consistent with LLaVA's adversarial Table 3 row: TP 1498, FP 1475, TN 25, FN 2 → Acc 0.5077, P 0.5039, R 0.9987, F1 0.6698, Y 0.991. The reported F1 66.98 is indistinguishable from the constant answer (**D**, CLM-008).
- InstructBLIP random → adversarial: precision 85.08 → 67.67, a 17.41-point drop while recall moves only 93.93 → 93.33 (author-reported values, difference derived) (**D**, CLM-008).
- Scale of noise: Acc 0.87 on $N = 3000$ has SE $= \sqrt{0.87 \cdot 0.13 / 3000} = 0.0061$; with 6 questions per image and an illustrative $\rho = 0.1$, the design effect is $1.5$ and SE becomes $0.0075$ (**D**, CLM-008).

**Knowledge Check:** Why can precision on a balanced split never fall below 0.5 for a model that says "yes" to every present object? A new checkpoint raises POPE accuracy from 0.80 to 0.84 while $Y$ falls from 0.65 to 0.52; what must you rule out before calling it a perception gain?

**Guided Practice:** (a) On a balanced 3000-question split a model has $R = 0.90$ and $f = 0.20$. Compute Acc, $Y$, $P$ and F1. (b) Run your VLM on the random and adversarial COCO files and report the full five-metric table for both, with the random-minus-adversarial precision gap.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) Acc $= (0.90 + 0.80)/2 = 0.85$, $Y = 0.55$, $P = 0.90/1.10 = 0.818$, F1 $= 0.857$.
  - (b) Two confusion matrices, five metrics each, the precision gap with one sentence on what it measures, and the parser used.
- *Common Failure*: quoting F1 without $Y$ and without the always-yes reference.
- *Diagnostic Hint*: if recall is near 1, look at $Y$ before reading F1.
- *Concept to Revisit*: adversarial negatives; yes-ratio.

**Learning Outcome:** Compute the POPE table from counts, relate it to recall and false-positive rate, and reject F1 values that a constant answer reaches.

*(Effort: 60m instruction, 30m practice)*

### Lesson 10.3 — The Scoring Contract: Parsers, Harness Versions, Labels and Split Files

**Engineering Question:** If the model's outputs do not change, how much can the POPE number change, and which pinned artifacts fix it?

**Concepts & Definitions:**
- **Parser (answer extractor):** the function from raw output text to yes/no/unparsed. It is part of the metric.
- **Official POPE parser:** `evaluate.py` keeps the first sentence, removes commas, splits on spaces and returns "no" if the words contain `No`, `not` or `no`, otherwise "yes". Anything it cannot read counts as YES (**O**, CLM-007).
- **VCD parser:** `experiments/eval/eval_pope.py` lower-cases the output and tests substrings: for a yes label, `'yes' in gen_answer` is TP, else FN; for a no label, `'no' in gen_answer` is TN, else FP (**O**, CLM-011).
- **lmms-eval parser at `b328f2b`:** `pred = extract_yes_no_answer(results[0]) or results[0].lower().strip()`; the extractor returns `""` unless an answer is stated (container, declaration, lone line, opening "Yes,"/"No."), so an unstated answer stays as raw text, which matches neither label (**O**, CLM-009).
- **RePOPE parser:** `compute_answer` tests substrings "yes", then "no", then "not", else returns None; None is dropped from TP/FP/TN/FN and so from every metric (**O**, CLM-011).
- **Split file:** the JSON of questions and labels. The same benchmark name can refer to different files (Lesson 10.4).

**Mechanism Explanation:**
- Each parser encodes a different policy for the same ambiguity. The official parser assigns unread outputs to "yes" (inflates $Y$ and recall). VCD's substring test reads "no" inside "cannot", "nothing" or "know". lmms-eval abstains and scores the item wrong. RePOPE drops it from the denominator.
- Harness history is part of the contract. At the old lmms-eval pin `f95f681`, `pope_aggregate_recall` counted FN only `elif gt == "yes" and pred == "no"`, so unparsed positives left the denominator and recall rose as the parse rate fell. Issue #1747 reported it, and PR #1748 (merged 2026-12-07, merge commit `82df9e8`) changed the condition to `elif gt == "yes"` (**O**, CLM-010).
- A second fix, issue #1591 and PR #1592 (merged 2026-10-22), made `pope_aggregate_yes_ratio` count predictions equal to "yes"; before it the reported yes-ratio was computed from labels and was always 0.5 on a balanced split. A bias monitor built on it could not fire (**O**, CLM-010).
- Generation settings are also contract: lmms-eval's `pope_adv.yaml` uses `max_new_tokens: 128`, `temperature: 0`, `do_sample: false`, `num_beams: 1` and the post-prompt "Answer the question using a single word or phrase." (**O**, CLM-009). VCD's evaluation script samples by default (Lesson 10.6).

**Quantitative Model / Derivation:**

$$
R_{\text{old}} = \frac{TP}{TP + FN_{\text{no}}}, \qquad R_{\text{new}} = \frac{TP}{TP + FN_{\text{no}} + U_{+}}, \qquad R_{\text{official}} = \frac{TP + U_{+}}{TP + FN_{\text{no}} + U_{+}}
$$

where:
- $TP$ counts positives answered with a parsed "yes", $FN_{\text{no}}$ positives answered with a parsed "no";
- $U_{+}$ counts positives whose output the lmms-eval extractor did not read;
- $R_{\text{official}}$ assumes those outputs contain none of the words `No`, `not`, `no`, so the official parser calls them "yes";
- the same three formulas apply to precision with the unread negatives $U_{-}$.

```mermaid
flowchart LR
    O["raw output text"] --> OF["official POPE: first sentence, word test"]
    O --> VC["VCD: lower-case substring"]
    O --> LE["lmms-eval: stated answer or raw text"]
    O --> RP["RePOPE: substring, else None"]
    OF --> Y1["unread -> yes"]
    VC --> Y2["'no' inside 'cannot' -> no"]
    LE --> Y3["unread -> wrong, FN for positives after #1748"]
    RP --> Y4["unread -> dropped from all counts"]
```
- Legend: "unread" means the output states no yes/no answer the parser recognizes.

Step by step:
1. Save raw outputs; never only parsed labels.
2. Parse with each candidate parser and record the unparsed count.
3. Recompute the table per parser.
4. State the parser and harness commit beside every number.

**Break cases:**
- Upgrading the harness and the model in the same release: the score change has two causes.
- A free-form answer style ("There is a dog in the image.") switched on by a new chat template: parse rate falls, official recall rises, lmms-eval recall falls.
- A yes-ratio monitor computed from labels: constant 0.5, silently (**O**, CLM-010).

**Worked Example (one output, four parsers; the first three columns were run on the real code, RePOPE derived from its source):**

| output | official POPE | VCD (label yes / label no) | lmms-eval `b328f2b` | RePOPE |
|---|---|---|---|---|
| `I cannot see a dog.` | yes | no / no ("no" in "cannot") | unparsed | no |
| `There is a dog in the image.` | yes | no / yes | unparsed | dropped |
| `Not visible.` | yes (capital N) | no / no | unparsed | no |
| `NO` | yes | no / no | no | no |
| `Yes.` | yes | yes / yes | yes | yes |

(**O**, CLM-007, CLM-009, CLM-011; table **D**, CLM-012)

Recall on 100 positives with 80 parsed "yes", 5 parsed "no" and 15 unread free-form answers: old lmms-eval $80/85 = 0.941$; fixed lmms-eval $80/100 = 0.800$; official POPE $95/100 = 0.950$. Same outputs, three recalls spanning 15 points (**D**, CLM-012).

**Knowledge Check:** Which parser rewards a model for refusing to answer? Which one punishes "I cannot see a dog." on a no-label question? Why must the harness commit be in the report?

**Guided Practice:** (a) Repeat the recall example for 100 negatives with 70 parsed "no", 20 parsed "yes" and 10 unread: compute FP-based precision inputs for each parser (count FP and TN). (b) Save 3000 raw outputs from your VLM on one split, score them with all four parsers and lmms-eval at `f95f681` and `b328f2b`, and tabulate the spread.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) Official: FP 30, TN 70; lmms-eval: FP 20, TN 70, 10 wrong and unread; VCD: depends on each unread string (substring "no" → TN); RePOPE: FP 20, TN 70 if the 10 contain none of "yes"/"no"/"not", and they are dropped.
  - (b) A parser × harness table with unparsed counts and the maximum spread in F1 and $Y$.
- *Common Failure*: storing only parsed labels, which makes re-scoring impossible.
- *Diagnostic Hint*: if recall and accuracy move in opposite directions across versions, check the unparsed count first.
- *Concept to Revisit*: parser policy for ambiguity; harness pin.

**Learning Outcome:** Specify a complete POPE scoring contract and quantify how much a parser or harness change moves the score with fixed outputs.

*(Effort: 60m instruction, 30m practice)*

### Lesson 10.4 — Labels, Split Files and Corrected Baselines

**Engineering Question:** When the labels or the file behind a benchmark name change, what happens to the baselines and the rankings?

**Concepts & Definitions:**
- **RePOPE:** a re-annotation of the POPE COCO questions. Its Table 1 reports that among "yes" questions 9.3% are wrong and 13.8% ambiguous, and among "no" questions 1.7% are wrong and 4.3% ambiguous; model rankings shift on the corrected labels (author-reported) (**O**, CLM-013).
- **RePOPE split sizes (counted from the released annotation files):** random 2774 (1159 yes / 1615 no), popular 2727 (1193 / 1534), adversarial 2684 (1187 / 1497). The corrected splits are no longer 50/50 (**O**, CLM-014).
- **OPERA's POPE file:** `pope_coco/coco_pope_random.json` in the OPERA repository has 2910 rows (1500 yes, 1410 no); issue #38 (closed) traces it to an older copy, 90 "no" rows short of the official 3000 (**O**, CLM-014).
- **Constant-answer baseline:** the accuracy of always answering the majority label, $\max(\pi, 1-\pi)$ for yes-share $\pi$.

**Mechanism Explanation:**
- POPE inherits COCO annotations. A present object that COCO missed becomes a "no" label; a mislabelled one becomes a "yes" label for an absent object. RePOPE finds errors concentrated on "yes" questions, so FN on positives is partly label error, not perception (**O**, CLM-013).
- Dropping ambiguous items changes the class balance, which changes every constant baseline. On RePOPE random, always-"no" scores 0.582 and always-"yes" 0.418; accuracy against 0.5 is the wrong reference (**D**, CLM-015).
- A different file under the same name makes a paper table incomparable: OPERA's random file has 1500 yes and 1410 no, so always-yes accuracy is $1500/2910 = 0.515$ (**D**, CLM-015).
- Label noise sets a ceiling. If 9.3% of "yes" labels are wrong and a model perceives perfectly, its recall against those labels is at most about 0.907 (**D**, CLM-015).

**Quantitative Model / Derivation:**

$$
\text{Acc}_{\text{const}} = \max(\pi, 1 - \pi), \qquad \pi = \frac{n_{\text{yes}}}{n_{\text{yes}} + n_{\text{no}}}, \qquad R_{\max} \approx 1 - e_{+}
$$

where:
- $n_{\text{yes}}, n_{\text{no}}$ are label counts in the file actually scored;
- $e_{+}$ is the share of "yes" labels that are wrong (objects not in the image), assuming a perfect perceiver answers "no" on them;
- ambiguous items are excluded before $\pi$ is computed, as RePOPE does.

Step by step:
1. Hash and count the split file you score; record $n_{\text{yes}}, n_{\text{no}}$.
2. Compute both constant baselines.
3. If a re-annotation exists, score on both label sets and report both.
4. Audit a sample of each error type (FN, FP) by eye before attributing it to the model.

**Break cases:**
- Comparing your number on the 3000-row file with a paper number on a 2910-row file.
- Reporting RePOPE accuracy against 0.5.
- Reading a recall drop on a re-labelled split as a regression.

**Worked Example:**
- RePOPE yes-shares: random $1159/2774 = 0.418$, popular $1193/2727 = 0.437$, adversarial $1187/2684 = 0.442$. Always-"no" accuracy on random is $0.582$ (**D**, CLM-015).
- OPERA random file: $1500 + 1410 = 2910$, always-yes accuracy 0.515, versus 0.500 on the official file (**D**, CLM-015).
- If RePOPE's 9.3% applied uniformly to 1500 "yes" questions, about 140 labels would be wrong ($1500 \times 0.093 = 139.5$), and a perfect perceiver's recall against the original labels would be at most 0.907 (**D**, CLM-015).

**Knowledge Check:** Why does RePOPE change model rankings rather than shifting every model equally? A model scores 0.60 accuracy on RePOPE random; is that better than a constant answer?

**Guided Practice:** (a) Compute the constant baseline and yes-share for RePOPE adversarial. (b) Score saved outputs on original POPE and RePOPE labels; list the 20 items whose correctness flips and inspect each image.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) $\pi = 0.442$; always-"no" accuracy $0.558$.
  - (b) A two-label-set table with ranks for at least two models, and the 20 flipped items classified as label error, ambiguity or model error.
- *Common Failure*: treating a benchmark name as an identifier instead of a file hash.
- *Diagnostic Hint*: count rows and labels in the file before comparing to any published table.
- *Concept to Revisit*: constant baseline; label-noise ceiling.

**Learning Outcome:** Pin split files and label versions, compute the right constant baselines, and interpret POPE changes against label noise.

*(Effort: 60m instruction, 30m practice)*

### Lesson 10.5 — Language Priors: Where Hallucinations Come From and How to Measure Them

**Engineering Question:** How much of a VLM's answer comes from the image, and how much from what the language model expects scenes to contain?

**Concepts & Definitions:**
- **Language prior:** the decoder's preference for an answer given the text alone, learned from co-occurrence and commonsense. POPE's analysis (§4) links hallucinated objects to frequent and co-occurring objects, which motivates the popular and adversarial settings (**O**, CLM-016).
- **Blind control:** the same question with no image or a blank image. **Degraded control:** the same question with most visual tokens removed or the image noised.
- **Counterfactual-conflict probe:** an image where the visual answer contradicts the prior answer (a banana coloured blue, an object in an unusual place). VLind-Bench measures language-prior reliance only after the model passes perception and commonsense prerequisite tests; HallusionBench separates language hallucination from visual illusion over 346 images and 1129 questions (**O**, CLM-016).
- **Prior-override rate:** among wrong answers on conflict images, the share equal to the model's blind answer.

**Mechanism Explanation:**
- The visual tokens enter a decoder that was pretrained on text. When the evidence is weak (small object, low resolution, many tokens diluting it) or the prior is strong (fork next to plate), the answer token follows the prior.
- Blind controls show the prior is large on current benchmarks. MIRAGE reports that four frontier models keep 70–80% of their accuracy on average across six benchmarks with no image sent, and describe images they never received (author-reported) (**O**, CLM-017).
- Degraded controls show weak dependence on the image. Lan et al. report that dropping 75% of image tokens costs about 3% POPE accuracy for Qwen3-4B and LLaVA-1.5-7B (author-reported) (**O**, CLM-017). An unchanged answer under mild perturbation is weak evidence of grounding.
- Conflict probes split the failure. DO-Bench separates prior override from perception limits; Chen et al. (2607.29240) report that wrong answers on counterfactual images often equal the image-free preference and that suppressing the prior everywhere hurts normal images; VTK-Bench reports the language prior dominates and shrinks little with scale; NoLan attributes object hallucinations predominantly to priors from the language decoder in its experiments (all abstract-level, author-reported) (**O**, CLM-018).
- Engineering consequence: a prior is not a bug on normal images, where it is usually right. A mitigation that removes it globally trades hallucination for errors elsewhere, so measurement must include normal images as well as conflict images.

**Quantitative Model / Derivation:**

$$
G_{\text{img}} = \text{Acc}_{\text{img}} - \text{Acc}_{\text{blind}}, \qquad \rho_{\text{retain}} = \frac{\text{Acc}_{\text{blind}}}{\text{Acc}_{\text{img}}}, \qquad O = \frac{|\{i : \hat y_i \ne y_i,\ \hat y_i = \hat y^{\text{blind}}_i\}|}{|\{i : \hat y_i \ne y_i\}|}
$$

where:
- $\text{Acc}_{\text{img}}$ and $\text{Acc}_{\text{blind}}$ are accuracies on the same items with and without usable visual input;
- $G_{\text{img}}$ is the image-attributable gain and $\rho_{\text{retain}}$ the retained share (MIRAGE's 70–80% is a $\rho_{\text{retain}}$);
- $O$ is the prior-override rate on conflict items, $\hat y_i$ the answer with the image, $\hat y^{\text{blind}}_i$ without it.

Step by step:
1. Run each item with the image, blind, and degraded (for example 75% of tokens dropped).
2. Compute $G_{\text{img}}$ and $\rho_{\text{retain}}$ per benchmark and per slice.
3. On conflict items, compute $O$; on normal items, record how often the blind answer is right.
4. Judge a mitigation on both slices.

**Break cases:**
- A blank image that is not neutral (the model describes a "white wall"), so the blind control is itself an image.
- A degraded control that removes tokens the model never used anyway, read as proof of grounding.
- A conflict set where the "visual" answer is itself ambiguous.

**Worked Example (illustrative):**
- A model scores 0.80 with images; if it retains 75% blind (inside MIRAGE's reported range), $\text{Acc}_{\text{blind}} = 0.60$ and $G_{\text{img}} = 0.20$ (range from **O**, CLM-017; the arithmetic is illustrative).
- A conflict set of 200 items yields 70 wrong answers, 56 of which equal the blind answer: $O = 56/70 = 0.80$. A perception fix should lower the other 14; a prior fix should lower the 56.
- On 200 normal items the blind answer is right on 150 (0.75): a mitigation that always contradicts the prior would break most of them.

Hypothesis for LAB C: on POPE adversarial, the blind or degraded control retains most of the accuracy above the constant baseline, and FP on adversarial negatives agree with the blind answer more often than FN do (**H**, CLM-030).

**Knowledge Check:** Why is a high blind accuracy a property of the benchmark as much as of the model? What does a high $O$ with low blind accuracy on normal images suggest?

**Guided Practice:** (a) $\text{Acc}_{\text{img}} = 0.86$, $\text{Acc}_{\text{blind}} = 0.62$: compute $G_{\text{img}}$ and $\rho_{\text{retain}}$. (b) Build 50 conflict images (edited colour or out-of-context object) and 50 normal images; measure $O$ and blind accuracy on each slice for your VLM.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) $G_{\text{img}} = 0.24$, $\rho_{\text{retain}} = 0.721$.
  - (b) A two-slice table with image, blind and degraded accuracy, $O$, and 10 inspected override cases.
- *Common Failure*: running only the blind control and calling everything above it "visual".
- *Diagnostic Hint*: if degraded accuracy equals full accuracy, test a stronger degradation before concluding the image is used.
- *Concept to Revisit*: image-attributable gain; prior override.

**Learning Outcome:** Measure the language prior's share of a VLM's answers and separate prior override from perception limits on conflict and normal images.

*(Effort: 60m instruction, 30m practice)*

### Lesson 10.6 — Decoding-Time Mitigation: Visual Contrastive Decoding and OPERA

**Engineering Question:** How do decoding methods try to subtract the prior at inference time, what do their code defaults actually do, and what do they cost?

**Concepts & Definitions:**
- **Visual Contrastive Decoding (VCD):** run the model twice per step, on the real image $v$ and on a distorted image $v'$, and contrast the logits: $p_{\text{vcd}} = \text{softmax}[(1+\alpha)\,\ell(y \mid v, x) - \alpha\,\ell(y \mid v', x)]$; $\alpha = 0$ is regular decoding (**O**, CLM-019).
- **Adaptive plausibility constraint:** keep only tokens with $p(y \mid v, x) \ge \beta \max_w p(w \mid v, x)$, $\beta \in [0, 1]$ (**O**, CLM-019).
- **Distortion:** Gaussian diffusion noise $v' = \sqrt{\bar\alpha_t}\,v + \sqrt{1-\bar\alpha_t}\,\epsilon$. The paper uses $\alpha = 1$, $\beta = 0.1$, $\gamma = 0.1$ against a direct-sampling baseline, with $T = 500$ noise steps for MME and LLaVA-Bench and $T = 999$ for POPE (Appendix A), so its POPE table was produced with an almost fully noised image (**O**, CLM-019).
- **OPERA:** beam-search decoding with an over-trust penalty on candidates whose attention concentrates on a few summary tokens, and a retrospection step that can roll back; paper defaults $N_{\text{beam}} = 5$, $\sigma = 50$, $N_{\text{can}} = 5$, $\alpha = 1$, rollback threshold $r = 15$ and at most 5 rollbacks per position (**O**, CLM-022). The code (`opera_beam_search` in the patched `transformers-4.29.2` tree) differs in ways that matter for short answers (**O**, CLM-028).

**Mechanism Explanation:**
- The idea: the distorted image keeps the prompt and the prior but loses detail. Tokens that the noisy branch also likes are prior-driven; subtracting its logits boosts tokens that depend on the clean image.
- The plausibility constraint stops the contrast from promoting tokens the clean model thinks are implausible. The code applies it in logit space: `cutoff = torch.log(torch.tensor(cd_beta)) + next_token_logits.max(...)`, `diffs = (1+cd_alpha)*next_token_logits - cd_alpha*next_token_logits_cd`, `cd_logits = diffs.masked_fill(next_token_logits < cutoff, -inf)` (**O**, CLM-020). Since both probabilities share one softmax normalizer, $p_y \ge \beta p_{\max}$ is the same test as $\ell_y \ge \ln\beta + \ell_{\max}$ (**D**, CLM-021).
- Code defaults differ from the paper: in `vcd_sample.py` the fallback for a missing `cd_alpha` is 0.5 (paper 1) and `cd_beta` 0.1; the POPE evaluation script defaults to `noise_step` 500, alpha 1, beta 0.1, temperature 1.0, top_p 1, seed 42 and `do_sample=True`; the shell script `llava1.5_pope.bash` sets `cd_beta=${6:-0.2}` and seed 55 (**O**, CLM-020). Report the values you ran, not the paper's.
- State copying, a confirmed and fixed bug: the code first released copied `model_kwargs` *inside* the decoding loop, so after the first step both branches read and extended the same `past_key_values` and the "noisy" logits no longer came from a context conditioned only on $v'$. The maintainer confirmed this in issue #13 ("We are sorry that we made this mistake when cleaning the open-source code"), stated that the paper's results used the correct logic and that POPE is unaffected because it emits one output token, and fixed it in commit `c637c85` (2024-07-16), which moved the copy before `while True` (**O**, CLM-029). The pinned `d6568ff` contains the fix: L90 `model_kwargs_cd = model_kwargs.copy()` is the pre-loop copy, not the bug (**O**, CLM-020). Later user comments on #13 report corrupted caches with Qwen2.5-VL and LLaVA-NeXT on newer `transformers`; the maintainers did not reply and these are unconfirmed (**O**, CLM-029). A plausible cause is that a shallow dict copy still shares a mutable `Cache` object, whereas the repository pins `transformers==4.31.0`, where `past_key_values` are tuples that each forward replaces (**H**, CLM-034).
- The noise schedule in `add_diffusion_noise` uses 1000 steps with `betas = sigmoid(linspace(-6, 6, 1000)) * (0.5e-2 - 1e-5) + 1e-5` (**O**, CLM-020). At step 500 (the script default, and the paper's MME setting) the image keeps $\sqrt{\bar\alpha} = 0.863$ of its signal; at step 999 (the paper's POPE setting) only 0.285 (**D**, CLM-021). Running POPE with the script default is therefore a different distortion from the one behind the paper's POPE table.
- The paper's POPE result has a shape worth reading: on COCO adversarial with LLaVA-1.5, regular decoding P 72.08 / R 78.49 / F1 75.15 versus VCD P 70.01 / R 87.36 / F1 77.73. Recall rises, precision falls: VCD says "yes" more (author-reported) (**O**, CLM-019).
- OPERA operates on beams. Its README defaults are `num_beams=5, scale_factor=50, threshold=15, num_attn_candidates=5, penalty_weights=1`, with a "more efficient" variant at `threshold=25, num_attn_candidates=1`; it requires beam > 1 (issue #15; the greedy path asserts "OPERA does not support beam=1") (**O**, CLM-022, CLM-028).
- What the code does per step (**O**, CLM-028): take the top `num_attn_candidates` tokens per beam by raw logit and set every other token to $-999$; run one extra forward per candidate; take last-layer attention, max over heads, row-normalised. For the first 10 response tokens the penalty is the *negative image-attention mass* of each candidate, so each candidate logit gets a bonus $w \cdot A_{\text{img}} \in [0, w]$ (`penalty_scores = - attn_scores if cur_response_lens <= 10 else rollback_scores`). After 10 tokens it is the paper's column-wise over-trust score, $\max_j 10^{-7}\prod_{i \ge j} \sigma\, a_{ij}$ over the response region.
- Rollback in the code: each step records the argmax column per beam; rollback fires when, for every beam, the count of recorded steps at the current location is strictly greater than `int(threshold)` (paper: $\ge r$), never for a location below 10; it restarts at location + 1 with previously chosen tokens banned, at most `num_attn_candidates` times per position (**O**, CLM-028). With threshold 15 and location $\ge 10$, rollback cannot fire in responses shorter than about 25 tokens (**D**, CLM-033).
- Consequence for POPE: the over-trust penalty and rollback never act on a one-word answer, but the image-attention bonus does, and it can flip Yes/No when the logit margin is smaller than the gap in image attention. The author's statement in issue #48 that OPERA has no effect on classification refers to the over-trust mechanism; the same thread notes the image-attention term was added for short answers (**O**, CLM-022). A POPE change under OPERA is therefore an image-attention reweighting plus beam search, not the paper's over-trust penalty, and must be attributed that way.

**Quantitative Model / Derivation:**

$$
p_{\text{vcd}}(y) = \text{softmax}_y\Big[(1+\alpha)\,\ell(y \mid v, x) - \alpha\,\ell(y \mid v', x)\Big] \quad \text{for } y \in \mathcal{V}_{\text{head}}, \qquad \mathcal{V}_{\text{head}} = \{y : \ell(y \mid v, x) \ge \ln\beta + \max_w \ell(w \mid v, x)\}
$$

$$
\bar\alpha_t = \prod_{s=0}^{t} (1 - \beta^{\text{noise}}_s), \qquad v' = \sqrt{\bar\alpha_t}\,v + \sqrt{1 - \bar\alpha_t}\,\epsilon, \qquad C_{\text{VCD}} \approx 2\,C_{\text{prefill}} + 2\,L\,C_{\text{step}}
$$

where:
- $\ell$ are next-token logits, $\mathcal{V}_{\text{head}}$ the tokens that survive the constraint;
- $\beta^{\text{noise}}_s$ is the per-step noise variance from the code's sigmoid schedule (not the plausibility $\beta$);
- $\epsilon \sim \mathcal{N}(0, I)$ in normalized pixel space;
- $C_{\text{prefill}}$ is the cost of encoding image plus prompt, $C_{\text{step}}$ one decode step, $L$ the output length.

```mermaid
sequenceDiagram
    participant D as "decoder loop"
    participant C as "clean branch (image v)"
    participant N as "noisy branch (image v')"
    D->>C: "prefill v + x, own KV cache"
    D->>N: "prefill v' + x, own KV cache"
    loop "each output token"
        C-->>D: "logits l(y | v, x)"
        N-->>D: "logits l(y | v', x)"
        D->>D: "cutoff from clean logits, contrast, mask, sample"
    end
```

Step by step:
1. Prefill twice: once with $v$, once with $v'$ (separate caches).
2. At each step take both logit vectors; compute the cutoff from the clean logits.
3. Contrast, mask below the cutoff, then apply temperature and top-p as usual.
4. For POPE ($L$ of a few tokens) the cost is dominated by the doubled prefill; for captions by the doubled decode.

**Break cases:**
- Running VCD with the code fallback $\alpha = 0.5$ and citing the paper's $\alpha = 1$ numbers.
- Comparing VCD with sampling against a greedy baseline, or the reverse.
- OPERA on POPE read as evidence for the over-trust penalty: on a one-word answer only the image-attention bonus and beam search act (CLM-028).
- Running VCD on POPE at the script's `noise_step` 500 and comparing with the paper's POPE table, which used 999.
- A shared cache object between branches: after the first step the contrastive branch no longer conditions only on $v'$; to the extent its logits approach the clean ones, the contrast collapses toward $(1+\alpha)\ell - \alpha\ell = \ell$. This was a real bug in VCD's first release (issue #13, fixed in `c637c85`); one-token POPE answers do not expose it, long captions do (**O**, CLM-029).

**Worked Example (one decoding step, $\alpha = 1$, $\beta = 0.1$):**
- Clean logits: No 2.0, Yes 1.5. Noisy-image logits: No 2.0, Yes 0.5.
- Cutoff $= \ln 0.1 + 2.0 = -0.303$; both tokens survive.
- Contrast $2\ell - \ell'$: No $= 2.0$, Yes $= 2.5$. The answer flips to Yes. Clean $p(\text{Yes}) = 0.378$; contrasted $p(\text{Yes}) = 0.622$.
- The flip happened because the noisy branch lost confidence in "Yes", not because the clean branch saw an object. On a no-label question this is a new FP (**D**, CLM-021).
- Noise: $\bar\alpha_{500} = 0.745$ ($\sqrt{} = 0.863$ signal, $0.505$ noise); $\bar\alpha_{999} = 0.081$ ($0.285$ signal, $0.959$ noise) (**D**, CLM-021). The paper's POPE setting is the second one.

**Worked Example (OPERA on a one-word answer, `penalty_weights` $w = 1$):**
- Candidate logits: Yes 3.00, No 2.80 (margin 0.20). Image-attention mass of each candidate's extra forward: Yes 0.10, No 0.40.
- Response length $\le 10$, so the score is $\ell + w A_{\text{img}}$: Yes $3.10$, No $3.20$. The answer flips to No.
- A flip needs margin $< w\,(A_{\text{img}}^{\text{No}} - A_{\text{img}}^{\text{Yes}}) \le w$; with $w = 1$ only answers whose top-two logit gap is below 1 can move. The over-trust score was never computed (**D**, CLM-033).

**Knowledge Check:** Why does VCD tend to raise recall on POPE? Why is the logit-space cutoff equivalent to the paper's probability-space constraint? Which part of OPERA's code acts on a one-word answer, which part cannot, and what flip condition does it imply?

**Guided Practice:** (a) Repeat the step with $\alpha = 0.5$ and with noisy logits No 1.0, Yes 1.5; does the answer flip? (b) In the VCD repository at the pinned commit, find the cutoff line, the `cd_alpha` fallback and the `model_kwargs` copy; state whether the copy is inside or outside the decoding loop and which commit moved it. (c) In OPERA's patched `generation/utils.py`, find the line that switches between the image-attention penalty and the over-trust score.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) $\alpha = 0.5$: $1.5\ell - 0.5\ell'$ gives No $2.0$, Yes $2.0$, a tie. Noisy No 1.0, Yes 1.5 with $\alpha = 1$: No $3.0$, Yes $1.5$, so the answer moves further toward No.
  - (b) `vcd_utils/vcd_sample.py` L142 (`cd_alpha` fallback 0.5), L150 (cutoff), L152–153 (contrast and mask), L90 (`model_kwargs.copy()`, before `while True`; moved there by `c637c85`, the issue #13 fix).
  - (c) `transformers-4.29.2/src/transformers/generation/utils.py`, `opera_beam_search` (L3116+): L3440 `penalty_scores = - attn_scores if cur_response_lens <= 10 else rollback_scores`; L3449 subtracts `penalty_weights * penalty_scores`.
- *Common Failure*: describing VCD as "removing hallucination" without stating which direction it moves the yes-ratio.
- *Diagnostic Hint*: log $Y$ for regular and contrastive decoding on the same items before reading accuracy.
- *Concept to Revisit*: plausibility constraint; noise schedule.

**Learning Outcome:** Derive and implement VCD, trace its defaults and cost at a pinned commit, and state which part of OPERA acts on short answers.

*(Effort: 60m instruction, 30m practice)*

### Lesson 10.7 — Is the Mitigation Real? Yes-Push Controls, Training-Side Methods and the Release Gate

**Engineering Question:** Given a method that improves a hallucination benchmark, how do we show the gain is better perception and not a yes-shift, a shorter output, or a benchmark artifact?

**Concepts & Definitions:**
- **Yes-push control:** a rule that only moves the answer threshold. cd_rethink's `olm_utils.py` forces Yes when $p(\text{yes}) + p(\text{no}) > 0.2$ and $|p(\text{yes}) - p(\text{no})| < 0.5$ (**O**, CLM-023).
- **Contrastive-decoding critique:** Yin et al. (2504.10020) report that POPE gains from contrastive decoding are reproduced by yes-pushing rules and by the plausibility constraint alone, and turn into losses where the model already leans yes (**O**, CLM-023).
- **Flip decomposition:** if a method changes $k$ answers from "no" to "yes" and $a$ of them have label yes, $\Delta\text{Acc} = (2a - k)/N$ (**D**, CLM-024).
- **Training-side mitigations:** robust instruction data with negative instructions (LRV-Instruction, 2306.14565: 400k GPT-4-generated instructions over 35k images, of which 180k are negative at three levels, nonexistent-object, existent-object-with-wrong-attribute and knowledge manipulation; author-reported POPE accuracy for mPLUG-Owl-7B rises from 0.52 to 0.86 on random and from 0.60 to 0.65 on adversarial, CLM-027); factually augmented RLHF with MMHal-Bench (LLaVA-RLHF, 2309.14525); hallucination-aware DPO (HA-DPO, 2311.16839); AI-feedback preference learning (RLAIF-V, 2405.17220) (**O**, CLM-025). Representation-side: test-time latent steering (VTI, 2410.15778) and internal-confidence feature editing (2410.02762) (**O**, CLM-026).
- **Training data sets the answer threshold:** LRV-Instruction's ratio ablation reports accuracy on positive / negative instructions of 0.97 / 0.05 when trained on positives only, 0.92 / 0.85 at 1:1 and 0.10 / 0.98 on negatives only (author-reported, Table 7) (**O**, CLM-027). The positive:negative mix of tuning data moves the yes-ratio directly, so a training-side gain needs the same matched bias control as a decoding one; LRV's POPE table reports no yes-ratio.

**Mechanism Explanation:**
- On a yes/no benchmark any method that changes answers is, at the output, a set of flips. Net "no → yes" flips gain accuracy only when more than half of the flipped items are truly "yes". That depends on the model's starting bias, not on the method's perception.
- The critique's numbers show this. LLaVA-1.5-7B greedy, COCO-random: Acc/Yes 87.1/39.2 → VCD 88.6/46.4; GQA-adversarial: 80.9/54.0 → VCD 78.0/63.3. On adversarial COCO: greedy 83.6/42.6, VCD 81.9/53.1, OLM yes-push 83.6/50.1. With sampling on random: sample 83.8, VCD 86.6, constraint only 85.4 (author-reported) (**O**, CLM-023).
- The constraint-alone result says more than half of VCD's sampling gain comes from truncating the sampling distribution, which any greedy-ish decoder gets, not from the contrast (**D**, CLM-024).
- Training-side methods report larger effects, scoped to their setups: HA-DPO reports MiniGPT-4 POPE accuracy 51.13% → 86.13%; RLAIF-V reports that its 7B model reduces object hallucination by 80.7% and overall hallucination by 33.7%; Jiang et al. report feature editing reduces hallucination by up to 25.7% (all abstract-level, author-reported) (**O**, CLM-025, CLM-026). A baseline at 51.13% on a balanced split is at the constant-answer level, so the starting yes-ratio is needed to read the gain.
- Preference tuning can shorten outputs and change refusal style, which moves CHAIR (Lesson 10.1) and parser behaviour (Lesson 10.3) as well as perception. The gate must hold length and parser fixed.

**Quantitative Model / Derivation:**

$$
\Delta\text{Acc} = \frac{2a - k}{N}, \qquad \Delta Y = \frac{k}{N} \quad\Longrightarrow\quad \frac{a}{k} = \frac{1}{2}\Big(1 + \frac{\Delta\text{Acc}}{\Delta Y}\Big)
$$

where:
- $k$ is the net number of answers moved from "no" to "yes", $a$ the number of those whose label is "yes";
- the identity assumes the method's net effect is one-directional; if it moves answers both ways, $a/k$ is a net figure and a paired item table is needed;
- $a/k > 0.5$ means the moved answers are more often right than wrong; $a/k = 0.5$ is what a random yes-push achieves on items the model was unsure about.

Step by step:
1. Score baseline and method on the same items with the same parser.
2. Compute $\Delta\text{Acc}$ and $\Delta Y$; get $a/k$.
3. Build a control that matches $\Delta Y$ by moving only the threshold (yes-push, or a logit bias on Yes).
4. Accept a perception claim only if the method beats the matched control on accuracy, and if CHAIR at matched $\bar m$ and the blind control (Lesson 10.5) agree.

**Break cases:**
- A method tuned on POPE random applied to a yes-leaning model or split: gains reverse (**O**, CLM-023).
- A preference-tuned model that answers in a new style: parse rate changes and recall moves for reasons of Lesson 10.3.
- Relative reductions ("80.7% less hallucination") quoted without the base rate, metric and output length.

**Worked Example:**
- COCO-random, VCD vs greedy: $\Delta\text{Acc} = +1.5$, $\Delta Y = +7.2$ → $a/k = (1 + 1.5/7.2)/2 = 0.604$. The flipped items were 60% truly present: the model started no-leaning (Y 39.2) (**D**, CLM-024).
- GQA-adversarial: $\Delta\text{Acc} = -2.9$, $\Delta Y = +9.3$ → $a/k = 0.344$. The same mechanism hurts a yes-leaning start (**D**, CLM-024).
- COCO-adversarial: VCD $\Delta\text{Acc} = -1.7$, $\Delta Y = +10.5$ → $a/k = 0.419$; OLM yes-push $\Delta\text{Acc} = 0$, $\Delta Y = +7.5$ → $a/k = 0.500$ (**D**, CLM-024).
- Sampling, random: constraint alone recovers $(85.4 - 83.8)/(86.6 - 83.8) = 1.6/2.8 = 0.571$ of VCD's gain (**D**, CLM-024).
- Relative reductions: an 80.7% reduction of an illustrative CHAIR$_s$ of 0.40 would give 0.077; the paper's base rate and metric must be read before such a number is used (arithmetic only).

Hypothesis for LAB D: on your model and split, VCD's accuracy change is within the uncertainty of a yes-push control matched to VCD's $\Delta Y$ (**H**, CLM-031).

**Knowledge Check:** Why does the same decoding method gain on one split and lose on another? What is the matched control for a method that lowers the yes-ratio? Why is HA-DPO's 51.13% baseline hard to interpret without $Y$?

**Guided Practice:** (a) A method moves POPE from Acc 0.82 / Y 0.60 to Acc 0.84 / Y 0.52 on 3000 balanced items. Assuming it only moves answers from "yes" to "no", derive the share of moved items whose label is "no". (b) Implement a logit bias on the "Yes" token, sweep it to match a mitigation's $\Delta Y$, and compare accuracies with an image-clustered bootstrap.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) $k = 0.08 \cdot 3000 = 240$ moved yes → no; $\Delta\text{Acc} = (2b - k)/N$ with $b$ moved items labelled "no": $b/k = (1 + 0.02/0.08)/2 = 0.625$.
  - (b) A curve of accuracy against $Y$ for the bias sweep, the mitigation as one point, and the vertical gap with its interval.
- *Common Failure*: comparing a mitigation with its unmodified baseline only.
- *Diagnostic Hint*: plot every method on the accuracy-versus-yes-ratio plane; points on the bias curve are bias shifts.
- *Concept to Revisit*: flip decomposition; matched control.

**Learning Outcome:** Decompose a benchmark gain into flips, build matched bias controls, and set a release gate for decoding and training mitigations.

*(Effort: 60m instruction, 30m practice)*

## 05 Literature & Production Source Map

**REFERENCE / BASELINE**
- [Object Hallucination in Image Captioning](https://arxiv.org/abs/1809.02156) — Rohrbach et al., EMNLP 2018. Reading pointers: §2.1 (CHAIR$_i$, CHAIR$_s$, 80 categories, both annotation sources), §3.2, Table 1 (**O**, CLM-001).
- [Evaluating Object Hallucination in Large Vision-Language Models](https://arxiv.org/abs/2305.10355) — Li et al., EMNLP 2023. Reading pointers: §4 (co-occurrence), §5.1–5.2 (pipeline, sampling, sizes), Tables 3–5 (**O**, CLM-004, CLM-005, CLM-006, CLM-016). The §5.1 prose describes precision and recall as "ratios of correctly answering questions whose answers are Yes or No"; the official code implements the standard TP/FP/FN definitions used here.
- [Mitigating Object Hallucinations in Large Vision-Language Models through Visual Contrastive Decoding](https://arxiv.org/abs/2311.16922) — Leng et al., CVPR 2024 (per repository README). Reading pointers: Eq. 2–5, §4 implementation details, Appendix A (noise step per benchmark), Table 1 (**O**, CLM-019).
- [OPERA: Alleviating Hallucination in Multi-Modal Large Language Models via Over-Trust Penalty and Retrospection-Allocation](https://arxiv.org/abs/2311.17911) — Huang et al., CVPR 2024. Reading pointer: §3 method, Table 7 defaults (**O**, CLM-022).
- [HallusionBench](https://arxiv.org/abs/2310.14566) — Guan et al., CVPR 2024; [VLind-Bench](https://arxiv.org/abs/2406.08702) — Lee et al., NAACL Findings 2025 (abstract level) (**O**, CLM-016).

**CURRENT DEFAULT** (the module's recommended baseline, derived from CLM-004, CLM-009, CLM-013, CLM-017 and CLM-023; not a survey of adoption): report POPE with all five metrics and the always-yes and constant-answer baselines, on a hashed split file, with the parser and harness commit stated (lmms-eval `b328f2b` or later, after PR #1748 and #1592), raw outputs saved, and RePOPE labels reported beside the original; report CHAIR with mentions per caption on union ground truth; include blind and degraded-image controls; accept a mitigation only against a matched yes-push or logit-bias control and a length-matched CHAIR comparison.

**WORKLOAD-DEPENDENT:**
- decoding mitigation (VCD, OPERA) for long free-form outputs where its cost (two prefills, or beams) is affordable; never judged on POPE alone (**O**, CLM-019, CLM-022);
- training-side mitigation (data, preference, steering) when outputs are long and the base model is tuned anyway; preference data design belongs to Vision-Language Module 07:
  - [Aligning Large Multimodal Models with Factually Augmented RLHF](https://arxiv.org/abs/2309.14525) — Sun et al. (2023, preprint) (**O**, CLM-025);
  - [HA-DPO](https://arxiv.org/abs/2311.16839) — Zhao et al. (2023, venue unconfirmed) (**O**, CLM-025);
  - [RLAIF-V](https://arxiv.org/abs/2405.17220) — Yu et al., CVPR 2025 (per repository README) (**O**, CLM-025);
  - [Mitigating Hallucination in Large Multi-Modal Models via Robust Instruction Tuning](https://arxiv.org/abs/2306.14565) — Liu et al., ICLR 2024 (per arXiv comment). Reading pointers: §3 (negative instructions at three semantic levels), Tables 3–4 (POPE, GAVIE), Table 7 (positive:negative ratio). GAVIE is scored by GPT-4 without human ground truth (**O**, CLM-027);
  - [VTI: latent space steering](https://arxiv.org/abs/2410.15778) — Liu et al., ICLR 2025 (per proceedings listing) and [Interpreting and Editing Vision-Language Representations](https://arxiv.org/abs/2410.02762) — Jiang et al., ICLR 2025 (**O**, CLM-026).

**FRONTIER / NEWER WORK** (2025–2026; author-reported; none replaces a measured baseline):
- [The Mirage of Performance Gains: Why Contrastive Decoding Fails to Mitigate Object Hallucinations in MLLMs?](https://arxiv.org/abs/2504.10020) — Yin et al., NeurIPS 2025 (per PDF footer). Changes the CURRENT DEFAULT: contrastive decoding needs yes-push and constraint-only controls (**O**, CLM-023).
- [RePOPE: Impact of Annotation Errors on the POPE Benchmark](https://arxiv.org/abs/2504.15707) — Neuhaus and Hein (2025, venue unconfirmed). Changes the CURRENT DEFAULT: report corrected labels beside the original (**O**, CLM-013, CLM-014).
- [NoLan](https://arxiv.org/abs/2602.22144) — Ren et al. (2026, venue unconfirmed): dynamic suppression of language priors (**O**, CLM-018).
- [MIRAGE: The Illusion of Visual Understanding](https://arxiv.org/abs/2603.21687) — Asadi et al. (2026, venue unconfirmed): 70–80% accuracy retained without images (**O**, CLM-017).
- [DO-Bench](https://arxiv.org/abs/2604.22822) — Wang et al. (2026, venue unconfirmed): prior override versus perception limit (**O**, CLM-018).
- [Seeing without Looking: Do Vision-Language Benchmarks Really Test Vision?](https://arxiv.org/abs/2605.22903) — Lan et al., CVPR 2026 GRAIL-V workshop (per arXiv comment): 75% of image tokens dropped, ≈3% POPE accuracy lost (**O**, CLM-017).
- [When Model Priors Conflict with Visual Evidence](https://arxiv.org/abs/2607.29240) — Chen et al. (2026, venue unconfirmed): selective prior calibration (**O**, CLM-018).
- [VTK-Bench](https://arxiv.org/abs/2611.33725) — Lu et al. (2026, venue unconfirmed): language prior versus text-modal bias (**O**, CLM-018).

**LEGACY / INSUFFICIENT:**
- POPE F1 or accuracy without yes-ratio and the always-yes baseline;
- POPE numbers without parser, harness commit and split-file hash; lmms-eval POPE recall from versions before PR #1748, and yes-ratio from versions before PR #1592;
- CHAIR$_s$ without CHAIR$_i$ and mentions per caption, or on segmentation-only ground truth;
- a decoding mitigation compared only with its own baseline, or with a baseline that uses a different sampling mode;
- OPERA or any long-output method evaluated only on one-word POPE answers (OPERA's POPE change comes from its image-attention bonus and beam search, not its over-trust penalty);
- relative hallucination reductions quoted without base rate, metric and length.

**PRODUCTION SOURCE TRACE**

| Repository @ commit | File | Symbol | What to observe |
|---|---|---|---|
| RUCAIBox/POPE @ `08d957b917e5a378a2f99d35b6293c536a66298b` | `evaluate.py`; `utils.py`; `main.py` | first-sentence parse (L12–21), `yes_ratio` (L38); `pope` (L26+) | unparsed → yes; positives from `image["objects"]`; `--sample_num` 3 (**O**, CLM-007) |
| LisaAnne/Hallucination @ `6e4d33c4bedf6dfcd24c61bf527f40714717be47` | `utils/chair.py`; `data/synonyms.txt` | `CHAIR.caption_to_words` (L98), `get_annotations` (L181), `compute_chair` (L190, L259–260) | segments ∪ captions; per-mention counting; 80 synonym lines; Python 2 (**O**, CLM-002) |
| EvolvingLMMs-Lab/lmms-eval @ `b328f2b282eca509fe9f78a15b29748cf48a404a` | `lmms_eval/tasks/pope/utils.py`; `pope_adv.yaml`; `lmms_eval/tasks/_task_utils/yes_no_extract.py` | `pope_process_results` (L18), `pope_aggregate_recall` (L54), `pope_aggregate_yes_ratio` (L75); `extract_yes_no_answer` | extractor abstains; unparsed positives are FN; yes-ratio from predictions; greedy, 128 tokens (**O**, CLM-009) |
| EvolvingLMMs-Lab/lmms-eval @ `f95f681fb1ce466ea5892393055b4a4b72bdc59c` | `lmms_eval/tasks/pope/utils.py` | `pope_aggregate_recall` | pre-fix `elif gt == "yes" and pred == "no"` (**O**, CLM-010) |
| DAMO-NLP-SG/VCD @ `d6568ff81b8fd306a49e630df44f2db5c2300191` | `vcd_utils/vcd_sample.py`; `vcd_utils/vcd_add_noise.py`; `experiments/eval/object_hallucination_vqa_llava.py`; `experiments/eval/eval_pope.py` | contrast and cutoff (L141–157), pre-loop `model_kwargs` copy (L90, issue #13 fix from `c637c85`); `add_diffusion_noise`; script defaults; substring parser | α fallback 0.5; log-space cutoff; sigmoid schedule; `noise_step` 500 (paper POPE: 999); `do_sample=True` (**O**, CLM-020, CLM-011, CLM-029) |
| shikiw/OPERA @ `e1bb7632508bdfaa5cdaf5b69b64419688107da8` | `README.md`; `pope_coco/coco_pope_random.json`; `transformers-4.29.2/src/transformers/generation/utils.py` | `model.generate(... opera_decoding=True ...)` example; `generate()` kwargs (L1156–1162); `opera_beam_search` (L3116+, penalty switch L3440, rollback test L3459) | defaults 5/50/15/5/1; 2910-row random file; image-attention bonus for the first 10 tokens; rollback count `> int(threshold)`, location $\ge 10$; bare `except:` falls back to plain re-scoring and also hides real errors in the rollback block (**O**, CLM-022, CLM-014, CLM-028) |
| ustc-hyin/cd_rethink @ `c996ec376cd55279f3695cbe2af895226aa955c9` | `inference/spurious_utils/olm_utils.py` | yes-push block (~L123–138) | `abs_diff < 0.5` → Yes (**O**, CLM-023) |
| YanNeu/RePOPE @ `bcf22e5690d587cce34e1728af3efdcfaf747d29` | `src/eval_utils.py`; `annotations/coco_repope_*.json` | `compute_answer` | None dropped from all counts; corrected split sizes (**O**, CLM-011, CLM-014) |

Scope statement: all traces are static readings at the listed commits, except that the official POPE, VCD and lmms-eval parsers were run on the five strings of Lesson 10.3. OPERA's beam-search implementation in the patched `transformers-4.29.2` tree was read statically on 2026-12-23, not run (CLM-028). Record the commit you run; the lmms-eval POPE task changed twice in the last three months.

### LAYER 2: ENGINEERING PRACTICE LAYER

## 06 Engineering Labs

All labs follow `PREDICT → BUILD → MEASURE → EXPLAIN → BREAK → IMPROVE → FALSIFY`.

### LAB A — CHAIR from Scratch and the Say-Less Control

- **Objective:** implement CHAIR in Python 3 (port of the pinned `chair.py` logic), match the reference on a sample, and test whether a decoding change lowers hallucination or only shortens captions.
- **Pre-Registered Hypothesis:** shorter decoding (lower `max_new_tokens` or a "be brief" prompt) lowers CHAIR$_s$ and $\bar m$ together; at matched $\bar m$ the gain shrinks (**H**, CLM-032).
- **Independent Variables:** decoding length, prompt, ground-truth source (segments only vs union), unique vs per-mention counting.
- **Dependent Variables:** CHAIR$_i$, CHAIR$_s$, $\bar m$, per-word flag audit, agreement with the reference script.
- **Break & Falsify:** use segmentation-only ground truth; corrupt one synonym line; feed a caption set with no vocabulary objects and record the failure.
- **Alignment:** Lesson 10.1.
- **Effort Estimate:** 3h.

### LAB B — One Output Set, Many POPE Numbers

- **Objective:** save raw outputs on three POPE splits and re-score them with the official, VCD, lmms-eval (`f95f681` and `b328f2b`) and RePOPE parsers.
- **Pre-Registered Hypothesis:** with outputs fixed, the spread across parsers and harness versions in recall or F1 exceeds the standard error of Lesson 10.2; the old lmms-eval recall is highest when the parse rate is lowest; the pre-#1592 yes-ratio is 0.5 on every split.
- **Independent Variables:** parser, harness commit, prompt suffix (single word vs free form), split.
- **Dependent Variables:** full five-metric table per parser, unparsed counts, maximum spread, SE.
- **Break & Falsify:** remove the "single word or phrase" post-prompt to induce free-form answers; re-score; show the spread grows.
- **Alignment:** Lessons 10.2 and 10.3.
- **Effort Estimate:** 3h.

### LAB C — Labels, Baselines and the Language Prior

- **Objective:** score on original POPE and RePOPE labels, compute constant baselines per file, and measure blind, degraded and conflict-image controls.
- **Pre-Registered Hypothesis:** blind or degraded controls retain most of the accuracy above the constant baseline on adversarial POPE, and adversarial FP agree with the blind answer more often than FN do (**H**, CLM-030).
- **Independent Variables:** label set, split file, image condition (full, blank, 75% tokens dropped, noised), conflict vs normal images.
- **Dependent Variables:** accuracy against the right constant baseline, $G_{\text{img}}$, $\rho_{\text{retain}}$, $O$, rank changes between label sets.
- **Break & Falsify:** score your outputs against the OPERA 2910-row file and compare with the official file; use a blank image that the model describes as a scene.
- **Alignment:** Lessons 10.4 and 10.5.
- **Effort Estimate:** 3h.

### LAB D — Visual Contrastive Decoding Against Matched Controls

- **Objective:** implement VCD on your VLM from the equations, check it against the pinned code, and compare it with greedy, sampling, constraint-only and a $\Delta Y$-matched logit-bias control.
- **Pre-Registered Hypothesis:** VCD's accuracy change is within the uncertainty of a yes-push control matched to its $\Delta Y$; constraint-only recovers a large share of the sampling-mode gain (**H**, CLM-031).
- **Independent Variables:** $\alpha_{\text{VCD}}$, $\beta$, noise step (500, 999), sampling vs greedy, seed, split.
- **Dependent Variables:** Acc, P, R, F1, $Y$, $a/k$, time per item and prefill count, CHAIR and $\bar m$ on 100 captions.
- **Break & Falsify:** run with the code fallback $\alpha = 0.5$; share one cache object between branches (the pre-`c637c85` bug) and log the per-step gap between clean and contrastive logits on long captions; evaluate on a yes-leaning split.
- **Alignment:** Lessons 10.6 and 10.7.
- **Effort Estimate:** 4h.

### LAB E — Release Gate for a Training-Side Mitigation

- **Objective:** evaluate a preference-tuned or steered checkpoint (public or your own) against its base with the full gate: POPE five metrics on two label sets, CHAIR at matched length, blind control, parser-fixed scoring, and a text-only regression check.
- **Pre-Registered Hypothesis:** part of the reported hallucination reduction is explained by shorter outputs and yes-ratio change; at matched length and $Y$ the gain is smaller but non-zero (**H**, CLM-032).
- **Independent Variables:** checkpoint, output length cap, parser, label set.
- **Dependent Variables:** gate metrics with image-clustered intervals, $a/k$, length-matched CHAIR, blind accuracy, a small text-only benchmark score.
- **Break & Falsify:** score the tuned model with a parser that mis-reads its new answer style; quote only the relative reduction and show what it hides.
- **Alignment:** Lesson 10.7.
- **Effort Estimate:** 3h.

**Runnable arithmetic check (CPU, synthetic; not a quality experiment):**
```python
import math

def pope(tp, fp, tn, fn):
    n = tp + fp + tn + fn
    p, r = tp / (tp + fp), tp / (tp + fn)
    return [(tp + tn) / n, p, r, 2 * p * r / (p + r), (tp + fp) / n]

def close(xs, ys, tol=5e-4):
    return all(abs(x - y) <= tol for x, y in zip(xs, ys))

# Lesson 10.1: CHAIR
def chair(m, h):
    return sum(h) / sum(m), sum(1 for x in h if x >= 1) / len(h), sum(m) / len(m)
assert math.isclose(3 / 20, 0.15) and math.isclose(2 / 5, 0.40) and 20 / 5 == 4.0
assert round(2 / 11, 3) == 0.182 and math.isclose(1 / 5, 0.20) and math.isclose(11 / 5, 2.2)
assert math.isclose(2 / 4, 0.5) and round(1 / 3, 3) == 0.333
ci, cs, mb = chair([5, 3, 4, 0, 6, 2], [1, 0, 2, 0, 0, 1])
assert math.isclose(ci, 0.20) and math.isclose(cs, 0.50) and round(mb, 2) == 3.33

# Lesson 10.2: POPE table, always-yes, balanced identities, SE
assert close(pope(1500, 1500, 0, 0), [0.5, 0.5, 1.0, 0.6667, 1.0])
assert close(pope(1498, 1475, 25, 2), [0.5077, 0.5039, 0.9987, 0.6698, 0.991])
assert round(85.08 - 67.67, 2) == 17.41
R, f = 0.90, 0.20
acc, Y, P = (R + 1 - f) / 2, (R + f) / 2, R / (R + f)
assert math.isclose(acc, 0.85) and math.isclose(Y, 0.55) and round(P, 3) == 0.818
assert round(2 * P * R / (P + R), 3) == 0.857
assert close(pope(1350, 300, 1200, 150), [acc, P, R, 2 * P * R / (P + R), Y], 1e-9)
se = math.sqrt(0.87 * 0.13 / 3000)
assert round(se, 4) == 0.0061 and math.isclose(1 + (6 - 1) * 0.1, 1.5)
assert round(se * math.sqrt(1.5), 4) == 0.0075

# Lesson 10.3: four parsers on five strings, recall under three policies
def official(t):
    t = t.split(".")[0] if "." in t else t
    w = t.replace(",", "").split(" ")
    return "no" if ("No" in w or "not" in w or "no" in w) else "yes"
def vcd(t, label):
    t = t.lower().strip()
    if label == "yes":
        return "yes" if "yes" in t else "no"
    return "no" if "no" in t else "yes"
def repope(t):
    t = t.lower()
    return "yes" if "yes" in t else "no" if "no" in t else "no" if "not" in t else None
outs = ["I cannot see a dog.", "There is a dog in the image.", "Not visible.", "NO", "Yes."]
assert [official(o) for o in outs] == ["yes"] * 5
assert [(vcd(o, "yes"), vcd(o, "no")) for o in outs] == [
    ("no", "no"), ("no", "yes"), ("no", "no"), ("no", "no"), ("yes", "yes")]
assert [repope(o) for o in outs] == ["no", None, "no", "no", "yes"]
TP, FNno, U = 80, 5, 15
assert round(TP / (TP + FNno), 3) == 0.941 and TP / (TP + FNno + U) == 0.8
assert (TP + U) / (TP + FNno + U) == 0.95
assert (70 + 0, 20 + 10) == (70, 30)          # practice (a), official: unread -> yes

# Lesson 10.4: split sizes, constant baselines, label-noise ceiling
for n, y, no in [(2774, 1159, 1615), (2727, 1193, 1534), (2684, 1187, 1497)]:
    assert y + no == n
assert round(1159 / 2774, 3) == 0.418 and round(1 - 1159 / 2774, 3) == 0.582
assert round(1193 / 2727, 3) == 0.437 and round(1187 / 2684, 3) == 0.442
assert round(1 - 1187 / 2684, 3) == 0.558
assert 1500 + 1410 == 2910 and 3000 - 2910 == 90 and round(1500 / 2910, 3) == 0.515
assert math.isclose(1500 * 0.093, 139.5) and math.isclose(1 - 0.093, 0.907)

# Lesson 10.5: image-attributable gain, retention, prior override
assert math.isclose(0.80 * 0.75, 0.60) and math.isclose(0.80 - 0.60, 0.20)
assert math.isclose(56 / 70, 0.80) and math.isclose(150 / 200, 0.75)
assert math.isclose(0.86 - 0.62, 0.24) and round(0.62 / 0.86, 3) == 0.721

# Lesson 10.6: VCD step, cutoff equivalence, noise schedule
def contrast(o, c, a):
    return {k: (1 + a) * o[k] - a * c[k] for k in o}
def softmax(d):
    z = sum(math.exp(v) for v in d.values())
    return {k: math.exp(v) / z for k, v in d.items()}
o, c = {"No": 2.0, "Yes": 1.5}, {"No": 2.0, "Yes": 0.5}
cut = math.log(0.1) + max(o.values())
assert round(cut, 3) == -0.303 and all(v >= cut for v in o.values())
po = softmax(o)
assert all((po[k] >= 0.1 * max(po.values())) == (o[k] >= cut) for k in o)
d = contrast(o, c, 1.0)
assert d == {"No": 2.0, "Yes": 2.5} and max(d, key=d.get) == "Yes"
assert round(po["Yes"], 3) == 0.378 and round(softmax(d)["Yes"], 3) == 0.622
assert contrast(o, c, 0.5) == {"No": 2.0, "Yes": 2.0}
assert contrast(o, {"No": 1.0, "Yes": 1.5}, 1.0) == {"No": 3.0, "Yes": 1.5}
betas = [1 / (1 + math.exp(-(-6 + 12 * i / 999))) * (0.5e-2 - 1e-5) + 1e-5 for i in range(1000)]
abar, prod = [], 1.0
for b in betas:
    prod *= 1 - b
    abar.append(prod)
assert round(abar[500], 3) == 0.745 and round(math.sqrt(abar[500]), 3) == 0.863
assert round(math.sqrt(1 - abar[500]), 3) == 0.505
assert round(abar[999], 3) == 0.081 and round(math.sqrt(abar[999]), 3) == 0.285
assert round(math.sqrt(1 - abar[999]), 3) == 0.959
# Lesson 10.6: OPERA short-answer rule, score = logit + w * image attention for the first 10 tokens
logit, a_img, w = {"Yes": 3.00, "No": 2.80}, {"Yes": 0.10, "No": 0.40}, 1.0
op = {k: logit[k] + w * a_img[k] for k in logit}
assert max(logit, key=logit.get) == "Yes" and max(op, key=op.get) == "No"
assert math.isclose(op["Yes"], 3.10) and math.isclose(op["No"], 3.20)
assert logit["Yes"] - logit["No"] < w * (a_img["No"] - a_img["Yes"]) <= w

# Lesson 10.7: flip decomposition on the critique's tables
def share(dacc, dy):
    return (1 + dacc / dy) / 2
assert round(share(88.6 - 87.1, 46.4 - 39.2), 3) == 0.604
assert round(share(78.0 - 80.9, 63.3 - 54.0), 3) == 0.344
assert round(share(81.9 - 83.6, 53.1 - 42.6), 3) == 0.419
assert round(share(83.6 - 83.6, 50.1 - 42.6), 3) == 0.5
assert round((85.4 - 83.8) / (86.6 - 83.8), 3) == 0.571
k, a, N = 216, 131, 3000                  # synthetic: k flips, a truly yes
assert math.isclose((2 * a - k) / N, 46 / 3000)
assert round(0.08 * 3000) == 240 and math.isclose(share(0.02, 0.08), 0.625)
assert round(0.40 * (1 - 0.807), 3) == 0.077
print("OK")
```

## 07 Break / Incident Scenarios

### Incident 10.1 — POPE F1 Up, Captions Worse, and a Yes-Ratio That Never Moved

**Incident Symptoms:**
A release ships a preference-tuned checkpoint with VCD decoding, evaluated with an lmms-eval upgrade made in the same week. The release note claims POPE adversarial F1 +4 points and "hallucination down". The yes-ratio dashboard has read 0.50 on every split for months. Within a week, users of the captioning feature report more invented objects; captions are also shorter. A researcher cannot reproduce the VCD gain from the paper's settings. An external comparison table puts the new model above a competitor whose number came from OPERA's repository files.

**Diagnostic Protocol (Task):**
1. **Form Competing Hypotheses:** harness change in recall (pre- vs post-#1748) or yes-ratio (pre-#1592 reads labels, always 0.5); parser policy change with a new answer style; VCD raising $Y$ rather than discrimination; VCD config drift (code fallback $\alpha = 0.5$, script $\beta = 0.2$, script `noise_step` 500 where the paper's POPE runs used 999, sampling on; in the open issue #24 a user who switched to 999 still could not reproduce the POPE numbers, so drift is one hypothesis, not the whole explanation); preference tuning shortening captions so CHAIR falls in offline tests while long production captions hallucinate; split-file mismatch (3000 vs 2910 rows) in the external table; label errors (RePOPE); real perception change.
2. **Identify Missing Evidence:** raw outputs for both checkpoints; harness commits and parser for each number; split-file hashes and label counts; full five-metric tables with $Y$ from predictions; VCD $\alpha$, $\beta$, noise step, sampling mode and seed as run; CHAIR$_i$, CHAIR$_s$ and $\bar m$ on production-length captions; blind control on both checkpoints.
3. **Design Discriminating Measurements:** re-score saved outputs from both checkpoints with one pinned parser and harness `b328f2b`; compute $Y$ from predictions; compute $a/k$ for the F1 change and a $\Delta Y$-matched logit-bias control; turn VCD off with the tuned checkpoint and on with the base; CHAIR at matched $\bar m$; rescore the competitor on the official 3000-row file and on RePOPE labels.
4. **Rank Explanations:** any change that disappears under a fixed parser and harness is measurement; a gain matched by the bias control is bias; a CHAIR gain that disappears at matched length is length; only what survives all three is perception.
5. **Intervene:** pin harness and parser in the release gate; compute yes-ratio from predictions and alert when it leaves a band; ship VCD only if it beats the matched control on long captions; cap length in the CHAIR gate; republish the comparison on one file and both label sets.
6. **Remeasure:** both checkpoints, with and without VCD, under the pinned contract: five-metric POPE on two label sets, $a/k$ against the control, CHAIR at matched length, blind accuracy and a hand-labelled sample of 100 production captions.

### LAYER 3: MASTERY / ASSESSMENT LAYER

## 08 Mastery Assessment

### Enterprise Transfer Problem — Hallucination Gate for a Retail Product-Photo Assistant

A retailer's assistant writes product descriptions and answers "does this listing photo show X?" questions for marketplace moderation. Invented accessories in descriptions cause returns; wrong "yes" answers let prohibited items through, wrong "no" answers block valid listings. A vendor proposes a decoding mitigation and a preference-tuned checkpoint, each with a benchmark gain.

**Required Deliverables:**
1. a hallucination taxonomy for this product with which errors CHAIR-style and POPE-style probes can and cannot see;
2. a POPE-style probe on in-domain photos with the full five-metric table, constant baselines and the cost of FP versus FN stated;
3. a scoring contract: parser, harness commit, split-file hash, label version and raw-output retention;
4. a CHAIR-style description metric on an in-domain vocabulary, with mentions per description;
5. blind, degraded and conflict-image controls with $G_{\text{img}}$ and $O$;
6. the vendor's decoding mitigation reproduced, with its code defaults traced and compared against a $\Delta Y$-matched control and constraint-only;
7. the preference-tuned checkpoint gated at matched length and parser, with $a/k$ and a text-only regression check;
8. a pinned source trace of every parser and decoder used;
9. a decision memo stating which boundary (perception, prior, measurement, bias) each claimed gain crosses.

## 09 Required Evidence & Rubric

### Required Artifact: Hallucination Evaluation and Mitigation Report

Submit raw outputs, parser and harness pins, split hashes, five-metric tables on two label sets, CHAIR with mentions, blind/degraded/conflict controls, mitigation runs with matched controls, source traces and the ship decision.

### Rubric Dimensions

- **Definitions:** *Insufficient* says "the model hallucinates less". *Competent* computes CHAIR and POPE correctly. *Strong* states what each misses and reports the denominators.
- **Measurement contract:** *Insufficient* quotes a benchmark number. *Competent* pins harness and parser. *Strong* shows the spread across parsers, versions and label sets on fixed outputs.
- **Bias analysis:** *Insufficient* reports F1. *Competent* reports $Y$ and the always-yes baseline. *Strong* decomposes gains into flips and beats a matched control.
- **Priors:** *Insufficient* assumes the image is used. *Competent* runs a blind control. *Strong* separates prior override from perception on conflict and normal images.
- **Mitigation:** *Insufficient* cites a paper's gain. *Competent* reproduces it with stated settings. *Strong* traces code defaults, measures cost, and shows where the method fails.
- **Operations:** *Insufficient* uses dashboards as given. *Competent* recomputes metrics from raw outputs. *Strong* detects monitors that cannot fire and adds gates for them.

## 10 Capability Traceability Matrix

| Capability | Taught | Practiced | Assessed | Evidence (artifact reviewers open) |
|---|---|---|---|---|
| CHAIR and caption hallucination | 10.1 | 10.1 Guided Practice (a) counts, (b) ground-truth comparison; LAB A | Mastery deliverables 1, 4; Incident 10.1 step 3 (matched length) | LAB A port-vs-reference match and length-matched table |
| POPE metrics and yes-bias | 10.2 | 10.2 Guided Practice (a) identities, (b) two splits; LAB B | Mastery deliverable 2 | LAB B five-metric tables with $Y$ and baselines |
| Scoring contract (parsers, harness) | 10.3 | 10.3 Guided Practice (a) negatives, (b) parser × harness; LAB B | Mastery deliverable 3; Incident 10.1 steps 1–3 | LAB B spread table with unparsed counts |
| Labels, split files, baselines | 10.4 | 10.4 Guided Practice; LAB C | Mastery deliverable 3; Incident 10.1 step 3 (file rescoring) | LAB C two-label-set table and file hashes |
| Language-prior measurement | 10.5 | 10.5 Guided Practice (a) gain, (b) conflict set; LAB C | Mastery deliverable 5 | LAB C blind/degraded/conflict table with $O$ |
| Decoding mitigation (VCD, OPERA) | 10.6 | 10.6 Guided Practice (a) step, (b) code trace; LAB D | Mastery deliverables 6, 8 | LAB D VCD runs with settings, cost and code trace |
| Matched controls and release gate | 10.7 | 10.7 Guided Practice (a) decomposition, (b) bias sweep; LABs D, E | Mastery deliverables 7, 9; Incident 10.1 steps 4–6 | LAB D/E accuracy-vs-$Y$ plot and gate report |
| Pinned source trace | 10.1, 10.3, 10.6, 10.7; §05 Production Source Trace | LABs A, B, D source reading | Mastery deliverable 8 | Trace of `chair.py`, POPE `evaluate.py`, lmms-eval `pope/utils.py` at two commits, VCD `vcd_sample.py`, `olm_utils.py`, RePOPE `eval_utils.py` |

## 11 Exit Criteria & Module Wrap-Up

### Exit Criteria

A learner passes when they can compute CHAIR and POPE from raw counts with their denominators and baselines, state and pin the full scoring contract, show how much a parser, harness or label change moves a fixed output set, measure the language prior's share with blind, degraded and conflict controls, implement and trace VCD, and accept or reject a mitigation by decomposing its gain and comparing it with matched bias and length controls.

### Module Wrap-Up (Final Mental Model Reconstruction)

A hallucination number is a count over a parser, a label file and an output length, taken from a model whose answer threshold can move. Before believing that a model sees better, hold the parser, labels, file and length fixed, put the result on the accuracy-versus-yes-ratio plane next to a bias-only control, and check that the image actually changes the answer.

### Cost & Telemetry Hook

- [Lesson 22.1](../../advanced-ai-engineering/22-ai-economics/README.md): decoding mitigations cost compute: VCD doubles prefill and decode work, OPERA runs beams; price them per accepted output, not per benchmark point.
- [Lesson 23.1](../../advanced-ai-engineering/23-observability-reliability/README.md) and [Lesson 23.4](../../advanced-ai-engineering/23-observability-reliability/README.md): log model, decoder settings, parser and harness commit; emit yes-ratio computed from predictions, unparsed rate, mean output length and mentions per caption; alert on yes-ratio leaving a band and on length shifts, and test that each monitor can fire.

## 12 Competency Targets

```yaml
competency:
  sfia: 5
  bloom: Evaluate -> Create
  solo: Relational -> Extended Abstract
  dreyfus: Competent
```
