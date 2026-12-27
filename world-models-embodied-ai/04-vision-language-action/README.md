# World Models Module 04 — Vision-Language-Action Models

## 00 Why This Module Exists

A vision-language-action (VLA) model is a vision-language model whose output is a robot command instead of text.
- The camera image and instruction go in through a VLM backbone.
- Continuous joint or end-effector commands come out, either as discrete tokens or through a continuous action head.
- The output then drives a physical system on a fixed control clock, where a late or wrong action has consequences a wrong sentence does not.

```mermaid
flowchart LR
    O["camera frame(s)<br/>+ proprioception"] --> V["vision encoder<br/>→ patch tokens"]
    L["instruction text"] --> T["text tokens"]
    V --> B["VLM backbone"]
    T --> B
    B --> A["action tokens<br/>or action head"]
    A --> U["un-normalize<br/>+ safety clip"]
    U --> R["robot controller<br/>(fixed rate f)"]
    R -. "next observation" .-> O
```
- Legend: proprioception: the robot's own joint and gripper state; f: control frequency in Hz.

This module covers the VLA paradigm, action spaces, action tokenization, the RT-1 / RT-2 / OpenVLA lineage, what transfers from web-scale pretraining, and the latency limits of running a multi-billion-parameter policy inside a control loop.
- VLM internals (vision encoder, projector, token budget) belong to [VLM Module 05](../../vision-language-models/05-vlm-connectors-fusion/README.md).
- Learned dynamics models and planning belong to [WM Module 02](../02-latent-world-models/README.md) and [WM Module 03](../03-planning/README.md).
- Long-horizon task decomposition with an LLM planner over skills belongs to [WM Module 05](../05-embodied-agents/README.md).
- Simulation, domain randomization, and transfer to hardware belong to [WM Module 06](../06-simulation-sim2real/README.md).

**Research status:** satellite 80/20 audit revision, 2026-11-28 (original 2026-11-26). Formulas below are derived in the text.
- Verified on 2026-11-28 against the current arXiv HTML versions of RT-1, RT-2, OpenVLA, ACT, Octo, π0, and FAST: action spaces, bin counts and bounds, token mapping, architectures, data sizes, and author-reported control rates. Statements checked this way are marked "verified 2026-11-28".
- Verified the OpenVLA tokenizer and `predict_action` code at `openvla/openvla@c8f03f48af692657d3060c19588038c7220e9af9` (see the source trace).
- Corrected: RT-2 writes actions as integer tokens only for its PaLI-X variant; its PaLM-E variant overwrites the 256 least frequently used tokens. Lesson WM4.4 now separates blocking and overlapped chunk execution.
- Added 2025 work on parallel decoding (OpenVLA-OFT), asynchronous chunk execution (real-time chunking), and co-training (π0.5); these were read at abstract and section level.
- All latency numbers in worked examples are **illustrative**, chosen to make the arithmetic clear, not measurements of any model or GPU. No item in this module remains `TODO_VERIFY`.

**Module Orientation**

- **Engineering problem:** turn a pretrained VLM into a policy whose actions are correctly scaled, correctly framed, and delivered before the control deadline.
- **What you will do:**
  - define an action contract (space, frame, units, rate, normalization);
  - build and audit an action tokenizer;
  - trace what an RT-2 or OpenVLA-style model reuses from its VLM;
  - budget per-step latency and compare single-step decoding with action chunking;
  - diagnose a deployment where a correct model moves the robot wrongly.
- **Environment:** Python 3.10+, NumPy, PyTorch, a small public robot dataset (for example a LeRobot or Open X-Embodiment subset), and a simulator or a replay harness. A GPU helps for LAB B but is optional: a smaller VLM can stand in to measure the loop.
- **Evidence rule:** separate source observations (**O**), derivations (**D**), and hypotheses that need measurement (**H**).
- **If You Only Have One Week**: Lessons WM4.2 and WM4.4. They cover the two places where VLA deployments most often fail silently: the action normalization contract and the control-loop deadline.

## 01 Baseline Assumptions

- [VLM Module 05](../../vision-language-models/05-vlm-connectors-fusion/README.md): vision encoder, projector, and image tokens in the LLM sequence.
- Core [Module 01](../../advanced-ai-engineering/01-foundation-model-internals/README.md): autoregressive decoding and tokenizers.
- Core [Module 02](../../advanced-ai-engineering/02-inference-gpu-fundamentals/README.md): prefill versus decode latency and memory per parameter.
- [WM Module 01](../01-model-based-learning/README.md): policy, state, action, and reward vocabulary.
- Mathematical prerequisites: vectors, coordinate frames, uniform quantization, and quantiles.

## 02 Target Mastery

```yaml
depth_contract:
  conceptual: REQUIRED
  mechanistic: REQUIRED
  mathematical: REQUIRED
  quantitative: REQUIRED
  implementation: REQUIRED
  source_code: SELECTIVE
  instrumentation: REQUIRED
  experimental: SELECTIVE
  statistical: NOT_APPLICABLE
  production_reasoning: REQUIRED
  failure_analysis: REQUIRED
  falsification: SELECTIVE
  security: SELECTIVE
  economics: SELECTIVE
  architecture_tradeoff: REQUIRED
  research_connection: SELECTIVE

estimated_effort:
  instruction: 2h
  guided_practice: 1.25h
  labs: 3h
  assessment: 0.75h
  source_trace: 0.5h
  total: 7.5h
```

The learner must be able to write the full action contract for a VLA, compute tokenization error and token counts, explain which capabilities come from web pretraining and which must come from robot data, and predict whether a given model and decoding scheme meets a control-rate deadline.

### LAYER 1: KNOWLEDGE / INSTRUCTIONAL LAYER

## 03 Knowledge Map

```mermaid
flowchart TD
    AC["<b>Action contract</b><br/>space, frame, units, rate, normalization"]
    TOK["<b>Action representation</b><br/>uniform bins / compressed tokens / continuous head"]
    ARCH["<b>Architecture + transfer</b><br/>VLM backbone, co-fine-tuning, robot data mix"]
    LOOP["<b>Control loop</b><br/>prefill, decode, chunking, deadline"]
    DEP["safe, on-time robot action"]

    AC --> TOK --> ARCH --> LOOP --> DEP
    AC --> LOOP
```

Keep three contracts separate:

1. **Action contract:** which quantities the model outputs, in which coordinate frame, in which units, at which control rate, with which normalization statistics.
2. **Representation contract:** how a continuous action becomes model output (bin count, bin bounds, token IDs, or the continuous head's output scaling).
3. **Timing contract:** the control frequency, the per-step deadline, and what the controller does when an action is late.

A VLA checkpoint is trained against one instance of each contract. Deployment on a robot must reproduce all three.

## 04 Lessons

### Lesson WM4.1 — The VLA Paradigm and the Action Contract

**Engineering Question:**
What exactly does a VLA output, and what must be known to turn that output into a correct robot motion?

**Concepts & Definitions:**

- **Policy:** a function from observation and goal to action, $a_t \sim \pi_\theta(a \mid o_t, \ell)$, where the VLA's parameters are $\theta$.
- **Action space:** a common manipulation choice is an end-effector delta: change in position $(\Delta x, \Delta y, \Delta z)$, change in orientation $(\Delta\text{roll}, \Delta\text{pitch}, \Delta\text{yaw})$, and a gripper command. That gives $D = 7$ dimensions. Joint-space actions instead command each joint.
- **Frame:** deltas can be expressed in the robot base frame or in the end-effector frame. The same numbers mean different motions in different frames.
- **Control frequency $f$:** how many actions per second the controller consumes. A delta action is a displacement *per step*, so its physical speed depends on $f$.
- **Normalization:** training pipelines rescale each action dimension using dataset statistics (mean/std or quantiles). The model emits normalized values; deployment must un-normalize with the **same** statistics.

Physical velocity implied by a delta action:

$$
v = \Delta p \cdot f
$$

where:

- $v$ is the commanded speed along one axis in m/s;
- $\Delta p$ is the per-step position delta along that axis in m;
- $f$ is the control frequency in Hz (steps per second).

**Mechanism Explanation:**

RT-1 used 7 arm dimensions ($x, y, z$, roll, pitch, yaw, gripper opening), 3 base dimensions ($x, y$, yaw), and a discrete mode dimension (arm, base, or terminate), each discretized, and commanded actions at 3 Hz (**O**, RT-1 §3–4, verified 2026-11-28). OpenVLA predicts a 7-dimensional action per step for single-arm end-effector control (**O**, OpenVLA Fig. 2 and §3.3, verified 2026-11-28). Pooled datasets such as Open X-Embodiment mix robots with different action spaces, frames, and rates, so every dataset needs its own normalization statistics and its own action contract.

**Break cases:**
- the deployment runs the controller at a different rate than the training data;
- the model was trained on base-frame deltas but the robot interprets them in the end-effector frame;
- un-normalization uses statistics from a different dataset;
- the gripper dimension is continuous in one dataset and binary open/close in another.

**Worked Example (rate mismatch):**
*Input.* A policy trained on data recorded at $f = 5$ Hz outputs $\Delta x = 0.01$ m per step. The deployment controller runs at 15 Hz.

*Steps.*
- Training-time speed: $0.01 \times 5 = 0.05$ m/s.
- Deployment speed: $0.01 \times 15 = 0.15$ m/s.
- Over a 2 s reach, the training data moved $0.10$ m; the deployment moves $0.30$ m.

*Result.* The model is "correct" and the robot overshoots by a factor of 3. Nothing in the model's logits reveals it.

**Knowledge Check:** Why is "the model outputs 7 numbers per step" an incomplete specification of a VLA's action space?

**Guided Practice:** Pick one dataset from a public robot collection. Write its action contract: dimensions and their order, units, frame, control rate, gripper convention, and normalization statistics. Mark every field you could not find in the dataset's metadata.

**Feedback Contract:**
- *Expected Evidence*: a filled contract table with a source for each field (metadata file, paper, or measured from the data, for example $f$ from timestamps).
- *Common Failure*: inferring the control rate from a paper's text when the recorded timestamps disagree.
- *Diagnostic Hint*: compute the median difference between consecutive timestamps; its inverse is the recorded rate.
- *Concept to Revisit*: Action contract.

**Learning Outcome:** Write a complete action contract and predict the physical effect of a rate or frame mismatch.

*(Effort: 25m instruction, 15m practice)*

### Lesson WM4.2 — Tokenizing Continuous Actions

**Engineering Question:**
How is a continuous multi-axis action turned into discrete tokens, and how much precision does that cost?

**Concepts & Definitions:**

- **Uniform binning:** each action dimension is clipped to bounds $[lo, hi]$ and split into $B$ equal bins. RT-1, RT-2, and OpenVLA use $B = 256$ bins per dimension (**O**, verified 2026-11-28 in all three papers).
- **Bound choice:** min/max bounds are stretched by outliers. RT-1 and RT-2 used min/max bounds; OpenVLA sets bounds at the 1st and 99th quantiles of each dimension of the training data, so rare extreme values are clipped (**O**, OpenVLA §3.3, verified 2026-11-28).
- **Token mapping:** RT-2's PaLI-X variant maps each bin to the existing token for that integer, because PaLI-X has a unique token for every integer up to 1000; its PaLM-E variant overwrites the 256 least frequently used tokens. OpenVLA follows the overwrite approach and replaces the last 256 tokens of the Llama tokenizer, which are its least used (**O**, RT-2 §3.2 and OpenVLA §3.3, verified 2026-11-28).
- **Compressed tokenization:** FAST applies a discrete cosine transform to an action chunk, quantizes the coefficients, and compresses them with byte-pair encoding, so smooth high-rate trajectories need fewer, less correlated tokens (**O**, FAST §V, verified 2026-11-28). π0.5 uses FAST tokens during pre-training and a flow-matching head for continuous actions in its final model (**O**, π0.5 §IV, verified 2026-11-28).

Bin index, reconstruction, and error:

$$
k = \min\!\left(B-1,\ \left\lfloor \frac{\mathrm{clip}(a, lo, hi) - lo}{w} \right\rfloor\right),
\qquad
\hat a = lo + \left(k + \tfrac12\right) w,
\qquad
w = \frac{hi - lo}{B}
$$

where:

- $a$ is one continuous action value for one dimension;
- $lo, hi$ are the bin bounds for that dimension;
- $B$ is the number of bins;
- $w$ is the bin width;
- $k \in \{0, \dots, B-1\}$ is the bin index (the token);
- $\hat a$ is the reconstructed value at the bin center.

*Step-by-step reading.*

1. Clipping forces $a$ into $[lo, hi]$; any value outside is mapped to the edge bin, so its error can be arbitrarily large.
2. Subtracting $lo$ and dividing by $w$ gives the position in bin units; the floor picks the bin.
3. The $\min(B-1, \cdot)$ handles $a = hi$, which would otherwise land in bin $B$.
4. For in-bounds $a$, the bin center is at most $w/2$ away, so the maximum error is $w/2 = (hi - lo)/(2B)$.

**Mechanism Explanation:**

Each step costs $D$ tokens, decoded one after another. Uniform bins spend equal resolution on all values, while most real deltas cluster near zero; that is why bound choice matters more than $B$ for precise manipulation. Compressed tokenizers and continuous heads (Lesson WM4.4) attack the token count and the precision limit directly.

**Worked Example (precision and clipping):**
*Input.* $\Delta x$ bounds $[-0.05, 0.05]$ m, $B = 256$, action $a = 0.0123$ m.

*Steps.*
- $w = 0.1 / 256 = 0.000390625$ m, so the maximum in-bounds error is $0.195$ mm.
- Position in bins: $(0.0123 + 0.05) / 0.000390625 = 159.49$, so $k = 159$.
- $\hat a = -0.05 + 159.5 \times 0.000390625 = 0.0123047$ m; error $\approx 0.005$ mm.
- An outlier $a = 0.08$ m clips to bin 255, $\hat a = 0.0498$ m; error $30.2$ mm.

*Result.* In-bounds precision is sub-millimetre; clipped values lose centimetres. If a single $0.5$ m outlier set the upper bound instead, $w$ would grow to $0.55/256 \approx 2.1$ mm, losing precision for every normal action.

**Knowledge Check:** Why can using 1st–99th percentile bounds improve fine manipulation even though it guarantees that about 2% of training values are clipped?

**Guided Practice:** On one dataset, tokenize every action dimension with min/max bounds and with 1st–99th percentile bounds at $B \in \{64, 256, 1024\}$. Report mean and max reconstruction error and the clipping rate for each setting.

**Feedback Contract:**
- *Expected Evidence*: a table per dimension showing the bin error that percentile bounds save, the clipping error they add with its rate, and the $B$ at which the second outweighs the first (with short tails or large $B$, percentile bounds can raise the mean error), plus the dimension where the gripper's binary values make binning trivial.
- *Common Failure*: computing bounds on the evaluation split, or on all datasets pooled when the model un-normalizes per dataset.
- *Diagnostic Hint*: a dimension whose histogram is a spike at zero plus long tails is the one where bound choice dominates.
- *Concept to Revisit*: Representation contract.

**Learning Outcome:** Build an action tokenizer, compute its error bound, and justify the bounds from data.

*(Effort: 35m instruction, 25m practice)*

### Lesson WM4.3 — Architecture Anatomy and What Transfers

**Engineering Question:**
Which parts of a VLA come from web-scale pretraining, which must be learned from robot data, and how do RT-1, RT-2, and OpenVLA differ?

**Concepts & Definitions:**

- **RT-1:** a 35M-parameter robot-specific model trained on about 130k robot demonstrations. An ImageNet-pretrained EfficientNet conditioned on the instruction embedding through FiLM feeds a TokenLearner, which reduces the token count, and a Transformer that outputs discretized actions (**O**, RT-1 §1 and §4, verified 2026-11-28).
- **RT-2:** a large pretrained VLM co-fine-tuned on web vision-language data and robot trajectories, with actions written as text tokens. The authors report better generalization to unseen objects and instructions than RT-1, scoped to their evaluation (**O**, author-reported).
- **OpenVLA:** an open 7B VLA built from a Llama 2 language model with fused DINOv2 and SigLIP vision features, trained on 970k robot episodes from Open X-Embodiment (**O**, OpenVLA abstract and §3, verified 2026-11-28).
- **Continuous action heads:** later models replace token decoding of actions. Octo, a Transformer policy trained on 800k Open X-Embodiment trajectories, predicts action chunks with a diffusion head; π0 adds a flow-matching "action expert" to a pretrained VLM and reports control at up to 50 Hz (**O**, Octo §1 and π0 §1, verified 2026-11-28; rates author-reported). See [Generative Media Module 05](../../generative-media/05-flow-matching/README.md) for flow matching.

Prefix length for one control step:

$$
N_{\text{prefix}} = n_{\text{img}} \cdot \left(\frac{S}{p}\right)^2 + N_{\text{text}} + N_{\text{proprio}}
$$

where:

- $N_{\text{prefix}}$ is the number of tokens processed before the first action token;
- $n_{\text{img}}$ is the number of camera images per step;
- $S$ is the image side length in pixels after resizing;
- $p$ is the vision encoder's patch size in pixels;
- $N_{\text{text}}$ is the number of instruction and template tokens;
- $N_{\text{proprio}}$ is the number of tokens used for robot state (zero if state is not an input).

This assumes one token per patch with no pooling or resampler; models that pool or resample (see [VLM Module 05](../../vision-language-models/05-vlm-connectors-fusion/README.md)) have fewer.

**Mechanism Explanation:**

What plausibly transfers from web data: object and attribute recognition, instruction grounding, and some semantic reasoning ("move the extinct animal"). What does not: contact dynamics, the robot's kinematics, and the action contract itself; these come only from robot data. Co-fine-tuning keeps web data in the mix so robot fine-tuning does not erase the semantic skills (**H** for any new setting; **O** as RT-2's reported design).

**Worked Example (prefix and per-step compute):**
*Input.* One 224 × 224 image, patch size 14, 20 instruction tokens, no proprioception tokens, a 7B backbone, $D = 7$ action tokens.

*Steps.*
- Image tokens: $(224 / 14)^2 = 16^2 = 256$.
- Prefix: $256 + 20 = 276$ tokens. (Fusing two encoders per patch, as OpenVLA does, changes the feature width, not the token count.)
- Forward FLOPs, using the $2 \times$ parameters per token rule from core Module 01: prefill $\approx 2 \times 7\times10^9 \times 276 = 3.9\times10^{12}$; each action token $\approx 1.4\times10^{10}$.
- Weights in bf16: $7\times10^9 \times 2 = 14$ GB before activations and KV cache.

*Result.* Prefill dominates FLOPs, but the 7 decode steps are serial, memory-bound passes over 14 GB of weights; Lesson WM4.4 turns this into a latency budget.

**Knowledge Check:** A VLA fine-tuned only on robot data follows "pick up the red cup" well but fails "pick up the drink container." Which ingredient of RT-2's recipe addresses this, and what evidence would show it is the cause?

**Guided Practice:** For a VLA you can load, print the processor output for one step: image tensor shape, token count of the full prompt, and the IDs used for action tokens. Confirm $N_{\text{prefix}}$ against the formula.

**Feedback Contract:**
- *Expected Evidence*: measured prefix length within a few tokens of the formula (template tokens explain the gap), and the list of action token IDs.
- *Common Failure*: assuming the model sees the full camera resolution; images are resized before patching.
- *Diagnostic Hint*: print the pixel tensor shape after the processor, not before.
- *Concept to Revisit*: Representation contract; VLM token budget.

**Learning Outcome:** Explain the VLA lineage and compute what a control step costs before measuring it.

*(Effort: 35m instruction, 20m practice)*

### Lesson WM4.4 — The Real-Time Control Loop

**Engineering Question:**
Can this model produce each action before the controller needs it, and what are the options when it cannot?

**Concepts & Definitions:**

- **Deadline:** at control rate $f$, a new action is needed every $1/f$ seconds.
- **Action chunking:** predict $H$ future actions per inference call (ACT, π0). It amortizes inference but executes some actions open-loop (**O**, ACT §IV-A, verified 2026-11-28).
- **Temporal ensembling:** query the policy every step and combine the overlapping predictions for the current step with an exponentially weighted average (ACT) (**O**, ACT §IV-A, verified 2026-11-28).
- **Blocking execution:** the next call starts only after the current chunk has finished executing.
- **Overlapped (asynchronous) execution:** the next call starts while the current chunk is still executing, so inference hides behind execution.
- **Staleness:** the observation used for an action is older than the action's execution time by the inference latency plus any time spent waiting in the chunk.

Per-call latency for token-decoded actions, and the sustainable action rate under each schedule:

$$
t_{\text{call}} = t_{\text{pre}} + t_{\text{prefill}} + N_{\text{act}} \cdot t_{\text{tok}},
\qquad
r_{\text{block}} = \frac{H}{t_{\text{call}} + H/f},
\qquad
f_{\max} = \frac{H}{t_{\text{call}}}
$$

where:

- $t_{\text{call}}$ is the time from observation capture to the last action being available;
- $t_{\text{pre}}$ is image capture, resize, and transfer time;
- $t_{\text{prefill}}$ is the prefill time for $N_{\text{prefix}}$ tokens;
- $N_{\text{act}} = D \cdot H$ is the number of action tokens decoded serially;
- $t_{\text{tok}}$ is the per-token decode time;
- $H$ is the number of actions per call (1 without chunking);
- $f$ is the controller rate in Hz, so one chunk takes $H/f$ seconds to execute;
- $r_{\text{block}}$ is the average action rate under blocking execution;
- $f_{\max}$ is the highest sustainable action rate under overlapped execution, with calls running back to back.

*Step-by-step reading.*

1. Prefill processes all prefix tokens in parallel, so it is one large step.
2. Action tokens are decoded one at a time, so their cost grows linearly with $D \cdot H$.
3. Blocking: each cycle is one call plus $H/f$ seconds of execution and yields $H$ actions, so the average rate is $H/(t_{\text{call}} + H/f)$, always below $f$.
4. Overlapped: calls run back to back while the previous chunk executes, so one call's $H$ actions arrive every $t_{\text{call}}$. The controller never starves if $t_{\text{call}} \le H/f$, i.e. $f \le f_{\max}$; otherwise it idles for $t_{\text{call}} - H/f$ at each chunk boundary. The first chunk still pays one full $t_{\text{call}}$ at startup.
5. A continuous head replaces the term $N_{\text{act}} \cdot t_{\text{tok}}$ with a fixed head cost (for flow matching, a fixed number of integration steps) independent of $H$ up to its trained chunk size.

**Mechanism Explanation:**

Author-reported rates on the authors' hardware (**O**, verified 2026-11-28): RT-1 runs at 3 Hz; RT-2's 55B model at 1–3 Hz and its 5B model at about 5 Hz; OpenVLA at about 6 Hz on one RTX 4090 in bf16 without compilation or speculative decoding, using 15 GB of GPU memory. Chunking raises $f_{\max}$ but lengthens open-loop execution; a continuous head decouples chunk size from decode count.

Overlapped execution has its own failure: the new chunk is computed from an older observation and may disagree with the actions still executing, which causes pauses or jerks at chunk boundaries. Real-time chunking (Black et al., 2025) addresses this at inference time for diffusion and flow policies: it freezes the actions that will execute during inference and inpaints the rest of the new chunk to stay consistent with them (**O**, RTC §1 and §4, verified 2026-11-28; benefits author-reported).

**Worked Example (illustrative numbers, not measurements):**
*Input.* $t_{\text{pre}} = 10$ ms, $t_{\text{prefill}} = 50$ ms, $t_{\text{tok}} = 15$ ms, $D = 7$.

*Steps.*
- Single step, $H = 1$: $t_{\text{call}} = 10 + 50 + 7 \times 15 = 165$ ms; $f_{\max} = 1 / 0.165 = 6.1$ Hz. A 10 Hz controller misses every deadline.
- Token chunk, $H = 8$, $f = 10$ Hz: $N_{\text{act}} = 56$, $t_{\text{call}} = 60 + 840 = 900$ ms.
  - Blocking: $r_{\text{block}} = 8 / (0.9 + 0.8) = 4.7$ actions/s, worse than single-step.
  - Overlapped: $f_{\max} = 8 / 0.9 = 8.9$ Hz. Because $0.9 > 0.8$ s, the 10 Hz controller still idles 0.1 s at every chunk boundary.
  - Either way, the last action in a chunk is based on an observation up to $0.9 + 0.8 = 1.7$ s old.
- Continuous head, $H = 8$, 10 integration steps at an illustrative 8 ms each: $t_{\text{call}} = 60 + 80 = 140$ ms; overlapped $f_{\max} = 8 / 0.14 = 57$ Hz; blocking $r_{\text{block}} = 8 / (0.14 + 0.8) = 8.5$ actions/s.

*Result.* Token decoding of chunks barely helps, and blocking execution can make it worse than single-step; the gain comes from removing the serial per-dimension decode and overlapping inference with execution. OpenVLA-OFT reports the same direction on real models: replacing autoregressive action tokens with parallel decoding of continuous action chunks raised action-generation throughput by 26× over base OpenVLA, and by 43× with 25-step chunks (**O**, Kim et al. 2025, author-reported, verified 2026-11-28).

**Knowledge Check:** Why can a chunked policy that meets the deadline still fail at catching a moving object, while a slower single-step policy succeeds?

**Guided Practice:** Instrument one inference call: timestamp capture, preprocessing, prefill end, and each action token. Report the distribution over 200 calls (p50, p95, max) and compute $f_{\max}$ at p95, not at the mean.

**Feedback Contract:**
- *Expected Evidence*: a per-stage timing table, a p95-based $f_{\max}$, and a statement of how many deadlines a chosen $f$ would miss.
- *Common Failure*: timing only `model.generate` and omitting capture, preprocessing, and host-to-device transfer.
- *Diagnostic Hint*: use one monotonic clock for every timestamp, as in core Module 21's stage ledger.
- *Concept to Revisit*: Timing contract.

**Learning Outcome:** Predict and measure whether a VLA meets a control deadline, and choose between single-step, chunked, and continuous-head decoding.

*(Effort: 25m instruction, 15m practice)*

## 05 Literature & Production Source Map

**REFERENCE / BASELINE**

- [RT-1: Robotics Transformer for Real-World Control at Scale](https://arxiv.org/abs/2212.06817) — Brohan et al. (2022). Reading pointer: action discretization and model architecture sections.
- [RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control](https://arxiv.org/abs/2307.15818) — Brohan et al. (2023). Reading pointer: actions as text tokens and co-fine-tuning.
- [OpenVLA: An Open-Source Vision-Language-Action Model](https://arxiv.org/abs/2406.09246) — Kim et al. (2024). Reading pointer: action tokenization (percentile bounds, overwritten tokens) and inference efficiency.
- [Open X-Embodiment: Robotic Learning Datasets and RT-X Models](https://arxiv.org/abs/2310.08864) — Open X-Embodiment Collaboration (2023). Reading pointer: dataset mixture and per-dataset action conventions.

**WORKLOAD-DEPENDENT / FRONTIER** (author-reported results; scope to their robots and tasks)

- [Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware (ACT)](https://arxiv.org/abs/2304.13705) — Zhao et al. (2023): action chunking and temporal ensembling.
- [Diffusion Policy](https://arxiv.org/abs/2303.04137) — Chi et al. (2023): diffusion over action sequences.
- [Octo: An Open-Source Generalist Robot Policy](https://arxiv.org/abs/2405.12213) — Octo Model Team (2024): diffusion action head on a Transformer backbone.
- [π0: A Vision-Language-Action Flow Model for General Robot Control](https://arxiv.org/abs/2410.24164) — Black et al. (2024): flow-matching action expert and action chunks.
- [FAST: Efficient Action Tokenization for Vision-Language-Action Models](https://arxiv.org/abs/2501.09747) — Pertsch et al. (January 2025): DCT plus byte-pair compression of action chunks. Read at section level (§V).

**NEWER WORK (2025; added in the 2026-11-28 audit, author-reported, scope to their robots and benchmarks)**

- [Fine-Tuning Vision-Language-Action Models: Optimizing Speed and Success (OpenVLA-OFT)](https://arxiv.org/abs/2502.19645) — Kim, Finn, Liang (February 2025). An optimized fine-tuning recipe for OpenVLA: parallel decoding with bidirectional attention (all actions in one forward pass), action chunking, continuous actions, and an L1 regression objective.
  - Reports LIBERO average success rising from 76.5% to 97.1% and 26× higher action-generation throughput than base OpenVLA.
  - Changes Lesson WM4.4: the decode term $N_{\text{act}} \cdot t_{\text{tok}}$ is a design choice, not a property of VLAs. Read at abstract and section level (Fig. 2, §1).
- [Real-Time Execution of Action Chunking Flow Policies (RTC)](https://arxiv.org/abs/2506.07339) — Black, Galliker, Levine (June 2025). An inference-time algorithm for diffusion and flow VLAs that generates the next chunk while the current one executes, freezing actions guaranteed to execute and inpainting the rest; no retraining.
  - Evaluated on 12 dynamic Kinetix simulation tasks and 6 real bimanual tasks; reports robustness to inference delay.
  - Changes Lesson WM4.4: overlapped execution needs a consistency mechanism at chunk boundaries. Read at abstract and section level (§1, §4).
- [π0.5: a Vision-Language-Action Model with Open-World Generalization](https://arxiv.org/abs/2504.16054) — Physical Intelligence (April 2025). Co-trains on multiple robots, high-level subtask prediction, object detection, and web data; uses FAST tokens in pre-training and a flow-matching action expert in the final model.
  - Reports long-horizon manipulation such as cleaning kitchens and bedrooms in homes unseen in training.
  - Extends Lesson WM4.3: co-training, which RT-2 introduced as co-fine-tuning with web data, remains the main lever for transfer. Read at abstract and section level (§IV).

**CURRENT DEFAULT:** a pinned action contract per dataset and robot, percentile-bounded normalization stored with the checkpoint, and a measured control-loop budget before any hardware run. For high-rate control, recent open recipes predict action chunks with parallel or continuous decoding instead of one autoregressive token per action dimension (OpenVLA-OFT, π0, π0.5).

**LEGACY / INSUFFICIENT:** reporting success rate without the control rate and action contract; un-normalizing with "the" dataset statistics when the checkpoint was trained on a mixture; timing only the model forward pass.

**SAFETY:** a VLA drives a physical system. Clip every action to workspace and velocity limits outside the model, keep a hardware emergency stop, and treat a new robot, frame, or rate as a new deployment that needs low-speed validation. See core [Module 18](../../advanced-ai-engineering/18-ai-security/README.md) for capability scoping.

**PRODUCTION SOURCE TRACE** (`openvla/openvla@c8f03f48af692657d3060c19588038c7220e9af9`, committed 2025-03-23; read 2026-11-28, static inspection only)

- `prismatic/vla/action_tokenizer.py`, class `ActionTokenizer` (Lesson WM4.2):
  - Defaults: `bins=256`, `min_action=-1`, `max_action=1`. Actions are already normalized to $[-1, 1]$ by the data pipeline before binning.
  - `self.bins = np.linspace(min_action, max_action, n_bins)` creates 256 **edges**, i.e. 255 intervals and 255 bin centers. This differs from the $B$-equal-bins formula in Lesson WM4.2: the implementation has $B - 1$ usable bins.
  - `__call__` clips, calls `np.digitize`, and maps index $i$ to token ID `vocab_size - i`, i.e. the last tokens of the Llama vocabulary.
  - `decode_token_ids_to_actions` subtracts 1 and clips the index to `[0, 254]` before looking up the bin center.
- `prismatic/extern/hf/modeling_prismatic.py`, method `predict_action` (Lessons WM4.1 and WM4.2, Incident WM4.1):
  - Generates exactly `get_action_dim(unnorm_key)` new tokens, maps them to bin centers, then un-normalizes with `0.5 * (x + 1) * (q99 - q01) + q01`.
  - A per-dimension `mask` in the stored statistics leaves some dimensions (typically the gripper) un-normalized.
  - `_check_unnorm_key` asserts that `unnorm_key` is given when the checkpoint holds statistics for more than one dataset and that the key exists. This catches a missing key but not a wrong one.
- Scope: one open implementation, not the only valid design. Other VLAs store normalization statistics and token mappings differently and must be checked separately.

### LAYER 2: ENGINEERING PRACTICE LAYER

## 06 Engineering Labs

All labs follow `PREDICT → BUILD → MEASURE → EXPLAIN → BREAK → IMPROVE → FALSIFY`.

### LAB A — Action Tokenizer Round-Trip and Contract Audit

- **Objective:** build a per-dimension action tokenizer for one public dataset, audit its error and clipping, and break it with contract mismatches.
- **Pre-Registered Hypothesis:** percentile bounds reduce mean reconstruction error on translation dimensions compared with min/max bounds at the same $B$, and the wrong normalization statistics cause a larger trajectory error than halving $B$.
- **Independent Variables:** bound method, $B$, normalization statistics used at decode time, assumed control rate.
- **Dependent Variables:** per-dimension mean and max reconstruction error, clipping rate, and end-point error of a replayed trajectory integrated from decoded deltas.
- **Break & Falsify:** decode with another dataset's statistics; integrate deltas at 3× the recorded rate; swap base and end-effector frames for one episode.
- **Alignment:** Lessons WM4.1 and WM4.2, Incident WM4.1.
- **Effort Estimate:** 1.5h.

### LAB B — Control-Loop Latency Budget

- **Objective:** measure per-call latency for a VLA (or a stand-in VLM of similar architecture) and compare single-step, token-chunked, and continuous-head decoding against a control deadline.
- **Pre-Registered Hypothesis:** at the chosen control rate, single-step token decoding misses the p95 deadline, token chunking meets it only with long open-loop execution, and a continuous head meets it with shorter staleness.
- **Independent Variables:** decoding scheme, chunk size $H$, image count, precision (bf16 versus int8/int4 weights), and GPU contention.
- **Dependent Variables:** per-stage latency (capture, preprocessing, prefill, per-token decode or head), p50/p95/max $t_{\text{call}}$, deadline misses per minute, and action staleness.
- **Break & Falsify:** add a second process on the GPU; add a second camera; run with a cold cache after model reload.
- **Alignment:** Lessons WM4.3 and WM4.4.
- **Effort Estimate:** 1.5h.

**Runnable arithmetic check (CPU; not a quality or latency experiment):**
```python
import math

def tok(a, lo, hi, B):
    w = (hi - lo) / B
    k = min(B - 1, int((min(max(a, lo), hi) - lo) // w))
    return k, lo + (k + 0.5) * w

lo, hi, B = -0.05, 0.05, 256
w = (hi - lo) / B
assert math.isclose(w, 0.000390625) and math.isclose(w / 2, 0.0001953125)
k, a_hat = tok(0.0123, lo, hi, B)
assert k == 159 and abs(a_hat - 0.0123) < w / 2
k, a_hat = tok(0.08, lo, hi, B)                  # clipped outlier
assert k == 255 and math.isclose(0.08 - a_hat, 0.0301953125)
assert tok(hi, lo, hi, B)[0] == B - 1            # upper edge stays in range
assert math.isclose(0.01 * 15 / (0.01 * 5), 3.0) # rate mismatch overshoot
assert (224 // 14) ** 2 + 20 == 276              # prefix tokens
assert 7e9 * 2 == 14e9                           # bf16 weight bytes
t_single = 10 + 50 + 7 * 15                      # illustrative ms
t_chunk = 10 + 50 + 7 * 8 * 15
t_head = 10 + 50 + 10 * 8
assert (t_single, t_chunk, t_head) == (165, 900, 140)
assert round(1000 / t_single, 1) == 6.1
assert round(8 * 1000 / t_chunk, 1) == 8.9 and round(8 * 1000 / t_head) == 57
assert round(8 / (0.9 + 8 / 10), 1) == 4.7       # blocking chunk execution
assert round(8 / (0.14 + 8 / 10), 1) == 8.5      # blocking, continuous head
assert math.isclose(0.9 - 8 / 10, 0.1)           # overlapped idle per chunk
edges = [-1 + 2 * i / 255 for i in range(256)]   # OpenVLA: linspace(-1, 1, 256)
centers = [(a + b) / 2 for a, b in zip(edges, edges[1:])]
assert len(centers) == 255                       # 256 edges -> 255 usable bins
print("OK")
```

## 07 Break / Incident Scenarios

### Incident WM4.1 — Correct Model, Wrong Motion After a Robot Swap

**Incident Symptoms:**
A team fine-tunes an open VLA on demonstrations from their own arm and validates it in replay: predicted actions match held-out demonstrations closely. On hardware, the arm moves in the right general direction but overshoots grasps, sometimes rotates the gripper the wrong way, and is jerky. GPU utilization is moderate; no errors are logged.

**Diagnostic Protocol (Task):**
1. **Form Competing Hypotheses:** un-normalization with the wrong dataset statistics, control rate different from the recording rate, base versus end-effector frame mismatch, rotation convention mismatch (Euler order or units), deadline misses causing skipped or repeated actions, or a genuine generalization failure.
2. **Identify Missing Evidence:** the `unnorm_key` or statistics actually used, the controller's rate and its behavior on a late action, the frame and rotation convention expected by the robot driver, and per-step timestamps of observation and action.
3. **Design Discriminating Measurements:** replay a recorded episode's *ground-truth* actions through the deployment path. If the robot still overshoots, the model is not the cause. Then replay model outputs with each contract field fixed one at a time.
4. **Rank Explanations:** a constant scale error points to normalization or rate; sign or axis errors point to frame or rotation convention; jerkiness that correlates with late actions points to the timing contract.
5. **Intervene:** store the action contract and statistics with the checkpoint, assert them at load time, run the controller at the recorded rate, and clip actions to safe limits.
6. **Remeasure:** end-point error on the same tasks at low speed first, then at full speed, with deadline misses logged.

### LAYER 3: MASTERY / ASSESSMENT LAYER

## 08 Mastery Assessment

### Transfer Problem — Bringing an Open VLA to a New Arm

You must deploy an open VLA checkpoint on an arm that was not in its training mixture, after fine-tuning on a few hundred demonstrations recorded at 10 Hz.

**Required Deliverables:**
1. the full action contract for the new arm and for the checkpoint's original training data, with every difference marked;
2. tokenizer bounds and $B$ for the fine-tuning data, with LAB A error and clipping evidence;
3. a hand-computed prefix length and per-call latency estimate, followed by the measured LAB B budget at p95;
4. a decoding choice (single-step, chunked, or continuous head) defended against the 10 Hz deadline and the task's need for closed-loop correction;
5. a statement of which capabilities you expect to transfer from pretraining and which you expect to need from the new demonstrations, and how you would test that split;
6. safety limits applied outside the model and the low-speed validation plan.

## 09 Required Evidence & Rubric

### Required Artifact: VLA Deployment Contract Sheet

Submit the action, representation, and timing contracts, the LAB A tokenizer audit, the LAB B latency table, and the Incident WM4.1 diagnosis.

### Rubric Dimensions

- **Mechanism:** *Insufficient* says "the VLM outputs actions." *Competent* traces tokenization, un-normalization, and the controller. *Strong* predicts the physical effect of each contract mismatch before testing it.
- **Quantitative:** *Insufficient* quotes model-card control rates. *Competent* computes prefix tokens, error bounds, and per-call latency. *Strong* uses measured p95 timing and staleness to choose a decoding scheme.
- **Diagnosis:** *Insufficient* retrains the model. *Competent* replays ground-truth actions through the deployment path. *Strong* isolates scale, sign, and timing errors one contract field at a time.
- **Safety:** *Insufficient* relies on the model's outputs being reasonable. *Competent* clips actions. *Strong* also validates at low speed and logs deadline misses as safety events.

## 10 Capability Traceability Matrix

| Capability | Taught | Practiced | Assessed | Evidence (artifact reviewers open) |
|---|---|---|---|---|
| Action contract | WM4.1 | WM4.1 Guided Practice; LAB A | Deliverables 1, 6; Incident WM4.1 | Contract table with a source per field |
| Action tokenization | WM4.2 | WM4.2 Guided Practice; LAB A | Deliverable 2 | Per-dimension error and clipping table |
| Architecture and transfer | WM4.3 | WM4.3 Guided Practice | Deliverables 3, 5 | Measured versus computed prefix length; transfer hypothesis and test |
| Control-loop timing | WM4.4 | WM4.4 Guided Practice; LAB B | Deliverables 3, 4; Incident WM4.1 | p95 stage-timing table and deadline-miss count |

## 11 Exit Criteria & Module Wrap-Up

### Exit Criteria

A learner passes when they can write a complete action contract, build and audit an action tokenizer, compute prefix length and per-call latency by hand, measure them on a real or stand-in model, choose a decoding scheme against a deadline, and diagnose a contract mismatch by replaying ground-truth actions.

### Module Wrap-Up (Final Mental Model Reconstruction)

A VLA is a VLM plus three contracts: what an action means, how it is represented, and when it must arrive. Most deployment failures break a contract, not the model. Pin all three with the checkpoint, measure the loop at p95, and enforce safety limits outside the model.

### Cost & Telemetry Hook

- [Lesson 22.1](../../advanced-ai-engineering/22-ai-economics/README.md): cost per robot-hour depends on the GPU needed to meet the deadline at p95, not on mean throughput.
- [Lesson 23.1](../../advanced-ai-engineering/23-observability-reliability/README.md): emit per-step observation and action timestamps, the normalization key, clipping events, and deadline misses so Incident WM4.1 is detectable from telemetry.
- Core [Module 05](../../advanced-ai-engineering/05-inference-optimization/README.md): quantization and speculative or parallel decoding are the levers for the decode term in Lesson WM4.4.

## 12 Competency Targets

```yaml
competency:
  sfia: 4
  bloom: Apply -> Analyze
  solo: Relational
  dreyfus: Advanced Beginner -> Competent
```
