# Vision-Language Module 06 — Multimodal Instruction Tuning

## 00 Why This Module Exists

A typical open vision-language model (VLM) is not trained from scratch. A pretrained vision encoder and a pretrained language model (LLM) are joined by a new connector and trained in stages.
- Every stage makes three decisions: which parameters move, which tokens carry loss, and what the stage costs in memory and compute.
- The usual failures in this phase are not bad architecture. They are bookkeeping failures: a template that masks every label, a placeholder that carries loss, an answer cut off by truncation, a checkpoint without the projector, or an encoder unfrozen at the wrong learning rate.
- None of these failures stops training. Most of them leave a loss curve that looks normal.

```mermaid
flowchart LR
    V["vision encoder (pretrained)"] --> P["projector / merger (new)"] --> L["LLM (pretrained)"]
    S1["Stage 1: align, train projector only"] -.-> P
    S2["Stage 2: instruction SFT, projector + LLM"] -.-> L
    S3["Optional: unfreeze encoder, lower LR"] -.-> V
    T["chat template + image placeholders + loss mask"] --> L
```
- Legend: dotted arrows mark the component a stage starts updating. SFT: supervised fine-tuning; LR: learning rate. The three-stage order shown is the LLaVA-style order, and it is not the only one (Lesson 6.7).

*Notation note.*
- $N$ is the number of LLM parameters; $P_{\text{train}}$ and $P_{\text{frozen}}$ are trainable and frozen parameter counts across the whole model.
- $n_{\text{img}}$, $n_{\text{prompt}}$, $n_{\text{ans}}$ are image-placeholder, prompt (system + user + template) and supervised answer tokens of one sample; $m_i \in \{0,1\}$ is the loss mask at position $i$.
- `-100` is PyTorch's default `ignore_index` and the label value every stack here uses for "no loss". `-200` is a LLaVA-repository input id for the image slot, not a tokenizer id.
- "Stage 1 / Stage 2" follow LLaVA naming. Qwen and LLaVA-OneVision-1.5 reports use S0/S1 or Stage-1/1.5/2; the lesson text maps each to what it updates.

Scope boundaries:
- Patchify, ViT token counts and encoder FLOPs belong to Vision-Language Module 01; dynamic resolution and tiling belong to Vision-Language Module 02.
- Projector, Q-Former, resampler and cross-attention design belong to Vision-Language Module 05. This module treats the connector as "the new parameters".
- Data mixtures, sampling, synthetic captions, catastrophic forgetting of text skills, text-only replay and multimodal preference tuning belong to Vision-Language Module 07. This module points there and does not teach them.
- Measuring the trained model (benchmarks, hallucination) belongs to Vision-Language Modules 10 and 11. General SFT, LoRA and DPO belong to core [Module 19](../../advanced-ai-engineering/19-model-adaptation/README.md); sharded optimizers to core [Module 26](../../advanced-ai-engineering/26-distributed-low-precision-training/README.md).

**Research cutoff:** 2026-12-22.
- LLaVA (arXiv 2304.08485), LLaVA-1.5 (2310.03744), Prismatic (2402.07865), Cambrian-1 (2406.16860), Idefics2 (2405.02246), MM1 (2403.09611), PaliGemma (2407.07726), LLaVA-OneVision (2408.03326), NVLM (2409.11402), Qwen2.5-VL (2502.13923), InternVL3 (2504.10479), LLaVA-OneVision-1.5 (2509.23661), Qwen3-VL (2511.21631), 2603.27744 and 2610.18598 were read by section from the arXiv PDF text on 2026-12-22. 2503.07603, 2611.26917 and 2502.11740 were read at abstract level. The registry records which.
- Source files were read statically at pinned commits of haotian-liu/LLaVA, huggingface/transformers, huggingface/trl, huggingface/nanoVLM and TRI-ML/prismatic-vlms on 2026-12-22. Nothing was executed.
- Re-verified on 2026-12-23: LLaVA-1.5 training time and hardware, and four venues (CLM-033). Open verification item: no peer-reviewed venue found for seven papers, cited here as arXiv preprints or technical reports (TODO_VERIFY, CLM-003). The TRL runtime label behaviour is a hypothesis with a falsification step in LAB B (**H**, CLM-011), not a fact.

**Module Orientation**

- **Engineering problem:** turn an encoder + projector + LLM into an instruction-following VLM with a stage plan whose parameters, labels, memory and compute are each stated and checked before the run.
- **What you will do:**
  - write a stage plan (what is frozen, what trains, at which LR) and trace it to the flags that implement it;
  - compute trainable parameters, weight-and-optimizer memory and per-token FLOPs for each stage;
  - argue both sides of "skip the projector-only stage" from controlled studies that disagree;
  - expand an image placeholder into the right number of visual positions and catch count mismatches;
  - decode the labels of a training sample and compute its supervised-token share;
  - detect silently zeroed samples, truncated answers and loss curves that fall without the image;
  - choose between frozen, LoRA and unfrozen encoder/LLM, and assert what each checkpoint contains.
- **Environment:** Python 3.10+, PyTorch, `transformers` and `trl` at or near the pinned commits, and nanoVLM or a ≤1B LLM with a small vision encoder. The arithmetic check runs on CPU with the standard library. LABs A, B and D run on CPU or one small GPU; LABs C and E need one GPU (Colab-class is enough at small scale).
- **Evidence rule:** separate source observations (**O**), derivations (**D**) and hypotheses that need measurement (**H**). Paper numbers are author-reported and scoped to their models, data and benchmarks.
- **If You Only Have One Week**: Lessons 6.2, 6.5 and 6.6. They cover what a stage costs, which tokens teach, and the silent failures that make a run teach nothing. Stage design, placeholders and unfreezing build on those three.

## 01 Baseline Assumptions

- Core [Module 00](../../advanced-ai-engineering/00-scientific-ai-engineering/README.md): paired comparisons, seeds and uncertainty, the observation/derivation/hypothesis split.
- Core [Module 01](../../advanced-ai-engineering/01-foundation-model-internals/README.md): decoder parameter and FLOP accounting, causal attention, next-token loss.
- Core [Module 19](../../advanced-ai-engineering/19-model-adaptation/README.md): SFT, LoRA and learning-rate schedules for text-only models.
- Vision-Language Modules 01 and 05: visual token counts per image, and the encoder–projector–LM blueprint.
- Mathematical prerequisites: cross-entropy, masked means, matrix shapes, byte counting, proportions.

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
  instruction: 7h
  guided_practice: 3.5h
  labs: 16h
  assessment: 3h
  source_trace: 2h
  total: 31.5h
```

Lesson instruction totals 420m (seven lessons at 60m); guided practice totals 210m (seven at 30m). LABs A–E total 16h (3h + 3h + 4h + 3h + 3h). The 2h source-trace budget covers LLaVA, transformers, TRL, nanoVLM and Prismatic together.

The learner must be able to write a stage plan and prove it from flags and parameter counts, predict each stage's memory and compute, defend or reject the projector-only stage with evidence from both sides, show exactly which positions carry loss in a multimodal sample, detect training runs that silently teach nothing, and choose and checkpoint an unfreezing scheme.

### LAYER 1: KNOWLEDGE / INSTRUCTIONAL LAYER

## 03 Knowledge Map

```mermaid
flowchart TD
    PLAN["stage plan: frozen / trainable / LR per component"] --> COST["cost: params, bytes, FLOPs per token"]
    PLAN --> ABL["is stage 1 needed? contested ablation"]
    TPL["chat template"] --> PH["image placeholder expansion"]
    PH --> SPLICE["splice features: masked_scatter / -200 slot"]
    SPLICE --> LBL["labels: -100 on image, prompt, padding"]
    TPL --> LBL
    LBL --> SHARE["supervised-token share, averaging rule"]
    LBL --> SILENT["silent failures: zeroed sample, truncation, loss without image"]
    PLAN --> UNF["unfreeze encoder / LLM, LoRA middle path"]
    UNF --> CKPT["checkpoint contract per stage"]
    SILENT --> CKPT
```
- Legend: the left branch is "which parameters move", the right branch is "which tokens teach". Both meet at the checkpoint you ship.

Keep four loss boundaries separate:

1. **Plan loss:** the stage updates the wrong set of parameters, at the wrong LR, or saves a checkpoint without them.
2. **Contract loss:** the template, placeholder count or truncation puts features or labels in the wrong positions.
3. **Signal loss:** labels exist but teach the wrong thing (placeholders, prompts) or nothing (all `-100`), or the loss falls without using the image.
4. **Capability loss:** the run is correct but the recipe choice (one stage vs two, frozen vs unfrozen) is worse for this data and resolution.

Name the boundary a symptom crosses before changing any hyperparameter. Boundaries 1–3 are bugs you can find by decoding tensors; boundary 4 needs an ablation.

## 04 Lessons

### Lesson 6.1 — The Staged Recipe: Align, Instruct, Unfreeze

**Engineering Question:** In a staged VLM recipe, which parameters does each stage update, on what data, at what learning rate, and how is that set in code?

**Concepts & Definitions:**
- **Stage 1, feature alignment:** vision encoder and LLM frozen; only the projector trains, on image–caption pairs. LLaVA trained on 595K filtered CC3M pairs for 1 epoch at LR 2e-3, batch 128 (**O**, CLM-001).
- **Stage 2, visual instruction tuning:** projector and LLM train; LLaVA states it "always keep[s] the visual encoder weights frozen" and trains on LLaVA-Instruct-158K for 3 epochs at LR 2e-5, batch 32, warm-up 3% (**O**, CLM-001).
- **LLaVA-1.5 recipe:** 558K pretraining pairs at batch 256, LR 1e-3; a 665K instruction mixture at batch 128, LR 2e-5; 1 epoch each, AdamW, weight decay 0, cosine schedule, DeepSpeed ZeRO 2/3. The authors "halve the learning rate in pretraining" because of the MLP projector (**O**, CLM-002).
- **Stage switch in code:** LLaVA's `--tune_mm_mlp_adapter True` calls `model.requires_grad_(False)` and then re-enables `mm_projector` parameters (**O**, CLM-005).
- **Merger-only S0:** Qwen3-VL's first stage trains "only the parameters of the MLP merger" on 67B tokens before S1–S3 train all parameters (**O**, CLM-021).

**Mechanism Explanation:**
- The projector starts random. The rationale for stage 1 is to give it a usable mapping before gradients from it reach the LLM. That rationale is a design hypothesis, and Lesson 6.3 shows controlled studies that disagree about it.
- Stage 2 is where the model learns to follow instructions about images. In LLaVA the encoder stays frozen; later recipes unfreeze it (Lesson 6.7).
- The stage is a set of flags, not a concept. `scripts/v1_5/pretrain.sh` passes `--tune_mm_mlp_adapter True`, `--mm_projector_type mlp2x_gelu`, `--mm_vision_select_layer -2`, `--learning_rate 1e-3`, `--num_train_epochs 1`, `--warmup_ratio 0.03`, `--weight_decay 0.`, `--model_max_length 2048`, `--version plain` and batch 32 per device. `finetune.sh` loads `--pretrain_mm_mlp_adapter .../mm_projector.bin`, sets LR 2e-5, `--version v1`, `llava_v1_5_mix665k.json`, batch 16 per device, `--image_aspect_ratio pad` and ZeRO-3 (**O**, CLM-005).
- `--version plain` versus `--version v1` is a template change between stages. Stage 1 sees caption-style text; stage 2 sees the chat template. A template that differs between training and inference is a contract bug (Lesson 6.4).
- Recipes after LLaVA keep the same skeleton but move the boundaries:
  - LLaVA-OneVision: Stage-1 updates only the projector; later stages update the full model, with the vision-encoder LR "5 times smaller than that for the LLM" (**O**, CLM-019).
  - LLaVA-OneVision-1.5: three stages — projector alignment, a "1.5" knowledge stage, then instruction tuning (**O**, CLM-019).
  - Qwen2.5-VL: phase 1 trains only the ViT; phase 2 unfreezes all parameters (**O**, CLM-021). The encoder moves first, not last.
- Reproductions drift. Prismatic's `LLaVa_v15_Reproduction_7B` config matches LLaVA-1.5's LR and batch sizes but sets `finetune_weight_decay = 0.1`, while LLaVA-1.5 reports weight decay 0 (**O**, CLM-013, CLM-002).

**Code trace (LLaVA @ `c121f04`, static; paraphrased control flow, quoted tokens exact):**

```text
llava/train/train.py  train()  ~l.927
  if model_args.tune_mm_mlp_adapter:
      model.requires_grad_(False)            # freeze encoder + LLM
      for p in <mm_projector parameters>:
          p.requires_grad = True             # stage 1: projector only
scripts/v1_5/pretrain.sh   --tune_mm_mlp_adapter True  --learning_rate 1e-3  --version plain
scripts/v1_5/finetune.sh   --pretrain_mm_mlp_adapter .../mm_projector.bin  --learning_rate 2e-5  --version v1
```
- What to observe: the stage boundary is one boolean plus a file path. If the path is wrong or missing, nothing fails; the projector simply starts from its initialisation (**O**, CLM-005).

**Quantitative Model / Derivation:**

$$
\theta^{(k)} \leftarrow \theta^{(k)} - \eta_k \,\nabla_{\theta^{(k)}} \mathcal{L}_k, \qquad \theta^{(k)} \subseteq \{\theta_V, \theta_P, \theta_L\}, \qquad \mathcal{L}_k = -\frac{\sum_i m_i \log p_\theta(x_i \mid x_{<i}, v)}{\sum_i m_i}
$$

where:
- $k$ indexes the stage; $\theta_V, \theta_P, \theta_L$ are encoder, projector and LLM parameters;
- $\theta^{(k)}$ is the trainable set in stage $k$ (stage 1: $\{\theta_P\}$; LLaVA stage 2: $\{\theta_P, \theta_L\}$);
- $\eta_k$ is the stage's peak learning rate, possibly different per parameter group;
- $m_i$ is the loss mask at position $i$ and $v$ the image features (Lesson 6.5 defines the mask).

Step by step:
1. List the three components and mark each frozen or trainable per stage.
2. For each trainable group, write its peak LR and schedule; a group with LR 0 is frozen in practice and should be marked `requires_grad=False` to save memory (nanoVLM does exactly this) (**O**, CLM-012).
3. Write the data and template per stage; the loss mask is part of the stage definition.
4. Write the checkpoint each stage must produce and the next stage must load (Lesson 6.7).

**Break cases:**
- Stage 2 launched without `--pretrain_mm_mlp_adapter`: the projector starts random, and the run is silently a single-stage run.
- A stage-1 LR (1e-3) applied to the LLM in stage 2: 50 times the LLaVA-1.5 stage-2 LR (**D**, CLM-030).
- `--version` left at `plain` for instruction data: the model is trained on captions formatted as answers.
- Per-device batch copied without the device count: LLaVA-1.5's scripts set 32 and 16 per device with `gradient_accumulation_steps 1` on 8 A100s (**O**, CLM-033), so the global 256 and 128 are 32×1×8 and 16×1×8 (**D**, CLM-030). On 4 GPUs the same scripts give 128 and 64 unless accumulation is doubled.

**Worked Example (LLaVA-1.5 stage plan, one epoch each):**

| stage | trainable | data | global batch | peak LR | optimizer steps | warm-up steps (3%) |
|---|---|---|---|---|---|---|
| 1 align | projector | 558K pairs | 256 | 1e-3 | ⌈558000/256⌉ = 2,180 | ≈ 65 |
| 2 SFT | projector + LLM | 665K mix | 128 | 2e-5 | ⌈665000/128⌉ = 5,196 | ≈ 156 |

- Stage LR ratio: 1e-3 / 2e-5 = 50. Original LLaVA stage 1: 595K / 128 → 4,649 steps at LR 2e-3 (**D**, CLM-030).
- Qwen3-VL S0 is 67B of about 2,167B stage tokens (67 + ~1,000 + ~1,000 + 100), about 3.1%, using the report's rounded sizes (**D**, CLM-030).
- Wall clock (author-reported): LLaVA-1.5 states "∼6 hours of pretraining and ∼20 hours of visual instruction tuning, using 8× A100s". The repo README gives 13B ≈ 5.5 h / ≈ 20 h on 8× A100 80G and 7B ≈ 3.5 h / ≈ 10 h (tuning on 8× A100 40G) (**O**, CLM-033). The paper's figures match the 13B row; that match is our inference, since the paragraph names no model size. For 13B, where both stages ran on 8× A100 80G, stage 2 takes about 20/5.5 ≈ 3.6× stage 1's time. The $6N$ versus $4N$ per-token cost (Lesson 6.2) and 665K versus 558K samples explain $1.5 \cdot 665/558 \approx 1.79\times$; the remainder would have to come from longer stage-2 sequences and ZeRO-3 communication. That split is not decomposed by the authors; LAB A measures step time per stage (times **O**, CLM-033; split **D**, CLM-028).

**Knowledge Check:** Which LLaVA flag makes stage 1 "projector only", and which line in `train.py` enforces it? Why is a template change between stages part of the stage plan rather than a data detail?

**Guided Practice:** (a) Write the stage table for LLaVA (original) from CLM-001 and compare its steps and LR with LLaVA-1.5. (b) Open `scripts/v1_5/pretrain.sh` and `finetune.sh` at the pinned commit and list every flag that differs between them, labelling each as plan, data, template or system.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) Stage 1 ⌈595000/128⌉ = 4,649 steps at 2e-3; stage 2 three epochs of 158K at batch 32, ⌈158000/32⌉ = 4,938 steps per epoch, 14,814 total at 2e-5 (exact counts depend on the dataset's final size and dropped last batch).
  - (b) A flag diff naming at least: adapter flag, LR, template version, data file, per-device batch, ZeRO stage, projector load path.
- *Common Failure*: Describing stages by their names ("alignment") instead of by trainable sets and LRs.
- *Diagnostic Hint*: Before every stage, print `sum(p.numel() for p in m.parameters() if p.requires_grad)` per component and compare with the plan.
- *Concept to Revisit*: Stage plan; template version per stage.

**Learning Outcome:** State a staged recipe as trainable sets, data, templates and LRs, and trace each to the flag that implements it.

*(Effort: 60m instruction, 30m practice)*

### Lesson 6.2 — What Each Stage Costs: Parameters, Memory, and FLOPs

**Engineering Question:** Before launching a stage, how much weight-and-optimizer memory does it need, and how much compute does each training token cost?

**Concepts & Definitions:**
- **Trainable fraction:** the share of parameters with optimizer state. Idefics2 reports about 15% trained for its fully autoregressive architecture and 25% for cross-attention in the frozen-backbone setting (**O**, CLM-016).
- **Mixed-precision Adam byte model:** a frozen parameter costs its 16-bit weight; a trainable parameter costs a 16-bit weight, a 16-bit gradient, a 32-bit master copy and two 32-bit Adam moments (**D**, CLM-028).
- **Backward split:** backward through a layer has an activation-gradient part and a weight-gradient part, each about the forward cost (**D**, CLM-028).
- **LoRA:** trainable low-rank adapters on frozen weights; Idefics2 found LoRA stabilised training where full unfreezing diverged (**O**, CLM-016).

**Mechanism Explanation:**
- Freezing saves memory almost in proportion to the frozen parameters, because optimizer state is the large term.
- Freezing saves less compute. In stage 1 the projector sits *before* the LLM, so the gradient must still flow back through every LLM layer to reach it. Only the LLM's weight-gradient work is skipped.
- The frozen encoder sits before the projector, so nothing upstream needs its gradients: its backward is skipped and it costs one forward per image.
- LoRA on the LLM brings memory close to stage 1 while adding trainable capacity inside the LLM; compute stays close to the frozen case because adapter weight gradients are small.

**Quantitative Model / Derivation:**

$$
M_{\text{w+opt}} \approx 2\,P_{\text{frozen}} + 16\,P_{\text{train}} \ \text{bytes}, \qquad C_{\text{token}} \approx \begin{cases} 6N & \text{LLM trained} \\ 4N & \text{LLM frozen, trainable module before it} \\ 2N & \text{nothing trainable before or inside the LLM} \end{cases}
$$

$$
P_{\text{proj}} = d_v d_h + d_h + d_h d_h + d_h, \qquad P_{\text{LoRA}} = n_{\text{layers}} \cdot n_{\text{mats}} \cdot r\,(d_{\text{in}} + d_{\text{out}})
$$

where:
- $2 = $ 16-bit weight; $16 = 2 + 2 + 4 + 4 + 4$ (weight, gradient, fp32 master, Adam $m$, Adam $v$);
- $N$ is LLM parameters; $C_{\text{token}}$ counts LLM FLOPs per sequence token (forward $2N$, activation gradients $2N$, weight gradients $2N$);
- $d_v$ is encoder output width, $d_h$ LLM hidden size, for a two-layer MLP projector with biases;
- $r$ is LoRA rank, $n_{\text{mats}}$ the adapted matrices per layer.

Assumptions (all stated in CLM-028): activations, encoder forward FLOPs, attention-score FLOPs and framework buffers are excluded; no ZeRO sharding; the byte model is for weights and optimizer state only.

Step by step:
1. Count projector parameters from its shapes.
2. Sum frozen parameters (encoder + LLM in stage 1) and trainable ones (projector).
3. Apply the byte model.
4. Choose the FLOP case from where the trainable parameters sit relative to the LLM.
5. Multiply by sequence tokens seen in the stage.

**Break cases:**
- Counting only trainable parameters: a 7B frozen LLM still needs about 14 GB for its 16-bit weights.
- Assuming stage 1 is "forward only": it is about $4N$, two-thirds of full training per token.
- Activations at 576 image tokens per sample dominate peak memory at large batch even when the byte model fits.
- A frozen module left with `requires_grad=True` and LR 0: its gradients and optimizer state are still allocated.

**Worked Example (LLaVA-1.5-like 7B; illustrative sizes):** encoder ~0.3B with $d_v = 1024$; LLM 7B with $d_h = 4096$; `mlp2x_gelu` projector.
- $P_{\text{proj}} = 1024 \cdot 4096 + 4096 + 4096 \cdot 4096 + 4096 = 20{,}979{,}712$.
- Stage 1: $2 \cdot 7.3\text{e}9 + 16 \cdot 20{,}979{,}712 \approx 14.94$ GB.
- Stage 2 (projector + LLM): $2 \cdot 0.3\text{e}9 + 16 \cdot (7\text{e}9 + P_{\text{proj}}) \approx 112.94$ GB, 7.56× stage 1, which is why stage 2 runs under ZeRO-3 (**O**, CLM-005).
- Projector + LoRA (rank 16 on q, k, v, o of 32 layers at 4096): $P_{\text{LoRA}} = 32 \cdot 4 \cdot 16 \cdot 8192 = 16{,}777{,}216$; memory $2 \cdot 7.3\text{e}9 + 16 \cdot (P_{\text{proj}} + P_{\text{LoRA}}) \approx 15.20$ GB.
- Everything unfrozen: $16 \cdot (7.3\text{e}9 + P_{\text{proj}}) \approx 117.14$ GB.
- Stage-1 compute with an assumed 640 tokens per sample (576 image + 64 text): $558{,}000 \cdot 640 = 3.57\text{e}8$ tokens; $4 \cdot 7\text{e}9 \cdot 3.57\text{e}8 \approx 1.0\text{e}19$ FLOPs (**D**, CLM-028).

**Knowledge Check:** Why does freezing the LLM cut stage-1 memory by about 7.6× but per-token compute only by one third? In which configuration would LLM compute fall to $2N$?

**Guided Practice:** (a) Compute $P_{\text{train}}$, memory and $C_{\text{token}}$ for a 0.5B LLM ($d_h = 896$) with a 768-wide encoder of 0.09B parameters, for projector-only and for projector + LLM. (b) In nanoVLM, set each LR group to 0 in turn and print trainable parameters and peak memory after one step.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) $P_{\text{proj}} = 768 \cdot 896 + 896 + 896^2 + 896 = 1{,}492{,}736$; projector-only $\approx 2 \cdot 0.59\text{e}9 + 16 \cdot 1.49\text{e}6 \approx 1.20$ GB; projector + LLM $\approx 2 \cdot 0.09\text{e}9 + 16 \cdot (0.5\text{e}9 + 1.49\text{e}6) \approx 8.20$ GB; $4N$ vs $6N$.
  - (b) A table of predicted vs measured memory; the gap attributed to activations and allocator overhead, estimated separately.
- *Common Failure*: Reporting memory with the frozen weights left out.
- *Diagnostic Hint*: `torch.cuda.max_memory_allocated()` after one optimizer step, not after the forward pass.
- *Concept to Revisit*: Byte model; backward split.

**Learning Outcome:** Predict each stage's trainable parameters, weight-and-optimizer memory and per-token FLOPs, and state which assumptions the prediction drops.

*(Effort: 60m instruction, 30m practice)*

### Lesson 6.3 — Is the Projector-Only Stage Needed? A Contested Ablation

**Engineering Question:** Should a new VLM run a separate projector-alignment stage, and what evidence would settle it for your model and data?

**Concepts & Definitions:**
- **Single-stage training:** skip the projector-only stage and train projector and LLM together from the start.
- **Prismatic finding:** on LLaVA-1.5 data, single-stage training improved aggregate performance ("p = 0.00558"), and "eliminating this first stage saves 20-25% of training cost" (author-reported) (**O**, CLM-014).
- **Cambrian-1 finding:** with adapter pretraining data of 0, 0.5M and 1.2M, "pre-training the connector first enhances model performance" (author-reported) (**O**, CLM-015).
- **Native multimodal pretraining:** InternVL3 reports that replacing the MLP warm-up with native multimodal pretraining is comparable on most benchmarks; Keh et al. report, at 1B scale, that introducing visual tokens 80% of the way through LLM pretraining gives a 2% average improvement on 6 tasks over adding them to a fully pretrained model (author-reported) (**O**, CLM-022).
- **Data-efficient alignment:** Gröger et al. report that 10–20% of the 558K alignment data recovers most of the gains, propose a training-free projector initialisation (PORTAL), and report an OCR gap that remains without paired data (author-reported) (**O**, CLM-024).

**Mechanism Explanation:**
- The two controlled studies disagree, and both are controlled. The disagreement is the lesson: the answer depends on the setup, not on a law.
- Differences that can flip the sign, all visible in their configs: Cambrian-1 varies adapter data size up to 1.2M and uses batch 512 with a vision LR of 1e-5 (**O**, CLM-015); Prismatic's reproduction config uses LLaVA-1.5 batch sizes and LRs with weight decay 0.1 in fine-tuning (**O**, CLM-013).
- Why stage 1 might help: a random projector produces large, unstructured inputs to the LLM; early stage-2 gradients then push the LLM to cope with noise.
- Why it might not: a small MLP adapts in a few hundred steps of stage 2 at LR 2e-5; the separate stage then costs compute that stage 2 would have spent better.
- Frontier recipes still keep a short alignment stage: Qwen3-VL S0 trains the merger only, about 3.1% of its stage tokens (**O**, CLM-021; **D**, CLM-030), and LLaVA-OneVision-1.5 keeps Stage-1 projector alignment (**O**, CLM-019). Neither is an ablation; they show practice, not proof.
- Stage *order* also matters in smaller studies: Tang et al. report curriculum-ordered stages best and reversed order worst with a frozen encoder and projector + LoRA (author-reported, small-scale preprint) (**O**, CLM-023).

**Quantitative Model / Derivation:**

$$
f_{\text{save}} = \frac{4 N T_1}{4 N T_1 + 6 N T_2} \quad\Longrightarrow\quad \frac{T_2}{T_1} = \frac{4\,(1 - f_{\text{save}})}{6\, f_{\text{save}}}
$$

where:
- $T_1, T_2$ are sequence tokens processed in stage 1 and stage 2;
- $f_{\text{save}}$ is the fraction of total LLM compute removed by dropping stage 1;
- the $4N$/$6N$ costs come from Lesson 6.2 (**D**, CLM-028); encoder forward and data loading are ignored.

Step by step:
1. Stage-1 compute is $4NT_1$; stage-2 compute is $6NT_2$.
2. Dropping stage 1 removes $4NT_1$.
3. Solve for the token ratio that would make the removed share equal a reported saving.

This is a consistency check, not a verification of Prismatic's accounting: a 20–25% saving fits the model if stage 2 processes about 2.0–2.7 times the tokens of stage 1 (**D**, CLM-030).

**Break cases:**
- Comparing a one-stage run against a two-stage run with a different total token budget: you are measuring budget, not staging.
- One seed per arm: the seed spread can exceed the effect (core Module 00).
- Skipping stage 1 *and* raising the LLM LR: two changes at once; the hypothesis for LAB C fixes the LR (**H**, CLM-031).
- Reading Qwen3-VL's S0 as proof that stage 1 is required: it is a recipe choice at one scale, not a controlled test.

**Worked Example (budget-matched design for LAB C):** a ≤1B VLM, stage-1 data 558K × 640 tokens, stage-2 data 665K samples.
- Arm A (two-stage): stage 1 at 1e-3 projector-only, then stage 2 at 2e-5.
- Arm B (one-stage): stage 2 only, same LR, same seed set.
- Arm C (budget-matched one-stage): arm B plus extra stage-2 steps whose LLM compute equals arm A's stage-1 compute: $4T_1 / 6 = 0.667\,T_1$ extra stage-2 tokens.
- If stage 2 averages 800 tokens per sample (assumed), arm C adds $0.667 \cdot 3.57\text{e}8 / 800 \approx 297{,}600$ samples, about 0.45 of an extra epoch (**D**, CLM-030).

**Knowledge Check:** Name two configuration differences between Prismatic and Cambrian-1 that could explain why they disagree. Why is arm C needed to interpret arm B?

**Guided Practice:** (a) Using the derivation, find $T_2/T_1$ for $f_{\text{save}} = 0.25$ and $0.20$. (b) Write a pre-registration for LAB C: arms, seeds, budget, metrics, and the decision rule that would make you keep or drop stage 1.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) 2.0 and 2.67.
  - (b) Three arms, at least three seeds each, fixed LR, a metric list including an OCR-heavy slice (because CLM-024 reports an OCR gap), and a rule stated before results.
- *Common Failure*: Quoting one paper as settled ("stage 1 is unnecessary") and skipping the ablation.
- *Diagnostic Hint*: Plot the first 500 stage-2 steps of arms A and B on one chart: loss spikes and grad-norm spikes show where the random projector hurts, if it does.
- *Concept to Revisit*: Single-stage training; budget matching.

**Learning Outcome:** Present both sides of the stage-1 question with their evidence and design a budget-matched ablation that decides it for a given model.

*(Effort: 60m instruction, 30m practice)*

### Lesson 6.4 — Chat Templates and Image Placeholders

**Engineering Question:** How does an image get into the token sequence, how many positions does it take, and what breaks when the count, the template or the length limit is wrong?

**Concepts & Definitions:**
- **Image placeholder:** a text marker (`<image>` in LLaVA) that is replaced by visual feature vectors. LLaVA's `constants.py` defines `DEFAULT_IMAGE_TOKEN = "<image>"`, `IMAGE_TOKEN_INDEX = -200` and `IGNORE_INDEX = -100` (**O**, CLM-004).
- **Expansion:** the HF LLaVA processor repeats the image token `num_image_tokens` times, computed as `(height // patch_size) * (width // patch_size) + num_additional_image_tokens`, minus one in one branch (`processing_llava.py` l.63–69) (**O**, CLM-009).
- **Splice:** HF `modeling_llava` writes features into the placeholder positions with `inputs_embeds.masked_scatter(special_image_mask, image_features)` and raises `"Image features and image tokens do not match, tokens: {n_image_tokens}, features: {n_image_features}"` when counts differ (**O**, CLM-008).
- **LLaVA-repo splice:** `prepare_inputs_labels_for_multimodal` replaces each `-200` slot by the image features and gives those positions labels filled with `IGNORE_INDEX` (**O**, CLM-006).
- **Prefix-LM layout:** PaliGemma uses `[image..., BOS, prefix..., SEP, suffix..., EOS, PAD...]` with full attention over image + prefix and causal attention on the suffix; 224/448/896 px give 256/1024/4096 image tokens (**O**, CLM-018).

**Mechanism Explanation:**
- Two designs exist. The LLaVA repo keeps one sentinel id (`-200`) in `input_ids` and expands it inside the model. HF expands the placeholder in the processor to $n_{\text{img}}$ copies of a real tokenizer id and scatters features into them. The second design makes `input_ids` length equal the final sequence length, so truncation and masks act on the true positions.
- The count must match exactly. The processor computes it from image size and patch size; the model computes features from the encoder. Change one (resolution, feature-select strategy that drops the CLS token, tiling) without the other and HF raises the mismatch error. A custom pipeline without that check would silently misplace features.
- The chat template decides where roles start and end. Training and inference must use the same template; LLaVA-1.5 even changes templates between stages (`plain` → `v1`) (**O**, CLM-005).
- Truncation in the LLaVA repo happens after splicing: `new_input_embeds = [x[:tokenizer_model_max_length] ...]` and the same for `new_labels` (`llava_arch.py` l.276–277) (**O**, CLM-006). The cut removes the end of the sequence, which is where the answer is.
- TRL refuses `truncation_mode='keep_end'` for vision datasets because image tokens could be silently dropped, and truncates `input_ids[:, : self.max_length]` otherwise (**O**, CLM-010).

**Code trace (two splice designs, static; quoted lines exact, `#` comments and `<...>` are ours):**

```text
# huggingface/transformers @ 0012fdd, models/llava/processing_llava.py  replace_image_token  l.63-69
num_image_tokens = (height // patch_size) * (width // patch_size) + num_additional_image_tokens
#   (one branch subtracts 1, l.68)
return image_token * num_image_tokens

# models/llava/modeling_llava.py  l.178-190 / l.236
error text: "Image features and image tokens do not match, tokens: {n_image_tokens}, features: {n_image_features}"
inputs_embeds = inputs_embeds.masked_scatter(special_image_mask, image_features)

# haotian-liu/LLaVA @ c121f04, llava/model/llava_arch.py  prepare_inputs_labels_for_multimodal  l.145, l.276-277
image-position labels <- torch.full((cur_image_features.shape[0],), IGNORE_INDEX, ...)
new_input_embeds = [x[:tokenizer_model_max_length] ...]
new_labels       = [x[:tokenizer_model_max_length] ...]
```
- What to observe: HF checks the count and leaves labels to the caller; the LLaVA repo masks image labels itself and truncates after the splice (**O**, CLM-006, CLM-008, CLM-009).

**Quantitative Model / Derivation:**

$$
n_{\text{img}} = \Big\lfloor \frac{H}{p} \Big\rfloor \Big\lfloor \frac{W}{p} \Big\rfloor + a - b, \qquad L = \sum_{j=1}^{J} n_{\text{img},j} + n_{\text{prompt}} + n_{\text{ans}}, \qquad \text{overflow} = \max(0,\, L - L_{\max})
$$

where:
- $H, W$ are the resized image height and width, $p$ the patch size;
- $a$ is extra encoder tokens kept (for example a CLS token), $b \in \{0, 1\}$ the processor branch that drops one;
- $J$ is the number of images in the sample, $L_{\max}$ the model's maximum length (`model_max_length` 2048 in LLaVA-1.5) (**O**, CLM-005).

Step by step:
1. Compute the patch grid from the *resized* image, not the original.
2. Add or remove special tokens per the feature-select strategy.
3. Multiply by images per sample; add text.
4. Compare with $L_{\max}$; right truncation removes the last overflow positions.

**Break cases:**
- Processor and model disagree on the CLS token: HF raises a count mismatch; a hand-rolled splice shifts every feature by one.
- 4 images × 576 = 2,304 positions, 256 over a 2048 limit before any text; the answer is always cut (**D**, CLM-029).
- PaliGemma at 896 px: 4,096 image tokens alone exceed a 2048 limit (**D**, CLM-029).
- `<image>` written in a user string by the dataset where no image is attached: the processor finds a placeholder without pixels (or the reverse) and fails or misaligns.

**Worked Example (single image, LLaVA-1.5 geometry):**
- 336×336, $p=14$: $24 \cdot 24 = 576$ placeholders. With $a = 1$ (CLS) and the branch $b = 1$: still 576.
- Sequence: 576 + 40 prompt + 60 answer = 676 ≤ 2048, no truncation.
- LLaVA-OneVision base image: 729 tokens $= 27^2$ (**O**, CLM-019).
- PaliGemma: $224/14 = 16 \to 256$; $448/14 = 32 \to 1{,}024$; $896/14 = 64 \to 4{,}096$ (**O**, CLM-018).
- Four images: $4 \cdot 576 = 2{,}304$, overflow $256$ with zero text (**D**, CLM-029).

**Knowledge Check:** Why does HF's processor-side expansion make truncation safer to reason about than a single `-200` sentinel? What does the mismatch error protect you from?

**Guided Practice:** (a) For a 2-image sample at 384 px with $p=14$ and no extra tokens ($\lfloor 384/14 \rfloor = 27$), 120 prompt tokens and $L_{\max} = 2048$, find the longest answer that survives. (b) Run the HF LLaVA processor on one image at two resolutions and print the count of image tokens in `input_ids`; then change the model's feature-select strategy and record the error.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) $2 \cdot 729 = 1{,}458$; $2048 - 1458 - 120 = 470$ answer tokens.
  - (b) Counts matching the formula and the verbatim mismatch error text with token and feature counts.
- *Common Failure*: Computing $n_{\text{img}}$ from the original image size instead of the resized one.
- *Diagnostic Hint*: Assert `(input_ids == image_token_id).sum() == image_features.shape[0] * image_features.shape[1]` in your own collator test.
- *Concept to Revisit*: Expansion; post-splice truncation.

**Learning Outcome:** Compute placeholder counts and sequence lengths, trace the splice in two codebases, and predict when truncation removes answers or images.

*(Effort: 60m instruction, 30m practice)*

### Lesson 6.5 — Loss Masks and the Supervised-Token Share

**Engineering Question:** In one multimodal sample, which positions carry loss, how big is that share, and how does the averaging rule change what the batch teaches?

**Concepts & Definitions:**
- **Loss mask:** labels set to `-100` are ignored by cross-entropy (**O**, CLM-004).
- **LLaVA loss targets:** "only green sequence/tokens are used to compute the loss": the assistant answers and the stop marker (`###` with Vicuna-v0) (**O**, CLM-001).
- **Answer-only and text-only losses in later recipes:** Idefics2 computes the loss only on answer tokens in SFT (**O**, CLM-016); InternVL3 "restrict[s] the loss computation exclusively to text tokens" with a weighted per-token loss (**O**, CLM-022).
- **Framework default, by dataset format:** TRL's `DataCollatorForVisionLanguageModeling` clones `input_ids` into `labels` and sets padding positions to `-100`. For conversational (`messages`) or text data it masks non-assistant tokens only `if self.assistant_only_loss`, which defaults to `False`. For prompt-completion data it masks the prompt `if self.completion_only_loss`, and `SFTTrainer` sets that to `True` when the config leaves it `None` (the default) and the dataset has `prompt` and `completion` keys (**O**, CLM-010).
- **Assistant mask:** `return_assistant_tokens_mask` is "only available for chat templates that support it via the `{% generation %}` keyword" (**O**, CLM-009).
- **Supervised-token share:** $s = n_{\text{ans}} / (n_{\text{img}} + n_{\text{prompt}} + n_{\text{ans}})$.

**Mechanism Explanation:**
- Every position costs compute; only labelled positions teach. A short VQA answer buys very little gradient per FLOP.
- The stop token must be supervised. Without it, the model never learns to end an answer (LLaVA supervises it explicitly) (**O**, CLM-001).
- Image positions should carry no loss. In the LLaVA repo they get `IGNORE_INDEX` during the splice (**O**, CLM-006). In HF `modeling_llava` the `labels` go straight to `self.loss_function` with no placeholder masking in that file (**O**, CLM-008). So with TRL, the question "do placeholder positions carry labels?" depends first on the dataset format. In prompt-completion form the image sits in the prompt, which is masked by default (**O**, CLM-010). In conversational form only padding is masked by default, and the answer depends on whether anything else masks the placeholders.
- Static reading of the conversational path suggests nothing does at the pinned commits: no image-token reference in `sft_trainer.py`, and the collator docstring's own example output keeps Qwen2.5-VL image-pad ids in `labels`. That is a hypothesis to falsify in LAB B, not a fact (**H**, CLM-011).
- Labels are shifted by one inside the loss (position $i$ predicts token $i+1$). Counting labelled positions ignores this shift; the share changes by at most one position per sample.
- Per-token averaging pools all labelled tokens in a batch, so long answers dominate. Per-sample averaging gives each sample equal weight. They are different objectives; decide which one you want.
- Prefix-LM models like PaliGemma can attend bidirectionally over image + prefix, and putting loss on the prefix is an ablation in its paper, not its default (**O**, CLM-018).

**Code trace (TRL @ `0c20001`, `trl/trainer/sft_trainer.py`, `DataCollatorForVisionLanguageModeling`, static):**

```text
l.364      assistant_only_loss: bool = False
# _collate_language_modeling  ("messages" or text datasets)
l.445-448  labels = output["input_ids"].clone()
           labels[output["attention_mask"] == 0] = -100
           if self.assistant_only_loss:
               labels[output.pop("assistant_masks") == 0] = -100
# _collate_prompt_completion  ("prompt" + "completion" datasets)
l.563-566  labels = input_ids.clone(); labels[attention_mask == 0] = -100
           if self.completion_only_loss: labels[completion_mask == 0] = -100
# SFTTrainer.__init__
l.1122-1123  if args.completion_only_loss is None:
                 self.completion_only_loss = "prompt" in dataset_sample and "completion" in dataset_sample
```
- What to observe: for conversational data under the default flag the only masked positions are padding. Placeholder positions hold the image token id in `input_ids`, so they hold it in `labels` too unless something downstream masks them (**O**, CLM-010). Whether anything does at runtime is CLM-011 (**H**, CLM-011). The same sample stored as prompt-completion gets its prompt masked by default, so converting the dataset format changes the loss mask without any flag change.

**Quantitative Model / Derivation:**

$$
\mathcal{L}_{\text{tok}} = \frac{\sum_{b}\sum_{i} m_{b,i}\,\ell_{b,i}}{\sum_{b}\sum_{i} m_{b,i}}, \qquad \mathcal{L}_{\text{samp}} = \frac{1}{B}\sum_{b} \frac{\sum_i m_{b,i}\,\ell_{b,i}}{\sum_i m_{b,i}}, \qquad w_b^{\text{tok}} = \frac{\sum_i m_{b,i}}{\sum_{b'}\sum_i m_{b',i}}
$$

where:
- $\ell_{b,i}$ is the token cross-entropy at position $i$ of sample $b$; $m_{b,i}$ its mask;
- $B$ is the number of samples; $w_b^{\text{tok}}$ is sample $b$'s weight under per-token averaging (under per-sample averaging every $w_b = 1/B$).

Step by step:
1. Decode the positions with $m = 1$ and confirm they are answer text plus end-of-turn.
2. Count $n_{\text{ans}}$ and divide by sequence length to get $s$.
3. For a batch, compute each sample's weight under both averaging rules.

**Break cases:**
- Conversational data with no assistant mask and no placeholder mask: user prompts and 576 placeholder positions carry loss; the loss is dominated by an easy target (**D**, CLM-029; runtime behaviour **H**, CLM-011).
- `assistant_only_loss=True` with a template that lacks `{% generation %}` markers: no assistant mask can be produced (**O**, CLM-009, CLM-010).
- End-of-turn token masked by a template change: answers run on.
- nanoVLM `BaseCollator._pad_batch` pads labels with `pad_token_id` while `VQACollator._pad_batch` pads with `-100` (**O**, CLM-012): whichever collator your path uses, decode padding labels before training.

**Worked Example (W2/W3, one image at 336 px):** prompt 40 tokens, answer 60.
- Correct mask: $s = 60/676 = 8.9\%$.
- Short VQA answer of 2 tokens (answer + end marker): $s = 2/618 = 0.32\%$.
- Batch of both under per-token averaging: $62/1{,}294 = 4.8\%$ of positions supervised; the VQA sample supplies $2/62 = 3.2\%$ of the loss. Under per-sample averaging it supplies 50% (**D**, CLM-029).
- Padding-only mask (conversational path, no assistant, no placeholder mask): 676 labelled positions, $576/676 = 85.2\%$ of them placeholders (ignoring the one-position shift) (**D**, CLM-029).

**Knowledge Check:** Why does LLaVA's supervision of `###` matter at inference time? Under per-token averaging, what happens to the influence of short-answer data when long conversations are added to the same batch?

**Guided Practice:** (a) A batch has three samples with 60, 2 and 200 supervised tokens. Give each sample's weight under both averaging rules. (b) Run the TRL VLM collator on 10 conversational samples at the pinned commit with `assistant_only_loss` False and True, and on the same samples converted to prompt-completion form with default `completion_only_loss`; for each, print the decoded supervised positions and the count of `labels == image_token_id`.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) Per-token: 60/262 = 22.9%, 2/262 = 0.76%, 200/262 = 76.3%; per-sample: 33.3% each.
  - (b) A table per sample and format; the conversational placeholder-label count reported as measured, which either supports or falsifies CLM-011; the prompt-completion count is expected to be 0 from the static reading (CLM-010).
- *Common Failure*: Trusting the dataset's `role` field or a framework flag without decoding the label tensor.
- *Diagnostic Hint*: `tokenizer.decode(input_ids[labels != -100])` for one sample before any training run, and `(labels == image_token_id).sum()`.
- *Concept to Revisit*: Assistant mask; averaging rule.

**Learning Outcome:** Decode and justify a loss mask, compute supervised-token share per sample and per batch, and choose the averaging rule deliberately.

*(Effort: 60m instruction, 30m practice)*

### Lesson 6.6 — Silent Failures: Zeroed Samples, Truncated Answers, and Loss That Lies

**Engineering Question:** How can a multimodal SFT run keep training while some or all samples teach nothing, and how do you detect each case from tensors instead of from the loss curve?

**Concepts & Definitions:**
- **Silent zeroing guard:** in LLaVA's `preprocess_v1` (and `preprocess_llama_2`), `if cur_len != total_len:` sets `target[:] = IGNORE_INDEX` and prints `WARNING: tokenization mismatch: {cur_len} vs. {total_len}. (ignored)`. The guard runs only `if cur_len < tokenizer.model_max_length` (**O**, CLM-004).
- **Reported symptom:** LLaVA issues report loss 0 from this mismatch, for example "tokenization mismatch: 1 vs. 165 (ignored) caused the loss to be 0" (#779), Qwen2 and Llama 3.1 backends with loss 0 (#1153, #1710). These are user reports; a commenter on #1153 traced theirs to a null `bos_token` and tokenizer rules (**O**, CLM-027).
- **Second cause of loss 0:** issues #1231 and #1621 report loss 0 or NaN tied to DeepSpeed configuration; a commenter reports `overlap_comm: false` fixed it, unconfirmed (**O**, CLM-027).
- **Loss falls without seeing:** Ge et al. report that text loss can fall without any use of the image, and propose measuring visual information gain (author-reported) (**O**, CLM-025).

**Mechanism Explanation:**
- The guard compares two lengths: the count of tokens the function expects to mask, computed round by round from the template, and the real tokenized length. A tokenizer whose BOS handling or separator tokenization differs from what the template code assumes makes them differ. The sample is then fully masked, and training continues.
- If every sample is zeroed, every label in the batch is `-100`. A mean over zero labelled tokens is $0/0$; frameworks report it as 0 or NaN depending on the reduction. LAB D records which one your stack prints.
- Truncation is a second path to zero. Text-only length passes the guard (`cur_len < model_max_length`), then post-splice truncation removes the answer (**O**, CLM-006): no warning is printed.
- A healthy-looking loss is not proof that the image is used. Captions and answers are partly predictable from text priors, so loss can fall while the visual pathway contributes nothing (**O**, CLM-025). Measure the loss gap between true, shuffled and blank images.
- Two causes, same symptom: the issues show loss 0 can come from masking or from distributed-training configuration. Decode labels before you touch DeepSpeed.

**Code trace (LLaVA @ `c121f04`, `llava/train/train.py`, `preprocess_v1` ~l.487, static):**

```text
if cur_len < tokenizer.model_max_length:
    if cur_len != total_len:
        target[:] = IGNORE_INDEX
        print(f"WARNING: tokenization mismatch: {cur_len} vs. {total_len}." f" (ignored)")
```
- What to observe: the outcome is a `print`, not an exception, and the check is skipped for samples at or above `model_max_length`, which are exactly the samples that post-splice truncation later cuts (**O**, CLM-004, CLM-006).

**Quantitative Model / Derivation:**

$$
\bar{\ell}_{\text{batch}} = \frac{\sum_b \sum_i m_{b,i}\,\ell_{b,i}}{\sum_b \sum_i m_{b,i}}, \qquad z = \frac{\#\{b : \sum_i m_{b,i} = 0\}}{B}, \qquad \Delta_{\text{vis}} = \bar{\ell}_{\text{shuffled}} - \bar{\ell}_{\text{true}}
$$

where:
- $z$ is the zeroed-sample rate; the effective batch is $(1 - z)B$ samples;
- $\Delta_{\text{vis}}$ is the loss gap when each image is replaced by another sample's image (or a blank) at fixed text and labels; $\Delta_{\text{vis}} \approx 0$ means the image is not being used.

Step by step:
1. Log $\sum_i m_{b,i}$ for every sample, not only the mean loss.
2. Compute $z$ per step and over the epoch.
3. Every $k$ steps, run a fixed probe batch with true, shuffled and blank images; log $\Delta_{\text{vis}}$.
4. Alert on $z > 0$ and on $\Delta_{\text{vis}}$ that does not grow.

**Break cases:**
- A backbone swap (new LLM, new tokenizer) without updating the template code: $z$ jumps from 0 to near 1; loss reads 0.
- Multi-image samples near `model_max_length`: answers truncated after the guard has already passed.
- Warnings printed per sample on rank 0 only, then filtered by the log aggregator: the guard fires and nobody sees it.
- A drop in loss after a template change that *adds* labels on prompts or placeholders: the loss is lower because the targets are easier, not because the model is better.

**Worked Example (synthetic batch of 8):** 3 samples hit the tokenization mismatch, 1 is truncated past its answer.
- $z = 4/8 = 0.5$; effective batch 4 of 8.
- Remaining supervised tokens: 60 + 60 + 2 + 2 = 124; the logged mean loss averages over those 124 only and looks normal.
- If all 8 were zeroed, the denominator is 0 and the logged value is 0 or NaN.
- Probe: $\bar{\ell}_{\text{true}} = 1.90$, $\bar{\ell}_{\text{shuffled}} = 1.94$: $\Delta_{\text{vis}} = 0.04$ nats, suspiciously small after a full stage (synthetic numbers) (**D**, CLM-029).

**Knowledge Check:** Why can the zeroing guard and post-splice truncation both produce samples with no labels, yet only one of them prints a warning? Why does a falling loss not show the model uses the image?

**Guided Practice:** (a) A run has $z = 0.25$ for its whole stage 2 of 5,196 steps. How many optimizer steps' worth of samples taught nothing? (b) In the LLaVA repo, force the mismatch by changing the tokenizer's BOS behaviour; count warnings, $z$, and the logged loss for 50 steps.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) $0.25 \cdot 5196 = 1{,}299$ steps' worth.
  - (b) A log showing the warning count equal to zeroed samples, $z$ per step, and the loss value printed when $z = 1$.
- *Common Failure*: Fixing DeepSpeed settings before decoding labels.
- *Diagnostic Hint*: Make the collator raise, not print, when a sample has zero supervised tokens.
- *Concept to Revisit*: Zeroing guard; visual information gain.

**Learning Outcome:** Detect zeroed and truncated samples from label counts, distinguish masking from system causes of loss 0, and measure whether training uses the image.

*(Effort: 60m instruction, 30m practice)*

### Lesson 6.7 — Unfreezing, the LoRA Middle Path, and the Checkpoint Contract

**Engineering Question:** When should the vision encoder or the LLM be unfrozen, at what learning rate, with what fallback, and what must each stage's checkpoint contain?

**Concepts & Definitions:**
- **Unfreezing helps (Cambrian-1):** "unfreezing ... benefits performance across all benchmarks except for a marginal change in knowledge benchmarks", with vision LR 1e-5 against instruction-tuning LR 2e-5 (author-reported) (**O**, CLM-015).
- **Unfreezing diverges (Idefics2):** unfreezing all parameters "would yield loss divergences"; LoRA stabilised training and gained 12.9 points (autoregressive) and 0.6 (cross-attention) (author-reported) (**O**, CLM-016).
- **Resolution dependence (MM1):** frozen encoder better at low resolution (+2.2), unfrozen better at 1344 px (+2.9); MM1 SFT unfreezes encoder and LLM at peak LR 1e-5, 10k steps, batch 256, sequence 2048 (author-reported) (**O**, CLM-017).
- **Slow warm-up (PaliGemma):** "do not freeze the image encoder", using a slow linear warm-up for it (**O**, CLM-018).
- **Lower encoder LR:** LLaVA-OneVision uses a vision-encoder LR 5× smaller than the LLM's (**O**, CLM-019).
- **Frozen LLM is poor (NVLM):** freezing the decoder-only LLM during SFT gives poor vision-language results; with cross-attention the drop is moderate (**O**, CLM-020).
- **Checkpoint contract:** LLaVA's `_save_checkpoint` saves only keys matching `mm_projector` / `vision_resampler` to `mm_projector.bin` when `tune_mm_mlp_adapter` is set, and the normal HF checkpoint otherwise; `create_optimizer` supports a separate `mm_projector_lr` group (**O**, CLM-007).

**Mechanism Explanation:**
- The encoder was trained contrastively (Vision-Language Module 03). Large early updates driven by an LLM loss can move its features faster than the projector and LLM can follow, which is the stated reason for low LRs and warm-ups.
- Evidence points both ways because the conditions differ: resolution (MM1), architecture (Idefics2's gain from LoRA is large for autoregressive and small for cross-attention), and LR (Cambrian-1's 1e-5).
- Order is a choice too: Qwen2.5-VL trains only the ViT first, then all parameters (**O**, CLM-021).
- LoRA is the middle path: trainable capacity in the frozen backbone at near-frozen memory (Lesson 6.2). Tang et al. also use projector + LoRA with a frozen encoder (**O**, CLM-023).
- Instruction tuning can also degrade pretrained *visual* knowledge, not only text skills (author-reported) (**O**, CLM-026). Forgetting and its measurement belong to Vision-Language Module 07.
- Per-group LRs are the mechanism. nanoVLM keeps three groups (`lr_mp = 0.00512`, `lr_vision_backbone = 5e-5`, `lr_language_backbone = 5e-5`) and sets `requires_grad = False` for any group whose LR is 0 (**O**, CLM-012).
- Checkpoints differ by stage. LLaVA issue #1373 reports "projector not saved in the finetuning stage" with `finetune_lora.sh` (user report) (**O**, CLM-007). A stage that resumes from a checkpoint without the projector restarts it from random.

**Code trace (nanoVLM @ `4e0c096` and LLaVA @ `c121f04`, static):**

```text
# nanoVLM models/config.py TrainConfig
lr_mp = 0.00512; lr_vision_backbone = 5e-5; lr_language_backbone = 5e-5
# nanoVLM train.py l.308-325: one param group per component; LR 0  ->  p.requires_grad = False
# nanoVLM train.py l.251:     warmup_steps = max_steps * 0.03

# LLaVA llava/train/llava_trainer.py  _save_checkpoint  l.230
if <tune_mm_mlp_adapter>:  save keys matching ['mm_projector', 'vision_resampler'] -> mm_projector.bin
else:                      normal HF checkpoint
```
- What to observe: the trainable set and the saved set are decided in different files. Assert both on every stage boundary (**O**, CLM-007, CLM-012).

**Quantitative Model / Derivation:**

$$
\eta_V = \frac{\eta_L}{\rho}, \qquad \eta_V(t) = \eta_V \cdot \min\!\Big(1, \frac{t}{t_w}\Big), \qquad M_{\text{unfrozen}} - M_{\text{LLM-only}} = 14\,P_V \ \text{bytes}
$$

where:
- $\eta_L, \eta_V$ are LLM and encoder peak LRs; $\rho$ the LR ratio (5 in LLaVA-OneVision; 2 in Cambrian-1's 2e-5 vs 1e-5);
- $t_w$ is the encoder's warm-up length in steps (a linear warm-up, as in PaliGemma's description);
- $P_V$ is encoder parameters; unfreezing moves them from 2 to 16 bytes each (**D**, CLM-028).

Step by step:
1. Decide per component: frozen, LoRA, or full.
2. For full, set its LR as a ratio of the LLM's and give it a warm-up.
3. Add the memory delta $14 P_V$ and the compute change (the encoder backward is now paid).
4. Write which file holds which parameters after the stage, and assert it on load.

**Break cases:**
- Encoder unfrozen at the LLM's LR from step 0 with a random projector: two noisy sources at once (**H**, CLM-032).
- A LoRA stage saved without merging, and a loader that expects merged weights: the adapter is silently dropped.
- Resume from `mm_projector.bin` into a stage that expects a full checkpoint, or the reverse.
- Comparing frozen and unfrozen at one resolution and generalising: MM1's sign flips with resolution (**O**, CLM-017).

**Worked Example (adding the encoder to stage 2, 7B, illustrative):**
- Encoder $P_V = 0.3$B: memory delta $14 \cdot 0.3\text{e}9 = 4.2$ GB; total ≈ 117.14 GB versus 112.94 GB (**D**, CLM-028).
- LRs: LLM 2e-5; Cambrian-1-like vision 1e-5 ($\rho = 2$); LLaVA-OneVision-like $\rho = 5$ gives 4e-6.
- Warm-up 3% of 5,196 steps ≈ 156 steps; a slower encoder warm-up at 10% ≈ 520 steps (assumed).
- nanoVLM ratio: $0.00512 / 5\text{e-}5 = 102.4$ between projector and backbones.

**Knowledge Check:** Give the three conditions under which the published evidence on unfreezing disagrees. What must be true of a stage-2 checkpoint for a stage-3 run to start correctly?

**Guided Practice:** (a) For a 0.09B encoder with LLM LR 5e-5 and $\rho = 5$, give $\eta_V$ and the memory delta. (b) At the LLaVA pinned commit, read `_save_checkpoint` and list, for pretrain, full finetune and LoRA finetune, which keys end up in which file; then load each into the next stage and assert the projector weights are not at initialisation.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) $\eta_V = 1\text{e-}5$; delta $14 \cdot 0.09\text{e}9 = 1.26$ GB.
  - (b) A table (stage → file → keys) and an assertion comparing projector weight norms before and after load.
- *Common Failure*: Unfreezing the encoder because "it helps" without stating resolution, LR ratio and warm-up.
- *Diagnostic Hint*: Log per-group gradient norms; an encoder gradient norm far above the LLM's early in training is the divergence warning.
- *Concept to Revisit*: Per-group LR; checkpoint contract.

**Learning Outcome:** Choose frozen, LoRA or full updates per component with an LR ratio and warm-up, justify the choice against conflicting evidence, and assert checkpoint contents per stage.

*(Effort: 60m instruction, 30m practice)*

## 05 Literature & Production Source Map

**REFERENCE / BASELINE**
- [Visual Instruction Tuning](https://arxiv.org/abs/2304.08485) — Liu et al., NeurIPS 2023. Reading pointers: §4.2 and Table 2 (input format, loss on answers and stop), the two-stage procedure, App. C hyperparameters (**O**, CLM-001).
- [Improved Baselines with Visual Instruction Tuning](https://arxiv.org/abs/2310.03744) — Liu et al., CVPR 2024. Reading pointers: §3, Table 3 and 7, App. A.2–A.3 and Table 9 (**O**, CLM-002). §3.3 reports ~6 h + ~20 h on 8× A100 (**O**, CLM-033).
- haotian-liu/LLaVA reference implementation (see trace below) (**O**, CLM-004, CLM-005, CLM-006, CLM-007).

**CURRENT DEFAULT** (the module's recommended baseline, derived from CLM-001, CLM-010, CLM-015, CLM-019 and CLM-021; not a survey of industry adoption): a pinned chat template identical at training and inference; processor-side placeholder expansion with a count assertion; loss on assistant tokens including end-of-turn, never on image placeholders or padding, verified by decoding; a short projector-alignment stage *and* a budget-matched single-stage arm, since the evidence is contested (Lesson 6.3); LLM trained in SFT; encoder frozen at low resolution and unfrozen with a lower LR ratio and warm-up when resolution or OCR demands it; per-group LRs; a checkpoint manifest per stage. 2025–2026 work changes this default in two places: Qwen3-VL keeps a merger-only S0 (**O**, CLM-021) and Gröger et al. report most alignment gains from 10–20% of the data (**O**, CLM-024), so the alignment stage can be short.

**WORKLOAD-DEPENDENT:**
- one-stage versus two-stage: [Prismatic VLMs](https://arxiv.org/abs/2402.07865) (ICML 2024) against [Cambrian-1](https://arxiv.org/abs/2406.16860) (NeurIPS 2024) (**O**, CLM-014, CLM-015);
- encoder unfreezing by resolution and architecture: [MM1](https://arxiv.org/abs/2403.09611) (ECCV 2024) (**O**, CLM-017), [What matters when building vision-language models?](https://arxiv.org/abs/2405.02246) (NeurIPS 2024) (**O**, CLM-016), [PaliGemma](https://arxiv.org/abs/2407.07726) (**O**, CLM-018);
- frozen versus trained LLM by fusion type: [NVLM](https://arxiv.org/abs/2409.11402) (**O**, CLM-020);
- stage order and data-stage curriculum: [LLaVA-OneVision](https://arxiv.org/abs/2408.03326) (TMLR) (**O**, CLM-019); [Qwen2.5-VL](https://arxiv.org/abs/2502.13923) encoder-first (**O**, CLM-021);
- per-token versus per-sample loss averaging and prefix-LM loss placement (Lesson 6.5).

**FRONTIER / NEWER WORK** (author-reported; none replaces a measured ablation on your model):
- [Should VLMs be Pre-trained with Image Data?](https://arxiv.org/abs/2503.07603) — Keh et al. (2025), ICLR 2025 per arXiv metadata: visual tokens 80% of the way through pretraining (**O**, CLM-022).
- [InternVL3](https://arxiv.org/abs/2504.10479) — Zhu et al. (2025), tech report: native multimodal pretraining comparable to MLP warm-up; loss on text tokens only (**O**, CLM-022).
- [LLaVA-OneVision-1.5](https://arxiv.org/abs/2509.23661) — An et al. (2025): three-stage recipe with a knowledge stage (**O**, CLM-019).
- [Qwen3-VL Technical Report](https://arxiv.org/abs/2511.21631) — Bai et al. (2025): merger-only S0, then all parameters (**O**, CLM-021).
- [Data Organization Matters in Multimodal Instruction Tuning](https://arxiv.org/abs/2603.27744) — Tang et al. (2026): stage order changes outcomes; small-scale (**O**, CLM-023).
- [Rethinking Projector Training in Multimodal LLMs](https://arxiv.org/abs/2610.18598) — Gröger et al. (2026), NeurIPS 2026 per arXiv comment: 10–20% alignment data, PORTAL, OCR gap (**O**, CLM-024).
- [What Does the Visual Encoder Buy?](https://arxiv.org/abs/2611.26917) — Ge et al. (2026), abstract only: loss can fall without using the image (**O**, CLM-025).
- [Mitigating Visual Knowledge Forgetting in MLLM Instruction-tuning via Modality-decoupled Gradient Descent](https://arxiv.org/abs/2502.11740) — Wu et al. (2025), Findings of EMNLP 2025, abstract only; forgetting belongs to Vision-Language Module 07 (**O**, CLM-026).
- Venues come from arXiv metadata or comments where marked, or from proceedings records (CLM-033). No peer-reviewed venue was found for PaliGemma, NVLM, Qwen2.5-VL, LLaVA-OneVision-1.5, Qwen3-VL, 2603.27744 and 2611.26917; they are cited as arXiv preprints or technical reports (TODO_VERIFY, CLM-003).

**LEGACY / INSUFFICIENT:**
- "stage 1 is required" or "stage 1 is unnecessary" stated without an ablation on your setup;
- framework label defaults trusted without decoding (`assistant_only_loss` off by default) (**O**, CLM-010);
- loss curves offered as evidence that the model uses images;
- `print` warnings as the only signal of fully masked samples;
- encoder unfrozen at the LLM LR with no warm-up;
- per-device batch sizes copied without device count and gradient accumulation.

**PRODUCTION SOURCE TRACE**

| Repository @ commit | File | Symbol | What to observe |
|---|---|---|---|
| haotian-liu/LLaVA @ `c121f0432da27facab705978f83c4ada465e46fd` | `llava/constants.py`; `llava/train/train.py` | `IGNORE_INDEX`, `IMAGE_TOKEN_INDEX`; `preprocess_v1` (l.414, guard ~l.487) | `-100` / `-200`; mismatch → `target[:] = IGNORE_INDEX` (**O**, CLM-004) |
| same | `llava/train/train.py`; `scripts/v1_5/pretrain.sh`, `finetune.sh` | `tune_mm_mlp_adapter` branch (l.927) | stage-1 freeze; LR 1e-3 vs 2e-5; template `plain` vs `v1` (**O**, CLM-005) |
| same | `llava/model/llava_arch.py` | `prepare_inputs_labels_for_multimodal` (l.145; truncation l.276–277) | image labels `IGNORE_INDEX`; truncation after splice (**O**, CLM-006) |
| same | `llava/train/llava_trainer.py` | `_save_checkpoint` (l.230), `create_optimizer` (l.150) | `mm_projector.bin` vs full checkpoint; `mm_projector_lr` (**O**, CLM-007) |
| huggingface/transformers @ `0012fdd57534259b2415c32ae0b7430bdf6bc4ea` | `src/transformers/models/llava/modeling_llava.py` | placeholder mask (l.178–190), `masked_scatter` (l.236), forward (l.343–346) | count-mismatch error; labels passed to loss unmasked (**O**, CLM-008) |
| same | `.../llava/processing_llava.py`; `src/transformers/processing_utils.py` | `replace_image_token` (l.63–69); `return_assistant_tokens_mask` (l.543–546) | placeholder count formula; `{% generation %}` requirement (**O**, CLM-009) |
| huggingface/trl @ `0c20001ed88dc3d83b67143c3b5acd8766b1c2fb` | `trl/trainer/sft_trainer.py` | `DataCollatorForVisionLanguageModeling` (l.274; labels l.445–448; default l.364); truncation l.521–524, l.866–871 | labels = `input_ids` clone, padding `-100`; assistant mask optional for `messages`; prompt masked by default for prompt-completion (l.563–566, l.1122–1123) (**O**, CLM-010) |
| huggingface/nanoVLM @ `4e0c0961846135c2217f95e54cb4c2d66eb55e42` | `models/config.py`; `train.py`; `data/collators.py` | `TrainConfig`; param groups (l.308–325); `_pad_batch` | per-group LRs; LR 0 → frozen; label padding differs by collator (**O**, CLM-012) |
| TRI-ML/prismatic-vlms @ `874c5bbff52b248294a3ab97006491a7faa698e6` | `prismatic/conf/models.py` | `LLaVa_v15_Reproduction_7B`, `Exp_7B_One_Stage` | align/finetune LR, batch, weight decay (**O**, CLM-013) |

Scope statement: all traces are static readings at the listed commits; line numbers drift. Whether the TRL collator plus HF LLaVA loss trains on placeholder positions at runtime for conversational data is the hypothesis CLM-011 (**H**, CLM-011), tested in LAB B.

### LAYER 2: ENGINEERING PRACTICE LAYER

## 06 Engineering Labs

All labs follow `PREDICT → BUILD → MEASURE → EXPLAIN → BREAK → IMPROVE → FALSIFY`.

### LAB A — Stage Plan and Cost Ledger

- **Objective:** write a three-stage plan for a small VLM (nanoVLM or a ≤1B LLM + small encoder), predict trainable parameters, weight-and-optimizer memory and per-token FLOPs, and measure them.
- **Pre-Registered Hypothesis:** measured peak memory exceeds the byte model by an activation term that grows linearly with batch × sequence length; per-step time for projector-only is about two-thirds of full LLM training at equal tokens (**D**, CLM-028).
- **Independent Variables:** trainable set (projector; projector + LoRA; projector + LLM; all), batch size, sequence length, gradient checkpointing.
- **Dependent Variables:** trainable parameter count per component, peak memory after one optimizer step, step time, tokens per second.
- **Break & Falsify:** leave a "frozen" group at LR 0 with `requires_grad=True`; omit the projector load between stages; check that the ledger detects both.
- **Alignment:** Lessons 6.1 and 6.2.
- **Effort Estimate:** 3h.

### LAB B — Token Contract Audit: Template, Placeholders, Labels

- **Objective:** for one dataset, decode every position's role (image, prompt, answer, end-of-turn, padding) and label under the LLaVA repo, HF processor + TRL collator, and nanoVLM.
- **Pre-Registered Hypothesis:** with TRL's VLM collator at the pinned commit, a conversational (`messages`) dataset and `assistant_only_loss=False`, image-placeholder positions carry non-`-100` labels, about 576 per 336 px image (**H**, CLM-011); with `assistant_only_loss=True` and a `{% generation %}` template only assistant tokens do; the same samples in prompt-completion form under default `SFTConfig` have 0 placeholder labels (static prediction from **O**, CLM-010).
- **Independent Variables:** codebase, dataset format (conversational, prompt-completion), `assistant_only_loss`, chat template (with and without generation markers), image resolution.
- **Dependent Variables:** per-sample $n_{\text{img}}$, $n_{\text{prompt}}$, $n_{\text{ans}}$, $s$, count of `labels == image_token_id`, decoded supervised text.
- **Break & Falsify:** CLM-011 is falsified if the placeholder-label count is 0 for conversational data under the default flags at the pinned commits; record which component masked them. A non-zero count in prompt-completion form would contradict the static reading of CLM-010; report it. Also change resolution without changing the model's feature strategy and record the mismatch error.
- **Alignment:** Lessons 6.4 and 6.5.
- **Effort Estimate:** 3h.

### LAB C — One-Stage versus Two-Stage, Budget-Matched

- **Objective:** decide for one small model whether the projector-only stage pays for itself.
- **Pre-Registered Hypothesis:** at a fixed LLM LR of 2e-5, the one-stage arm shows larger early loss and gradient-norm spikes than the two-stage arm, but the budget-matched one-stage arm's final metrics fall within the seed spread of the two-stage arm (**H**, CLM-031).
- **Independent Variables:** arm (two-stage, one-stage, budget-matched one-stage), alignment data fraction (100%, 20%, 10%), seed (≥3).
- **Dependent Variables:** first-500-step loss and grad-norm maxima, total LLM FLOPs, a general VQA metric, an OCR-heavy slice, with per-seed spread.
- **Break & Falsify:** raise the LLM LR 10× in the one-stage arm only and record whether spikes and final gaps grow; report results against the pre-registration even if they contradict it.
- **Alignment:** Lesson 6.3.
- **Effort Estimate:** 4h.

### LAB D — Fault Injection: Zeroed Samples, Truncation, and the Visual Gap

- **Objective:** reproduce the silent failures of Lesson 6.6 and build detectors that fire on each.
- **Pre-Registered Hypothesis:** a tokenizer/template mismatch drives the zeroed-sample rate $z$ toward 1 while the logged loss reads 0 or NaN; multi-image overflow produces zero-label samples with no warning; a shuffled-image probe shows a positive $\Delta_{\text{vis}}$ that grows during stage 1 (predictions to measure, grounded in **O**, CLM-004, CLM-006, CLM-025).
- **Independent Variables:** tokenizer BOS setting, images per sample (1–4), `model_max_length`, probe image condition (true, shuffled, blank).
- **Dependent Variables:** warning count, $z$ per step, supervised tokens per sample, logged loss, $\Delta_{\text{vis}}$ over steps.
- **Break & Falsify:** set a DeepSpeed configuration reported in issue #1231 and show the loss symptom can arise with correct labels; your detector must separate the two causes.
- **Alignment:** Lesson 6.6.
- **Effort Estimate:** 3h.

### LAB E — Frozen, LoRA, or Unfrozen Encoder at Two Resolutions

- **Objective:** compare encoder frozen, encoder LoRA and encoder full at two resolutions, with a stated LR ratio and warm-up, and verify each stage's checkpoint contents.
- **Pre-Registered Hypothesis:** unfreezing at the LLM's LR without warm-up produces larger loss spikes than at a 5× lower LR with warm-up; unfreezing helps more on an OCR-heavy slice at the higher resolution than at the lower one (**H**, CLM-032).
- **Independent Variables:** encoder mode, LR ratio $\rho \in \{1, 2, 5\}$, warm-up length, resolution (low, high).
- **Dependent Variables:** loss and per-group grad-norm curves, general and OCR-slice metrics with seed spread, memory, checkpoint key lists.
- **Break & Falsify:** resume a stage from a projector-only file into a full-checkpoint loader (and the reverse) and record whether it fails loudly.
- **Alignment:** Lesson 6.7.
- **Effort Estimate:** 3h.

**Runnable arithmetic check (CPU, synthetic; not a quality experiment):**
```python
import math

# Lesson 6.1: steps, warm-up, LR ratios, stage shares
assert math.ceil(558_000 / 256) == 2180 and math.ceil(665_000 / 128) == 5196
assert round(0.03 * 2180) == 65 and round(0.03 * 5196) == 156
assert math.isclose(1e-3 / 2e-5, 50.0)
assert math.ceil(595_000 / 128) == 4649
assert math.ceil(158_000 / 32) == 4938 and 3 * 4938 == 14814
assert 32 * 1 * 8 == 256 and 16 * 1 * 8 == 128 and 32 * 4 == 128 and 16 * 4 == 64
assert round(20 / 5.5, 1) == 3.6 and round(1.5 * 665 / 558, 2) == 1.79
assert 67 + 1000 + 1000 + 100 == 2167 and round(100 * 67 / 2167, 1) == 3.1

# Lesson 6.2: projector, memory, FLOPs, LoRA
proj = 1024 * 4096 + 4096 + 4096 * 4096 + 4096
assert proj == 20_979_712
assert 2 + 2 + 4 + 4 + 4 == 16
stage1 = (2 * 7.3e9 + 16 * proj) / 1e9
stage2 = (2 * 0.3e9 + 16 * (7e9 + proj)) / 1e9
assert round(stage1, 2) == 14.94 and round(stage2, 2) == 112.94
assert round(stage2 / stage1, 2) == 7.56
lora = 32 * 4 * 16 * (4096 + 4096)
assert lora == 16_777_216
assert round((2 * 7.3e9 + 16 * (proj + lora)) / 1e9, 2) == 15.20
allfull = 16 * (7.3e9 + proj) / 1e9
assert round(allfull, 2) == 117.14
tokens1 = 558_000 * 640
assert tokens1 == 357_120_000
assert math.isclose(4 * 7e9 * tokens1, 1.0e19, rel_tol=0.01)
small_proj = 768 * 896 + 896 + 896 * 896 + 896
assert small_proj == 1_492_736
assert round((2 * 0.59e9 + 16 * small_proj) / 1e9, 2) == 1.20
assert round((2 * 0.09e9 + 16 * (0.5e9 + small_proj)) / 1e9, 2) == 8.20

# Lesson 6.3: consistency check and budget-matched arm
def ratio(f):
    return 4 * (1 - f) / (6 * f)
assert math.isclose(ratio(0.25), 2.0) and round(ratio(0.20), 2) == 2.67
extra_tokens = 4 * tokens1 / 6
assert round(extra_tokens / 800, -2) == 297_600 and round(extra_tokens / 800 / 665_000, 2) == 0.45

# Lesson 6.4: placeholder counts and truncation
assert (336 // 14) ** 2 == 576 and 576 + 1 - 1 == 576
assert 576 + 40 + 60 == 676 and 676 <= 2048
assert 27 ** 2 == 729 and 384 // 14 == 27
assert [(s // 14) ** 2 for s in (224, 448, 896)] == [256, 1024, 4096]
assert 4 * 576 == 2304 and 2304 - 2048 == 256
assert 2048 - 2 * 729 - 120 == 470

# Lesson 6.5: supervised share and averaging
assert round(100 * 60 / 676, 1) == 8.9 and round(100 * 2 / 618, 2) == 0.32
assert 676 + 618 == 1294 and round(100 * 62 / 1294, 1) == 4.8 and round(100 * 2 / 62, 1) == 3.2
assert round(100 * 576 / 676, 1) == 85.2
sup = [60, 2, 200]
assert sum(sup) == 262
assert [round(100 * x / 262, 2) for x in sup] == [22.9, 0.76, 76.34]

# Lesson 6.6: zeroed samples and visual gap
assert 4 / 8 == 0.5 and 60 + 60 + 2 + 2 == 124
assert math.isclose(1.94 - 1.90, 0.04)
assert round(0.25 * 5196) == 1299

# Lesson 6.7: unfreezing deltas and LR ratios
assert 16 - 2 == 14
assert math.isclose(14 * 0.3e9 / 1e9, 4.2) and math.isclose(112.94 + 4.2, 117.14)
assert math.isclose(2e-5 / 1e-5, 2.0) and math.isclose(2e-5 / 5, 4e-6)
assert round(0.10 * 5196) == 520
assert math.isclose(0.00512 / 5e-5, 102.4)
assert math.isclose(5e-5 / 5, 1e-5) and math.isclose(14 * 0.09e9 / 1e9, 1.26)
```

## 07 Break / Incident Scenarios

### Incident 06.1 — New Backbone, Healthy Loss, Blind Model

**Incident Symptoms:**
A team ports its LLaVA-style recipe to a newer LLM backbone and moves stage 2 from the LLaVA repository to TRL with the HF processor. Stage-2 loss starts lower than the old run and falls smoothly. The released checkpoint answers text questions well but describes images generically, ignores text in screenshots, and on multi-image document prompts never finishes an answer. A follow-up LoRA stage resumed from the stage-2 output gives the same results whatever image is attached. Logs show a few thousand `tokenization mismatch` warnings in the first run on the old stack, which nobody read.

**Diagnostic Protocol (Task):**
1. **Form Competing Hypotheses:** placeholder positions carrying labels under the default collator with conversational data (**H**, CLM-011); `assistant_only_loss` off, so prompts carry loss; zeroed samples from template/tokenizer mismatch (**O**, CLM-004, CLM-027); post-splice or `max_length` truncation cutting answers and end-of-turn on multi-image samples (**O**, CLM-006, CLM-010); projector not loaded or not saved between stages (**O**, CLM-007); loss falling from text priors without visual use (**O**, CLM-025); encoder frozen at a resolution too low for screenshots (**O**, CLM-017); data-mixture change (Vision-Language Module 07).
2. **Identify Missing Evidence:** template versions per stage, decoded labels for a sample of each source in both stacks, $z$ per step, supervised tokens per sample, sequence lengths versus `max_length`, checkpoint key lists and projector weight norms per stage, $\Delta_{\text{vis}}$ on a probe batch.
3. **Design Discriminating Measurements:** count `labels == image_token_id` and decoded supervised text per sample; recompute stage-2 loss with a corrected mask on a fixed batch (a lower loss under the buggy mask is the signature of easy targets); count samples with zero supervised tokens after truncation; compare projector weights in the LoRA stage against their stage-1 values; run the true/shuffled/blank probe on each checkpoint.
4. **Rank Explanations:** rank by which measurement first differs from the old release; mask and checkpoint bugs are checked before recipe choices such as unfreezing.
5. **Intervene:** enable assistant-only loss with a `{% generation %}` template and mask placeholders explicitly; make zero-supervised samples raise; raise `max_length` or drop overflow samples; assert projector keys at every load; then, only if the probe gap is still small, test encoder unfreezing at a higher resolution with a lower LR ratio.
6. **Remeasure:** $z$, placeholder-label count, supervised-token share by source, $\Delta_{\text{vis}}$, a screenshot/OCR slice and a general VQA metric with seed spread, end-of-turn rate on multi-image prompts, all against the previous release.

### LAYER 3: MASTERY / ASSESSMENT LAYER

## 08 Mastery Assessment

### Enterprise Transfer Problem — Screenshot Understanding for an Internal Support Assistant

A company has a 7B text assistant used by support staff and wants it to read product screenshots and error dialogs. Budget: one 8-GPU node for two weeks. Text quality must not regress beyond a declared margin (measured per Vision-Language Module 07). Screenshots contain small text.

**Required Deliverables:**
1. a stage plan (trainable sets, LRs, LR ratios, warm-ups, templates, data per stage) traced to flags in the chosen codebase;
2. a cost ledger per stage: parameters, weight-and-optimizer memory, per-token FLOPs, predicted and measured peak memory;
3. a decision on the projector-only stage with both sides' evidence and a budget-matched ablation result;
4. a placeholder-count and truncation analysis for single- and multi-image samples at the chosen resolution;
5. a decoded label audit per data source with supervised-token share and the averaging rule chosen;
6. detectors for zeroed samples, truncated answers and a small visual gap, with their alert thresholds;
7. an encoder/LLM unfreezing decision with resolution-sliced evidence;
8. a checkpoint manifest per stage and a load-time assertion;
9. an incident diagnosis that separates plan, contract, signal and capability loss.

## 09 Required Evidence & Rubric

### Required Artifact: Training Stage Card

Submit the stage plan, cost ledger, ablation pre-registration and results, label audit, detector logs, checkpoint manifests, pinned source trace and the Incident 06.1 diagnosis.

### Rubric Dimensions

- **Mechanism:** *Insufficient* says "fine-tune on image data". *Competent* states trainable sets and which tokens carry loss. *Strong* predicts how each flag changes memory, compute and labels before running.
- **Mathematics:** *Insufficient* quotes recipe sizes. *Competent* computes parameters, bytes, FLOPs and supervised shares. *Strong* reconciles predictions with measured memory and step time and states every dropped term.
- **Evidence:** *Insufficient* cites one paper on staging. *Competent* cites both sides. *Strong* runs a budget-matched, multi-seed ablation and decides by a pre-registered rule.
- **Implementation:** *Insufficient* trusts framework defaults. *Competent* decodes labels. *Strong* asserts placeholder counts, zero-supervised samples and checkpoint keys in code.
- **Operations:** *Insufficient* reads the loss curve. *Competent* logs $z$ and supervised tokens. *Strong* tracks $\Delta_{\text{vis}}$ and separates masking from system causes of loss 0.

## 10 Capability Traceability Matrix

| Capability | Taught | Practiced | Assessed | Evidence (artifact reviewers open) |
|---|---|---|---|---|
| Stage plan as trainable sets and flags | 6.1 | 6.1 Guided Practice (a) LLaVA steps, (b) flag diff; LAB A | Mastery deliverable 1 | Flag diff and per-component trainable counts |
| Stage cost accounting | 6.2 | 6.2 Guided Practice (a) small model, (b) LR-0 groups; LAB A | Mastery deliverable 2 | LAB A predicted vs measured memory and step-time ledger |
| Contested projector-only stage | 6.3 | 6.3 Guided Practice (a) token ratio, (b) pre-registration; LAB C | Mastery deliverable 3 | LAB C three-arm, multi-seed results against pre-registration |
| Placeholder expansion and truncation | 6.4 | 6.4 Guided Practice (a) answer budget, (b) mismatch error; LAB B | Mastery deliverable 4; Incident 06.1 step 3 | Placeholder counts and overflow table |
| Loss masks and supervised share | 6.5 | 6.5 Guided Practice (a) averaging, (b) TRL audit; LAB B | Mastery deliverable 5; Incident 06.1 steps 1–3 | Decoded label audit and CLM-011 measurement |
| Silent failure detection | 6.6 | 6.6 Guided Practice (a) wasted steps, (b) forced mismatch; LAB D | Mastery deliverable 6; Incident 06.1 steps 2–6 | $z$, warning counts and $\Delta_{\text{vis}}$ logs |
| Unfreezing and checkpoint contract | 6.7 | 6.7 Guided Practice (a) LR and memory, (b) checkpoint keys; LAB E | Mastery deliverables 7–8 | Resolution-sliced unfreeze results and checkpoint manifest |
| Pinned source trace | 6.1, 6.4–6.7; §05 Production Source Trace | LABs A, B, D, E source reading | Mastery deliverables 1, 5, 8 | Trace of LLaVA preprocess/splice/save, HF processor/model, TRL collator, nanoVLM groups at pinned commits |

## 11 Exit Criteria & Module Wrap-Up

### Exit Criteria

A learner passes when they can state a staged recipe as trainable sets and flags, predict each stage's memory and compute, defend a decision on the projector-only stage with evidence from both sides and a budget-matched ablation, compute placeholder counts and truncation, decode and justify every label in a sample, detect zeroed and truncated samples and an unused image pathway, and choose and checkpoint an unfreezing scheme with stated LR ratios and warm-ups.

### Module Wrap-Up (Final Mental Model Reconstruction)

Multimodal instruction tuning is two ledgers kept in step: which parameters move (and what that costs), and which positions teach (and whether they teach anything). Both ledgers can be wrong while the loss curve looks fine. Decode the labels, count the parameters, probe with shuffled images, assert the checkpoint, and only then argue about recipes.

### Cost & Telemetry Hook

- [Lesson 22.1](../../advanced-ai-engineering/22-ai-economics/README.md): cost per stage from the $4N$/$6N$ token model plus encoder forward, and the compute wasted by the zeroed-sample rate $z$.
- [Lesson 23.1](../../advanced-ai-engineering/23-observability-reliability/README.md) and [Lesson 23.4](../../advanced-ai-engineering/23-observability-reliability/README.md): log template version, trainable set and LR per group, supervised tokens per sample, $z$, placeholder-label count, truncation count, $\Delta_{\text{vis}}$ and checkpoint key manifest with every stage; alert on $z > 0$, not on loss alone.

## 12 Competency Targets

```yaml
competency:
  sfia: 5
  bloom: Evaluate -> Create
  solo: Relational -> Extended Abstract
  dreyfus: Competent
```
