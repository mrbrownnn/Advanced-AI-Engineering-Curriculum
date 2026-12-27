# Speech Module 09 — Neural Vocoders

## 00 Why This Module Exists

A neural vocoder turns acoustic frames (almost always a log-mel spectrogram) into a waveform. In a two-stage TTS system it is the last network before the loudspeaker.
- The acoustic model decides *what* is said, in which voice, with which rhythm.
- The vocoder decides whether it sounds like a recording or like a buzzing, metallic copy.

The vocoder is also where the most common silent failure in TTS lives: **the mel contract**. A vocoder was trained on one exact definition of "mel spectrogram". Feed it mels made a different way and it still produces audio, just worse.
- No exception is raised.
- No shape check fails: 80 bands are 80 bands.
- The error shows up only as timbre, pitch, or high-frequency damage that a listener notices and a unit test does not.

```mermaid
flowchart LR
    T["text"] --> AM["acoustic model<br/>(Speech Module 08)"] --> M["log-mel frames<br/>(the contract)"] --> V["vocoder<br/>(this module)"] --> W["waveform"]
```
- Legend: log-mel: logarithm of mel-filtered STFT magnitude, one vector per hop.

This module teaches one knowledge type in depth: **mel-to-waveform generation and its interface contract**. It covers:
- the frame and sample accounting that ties hop, padding and upsampling together;
- the autoregressive baseline (WaveNet) and why it was replaced for serving;
- the GAN family (HiFi-GAN, BigVGAN): generator arithmetic, discriminators, and loss weights traced to pinned code;
- the Fourier-head family (Vocos): magnitude and phase per STFT bin plus an inverse STFT;
- the mel contract mismatch between HiFi-GAN, BigVGAN v2 and Vocos, computed number by number;
- real-time factor, streaming delay, and fine-tuning on predicted mels.

Scope boundaries:
- STFT, windows and mel filterbank construction from first principles belong to Speech Module 02. This module uses them and lists only the fields a vocoder depends on.
- Codec decoders that turn RVQ tokens into audio (EnCodec, DAC, Mimi) belong to Speech Module 04.
- The acoustic models that produce the mel (Tacotron 2, FastSpeech 2, VITS, flow matching) belong to Speech Module 08.
- Codec-language-model TTS and cloning belong to Speech Module 10.
- Chunked streaming systems, jitter buffers and capacity belong to Speech Module 11.
- MOS/MUSHRA protocol, UTMOS and confidence intervals belong to Speech Module 12.

**Research cutoff:** 2026-11-29. The HiFi-GAN and WaveNet papers were read in full for the cited sections on 2026-11-30. HiFi-GAN, BigVGAN, Vocos, torchaudio and librosa source files were read at pinned commits on 2026-11-29/30. A 2026-12-01 verification pass read BigVGAN Tables 1-2, Vocos Tables 1, 2 and 6, the EffVOC abstract, the arXiv comment fields that state venues, librosa's mel-scale constants, and PyTorch's `stft` argument check at release tags. The remaining 2025-2026 frontier papers are cited at abstract level; every unread item is marked TODO_VERIFY.

**Module Orientation**

- **Engineering problem:** produce a waveform from acoustic frames with the quality the vocoder was trained for, at a known latency, without a silent contract mismatch.
- **What you will do:** account for every frame and sample;
  - derive the transposed-convolution length rule and the WaveNet receptive field;
  - trace HiFi-GAN's losses from the paper to the code, including where the feature-matching weight 2 actually lives;
  - compute how far a mismatched mel moves energy before you listen;
  - compare GAN and Fourier-head vocoders;
  - and measure RTF and first-audio delay correctly.
- **Environment:** Python 3.10+, PyTorch, torchaudio and a pinned librosa for extraction labs; a CPU is enough for LABs A, B and D; LABs C and E are COLAB-GPU optional. Record library versions, checkpoint names and every mel-contract field.
- **Evidence rule:** separate source observations (**O**), derivations (**D**), and hypotheses that need your own measurement (**H**). MOS and speed numbers from papers are author-reported and tied to their data and hardware.
- **If You Only Have One Week**: Lessons 9.1, 9.5 and 9.7. They cover the frame accounting, the mel contract mismatch, and latency. The architectures in 9.2-9.4 and 9.6 explain *why* the contract matters, but 9.5 is what prevents the incident.

## 01 Baseline Assumptions

- Speech Module 01: sample rate, Nyquist frequency ($f_s/2$), quantization, resampling.
- Speech Module 02: windowing, STFT with hop and $n_{\text{fft}}$, centered versus uncentered frames, mel filterbanks, log compression.
- Speech Module 08: what an acoustic model outputs and at which frame rate.
- Core [Module 05](../../advanced-ai-engineering/05-inference-optimization/README.md): sequential steps versus per-step cost.
- Core [Module 04](../../advanced-ai-engineering/04-serving-scheduling-capacity/README.md): latency distributions and capacity.
- Mathematical prerequisites: logarithms (natural and base 10), floor and ceiling, 1D convolution with stride and dilation, least-squares and L1 losses.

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
  instruction: 6.5h
  guided_practice: 3.5h
  labs: 17h
  assessment: 3h
  source_trace: 2h
  total: 32h
```

Lesson instruction totals 390m; guided practice totals 210m. LABs A-E total 17h. Source tracing covers HiFi-GAN, BigVGAN, Vocos, torchaudio and librosa at the pinned commits. Security is NOT_APPLICABLE here: consent, watermarking and cloning misuse are taught in Speech Module 10.

The learner must be able to write a mel contract, compute frame and sample counts, derive the upsampling and receptive-field arithmetic, trace a GAN vocoder's objective in source, quantify a mel mismatch numerically, choose between GAN and Fourier-head vocoders, and measure vocoder latency without confusing RTF with first-audio delay.

### LAYER 1: KNOWLEDGE / INSTRUCTIONAL LAYER

## 03 Knowledge Map

```mermaid
flowchart TD
    C["<b>Mel contract</b><br/>sr, n_fft, hop, win, padding, n_mels,<br/>fmin, fmax, scale, norm, power, log floor"]
    AR["<b>Autoregressive</b><br/>WaveNet: one step per sample"]
    GAN["<b>GAN, time domain</b><br/>HiFi-GAN, BigVGAN:<br/>transposed-conv upsampling"]
    FH["<b>Fourier head</b><br/>Vocos: magnitude + phase<br/>per bin, then iSTFT"]
    L["<b>Losses</b><br/>adversarial + feature matching + mel L1"]
    OUT["waveform + RTF + first-audio delay"]

    C --> AR
    C --> GAN
    C --> FH
    GAN --> L
    FH --> L
    AR --> OUT
    GAN --> OUT
    FH --> OUT
```
- Legend: sr: sample rate; hop: samples between frames; iSTFT: inverse short-time Fourier transform; RTF: real-time factor.

Keep three failure boundaries separate:

1. **Contract failure:** the mel was computed differently from the vocoder's training mel. The weights are fine; the input is wrong. Detected by diffing extractors, not by listening.
2. **Model failure:** the contract matches, but the vocoder is out of its training distribution (unseen speaker, singing, noisy predicted mels). Detected by paired listening and objective proxies per slice.
3. **System failure:** quality is fine offline, but streaming chunking, padding at chunk edges, warm-up, or hardware make it late or discontinuous. Detected by timing and boundary tests.

## 04 Lessons

### Lesson 9.1 — The Mel-to-Waveform Contract and Frame Accounting

**Engineering Question:**
Given a waveform length, a hop and a padding rule, how many mel frames exist, how many samples will the vocoder return, and which numbers must two systems agree on?

**Concepts & Definitions:**

- **Two-stage TTS:** an acoustic model predicts mel frames from text and a separately trained vocoder converts frames to waveform. Tacotron 2 established this split with a WaveNet vocoder (**O**, CLM-002).
- **Mel contract:** the complete definition of the vocoder's input. Twelve fields: sample rate $f_s$, $n_{\text{fft}}$, hop $h$, window length and type, padding rule, number of bands $n_{\text{mels}}$, $f_{\min}$, $f_{\max}$, mel scale (Slaney or HTK), filter normalization, magnitude or power, and log base plus floor.
- **Frame rate:** $f_s/h$ frames per second. Two systems with equal hop but different sample rates do not have interchangeable frames.
- **Padding rule:** how many samples are added before the first frame. HiFi-GAN reflect-pads $(n_{\text{fft}}-h)/2$ on each side and calls `torch.stft(center=False)` (**O**, CLM-007). A centered STFT pads $n_{\text{fft}}/2$ on each side.

At the pinned HiFi-GAN commit, V1 is 22,050 Hz, $n_{\text{fft}}=1024$, window 1024, hop 256, 80 bands, $f_{\min}=0$, $f_{\max}=8000$ (**O**, CLM-006).

$$
N_{\text{frames}} = 1 + \left\lfloor \frac{N + 2p - n_{\text{fft}}}{h} \right\rfloor,
\qquad
N_{\text{out}} = h \cdot N_{\text{frames}}
$$

where:

- $N$ is the number of waveform samples;
- $p$ is the padding added on *each* side before framing;
- $n_{\text{fft}}$ is the analysis window length in samples (here equal to the FFT size);
- $h$ is the hop in samples;
- $N_{\text{out}}$ is the number of samples a vocoder that emits exactly $h$ samples per frame returns.

*Step-by-step.*

1. After padding, the signal has $N + 2p$ samples.
2. The first window starts at sample 0 and needs $n_{\text{fft}}$ samples, so $N + 2p - n_{\text{fft}}$ samples remain for further starts.
3. Each further frame starts $h$ samples later; $\lfloor\cdot\rfloor$ counts how many complete further windows fit; add 1 for the first.
4. A vocoder whose upsampling product equals $h$ (Lesson 9.3) emits $h$ samples per frame, so $N_{\text{out}} = h N_{\text{frames}}$, which generally differs from $N$.

**Mechanism Explanation:**

The acoustic model never sees a waveform at inference. It must emit frames at exactly the vocoder's frame rate and with exactly the vocoder's frame values. Duration predictors, streaming chunkers, and lip-sync alignment all depend on $N_{\text{frames}}$ and $N_{\text{out}}$. An off-by-one frame is invisible in a single utterance and visible as drift in concatenated or streamed output.

**Break cases:**
- training mels computed with a centered STFT, inference mels with manual padding: one extra frame per utterance;
- 24 kHz acoustic model with a 22.05 kHz vocoder: same hop, different frame rate, wrong duration and pitch;
- trimming the vocoder output to $N$ in training but not at inference.

**Worked Example (10 s at 22,050 Hz):**

*Input.* $N = 220{,}500$, $n_{\text{fft}}=1024$, $h=256$.

*Steps.*
- HiFi-GAN manual padding: $p = (1024-256)/2 = 384$.
  - $N + 2p - n_{\text{fft}} = 220{,}500 + 768 - 1024 = 220{,}244$.
  - $\lfloor 220{,}244/256 \rfloor = 860$, so $N_{\text{frames}} = 861$.
  - $N_{\text{out}} = 861 \times 256 = 220{,}416$: 84 samples (3.8 ms) short.
- Centered STFT: $p = 512$.
  - $N + 1024 - 1024 = 220{,}500$; $\lfloor 220{,}500/256 \rfloor = 861$, so $N_{\text{frames}} = 862$.
  - $N_{\text{out}} = 220{,}672$: 172 samples (7.8 ms) long.
- Frame rates: $22{,}050/256 = 86.13$ frames/s; Vocos at 24 kHz with hop 256: $24{,}000/256 = 93.75$ frames/s (**D**, CLM-020).

*Result.* The two padding rules disagree by one frame on the same audio. A model trained on one and served with the other is off by 256 samples per utterance and by a different number of frames per second if the sample rate also differs.

**Knowledge Check:** Two vocoders both use hop 256 and 80 bands. Why can you still not feed one's mels to the other without checking more fields?

**Guided Practice:** (a) Compute $N_{\text{frames}}$ for 3.0 s at 24 kHz with Vocos-style centered padding ($n_{\text{fft}}=1024$, $h=256$). (b) Write the twelve-field contract for a TTS checkpoint you use, filling each field from its config file, not from memory.

**Feedback Contract:**
- *Expected Evidence*: (a) $N=72{,}000$, centered $p=512$: $1+\lfloor 72{,}000/256\rfloor = 1 + 281 = 282$ frames. A head that returns $h$ samples per frame gives $N_{\text{out}} = 72{,}192$; `torch.istft(center=True)` trims the padding and gives $281\times256=71{,}936$. Check which one your pinned vocoder uses. (b) A table with twelve rows, a source file and line for each, and "unknown" where the config is silent.
- *Common Failure*: Treating `n_mels` and hop as the whole contract.
- *Diagnostic Hint*: If durations are off by a constant per utterance, check padding before checking the model.
- *Concept to Revisit*: Mel contract; frame rate.

**Learning Outcome:** Compute frame and sample counts for any padding rule and write a complete mel contract.

*(Effort: 40m instruction, 25m practice)*

### Lesson 9.2 — The Autoregressive Baseline: WaveNet, Mu-Law, and Sequential Cost

**Engineering Question:**
Why did a model that produced very natural speech become a reference rather than a serving default?

**Concepts & Definitions:**

- **Autoregressive waveform model:** WaveNet factorizes $p(\mathbf{x})=\prod_{t=1}^{T} p(x_t \mid x_1,\dots,x_{t-1})$ and samples one value at a time (**O**, CLM-001).
- **Dilated causal convolution:** a convolution that sees only past samples and skips inputs with a step (the dilation). WaveNet doubles dilation per layer, $1, 2, 4, \dots, 512$, then repeats the block; each block has a receptive field of 1024 samples (**O**, CLM-001).
- **Mu-law companding:** a logarithmic mapping applied before quantizing to 256 classes, so the softmax has 256 outputs instead of 65,536 for 16-bit audio (**O**, CLM-001).
- **Non-autoregressive families:** Parallel WaveNet (distillation), WaveRNN (compact AR), WaveGlow (flow), MelGAN and Parallel WaveGAN (GAN with multi-scale or multi-resolution STFT objectives), DiffWave and WaveGrad (diffusion with an iteration-count knob), iSTFTNet (inverse STFT replaces final upsampling) (**O**, CLM-003; abstract-level). Venues stated in the arXiv comment field: Parallel WaveGAN ICASSP 2020, DiffWave ICLR 2021 (oral), iSTFTNet ICASSP 2022 (**O**, CLM-029); the others are not stated there (TODO_VERIFY, CLM-028).

$$
f(x) = \operatorname{sign}(x)\,\frac{\ln(1+\mu|x|)}{\ln(1+\mu)}, \qquad -1<x<1,\ \mu=255
$$

where:

- $x$ is the waveform sample scaled to $(-1, 1)$;
- $\mu$ sets the compression strength;
- $f(x)\in(-1,1)$ is then quantized uniformly to 256 levels.

*Step-by-step.*

1. Near zero, $\ln(1+\mu|x|)\approx \mu|x|$, so $f(x)\approx \frac{\mu}{\ln(1+\mu)}x = 45.99\,x$: small amplitudes are stretched about 46 times.
2. A uniform level in $f$-space has width $2/255 = 0.00784$; mapped back near zero it covers $0.00784/45.99 = 0.000171$ in $x$.
3. Linear 8-bit quantization would use $0.00784$ everywhere, so quiet speech gets about 46 times finer steps under mu-law, at the cost of coarser steps for loud samples.

Receptive field of a stack of $B$ blocks with kernel size 2 and dilations $1\ldots512$:

$$
R(B) = 1 + B\sum_{i=0}^{9} 2^i = 1 + 1023B
$$

where $B$ is the number of repeated blocks and $2^i$ is the dilation of layer $i$; each kernel-2 layer extends the window by its dilation. For one block, $R=1024$, matching the paper's statement (**D**, derived from CLM-001).

**Mechanism Explanation:**

Training is parallel (teacher forcing: all past samples are known). Inference is sequential: one network evaluation per output sample. At 22,050 Hz that is 22,050 dependent evaluations for one second of audio; a GAN vocoder processes the 86 frames of that second in one parallel pass. HiFi-GAN's Table 1 shows the consequence: a WaveNet (MoL) baseline at 0.07 kHz on a V100, that is $\times 0.003$ real time, against $\times 167.86$ for HiFi-GAN V1 (**O**, CLM-008; author-reported).

**Break cases:**
- receptive field shorter than the prosodic context: WaveNet's authors note its 240 ms receptive field was not long enough for long-term F0 dependency in one experiment (**O**, CLM-001);
- quantization noise audible when mu-law is applied to already-quiet, low-bit audio;
- sampling temperature and error accumulation over long sequences.

**Worked Example (receptive field and mu-law):**

*Input.* 16 kHz audio (the paper's TTS systems were built from 16 kHz speech), dilations $1\ldots512$, sample $x=0.01$.

*Steps.*
- One block: 1024 samples = $1024/16{,}000 = 64$ ms.
- Three blocks: $1+3\times1023 = 3070$ samples = 191.9 ms; four blocks: 4093 samples = 255.8 ms.
- The paper's TTS receptive field was 240 ms = 3840 samples, between three and four blocks. The paper states only the 240 ms figure; no TTS layer or block count appears anywhere in its text, so the exact configuration is unpublished (TODO_VERIFY, CLM-028). Three full blocks plus a partial fourth, or a different kernel size, are both consistent with 240 ms.
- Mu-law: $f(0.01) = \ln(3.55)/\ln(256) = 1.2669/5.5452 = 0.2285$; level $(0.2285+1)/2\times255 = 156.6 \to 157$. Linear: $(0.01+1)/2\times 255 = 128.8 \to 129$, just one step above zero-level 128 (rounding to nearest).

*Result.* A quiet sample lands 29 levels above the midpoint under mu-law and 1 level above under linear quantization.

**Knowledge Check:** Why is WaveNet training fast but inference slow, and which number in this lesson states the cost?

**Guided Practice:** (a) Compute $R(B)$ and its duration at 24 kHz for $B=2$ and $B=5$. (b) Compute the mu-law level of $x=-0.5$.

**Feedback Contract:**
- *Expected Evidence*: (a) $B=2$: 2047 samples = 85.3 ms; $B=5$: 5116 samples = 213.2 ms. (b) $f(-0.5) = -\ln(128.5)/\ln 256 = -4.8559/5.5452 = -0.8757$; level $(1-0.8757)/2\times255 = 15.8\to16$.
- *Common Failure*: Adding dilations without the leading $+1$, or counting $2^{10}$ as the last dilation.
- *Diagnostic Hint*: Check $R(1)=1024$ before generalizing.
- *Concept to Revisit*: Receptive field; sequential steps.

**Learning Outcome:** Derive WaveNet's receptive field and mu-law levels and explain its serving cost.

*(Effort: 45m instruction, 25m practice)*

### Lesson 9.3 — The HiFi-GAN Generator: Upsampling Contract and Multi-Receptive-Field Fusion

**Engineering Question:**
How does a convolutional generator turn 86 frames per second into 22,050 samples per second exactly, and what breaks if its rates and the hop disagree?

**Concepts & Definitions:**

- **Transposed convolution (ConvTranspose1d):** a learned upsampler; with stride $u$ it inserts $u-1$ positions between inputs and convolves.
- **Upsampling contract:** the product of the generator's strides must equal the hop $h$. HiFi-GAN V1: rates $[8,8,2,2]$, kernels $[16,16,4,4]$, padding $(k-u)//2$, initial channels 512 (**O**, CLM-006). BigVGAN v2 22 kHz: rates $[4,4,2,2,2,2]$, kernels $[8,8,4,4,4,4]$, initial channels 1536 (**O**, CLM-011).
- **Multi-receptive-field fusion (MRF):** after each upsampling layer, several residual blocks with different kernel sizes and dilations run in parallel and their outputs are averaged (`xs / self.num_kernels` in code) (**O**, CLM-006).
- **Output nonlinearity:** HiFi-GAN ends with `leaky_relu -> conv_post -> tanh`, bounding samples to $(-1,1)$ (**O**, CLM-006). BigVGAN v2 configs set `use_tanh_at_final` to false (**O**, CLM-011).

$$
L_{\text{out}} = (L-1)u - 2p + k, \qquad p = \frac{k-u}{2}
\;\Rightarrow\; L_{\text{out}} = uL
$$

where:

- $L$ is the input length (frames or intermediate steps), $L_{\text{out}}$ the output length;
- $u$ is the stride (upsampling rate), $k$ the kernel size, $p$ the padding on each side;
- PyTorch's formula with dilation 1 and no output padding is $(L-1)u - 2p + (k-1) + 1$.

*Step-by-step.*

1. Substitute $p=(k-u)/2$: $(L-1)u - (k-u) + k$.
2. Expand: $uL - u - k + u + k = uL$.
3. With $n$ layers, the length is multiplied by $\prod_i u_i$. V1: $8\cdot8\cdot2\cdot2=256$. BigVGAN v2: $4\cdot4\cdot2\cdot2\cdot2\cdot2=256$. Both equal hop 256 (**D**, CLM-019).
4. The rule needs $k-u$ even. All pinned configs satisfy that: $16-8$, $4-2$, $8-4$.

**Mechanism Explanation:**

The generator never sees a sample count; it sees frames and multiplies length by 256. If the acoustic model's hop were 300, every frame would still produce 256 samples: speech would come out about 15% shorter ($256/300$), with no error raised. Pitch follows the frequencies written in the mel, so it need not rise: check duration first. Training uses random segments (HiFi-GAN `segment_size` 8192 = 32 frames; BigVGAN v2 65,536 = 256 frames), so the generator learns a local, translation-equivariant map; any frame count works at inference (**O**, CLM-006, CLM-011).

**Break cases:**
- custom config with $\prod u_i \neq h$;
- odd $k-u$, giving one extra or missing sample per layer and accumulated drift;
- export to a runtime that implements transposed convolution padding differently.

**Worked Example (length trace through V1):**

*Input.* 100 mel frames.

*Steps.*
- Layer 1, $k=16$, $u=8$, $p=4$: $(99)(8) - 8 + 16 = 800$.
- Layer 2, $k=16$, $u=8$: $800\to6400$.
- Layer 3, $k=4$, $u=2$, $p=1$: $(6399)(2) - 2 + 4 = 12{,}800$.
- Layer 4: $12{,}800 \to 25{,}600 = 256\times100$.
- Duration: $25{,}600/22{,}050 = 1.161$ s.

*Result.* Exactly $h$ samples per frame at each stage boundary; the check is pure arithmetic and runs before any listening.

**Knowledge Check:** A config has rates $[8,8,4]$ and kernels $[16,16,8]$ (HiFi-GAN V3). Does it satisfy the hop-256 contract, and does each layer satisfy the even-$(k-u)$ condition?

**Guided Practice:** (a) Trace 37 frames through BigVGAN v2's six layers. (b) Propose rates and kernels for hop 240 at 24 kHz with four layers and even $k-u$.

**Feedback Contract:**
- *Expected Evidence*: (a) $37\to148\to592\to1184\to2368\to4736\to9472 = 256\times37$. (b) For example $[5,4,4,3]$ (product 240) with kernels $[15,8,8,9]$ (odd rates need odd kernels); any answer whose product is 240 and whose $k-u$ are even.
- *Common Failure*: Forgetting that $p$ is applied on both sides.
- *Diagnostic Hint*: Print tensor lengths after every `ConvTranspose1d` on a dummy input.
- *Concept to Revisit*: Upsampling contract.

**Learning Outcome:** Verify that a generator's upsampling stack matches the hop and trace lengths layer by layer.

*(Effort: 45m instruction, 25m practice)*

### Lesson 9.4 — Adversarial Training: Discriminators and Loss Weights, Paper versus Code

**Engineering Question:**
What exactly does HiFi-GAN optimize, with which weights, and where in the code is each weight applied?

**Concepts & Definitions:**

- **Least-squares GAN (LSGAN):** the discriminator pushes real outputs to 1 and generated outputs to 0 with squared error; the generator pushes generated outputs to 1 (HiFi-GAN Eq. 1-2) (**O**, CLM-004).
- **Multi-period discriminator (MPD):** for each period $p\in\{2,3,5,7,11\}$, reshape length-$T$ audio into a $T/p \times p$ grid and apply 2D convolutions with kernel width 1 on the period axis, so each sub-discriminator sees samples spaced $p$ apart. Periods are chosen to avoid overlaps (**O**, CLM-004).
- **Multi-scale discriminator (MSD):** MelGAN's discriminator applied at three scales: raw audio, $\times2$ average-pooled and $\times4$ average-pooled (**O**, CLM-004). In the pinned code, `MultiScaleDiscriminator` holds three `DiscriminatorS` (the first built with spectral norm) and two `AvgPool1d(4, 2, padding=2)` between them (**O**, CLM-006). With the five MPD periods that gives $K = 5 + 3 = 8$ sub-discriminators.
- **MPD code detail:** the first four `Conv2d` layers of `DiscriminatorP` use kernel $(5,1)$, stride $(3,1)$ and padding $(\text{get\_padding}(5,1), 0) = (2, 0)$ with the 5 hard-coded, so the constructor's `kernel_size` argument does not change the padding; `get_padding(k, d) = (k d - d)/2` (**O**, CLM-006).
- **Feature-matching loss:** L1 distance between discriminator intermediate features of real and generated audio, averaged per layer (Eq. 4).
- **Mel loss:** L1 between log-mels of real and generated audio (Eq. 3), computed with the loss contract (`fmax_for_loss`), not the input contract (**O**, CLM-007).

$$
\mathcal{L}_G = \sum_{k=1}^{K}\Big[\mathcal{L}_{\text{Adv}}(G;D_k) + \lambda_{fm}\,\mathcal{L}_{FM}(G;D_k)\Big] + \lambda_{mel}\,\mathcal{L}_{Mel}(G),
\qquad \lambda_{fm}=2,\ \lambda_{mel}=45
$$

where:

- $G$ is the generator and $D_k$ the $k$-th sub-discriminator across MPD and MSD ($K = 8$ for HiFi-GAN);
- $\mathcal{L}_{\text{Adv}}(G;D_k) = \mathbb{E}_s[(D_k(G(s))-1)^2]$, with $s$ the input mel;
- $\mathcal{L}_{FM}(G;D_k)=\mathbb{E}\big[\sum_i \frac{1}{N_i}\lVert D_k^i(x)-D_k^i(G(s))\rVert_1\big]$ over the layers $i$ of $D_k$ with $N_i$ features;
- $\mathcal{L}_{Mel}=\mathbb{E}\lVert\phi(x)-\phi(G(s))\rVert_1$ with $\phi$ the log-mel transform.

The paper states $\lambda_{fm}=2$ and $\lambda_{mel}=45$ in Eq. 5 (**O**, CLM-004).

*Paper versus code.* At the pinned commit:
- `train.py` computes `loss_mel = F.l1_loss(y_mel, y_g_hat_mel) * 45` and `loss_gen_all = loss_gen_s + loss_gen_f + loss_fm_s + loss_fm_f + loss_mel`. Read alone, this looks like feature-matching weight 1.
- `models.py::feature_loss` ends with `return loss*2`. The weight 2 is applied *inside* the loss function.
- So the code's effective weights are adversarial 1, feature matching 2, mel 45, exactly the paper's Eq. 5 (**O**, CLM-005). The research dossier for this module had recorded "weight 1 in code"; reading `feature_loss` corrected it.

*Step-by-step (why mel dominates the gradient budget).*

1. The mel L1 is in log units, often a few tenths per bin at convergence; multiplied by 45 it contributes tens of units.
2. Each LSGAN term lies roughly in $[0,1]$ once the game is balanced, and there are $K$ of them.
3. So early training is mostly regression to the mel, and the discriminators add the fine periodic structure that L1 cannot (the paper's ablation removes each component; see Section 4.2).
4. BigVGAN v2's 22 kHz config sets `lambda_melloss` to 15 with a multi-scale mel loss and swaps the multi-resolution discriminator for a CQT discriminator (`use_cqtd_instead_of_mrd`) (**O**, CLM-011). Its mel term is therefore not comparable number-for-number with HiFi-GAN's.

**Mechanism Explanation:**

The MPD's reshape is the key idea: a speech period of $P$ samples lines up into columns when the grid width $p$ divides it, so a width-1 kernel along columns compares samples one period apart. Prime periods 2, 3, 5, 7, 11 cover many periods with little overlap (**O**, CLM-004). The mel loss ties the output to the input mel; the feature-matching loss gives the generator a dense learned similarity signal.

**Break cases:**
- re-weighting `feature_loss` in `train.py` without noticing the internal factor 2, doubling it to an effective 4;
- changing `fmax_for_loss` changes the mel loss target band without changing the input;
- comparing loss curves between HiFi-GAN (mel weight 45) and BigVGAN v2 (mel weight 15, multi-scale) as if they were the same metric.

**Worked Example (synthetic loss budget):**

*Input.* Synthetic values at one step: total adversarial term over all sub-discriminators 3.0, raw feature-matching sum (before the factor) 1.5, mel L1 0.40. Not measured values.

*Steps.*
- HiFi-GAN: $3.0 + 2\times1.5 + 45\times0.40 = 3.0 + 3.0 + 18.0 = 24.0$; mel share $18/24 = 75\%$.
- Same raw values with mel weight 15: $3.0 + 3.0 + 6.0 = 12.0$; mel share 50%.
- MPD grid heights for an 8192-sample segment after padding to a multiple of $p$: $\lceil 8192/p\rceil$ = 4096, 2731, 1639, 1171, 745 for $p=2,3,5,7,11$.

*Result.* The weights change which loss dominates; the same "mel loss 0.40" means a different share of the update in the two recipes.

**Knowledge Check:** You want feature matching at weight 1. What do you change, and where?

**Guided Practice:** (a) Read `feature_loss`, `generator_loss` and `discriminator_loss` in the pinned `models.py` and write each as an equation. (b) Recompute the synthetic budget with mel L1 0.25 for both recipes.

**Feedback Contract:**
- *Expected Evidence*: (a) Three equations with the factor 2 inside $\mathcal{L}_{FM}$ and the LSGAN targets 1 and 0. (b) HiFi-GAN $3+3+11.25=17.25$ (mel 65.2%); mel weight 15: $3+3+3.75=9.75$ (mel 38.5%).
- *Common Failure*: Assuming the training script lists every weight.
- *Diagnostic Hint*: Search every `return` in loss functions for constants.
- *Concept to Revisit*: Loss weights; loss contract versus input contract.

**Learning Outcome:** State a GAN vocoder's objective with every weight traced to a line of pinned code.

*(Effort: 55m instruction, 30m practice)*

### Lesson 9.5 — The Mel Contract Mismatch: HiFi-GAN V1, BigVGAN v2 and Vocos

**Engineering Question:**
Three popular vocoders all say "80 or 100 log-mel bands, hop 256". How different are their inputs really, and how far does a mismatch move energy before anyone listens?

**Concepts & Definitions:**

- **$f_{\max}$:** the top edge of the mel filterbank. HiFi-GAN V1 uses 8000 Hz (**O**, CLM-006). BigVGAN v2 22 kHz sets `fmax: null`, which librosa resolves to $f_s/2 = 11{,}025$ Hz; the README table lists 11025 for that checkpoint, 8000 for its `fmax8k` sibling, and 8000 for the v1 `bigvgan_22khz_80band` (**O**, CLM-011, CLM-012).
- **Mel scale:** librosa defaults to the Slaney scale (`htk=False`), linear below 1 kHz and logarithmic above; torchaudio defaults to `mel_scale="htk"` (**O**, CLM-017, CLM-018).
- **Filter normalization:** librosa defaults to `norm="slaney"` (each triangle scaled to equal area); torchaudio's `MelSpectrogram` defaults to `norm=None` (peak 1) (**O**, CLM-017, CLM-018).
- **Magnitude versus power:** torchaudio's `MelSpectrogram` defaults to `power=2.0`; Vocos overrides it with `power=1`; HiFi-GAN and BigVGAN take the magnitude $\sqrt{\mathrm{re}^2+\mathrm{im}^2+10^{-9}}$ (**O**, CLM-007, CLM-013, CLM-015, CLM-017).
- **Log floor:** HiFi-GAN and BigVGAN compute $\ln(\max(x, 10^{-5}))$; Vocos computes $\ln(\max(x, 10^{-7}))$ (**O**, CLM-007, CLM-013, CLM-015).
- **Padding:** HiFi-GAN/BigVGAN reflect-pad $(n_{\text{fft}}-h)/2$ with `center=False`; Vocos defaults to `padding="center"` (**O**, CLM-007, CLM-013, CLM-015).

The three contracts side by side (all from pinned source):

| field | HiFi-GAN V1 | BigVGAN v2 22 kHz 80-band | Vocos mel 24 kHz |
|---|---|---|---|
| $f_s$ | 22,050 | 22,050 | 24,000 |
| $n_{\text{fft}}$ / win / hop | 1024 / 1024 / 256 | 1024 / 1024 / 256 | 1024 / 1024 (default) / 256 |
| bands | 80 | 80 | 100 |
| $f_{\min}$ / $f_{\max}$ | 0 / 8000 | 0 / null = 11,025 | 0 (default) / None = 12,000 |
| library | librosa `filters.mel` | librosa `filters.mel` | torchaudio `MelSpectrogram` |
| scale / norm | Slaney / slaney | Slaney / slaney | HTK / None |
| magnitude | power 1 | power 1 | power 1 (override of default 2.0) |
| log floor | $10^{-5}$ | $10^{-5}$ | $10^{-7}$ |
| padding | reflect 384, `center=False` | reflect 384, `center=False` | `center=True` |

Sources: CLM-006, CLM-007, CLM-011, CLM-013, CLM-015, CLM-017 (all **O**). The torchaudio defaults that apply to Vocos are exactly those it does not override: `f_min=0`, `f_max=None`, `win_length=None` (so $n_{\text{fft}}$), Hann window, `pad_mode="reflect"`, `norm=None`, `mel_scale="htk"`, `normalized=False` (**O**, CLM-017).

Mel scales used below:

$$
m_{\text{HTK}}(f) = 2595\,\log_{10}\!\left(1+\frac{f}{700}\right),
\qquad
m_{\text{Slaney}}(f) =
\begin{cases}
\dfrac{f}{200/3}, & f<1000\\[6pt]
15 + \dfrac{\ln(f/1000)}{\ln(6.4)/27}, & f\ge 1000
\end{cases}
$$

where:

- $f$ is frequency in Hz and $m$ is the mel value on that scale;
- $200/3$ Hz per mel is the linear segment of the Slaney scale, which reaches 15 mel at 1 kHz;
- $\ln(6.4)/27$ is the Slaney log step per mel above 1 kHz.

These constants match librosa at the pinned commit: `hz_to_mel` uses `2595.0 * np.log10(1.0 + frequencies / 700.0)` for HTK and `f_sp = 200.0 / 3`, `min_log_hz = 1000.0`, `logstep = np.log(6.4) / 27.0` for Slaney, and `filters.mel` applies `enorm = 2.0 / (mel_f[2:n_mels+2] - mel_f[:n_mels])` under its default `norm="slaney"` (**O**, CLM-018).

Band centres: with $n$ bands between $f_{\min}$ and $f_{\max}$, take $n+2$ points equally spaced in mel from $m(f_{\min})$ to $m(f_{\max})$ and map back to Hz. Band $j$ (0-based) has lower edge point $j$, centre point $j+1$, upper edge point $j+2$. Slaney normalization multiplies band $j$ by $2/(f_{j+2}-f_j)$.

*Step-by-step (three separate mismatches).*

1. **$f_{\max}$ 8000 versus 11,025, same Slaney scale, 80 bands.** $m(8000)=45.25$ and $m(11{,}025)=49.91$ Slaney mel. The 82 points spread over a wider range, so every band index moves up in frequency. Band 40: 1,722 Hz versus 2,025 Hz (ratio 1.176). Band 70: 5,449 versus 7,218 Hz (ratio 1.325). Band 79: 7,699 versus 10,568 Hz (**D**, CLM-021).
2. **What the vocoder does with it.** A vocoder trained with $f_{\max}=11{,}025$ reads band 40 as energy near 2,025 Hz. An acoustic model trained with $f_{\max}=8000$ put energy there that came from 1,722 Hz. Formants and harmonics are rendered at the wrong frequencies, increasingly so toward high bands; nothing fails loudly. The HiFi-GAN maintainers answer the same question in issue #80: the vocoder's fmax should equal the first-stage model's fmax (**H**, CLM-023).
3. **Slaney norm versus no norm.** At $f_{\max}=8000$ the Slaney scale factors are 0.02685 for band 0 and 0.00338 for band 79: $\ln$ values $-3.617$ and $-5.689$. Removing normalization adds $+3.617$ nats to band 0 and $+5.689$ to band 79. That is a large offset plus a 2.07-nat tilt across the bank (**D**, CLM-021).
4. **HTK versus Slaney scale.** At $f_{\max}=8000$ with 80 bands, band 0 is centred at 22.1 Hz (HTK) versus 37.2 Hz (Slaney), band 79 at 7,734 versus 7,699 Hz. The two scales place bands differently: HTK sits lower at the bottom of the bank but higher in the middle (band 40: 1,806 versus 1,722 Hz), so the same index means a different frequency (**D**, CLM-021).
5. **Log floor.** $\ln 10^{-5} = -11.513$, $\ln 10^{-7} = -16.118$. Silent bins differ by $\ln 100 = 4.605$ nats. Only bins below the higher floor are affected: silence, pauses, and the high band of band-limited audio (**D**, CLM-021).
6. **Power versus magnitude.** $\ln(|X|^2) = 2\ln|X|$. Forgetting `power=1` in torchaudio doubles every log value, and a $-6$ becomes $-12$.

**Mechanism Explanation:**

A vocoder is a learned inverse of one specific feature map. Its first convolution has learned weights for "band $j$ at level $v$". If band $j$ means a different frequency, or level $v$ means a different energy, the network extrapolates. HiFi-GAN's authors excluded MelGAN and MoL WaveNet from their Tacotron 2 comparison because of pre-processing differences such as frequency clipping, and state that input-representation mismatch produced low-quality audio (**O**, CLM-009). That is the mechanism of this lesson stated by the people who trained the model.

There are also two library-version traps. The first is librosa. HiFi-GAN's pinned `meldataset.py` calls `librosa_mel_fn(sampling_rate, n_fft, num_mels, fmin, fmax)` positionally (**O**, CLM-007). librosa's current signature is keyword-only (`mel(*, sr, n_fft, ...)`). The changelog says 0.9.0 (2022-02-07) restricted positional arguments, 0.9.1 (2022-02-15) turned those errors into warnings, and 0.10.0 (2023-02-20, PR #1521) removed backward compatibility. So the call raises on 0.9.0 and on 0.10.0 or later, and only warns on 0.9.1-0.9.2 (**O**, CLM-018). The dangerous fix is not the `TypeError`; it is replacing the call with a different mel function "that works" and silently changing scale, norm or floor. BigVGAN already calls librosa with keywords (**O**, CLM-013).

The second is PyTorch. The same `mel_spectrogram` calls `torch.stft(..., center=False)` without `return_complex`. In PyTorch's `aten/src/ATen/native/SpectralOps.cpp`, releases 1.8.0 through 1.13.1 only warn that `stft` "will soon require the return_complex parameter be given for real inputs"; from 2.0.0 a `TORCH_CHECK` raises "stft requires the return_complex parameter be given for real inputs" (**O**, CLM-030). Therefore the pinned HiFi-GAN feature code fails on PyTorch 2.0 or later. This conclusion is derived from the source at the release tags; the code was not executed (**D**, CLM-031). Passing `return_complex=True` and computing $\sqrt{\mathrm{re}^2+\mathrm{im}^2+10^{-9}}$ from the complex output, as BigVGAN does (**O**, CLM-013), keeps the contract; switching to a different extractor to "make it run" does not.

A small source detail: in HiFi-GAN's `mel_spectrogram`, the cache test `if fmax not in mel_basis` checks a key that is never stored (keys are `str(fmax)+'_'+device`), so the basis is rebuilt every call. That is a speed bug, not a contract bug (**O**, CLM-007).

```mermaid
flowchart TD
    W["same waveform"] --> E1["extractor A<br/>(acoustic model's)"]
    W --> E2["extractor B<br/>(vocoder's)"]
    E1 --> D["per-field diff:<br/>shape, frame count,<br/>band centres, max abs diff"]
    E2 --> D
    D --> OK{"within tolerance?"}
    OK -- "yes" --> L["listen / proxy metrics"]
    OK -- "no" --> F["fix contract first"]
```

**Break cases:**
- BigVGAN v2 22 kHz full-band checkpoint behind an acoustic model trained on HiFi-GAN V1 mels ($f_{\max}$ 8000): the README offers the `fmax8k` variant for exactly this case (**O**, CLM-012);
- a team "upgrades" feature extraction to torchaudio and keeps the HiFi-GAN checkpoint (issue #170 asks how to make that substitution) (**H**, CLM-023);
- `pip install -U librosa` or a PyTorch 2.x base image under the pinned HiFi-GAN training code (**D**, CLM-031);
- Vocos fed 22.05 kHz mels: wrong rate, wrong band count, wrong scale, wrong floor at once.

**Worked Example (diff before you listen):**

*Input.* HiFi-GAN V1 contract versus BigVGAN v2 22 kHz full-band contract; everything equal except $f_{\max}$.

*Steps.*
- Shapes: both 80 bands, 861 frames for 10 s (Lesson 9.1). A shape check passes.
- Band centres (Slaney): band 20 at 782 versus 863 Hz; band 40 at 1,722 versus 2,025 Hz; band 60 at 3,711 versus 4,725 Hz; band 79 at 7,699 versus 10,568 Hz.
- Interpretation: from band 39 upward (41 bands), energy is displaced by more than 17%; the highest band by 37%.
- Floor check: both use $10^{-5}$, so silence agrees.

*Result.* The shapes agree and the floors agree, yet 41 of 80 bands describe frequencies more than 17% apart. Pick the vocoder whose $f_{\max}$ matches, or retrain/fine-tune; do not "try it and listen".

**Knowledge Check:** Which of the six mismatches above leave the shape, frame count and value range plausible, so that only a numerical diff catches them?

**Guided Practice:** (a) Compute HTK band centres for bands 40 and 70 at $f_{\max}=8000$ and 11,025 with 80 bands. (b) Run both librosa (`htk=False, norm="slaney"`) and torchaudio (defaults plus `power=1`) on one utterance with the HiFi-GAN fields, and report the maximum absolute log difference per band.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) HTK, $f_{\max}$ 8000: band 40 at 1,806 Hz, band 70 at 5,674 Hz; $f_{\max}$ 11,025: 2,215 and 7,579 Hz (ratios 1.23 and 1.34). Check with the runnable block in §06.
  - (b) A per-band plot with low bands differing by roughly the Slaney log scale factor and the high bands differing by more, plus the library versions used.
- *Common Failure*: Comparing only `shape` and `mean`.
- *Diagnostic Hint*: Diff the filterbank matrices themselves before diffing spectrograms.
- *Concept to Revisit*: Mel contract; Slaney versus HTK; log floor.

**Learning Outcome:** Quantify every field of a mel-contract mismatch numerically and choose a matching vocoder before listening.

*(Effort: 90m instruction, 45m practice)*

### Lesson 9.6 — BigVGAN and Vocos: Periodic Activations versus Fourier Heads

**Engineering Question:**
When should you choose a large universal time-domain GAN vocoder, and when a frame-rate Fourier-head vocoder?

**Concepts & Definitions:**

- **Snake activation:** $\operatorname{snake}(x)=x+\frac{1}{\alpha}\sin^2(\alpha x)$ with a learned per-channel $\alpha$; SnakeBeta uses a separate $\beta$ for the amplitude: $x+\frac{1}{\beta}\sin^2(\alpha x)$. Both store parameters in log scale when `snake_logscale` is set (**O**, CLM-010, CLM-011).
- **Anti-aliased activation:** the nonlinearity is wrapped in `Activation1d`, which upsamples, applies the activation and low-pass downsamples, to limit aliasing created by the nonlinearity (**O**, CLM-010).
- **BigVGAN:** a HiFi-GAN-style generator with Snake and anti-aliasing, 112M parameters at full size, whose abstract reports good out-of-distribution generalization without fine-tuning (author-reported) (**O**, CLM-014). On LibriTTS test (Table 2, MOS with 95% CI), ground truth scores 4.40, HiFi-GAN V1 4.08, BigVGAN-base (14M) 4.10 and BigVGAN (112M) 4.11; the authors say the three "perform comparably well in terms of MOS". Table 1 (24 kHz, one RTX 8000) reports synthesis at $93.75\times$ real time for HiFi-GAN V1, $70.18\times$ for BigVGAN-base and $31.87\times$ for BigVGAN. BigVGAN also replaces HiFi-GAN's MSD with a multi-resolution discriminator (MRD) (**O**, CLM-014; author-reported).
- **Fourier head (Vocos):** the backbone runs at the frame rate; a linear layer emits $n_{\text{fft}}+2$ numbers per frame, split into log-magnitude and phase for $n_{\text{fft}}/2+1$ bins; magnitude is $\exp$ then clipped at 100; the complex spectrum $S = |S|(\cos\phi + j\sin\phi)$ goes through an inverse STFT (**O**, CLM-016).
- **NOLA (nonzero overlap-add):** an inverse STFT divides by the summed squared window envelope; Vocos asserts the envelope exceeds $10^{-11}$ (**O**, CLM-016).

$$
\text{values per second} = (n_{\text{fft}}+2)\cdot\frac{f_s}{h}
$$

where $n_{\text{fft}}+2 = 2(n_{\text{fft}}/2+1)$ counts one magnitude and one phase per one-sided bin, and $f_s/h$ is the frame rate.

*Step-by-step.*

1. Vocos: $n_{\text{fft}}=1024$, so $1026$ outputs per frame: 513 magnitudes and 513 phases.
2. Frame rate $24{,}000/256 = 93.75$.
3. Values per second $1026\times93.75 = 96{,}187.5$ for 24,000 output samples per second: about 4.0 times overcomplete, because the STFT with hop $n_{\text{fft}}/4$ is redundant.
4. No upsampling stack: all convolutions run at 93.75 steps/s instead of up to 24,000 steps/s in a time-domain generator's last layers. That is where the speed comes from.
5. What the authors measured (Vocos paper Sec. 4.3, Table 6: one A100 GPU and an AMD EPYC 7542 CPU, batch 16 of 1 s clips, PyTorch, 24 kHz). Speed in multiples of real time (xRT), GPU / CPU: HiFi-GAN 495.54 / 5.84, BigVGAN 98.61 / 0.40, iSTFTNet 1045.94 / 14.44, Vocos 6696.52 / 169.63, with 13.5M parameters for Vocos versus 14.0M for HiFi-GAN and for the BigVGAN they compared. On GPU that is $6696.52/495.54 = 13.5\times$ HiFi-GAN and $6696.52/98.61 = 67.9\times$ BigVGAN, which the paper words as "approximately 13 times" and "nearly 70 times"; on CPU the ratios are $29.0\times$ and $424\times$ (**O**, CLM-027; author-reported).
6. Quality on LibriTTS (Table 1): UTMOS HiFi-GAN 3.669, iSTFTNet 3.564, BigVGAN 3.749, Vocos 3.734, ground truth 4.058; PESQ BigVGAN 3.693, Vocos 3.70. Listening MOS (Table 2): ground truth 3.81, HiFi-GAN 3.54, iSTFTNet 3.57, BigVGAN 3.64, Vocos 3.62, with no significant Vocos/BigVGAN difference reported ($p>0.05$) (**O**, CLM-027; author-reported). The BigVGAN in this comparison is the one the Vocos authors evaluated; compare its row with BigVGAN's own Table 1 only by ratio, never across papers by absolute speed.

**Mechanism Explanation:**

BigVGAN keeps the time-domain upsampling path and changes the inductive bias: the periodic Snake term makes periodic waveforms easy to represent, and anti-aliasing reduces spurious high-frequency components. It is heavier and benefits from a fused CUDA kernel, which the code marks inference-only; the README reports 1.5-3x speedup on one A100 (author-reported) (**O**, CLM-010, CLM-012).

Vocos moves the hard part to phase. Magnitude is smooth and easy to regress; phase wraps and must be consistent between overlapping frames. A 2026 preprint argues Vocos is effective for magnitude but less so for phase, and that 1D convolutions hinder phase-difference prediction; another proposes a harmonic discriminator because STFT discriminators have uniform frequency resolution; range-null space vocoders project mel to linear spectrum and learn only the remainder (**O**, CLM-026; abstract-level, author-reported).

```mermaid
flowchart LR
    M["log-mel, 93.75 frames/s"] --> B["ConvNeXt-style backbone<br/>8 layers, dim 512"] --> H["Linear to 1026"]
    H --> MAG["exp, clip at 100"]
    H --> PH["cos, sin"]
    MAG --> S["complex spectrum"]
    PH --> S
    S --> I["custom iSTFT<br/>(center or same padding)"] --> W["24 kHz audio"]
```

**Break cases:**
- changing Vocos hop or window without checking the overlap-add envelope (NOLA assert);
- training BigVGAN with `use_cuda_kernel=True` (inference only);
- singing or out-of-domain pitch with a Fourier-head vocoder: the Vocos paper shows an out-of-distribution singing example only qualitatively (Fig. 3, no number) (**O**, CLM-027), and the "Revisiting Vocos" preprint argues phase is its weaker output (**O**, CLM-026). Whether that becomes f0 or harmonic error on your material is a measurement to make (LAB C), not a reported result;
- assuming a universal checkpoint removes the mel contract: BigVGAN still needs its own config's mel (**O**, CLM-012).

**Worked Example (cost shape):**

*Input.* One second of output.

*Steps.*
- HiFi-GAN V1 at 22,050 Hz: the last transposed convolution and its MRF blocks run on 22,050 positions; the first on 86.13.
- Vocos at 24 kHz: every backbone layer runs on 93.75 positions; the iSTFT is an FFT per frame plus overlap-add.
- Output parameterization: HiFi-GAN emits 22,050 numbers; Vocos emits 96,187.5 numbers (4.0 times its 24,000 samples).

*Result.* Vocos trades a redundant output for frame-rate compute; BigVGAN trades compute for a stronger periodic bias. Neither choice removes the need to measure on your speakers and material.

**Knowledge Check:** Why is the phase output of a Fourier head harder to learn than its magnitude output?

**Guided Practice:** (a) Compute values per second for a Fourier head with $n_{\text{fft}}=512$, $h=128$ at 16 kHz. (b) From the pinned `bigvgan.py`, list where `Activation1d` is applied and what `use_tanh_at_final` does.

**Feedback Contract:**
- *Expected Evidence*: (a) $514\times125 = 64{,}250$ values/s, 4.02 times 16,000. (b) Activation1d around each Snake/SnakeBeta in the AMP blocks, and once more before `conv_post`: `BigVGAN.__init__` builds `activation_post` as `Snake` or `SnakeBeta` per `h.activation` (anything else raises `NotImplementedError`) and wraps it in `Activation1d`; `forward` runs `activation_post`, then `conv_post`, then `tanh` if `use_tanh_at_final` (which defaults to true when the key is absent) or else `clamp(-1, 1)`. The v2 configs set the flag false, so v2 checkpoints clamp (**O**, CLM-010, CLM-011).
- *Common Failure*: Calling Vocos "a GAN without discriminators": it is trained adversarially too, with a mel loss alongside (look up the loss coefficients in the pinned `configs/vocos.yaml`; this module does not import their values).
- *Diagnostic Hint*: For phase artifacts, compare group delay or instantaneous frequency, not only mel L1.
- *Concept to Revisit*: Fourier head; NOLA; Snake.

**Learning Outcome:** Explain the cost and failure profile of time-domain GAN versus Fourier-head vocoders and choose per workload.

*(Effort: 60m instruction, 30m practice)*

### Lesson 9.7 — Latency, Real-Time Factor, Streaming, and Fine-Tuning on Predicted Mels

**Engineering Question:**
Is the vocoder fast enough, and good enough on *your* acoustic model's mels rather than on ground truth?

**Concepts & Definitions:**

- **Real-time factor (RTF):** compute time divided by audio duration; RTF < 1 is faster than real time. "×167.86 real time" is RTF $1/167.86$.
- **Algorithmic latency:** delay forced by the algorithm before any compute: a chunk of $C$ frames plus $L$ lookahead frames must exist before the first sample can be produced.
- **Time to first audio:** algorithmic latency plus compute of the first chunk plus queueing; RTF alone does not give it (**D**, CLM-022).
- **Predicted-mel fine-tuning:** continue training the vocoder on mels produced by the deployed acoustic model in teacher-forcing mode, paired with the ground-truth audio.

$$
\text{RTF} = \frac{\tau_{\text{compute}}}{D},
\qquad
t_{\text{first}} \ge \frac{(C+L)\,h}{f_s} + \tau_{\text{first chunk}}
$$

where:

- $\tau_{\text{compute}}$ is the wall-clock time to generate audio of duration $D$ seconds;
- $C$ is chunk size in frames, $L$ lookahead frames, $h$ hop, $f_s$ sample rate;
- $\tau_{\text{first chunk}}$ is the compute time for that first chunk, which includes any warm-up not excluded.

*Step-by-step.*

1. Offline, stages run in sequence, so $\text{RTF}_{\text{total}}=\sum_i\tau_i/D$.
2. Streaming, the first chunk cannot start until $C+L$ frames exist, whatever the RTF.
3. A vocoder with RTF 0.01 and a 10-frame chunk at hop 256 and 22,050 Hz still waits 116 ms of audio before it can start.

**Mechanism Explanation:**

HiFi-GAN Table 1 reports V1 at 3,701 kHz on a V100 ($\times167.86$) and 31.74 kHz on a 2.6 GHz laptop CPU ($\times1.43$), fp32, ground-truth mels, LJSpeech (**O**, CLM-008; author-reported). Note the rounding: $31.74/22.05 = 1.4395$, printed as 1.43; $3701/22.05 = 167.85$, printed as 167.86 because 3,701 is itself rounded.

Streaming adds costs that offline RTF hides. A 2025 comparison lists limited parallelism, inter-frame dependency and parameter-loading overhead as streaming bottlenecks on CPU; MelFlow reports 32 ms algorithmic and 48 ms total latency at 16 kHz with a flow-matching vocoder (**O**, CLM-025; author-reported, abstract-level). EffVOC (2026) reports 20 ms algorithmic delay "vs. 32 ms or more" for compared methods, with MOS 4.17/4.15 wideband and 4.14/4.11 fullband for amplitude-spectrum/mel inputs (**O**, CLM-032; author-reported, abstract-level). Streaming system design is Speech Module 11.

Throughput numbers are also batch- and hardware-specific. Vocos's speed table measures batches of 16 one-second clips: BigVGAN at $0.40\times$ real time on the EPYC CPU is RTF $1/0.40 = 2.5$, slower than real time, while the same model is $98.61\times$ on the A100 (**O**, CLM-027). A vocoder choice that is fine on a GPU pool can be infeasible on a CPU pool.

Quality on predicted mels is the other gap. HiFi-GAN's end-to-end test with Tacotron 2 mels reports V1 MOS 3.91 without fine-tuning and 4.18 after fine-tuning on teacher-forced predictions for up to 100k steps, ground truth 4.23. Their Figure 3 shows that mel error against the predicted mel *increased* after fine-tuning while perceived quality rose (**O**, CLM-009; author-reported). Whether that transfers to your acoustic model is a hypothesis to test (**H**, CLM-024).

**Break cases:**
- timing the first call, which includes CUDA context, kernel autotuning and model load;
- reporting GPU RTF without synchronizing before reading the clock;
- chunked vocoding with no overlap or context at chunk edges: clicks at every boundary;
- fine-tuning on predicted mels without holding out speakers, then reporting on the training speakers.

**Worked Example (pipeline and streaming budget):**

*Input.* Hypothetical 8 s utterance: text front-end 5 ms, acoustic model 10 steps × 15 ms, vocoder 60 ms. Streaming: $C=8$, $L=2$, $h=256$, $f_s=22{,}050$.

*Steps.*
- Offline compute: $0.005+0.150+0.060 = 0.215$ s; RTF $0.215/8 = 0.0269$; vocoder share $0.060/0.215 = 27.9\%$.
- HiFi-GAN V1 RTF from Table 1: GPU $1/167.86 = 0.00596$; CPU $22.05/31.74 = 0.695$ (**D**, CLM-022).
- Streaming algorithmic floor: $(8+2)\times256/22{,}050 = 0.1161$ s = 116.1 ms before any compute.
- MelFlow's 32 ms at 16 kHz is 512 samples of algorithmic delay, for comparison.
- Fine-tuning effect from Table 4: $4.18-3.91 = +0.27$ MOS; remaining gap to ground truth 0.05.
- CPU pool from Vocos Table 6: HiFi-GAN RTF $1/5.84 = 0.171$, Vocos $1/169.63 = 0.0059$, BigVGAN $1/0.40 = 2.5$ (batch 16, author-reported).

*Result.* The offline RTF of 0.027 says nothing about the 116 ms floor set by chunking; fine-tuning on predicted mels closed most of the reported gap in the paper's setting.

**Knowledge Check:** An offline RTF of 0.03 is measured. Why does that number not guarantee a low time to first audio in a streaming product?

**Guided Practice:** (a) Measure RTF for one vocoder on five utterances of different lengths, excluding three warm-up runs, on CPU and (if available) GPU. (b) Compute the algorithmic floor for $C=4$, $L=0$ at Vocos's 24 kHz and hop 256.

**Feedback Contract:**
- *Expected Evidence*: (a) A table of per-utterance RTF with hardware, thread count, precision, batch size and library versions; warm-up excluded and stated. (b) $4\times256/24{,}000 = 42.7$ ms.
- *Common Failure*: Reporting a single mean RTF that includes the first call.
- *Diagnostic Hint*: Synchronize the GPU before reading the clock; plot RTF against utterance length to expose fixed overhead.
- *Concept to Revisit*: RTF; algorithmic latency; predicted-mel gap.

**Learning Outcome:** Report vocoder RTF and first-audio delay correctly and decide when to fine-tune on predicted mels.

*(Effort: 55m instruction, 30m practice)*

## 05 Literature & Production Source Map

**REFERENCE / BASELINE**

- [WaveNet: A Generative Model for Raw Audio](https://arxiv.org/abs/1609.03499) — van den Oord et al. (2016). Reading pointers: Section 2 Eq. 1 (factorization), Section 2.1 (dilations $1\ldots512$, 1024-sample block), Section 2.2 (mu-law, $\mu=255$, 256 values), Section 3.2 (240 ms TTS receptive field) (**O**, CLM-001). Venue not stated in the arXiv metadata (TODO_VERIFY, CLM-028).
- [Tacotron 2](https://arxiv.org/abs/1712.05884) — Shen et al. (ICASSP 2018 per the arXiv comment). Two-stage text-to-mel-to-vocoder design (**O**, CLM-002, CLM-029; abstract-level).
- [HiFi-GAN](https://arxiv.org/abs/2010.05646) — Kong, Kim, Bae (NeurIPS 2020). Reading pointers: Section 2.2-2.3 (MSD with three scales; MPD), Section 2.4 Eq. 1-8 ($\lambda_{fm}=2$, $\lambda_{mel}=45$), Table 1 (MOS and speed), Section 4.4 with Table 4, Figure 3 and footnote 4 (predicted mels and input mismatch) (**O**, CLM-004, CLM-008, CLM-009).
- Non-autoregressive families: [Parallel WaveNet](https://arxiv.org/abs/1711.10433), [WaveRNN](https://arxiv.org/abs/1802.08435), [WaveGlow](https://arxiv.org/abs/1811.00002), [MelGAN](https://arxiv.org/abs/1910.06711), [Parallel WaveGAN](https://arxiv.org/abs/1910.11480), [DiffWave](https://arxiv.org/abs/2009.09761), [WaveGrad](https://arxiv.org/abs/2009.00713), [iSTFTNet](https://arxiv.org/abs/2203.02395) (**O**, CLM-003; abstract-level). Venues from arXiv comments: Parallel WaveGAN ICASSP 2020, DiffWave ICLR 2021 (oral), iSTFTNet ICASSP 2022 (**O**, CLM-029); Parallel WaveNet, WaveRNN, WaveGlow, MelGAN and WaveGrad have no venue in their arXiv metadata (TODO_VERIFY, CLM-028).

**CURRENT DEFAULT** (the module's recommended baseline, derived from CLM-008, CLM-012, CLM-014 and CLM-015; not an industry survey): a GAN or Fourier-head mel vocoder *whose mel contract matches the acoustic model field by field*, chosen from a released checkpoint with a published config (BigVGAN v2 with the matching $f_{\max}$ variant, HiFi-GAN fine-tuned on predicted mels, or Vocos for 24 kHz/100-band pipelines), with a contract diff in CI and RTF plus first-audio delay measured on target hardware.

**WORKLOAD-DEPENDENT:**
- universal (BigVGAN) versus speaker-fine-tuned (HiFi-GAN LJ_FT_T2-style) checkpoints;
- GAN time-domain versus Fourier head, by hardware and phase sensitivity (singing, expressive speech);
- full-band versus band-limited ($f_{\max}$ 8000) mels, decided by the acoustic model, not the vocoder;
- chunk size and lookahead for streaming.

**FRONTIER / NEWER WORK** (abstract-level, author-reported; none is a default):

- Streaming: [2506.03554](https://arxiv.org/abs/2506.03554) (Yoneyama et al., 2025) on CPU latency-throughput and streaming bottlenecks; [MelFlow, 2509.15085](https://arxiv.org/abs/2509.15085) (Welker et al., 2025): 16 kHz, 32 ms algorithmic and 48 ms total latency (**O**, CLM-025).
- Phase and discriminators: [Revisiting Vocos, 2607.24323](https://arxiv.org/abs/2607.24323) (2026); [Universal Harmonic Discriminator, 2512.03486](https://arxiv.org/abs/2512.03486) (2025); range-null space vocoders [2507.20731](https://arxiv.org/abs/2507.20731) and [2603.08574](https://arxiv.org/abs/2603.08574) (**O**, CLM-026).
- [Vocos, 2306.00814](https://arxiv.org/abs/2306.00814) (Siuzdak, 2023): architecture taken from code; Tables 1, 2 and 6 and Sec. 4.3 read for UTMOS/PESQ/MOS and A100/EPYC speed (**O**, CLM-027; author-reported). Venue unconfirmed: the arXiv metadata gives none and the repository cites the arXiv preprint (TODO_VERIFY, CLM-028).
- [BigVGAN, 2206.04658](https://arxiv.org/abs/2206.04658) (ICLR 2023 per the arXiv comment): Table 1 (speed, parameters), Table 2 (LibriTTS MOS/SMOS), Sec. 4.2 (MSD replaced by MRD) (**O**, CLM-014, CLM-029).
- [EffVOC, 2609.04226](https://arxiv.org/abs/2609.04226) (Shi, Welker, Gerkmann, Fingscheidt, 2026): 20 ms algorithmic delay, wideband/fullband from amplitude spectrum or mel (**O**, CLM-032; abstract-level).
- [UnivNet, 2106.07889](https://arxiv.org/abs/2106.07889) (INTERSPEECH 2021) and [BigVSAN, 2309.02836](https://arxiv.org/abs/2309.02836) (ICASSP 2024; its v2 comment says Eq. 5 of v1 was wrong): venues from arXiv comments only; no result is claimed (**O**, CLM-029).

**LEGACY / INSUFFICIENT:**
- autoregressive sample-by-sample vocoders for serving (WaveNet MoL at $\times0.003$ real time in HiFi-GAN Table 1);
- "80 bands and hop 256" treated as the whole contract;
- choosing a vocoder by checkpoint name without reading its config's $f_{\max}$;
- offline RTF quoted as streaming latency;
- unpinned librosa or PyTorch in a HiFi-GAN-family training image.

**PRODUCTION SOURCE TRACE**

- `jik876/hifi-gan` @ `4769534d45265d52a904b850da5a622601885777` (read 2026-11-30): `config_v1.json`; `models.py` `Generator`, `MultiPeriodDiscriminator`, `feature_loss` (returns `loss*2`); `train.py` generator step (`* 45`, `fmax_for_loss`); `models.py` `MultiScaleDiscriminator`, `DiscriminatorP.__init__`, `utils.py` `get_padding`; `meldataset.py` `mel_spectrogram`, `dynamic_range_compression_torch` (**O**, CLM-005, CLM-006, CLM-007).
- `NVIDIA/BigVGAN` @ `7d2b454564a6c7d014227f635b7423881f14bdac`: `activations.py` `Snake`, `SnakeBeta`; `bigvgan.py` `AMPBlock1`, `use_cuda_kernel`, `activation_post`, `use_tanh_at_final`; `configs/bigvgan_v2_22khz_80band_256x.json` and `..._fmax8k_256x.json`; `meldataset.py`; README table (**O**, CLM-010, CLM-011, CLM-012, CLM-013).
- `gemelo-ai/vocos` (formerly `charactr-inc/vocos`) @ `eb39abfc42c1dee4854d9b10d44dd7d4fd3b0e53`: `vocos/feature_extractors.py` `MelSpectrogramFeatures`; `vocos/modules.py` `safe_log`; `vocos/heads.py` `ISTFTHead`; `vocos/spectral_ops.py` `ISTFT`; `configs/vocos.yaml` (**O**, CLM-015, CLM-016).
- `pytorch/audio` @ `efaadd2ab0a31d871c9bb6b05262e302d07d4fe8`: `src/torchaudio/transforms/_transforms.py` `MelSpectrogram.__init__`, signature lines 566-585 (**O**, CLM-017).
- `librosa/librosa` @ `6327f7fe4c7ee0c81e887ed7f92845ddd1c86369`: `librosa/filters.py` `mel`; `librosa/core/convert.py` `hz_to_mel`, `mel_to_hz`; `docs/changelog.rst` v0.9.0, v0.9.1, v0.10.0 (**O**, CLM-018).
- `pytorch/pytorch` at tags `v1.13.1` and `v2.0.0`: `aten/src/ATen/native/SpectralOps.cpp` `stft` (warning versus `TORCH_CHECK` on missing `return_complex`) (**O**, CLM-030).
- Scope: static reading; nothing was trained or executed at these commits.

### LAYER 2: ENGINEERING PRACTICE LAYER

## 06 Engineering Labs

All labs follow `PREDICT → BUILD → MEASURE → EXPLAIN → BREAK → IMPROVE → FALSIFY`.

### LAB A — Frame, Sample and Upsampling Accounting

- **Hardware:** CPU.
- **Objective:** verify frame counts, output lengths and upsampling products for HiFi-GAN V1, BigVGAN v2 22 kHz and Vocos with dummy tensors.
- **Pre-Registered Hypothesis:** the measured lengths equal $1+\lfloor(N+2p-n_{\text{fft}})/h\rfloor$ and $h N_{\text{frames}}$ for every padding rule; any deviation traces to padding, not the network.
- **Independent Variables:** waveform length, padding rule (manual reflect versus centered), config.
- **Dependent Variables:** frame count, output samples, per-layer lengths, end trim.
- **Break & Falsify:** use an upsampling stack whose product is 240 with hop 256, and measure duration and pitch on a sine input. (Changing one rate of the pinned stacks cannot give 240, so use a small teaching stack such as $[16,4,2,2]$ with one rate changed.)
- **Alignment:** Lessons 9.1, 9.2 and 9.3.
- **Effort Estimate:** 3h.

### LAB B — Mel Contract Diff Harness

- **Hardware:** CPU.
- **Objective:** build a harness that computes HiFi-GAN-style (librosa, Slaney, $10^{-5}$), BigVGAN v2 full-band and Vocos-style (torchaudio, HTK, $10^{-7}$) mels from the same audio and reports per-field and per-band differences.
- **Pre-Registered Hypothesis:** shapes agree where band counts agree, but filterbank and log-value differences exceed 1 nat in at least half the bands for every cross-library pair (**H**, CLM-023).
- **Independent Variables:** $f_{\max}$, scale, norm, power, floor, padding, library version (including a librosa 0.10+ environment with HiFi-GAN's positional call, and PyTorch 1.13.1 versus 2.x for its `torch.stft` call without `return_complex`).
- **Dependent Variables:** filterbank matrix difference, band-centre table, max and mean absolute log difference per band, frame count, exception or warning raised.
- **Break & Falsify:** change exactly one field at a time; the hypothesis fails if a single-field change other than floor shows sub-0.1-nat differences everywhere.
- **Alignment:** Lesson 9.5 and Incident 09.1.
- **Effort Estimate:** 4h.

### LAB C — Vocoder Families under Matched and Mismatched Contracts

- **Hardware:** COLAB-GPU optional; CPU works for short clips.
- **Objective:** re-synthesize held-out speech with HiFi-GAN V1, BigVGAN v2 (full-band and `fmax8k`) and Vocos, first with each model's own mel, then with deliberately mismatched mels.
- **Pre-Registered Hypothesis:** matched contracts beat mismatched ones on every proxy; $f_{\max}$ and scale/norm mismatches degrade more than floor-only mismatch (**H**, CLM-023).
- **Independent Variables:** vocoder, mel contract condition, speaker/material slice (read speech, expressive, singing).
- **Dependent Variables:** mel L1 under each vocoder's own extractor, log-f0 RMSE, voicing error, an automatic MOS proxy, and a small blind listening panel; report paired differences with uncertainty.
- **Break & Falsify:** include a singing slice to probe the phase weakness argued for Fourier heads (**O**, CLM-026); the prediction that it shows up as larger log-f0 RMSE for Vocos than for BigVGAN is yours to test, not a reported result.
- **Alignment:** Lessons 9.4 and 9.6.
- **Effort Estimate:** 4h.

### LAB D — RTF and First-Audio Delay

- **Hardware:** CPU; GPU optional.
- **Objective:** measure RTF and time to first audio for two vocoders, offline and in chunked mode.
- **Pre-Registered Hypothesis:** first-audio delay is dominated by $(C+L)h/f_s$ for small models and does not track offline RTF.
- **Independent Variables:** chunk size, lookahead, threads, precision, device, warm-up policy.
- **Dependent Variables:** RTF per utterance, first-audio delay distribution (p50/p95), boundary artifacts at chunk edges.
- **Break & Falsify:** include the first call in timing once and show the difference; remove chunk overlap and measure clicks.
- **Alignment:** Lesson 9.7.
- **Effort Estimate:** 3h.

### LAB E — Fine-Tuning on Predicted Mels

- **Hardware:** COLAB-GPU.
- **Objective:** fine-tune a HiFi-GAN-family vocoder on teacher-forced mels from your acoustic model and compare with the ground-truth-mel checkpoint and a universal BigVGAN with matching $f_{\max}$.
- **Pre-Registered Hypothesis:** fine-tuning improves paired quality on predicted mels for held-out speakers and texts without regressing ground-truth-mel quality beyond a declared margin (**H**, CLM-024).
- **Independent Variables:** fine-tuning steps, base checkpoint, speakers held out.
- **Dependent Variables:** paired proxy/listening scores, mel L1 against predicted and ground-truth mels, regression on ground-truth mels.
- **Break & Falsify:** fine-tune on mels from a mismatched extractor and show that the fine-tune absorbs, but does not remove, the mismatch.
- **Alignment:** Lessons 9.5 and 9.7.
- **Effort Estimate:** 3h.

**Runnable arithmetic check (CPU, synthetic; not a quality experiment):**
```python
import math

# Lesson 9.1: frame accounting
def frames(n, nfft, hop, pad):
    return 1 + (n + 2 * pad - nfft) // hop
N = 220500
assert frames(N, 1024, 256, (1024 - 256) // 2) == 861
assert frames(N, 1024, 256, 512) == 862
assert 861 * 256 == 220416 and N - 220416 == 84
assert 862 * 256 == 220672 and 220672 - N == 172
assert round(84 / 22050 * 1000, 1) == 3.8 and round(172 / 22050 * 1000, 1) == 7.8
assert round(22050 / 256, 2) == 86.13 and 24000 / 256 == 93.75
assert frames(72000, 1024, 256, 512) == 282 and 282 * 256 == 72192

# Lesson 9.2: receptive field and mu-law
R = lambda b: 1 + 1023 * b
assert R(1) == 1024 and 1024 / 16000 * 1000 == 64
assert R(3) == 3070 and round(R(3) / 16, 1) == 191.9
assert R(4) == 4093 and round(R(4) / 16, 1) == 255.8
assert 0.240 * 16000 == 3840
assert R(2) == 2047 and round(R(2) / 24, 1) == 85.3
assert R(5) == 5116 and round(R(5) / 24, 1) == 213.2
mu = 255
f = lambda x: math.copysign(math.log(1 + mu * abs(x)) / math.log(1 + mu), x)
level = lambda y: round((y + 1) / 2 * 255)
assert round(f(0.01), 4) == 0.2285 and level(f(0.01)) == 157
assert round((0.01 + 1) / 2 * 255, 1) == 128.8 and level(0.01) == 129
assert round(mu / math.log(1 + mu), 2) == 45.99
assert round(2 / 255 / (mu / math.log(1 + mu)), 6) == 0.000171
assert round(f(-0.5), 4) == -0.8757 and level(f(-0.5)) == 16

# Lesson 9.3: transposed-conv length rule and upsampling products
def tconv(L, k, u):
    p = (k - u) // 2
    return (L - 1) * u - 2 * p + (k - 1) + 1
L = 100
for k, u in zip([16, 16, 4, 4], [8, 8, 2, 2]):
    L = tconv(L, k, u)
assert L == 25600 == 256 * 100 and round(25600 / 22050, 3) == 1.161
L = 37
for k, u in zip([8, 8, 4, 4, 4, 4], [4, 4, 2, 2, 2, 2]):
    L = tconv(L, k, u)
assert L == 9472 == 256 * 37
assert 8 * 8 * 2 * 2 == 256 == 4 * 4 * 2 * 2 * 2 * 2 == 8 * 8 * 4
assert 5 * 4 * 4 * 3 == 240 and all((k - u) % 2 == 0 for k, u in zip([15, 8, 8, 9], [5, 4, 4, 3]))
assert 8192 // 256 == 32 and 65536 // 256 == 256

# Lesson 9.4: synthetic loss budget and MPD grid heights
hifi = 3.0 + 2 * 1.5 + 45 * 0.40
assert math.isclose(hifi, 24.0) and math.isclose(45 * 0.40 / hifi, 0.75)
big = 3.0 + 2 * 1.5 + 15 * 0.40
assert math.isclose(big, 12.0) and math.isclose(15 * 0.40 / big, 0.5)
assert math.isclose(3 + 3 + 45 * 0.25, 17.25) and round(45 * 0.25 / 17.25, 3) == 0.652
assert math.isclose(3 + 3 + 15 * 0.25, 9.75) and round(15 * 0.25 / 9.75, 3) == 0.385
assert [math.ceil(8192 / p) for p in (2, 3, 5, 7, 11)] == [4096, 2731, 1639, 1171, 745]

# Lesson 9.5: mel contract arithmetic
htk = lambda hz: 2595 * math.log10(1 + hz / 700)
htk_inv = lambda m: 700 * (10 ** (m / 2595) - 1)
FSP, STEP = 200 / 3, math.log(6.4) / 27
sl = lambda hz: hz / FSP if hz < 1000 else 15 + math.log(hz / 1000) / STEP
sl_inv = lambda m: m * FSP if m < 15 else 1000 * math.exp(STEP * (m - 15))
def points(n, fmax, fwd, inv):
    a, b = fwd(0.0), fwd(fmax)
    return [inv(a + (b - a) * i / (n + 1)) for i in range(n + 2)]
assert round(sl(8000), 2) == 45.25 and round(sl(11025), 2) == 49.91
s8, s11 = points(80, 8000, sl, sl_inv), points(80, 22050 / 2, sl, sl_inv)
centre = lambda pts, j: pts[j + 1]
assert [round(centre(s8, j)) for j in (20, 40, 60, 79)] == [782, 1722, 3711, 7699]
assert [round(centre(s11, j)) for j in (20, 40, 60, 79)] == [863, 2025, 4725, 10568]
assert round(centre(s11, 40) / centre(s8, 40), 3) == 1.176
assert round(centre(s11, 70) / centre(s8, 70), 3) == 1.325
assert round(centre(s8, 70)) == 5449 and round(centre(s11, 70)) == 7218
assert sum(centre(s11, j) / centre(s8, j) > 1.17 for j in range(80)) == 41
assert round(centre(s11, 79) / centre(s8, 79), 2) == 1.37
scale0, scale79 = 2 / (s8[2] - s8[0]), 2 / (s8[81] - s8[79])
assert round(scale0, 5) == 0.02685 and round(scale79, 5) == 0.00338
assert round(math.log(scale0), 3) == -3.617 and round(math.log(scale79), 3) == -5.689
assert round(math.log(scale0) - math.log(scale79), 2) == 2.07
h8, h11 = points(80, 8000, htk, htk_inv), points(80, 11025, htk, htk_inv)
assert round(centre(h8, 0), 1) == 22.1 and round(centre(s8, 0), 1) == 37.2
assert round(centre(h8, 79)) == 7734
assert round(centre(h8, 40)) == 1806 and round(centre(s8, 40)) == 1722
assert min(j for j in range(80) if centre(s11, j) / centre(s8, j) > 1.17) == 39
assert [round(centre(h8, j)) for j in (40, 70)] == [1806, 5674]
assert [round(centre(h11, j)) for j in (40, 70)] == [2215, 7579]
assert round(centre(h11, 40) / centre(h8, 40), 2) == 1.23 and round(centre(h11, 70) / centre(h8, 70), 2) == 1.34
assert round(math.log(1e-5), 3) == -11.513 and round(math.log(1e-7), 3) == -16.118
assert round(math.log(1e-5) - math.log(1e-7), 3) == round(math.log(100), 3) == 4.605

# Lesson 9.6: Fourier-head output size
assert 1024 + 2 == 2 * (1024 // 2 + 1) == 1026
assert 1026 * 93.75 == 96187.5 and round(96187.5 / 24000, 1) == 4.0
assert 514 * (16000 / 128) == 64250 and round(64250 / 16000, 2) == 4.02
assert round(6696.52 / 495.54, 1) == 13.5 and round(6696.52 / 98.61, 1) == 67.9
assert round(169.63 / 5.84, 1) == 29.0 and round(169.63 / 0.40) == 424
assert 4.11 - 4.08 < 0.05 and round(4.40 - 4.11, 2) == 0.29

# Lesson 9.7: RTF and streaming floor
assert math.isclose(0.005 + 0.150 + 0.060, 0.215)
assert round(0.215 / 8, 4) == 0.0269 and round(0.060 / 0.215 * 100, 1) == 27.9
assert round(1 / 167.86, 5) == 0.00596 and round(22.05 / 31.74, 3) == 0.695
assert round(31.74 / 22.05, 4) == 1.4395 and round(3701 / 22.05, 2) == 167.85
assert round((8 + 2) * 256 / 22050 * 1000, 1) == 116.1
assert 0.032 * 16000 == 512
assert round(4 * 256 / 24000 * 1000, 1) == 42.7
assert round(4.18 - 3.91, 2) == 0.27 and round(4.23 - 4.18, 2) == 0.05
assert round(1 / 5.84, 3) == 0.171 and round(1 / 169.63, 4) == 0.0059 and 1 / 0.40 == 2.5
print("ok")
```

## 07 Break / Incident Scenarios

### Incident 09.1 — The Upgrade That Made Every Voice Sound Thin

**Incident Symptoms:**
A team replaces its HiFi-GAN V1 checkpoint with a BigVGAN v2 22 kHz 80-band checkpoint "because it is universal", and in the same release rebuilds the training image, which pulls a newer librosa. The acoustic model is unchanged. Nothing errors in serving. Listeners report thinner, slightly "lifted" voices with harsh high frequencies; automatic WER is unchanged; a quality proxy drops on every speaker. The training job for the next acoustic model fails with a `TypeError` inside `librosa.filters.mel`, and an engineer patches feature extraction to `torchaudio.transforms.MelSpectrogram` to unblock it.

**Diagnostic Protocol (Task):**
1. **Form Competing Hypotheses:**
   - $f_{\max}$ mismatch: acoustic model trained on $f_{\max}=8000$ mels, BigVGAN v2 full-band expects 11,025 (**O**, CLM-011, CLM-012);
   - library-convention change introduced by the torchaudio patch: HTK scale, no norm, power 2 by default (**O**, CLM-017);
   - library version break: librosa positional call fails on 0.10+ (**O**, CLM-018), and the pinned `torch.stft` call fails on PyTorch 2.0+ (**D**, CLM-031);
   - out-of-distribution vocoder behaviour on predicted mels (**O**, CLM-009);
   - loudness or resampling change elsewhere in the pipeline.
2. **Identify Missing Evidence:** the twelve-field mel contract of the acoustic model's training data, the vocoder's `config.json`, library versions in both images, a stored reference mel for a fixed waveform, and before/after audio for the same text.
3. **Design Discriminating Measurements:**
   - diff the acoustic model's extractor against the vocoder's on one waveform (LAB B harness): band centres, filterbank, log values;
   - swap only the vocoder to the `fmax8k` variant and re-run the proxy;
   - re-extract training mels with the old librosa pinned and with the torchaudio patch and diff them;
   - resynthesize ground-truth mels (not predicted) with each vocoder to separate contract from predicted-mel effects.
4. **Rank Explanations:** the Lesson 9.5 arithmetic predicts that half the bands are displaced by more than 17% under the $f_{\max}$ mismatch, which matches "lifted, thin" timbre; the torchaudio patch would affect only the *next* acoustic model, not current serving. Rank $f_{\max}$ first for the live symptom and the patch first for the next release risk.
5. **Intervene:** serve `bigvgan_v2_22khz_80band_fmax8k_256x` or roll back to HiFi-GAN; revert the torchaudio patch; pin librosa and PyTorch, or convert the HiFi-GAN calls to keywords and `return_complex=True` with identical arguments; add the contract diff to CI.
6. **Remeasure:** proxy and paired listening on all speakers, contract diff equal within tolerance, a training-image test that recomputes the stored reference mel, and canary before full rollout.

### LAYER 3: MASTERY / ASSESSMENT LAYER

## 08 Mastery Assessment

### Enterprise Transfer Problem — Multi-Locale TTS Vocoder Consolidation

Your company runs three TTS stacks (22.05 kHz HiFi-GAN-based, 24 kHz Vocos-based, and a new flow-matching acoustic model) and wants one vocoder service with a 150 ms first-audio target on CPU and GPU pools.

**Required Deliverables:**
1. the twelve-field mel contract for each acoustic model, sourced to config lines and library versions;
2. a contract diff report (LAB B harness) for every acoustic-model/vocoder pair under consideration, with the band-centre and log-offset arithmetic of Lesson 9.5;
3. frame/sample accounting and upsampling checks for every candidate (LAB A);
4. the objective of the chosen vocoder traced to pinned source with every loss weight, including any internal constants (Lesson 9.4);
5. a quality comparison on matched contracts by slice (read, expressive, singing if relevant) with paired uncertainty (LAB C);
6. RTF and first-audio delay distributions on both pools with chunk and lookahead declared (LAB D);
7. a fine-tune versus universal-checkpoint decision with evidence (LAB E);
8. a CI and release plan: stored reference mels, pinned libraries, canary, rollback;
9. an incident diagnosis in the style of Incident 09.1 for one injected mismatch.

## 09 Required Evidence & Rubric

### Required Artifact: Vocoder Contract and Release Report

Submit contracts, extractor diffs, accounting checks, source trace of the objective, quality comparison, latency measurements, fine-tuning decision, CI tests and rollback plan.

### Rubric Dimensions

- **Mechanism:** *Insufficient* says "the vocoder turns mels into audio". *Competent* explains upsampling, discriminators and Fourier heads. *Strong* links each contract field to what the first layer learned and predicts the symptom of each mismatch.
- **Mathematics:** *Insufficient* quotes formulas. *Competent* computes frames, upsampling, receptive field and mel band centres. *Strong* uses those numbers to rank hypotheses before listening.
- **Source:** *Insufficient* cites the paper only. *Competent* traces configs and loss code at a commit. *Strong* finds internal constants (`loss*2`), loss-versus-input contracts (`fmax_for_loss`) and library defaults that apply implicitly.
- **Evaluation:** *Insufficient* one listening session. *Competent* paired proxies and listening per slice. *Strong* separates contract, model and system failures with discriminating swaps.
- **Performance:** *Insufficient* one mean RTF including warm-up. *Competent* RTF per utterance with hardware. *Strong* separates algorithmic delay, first-chunk compute and queueing.
- **Operations:** *Insufficient* unpinned libraries. *Competent* pinned versions. *Strong* reference-mel CI, canary and rollback of the acoustic-model/vocoder pair as one unit.

## 10 Capability Traceability Matrix

| Capability | Taught | Practiced | Assessed | Evidence (artifact reviewers open) |
|---|---|---|---|---|
| Frame and sample accounting | 9.1 | 9.1 Guided Practice; LAB A | Mastery deliverable 3 | LAB A length table per padding rule |
| Autoregressive baseline arithmetic | 9.2 | 9.2 Guided Practice; LAB A | Mastery deliverable 3 | Receptive-field and mu-law calculations |
| Upsampling contract | 9.3 | 9.3 Guided Practice; LAB A | Mastery deliverable 3 | Per-layer length trace for each candidate |
| GAN objective traced to source | 9.4 | 9.4 Guided Practice; LAB C | Mastery deliverable 4 | Loss equations with file/line for every weight |
| Mel contract mismatch quantification | 9.5 | 9.5 Guided Practice; LAB B | Mastery deliverables 1-2, 9; Incident 09.1 steps 3-4 | Contract tables, filterbank diff, band-centre table |
| GAN versus Fourier-head choice | 9.6 | 9.6 Guided Practice; LAB C | Mastery deliverable 5 | Slice-wise paired comparison with uncertainty |
| Latency and predicted-mel fine-tuning | 9.7 | 9.7 Guided Practice; LABs D, E | Mastery deliverables 6-8 | RTF/first-audio distributions; fine-tune decision record |

## 11 Exit Criteria & Module Wrap-Up

### Exit Criteria

A learner passes when they can write a complete mel contract from configs, compute frames and output samples for any padding rule, verify an upsampling stack, derive WaveNet's receptive field and mu-law levels, trace a GAN vocoder's loss weights to pinned code including internal constants, compute the band-centre and log-offset effect of an $f_{\max}$, scale, norm, power or floor mismatch, choose between GAN and Fourier-head vocoders with evidence, and report RTF and first-audio delay correctly.

### Module Wrap-Up (Final Mental Model Reconstruction)

A vocoder is a learned inverse of one feature map. Its architecture (sequential samples, upsampling convolutions, or a Fourier head) decides cost and failure texture; its training mel decides what its input *means*. Write the contract down, diff it numerically, measure latency as the user experiences it, and adapt the vocoder to the mels it will actually receive.

### Cost & Telemetry Hook

- [Lesson 22.1](../../advanced-ai-engineering/22-ai-economics/README.md): cost per audio hour for the vocoder stage at the declared RTF and hardware, reported against the quality target it must meet.
- [Lesson 23.1](../../advanced-ai-engineering/23-observability-reliability/README.md): emit vocoder checkpoint, mel-contract hash, librosa/torchaudio versions, chunk size, RTF and first-audio delay per request, so a contract change is visible before listeners report it.

## 12 Competency Targets

```yaml
competency:
  sfia: 5
  bloom: Evaluate -> Create
  solo: Relational -> Extended Abstract
  dreyfus: Competent
```
