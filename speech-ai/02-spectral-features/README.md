# Speech Module 02 — Spectral Features

## 00 Why This Module Exists

A pretrained speech encoder does not consume audio. It consumes a matrix of frames × feature bins that a specific frontend produced: a framing rule, a window, a padding convention, an FFT size, a filter bank, a log, a floor, and a normalization.
- Every one of those choices is a parameter of the model, even though none of them is stored in the checkpoint weights.
- Two libraries that both say "80-bin log-mel, 25 ms / 10 ms" can disagree on frame count, edge frames, filter shapes, log base, and dynamic-range floor.
- A shape mismatch fails loudly. Almost every other mismatch runs and silently degrades accuracy.

```mermaid
flowchart LR
    W["waveform<br/>(16 kHz float)"] --> P["pad / frame<br/>(center or snip_edges)"] --> S["window + FFT<br/>(power spectrum)"] --> M["mel filter bank<br/>(scale + norm)"] --> L["log + floor + scale"] --> X["model input<br/>(n_mels x frames)"]
    L --> C["DCT -> MFCC<br/>(optional)"]
    X --> A["SpecAugment<br/>(training only)"]
```
- Legend: FFT: fast Fourier transform; MFCC: mel-frequency cepstral coefficients; SpecAugment: time warp plus time and frequency masking of the log-mel matrix.

This module teaches one knowledge type: **the spectral feature contract**, from windowed STFT to log-mel and MFCC, and how to prove two implementations of it are the same.
- Sampling, quantization, resampling, channels, and loudness belong to Speech Module 01 (digital audio signals).
- Self-supervised encoders that learn directly from the waveform belong to Speech Module 03.
- What the encoder does with the frames (CTC, transducers, Whisper-style decoding) belongs to Speech Modules 05 and 06.
- Mel-spectrogram inversion for vocoders belongs to Speech Module 09.
- Token budgets for audio inside a multimodal LLM belong to core [Module 21](../../advanced-ai-engineering/21-multimodal-ai-systems/README.md).

*Notation note.* $f_s$ is the sample rate (Hz), $L$ the signal length (samples), $N$ the FFT size (`n_fft`), $h$ the hop (samples), $M$ the number of mel bins (`n_mels`), $t$ a frame index, $k$ an FFT bin index, $m$ a mel value, and $f$ a frequency in Hz.

**Research cutoff:** 2026-11-29. Code was read statically at the commits in §05 (nothing executed: no torch, NumPy, or librosa was installed on the verification machine). Every worked number in this module is reproduced with the Python standard library in the §06 check.
- Closed since the previous satellite revision: which Whisper checkpoints use 128 mel bins (**O**, CLM-005), and what `torch.stft` does by default (**O**, CLM-006, read from the pinned PyTorch source).
- Closed in the 2026-12-02 verification pass: the original PCEN constants, read from Wang et al. (ICASSP 2017) (**O**, CLM-023); publication venues and bibliographic details, including Davis and Mermelstein (1980) and Slaney's Auditory Toolbox report (**O**, CLM-027); the torchaudio and librosa hop defaults (**O**, CLM-007, CLM-013); the source of HF's "~8x slower" comment (**O**, CLM-016); and the bodies of two 2025–2026 papers (**O**, CLM-031).
- Nothing in this module remains `TODO_VERIFY`. The MFCC DCT is presented as librosa's implementation at its pinned commit, not as Davis and Mermelstein's exact transform, because that paper's body was not read.
- No paper was found that quantifies cross-library mel-extraction differences. This module does not cite one; it teaches you to measure the difference yourself.

**Module Orientation**

- **Engineering problem:** make the feature matrix a model receives reproducible bit-for-bit (or within a declared tolerance) from a waveform, across training, serving, and streaming code paths and across libraries.
- **What you will do:**
  - predict frame counts and resolutions by hand under three padding conventions;
  - rebuild HTK, Kaldi, and Slaney mel filter banks from their formulas;
  - trace Whisper's log-mel frontend at a pinned commit and reproduce its log/floor/scale arithmetic;
  - compute MFCCs and show why two "MFCC" implementations are not interchangeable;
  - build a parity harness that localizes the first stage where two frontends diverge;
  - connect frame rate to encoder sequence length and to SpecAugment's mask sizes.
- **Environment:** Python 3.10+, NumPy, and at least two of `librosa`, `torchaudio`, `transformers` (all pinned in a lock file), CPU only. A small set of clean, noisy, and telephony clips plus synthetic tones.
- **Evidence rule:** separate source observations (**O**), derivations (**D**), and hypotheses that need measurement (**H**). Numbers from papers are author-reported and scoped to their setups.
- **If You Only Have One Week**: Lessons 2.2, 2.3, and 2.6. They cover the three places where frontend bugs actually live: padding/frame count, mel scale and normalization, and cross-library parity.

## 01 Baseline Assumptions

- Core [Module 00](../../advanced-ai-engineering/00-scientific-ai-engineering/README.md): paired comparisons, the observation/derivation/hypothesis split, and changing one factor at a time.
- Core [Module 01](../../advanced-ai-engineering/01-foundation-model-internals/README.md): sequence length and why self-attention cost grows with its square.
- Speech Module 01: sample rate, sample scaling (int16 versus float in $[-1, 1]$), mono downmix, and resampling. This module assumes a correct 16 kHz float waveform arrives at its input.
- Mathematical prerequisites: complex numbers and magnitude, the discrete Fourier transform as a tool (not derived), logarithms in several bases, and matrix–vector products.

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
  security: AWARENESS
  economics: SELECTIVE
  architecture_tradeoff: REQUIRED
  research_connection: SELECTIVE

estimated_effort:
  instruction: 5h
  guided_practice: 3h
  labs: 12h
  assessment: 2h
  source_trace: 1.5h
  total: 23.5h
```

Lesson instruction totals 300m (40 + 45 + 45 + 45 + 40 + 50 + 35); guided practice totals 180m (25 + 25 + 30 + 25 + 20 + 30 + 25). LABs A–E total 12h (2 + 2.5 + 2.5 + 3 + 2). The 1.5h source-trace budget covers the five pinned repositories in §05, counted once.

The learner must be able to state a complete feature contract, predict frame counts and filter-bank properties from it, reproduce a reference frontend within a declared tolerance, localize the stage where two frontends diverge, and explain which divergences fail loudly and which degrade silently.

### LAYER 1: KNOWLEDGE / INSTRUCTIONAL LAYER

## 03 Knowledge Map

```mermaid
flowchart TD
    IN["<b>16 kHz float waveform</b>"]
    FR["<b>Framing</b><br/>n_fft, hop, padding mode"]
    WIN["window<br/>(Hann periodic / Povey)"]
    PS["power spectrum<br/>|X|^2, N/2+1 bins"]
    FB["<b>Mel filter bank</b><br/>scale, edges, norm"]
    LOG["<b>Log + floor + normalize</b>"]
    MF["DCT-II -> MFCC"]
    OUT["feature matrix<br/>+ contract manifest"]
    ENC["encoder frame rate<br/>(conv stride)"]

    IN --> FR --> WIN --> PS --> FB --> LOG --> OUT
    LOG --> MF --> OUT
    OUT --> ENC
```
- Legend: Povey: Kaldi's default window, a Hann window raised to the power 0.85; DCT-II: type-II discrete cosine transform.

Keep three failure classes separate:

1. **Shape failures:** the matrix has the wrong number of bins or frames. They usually crash (wrong `n_mels`) or misalign timestamps (wrong frame count).
2. **Value failures with the right shape:** padding mode, mel scale, filter normalization, log base, floor, or scaling differ. The model runs; accuracy drops.
3. **Statistic failures:** the frontend depends on the whole input (a per-input maximum, a mean/variance), so the same audio produces different features when it is chunked or streamed.

Lessons 2.1–2.2 fix the frame grid, 2.3–2.5 fix the values on it, 2.6 proves parity, and 2.7 connects the grid to the encoder and to augmentation.

## 04 Lessons

### Lesson 2.1 — Frames, Windows, and the Short-Time Fourier Transform

**Engineering Question:**
What does one feature frame actually contain, and what time and frequency resolution does the frontend contract buy?

**Concepts & Definitions:**

- **Frame:** a block of $N$ consecutive samples (`n_fft` or the window length). **Hop** $h$: samples between the starts of consecutive frames. Frame rate is $f_s/h$ frames per second.
- **Window $w[n]$:** a taper multiplied into each frame before the FFT, so frame edges do not create spurious high-frequency energy.
  - **Hann, periodic:** `torch.hann_window(N)` defaults to `periodic=True`, which equals a symmetric Hann of length $N+1$ with the last sample dropped (**O**, CLM-006).
  - **Povey (Kaldi):** $w[n]=\left(0.5-0.5\cos\frac{2\pi n}{N-1}\right)^{0.85}$, "like hamming but goes to zero at edges" (**O**, CLM-019).
- **STFT:** for each frame $t$, the DFT of the windowed frame. **Power spectrum:** $|X_t[k]|^2$. For a real signal only the $N/2+1$ non-negative frequency bins are kept ("one-sided").
- **Frequency resolution** $\Delta f=f_s/N$: spacing between FFT bins. **Window duration** $N/f_s$: the time span one frame summarizes.
- **Pre-emphasis:** a first-difference filter $y[n]=x[n]-a\,x[n-1]$ that tilts the spectrum toward high frequencies. Kaldi's default is $a=0.97$; Whisper applies none (**O**, CLM-008, CLM-003).

The STFT used by every library in this module is:

$$
X_t[k]=\sum_{n=0}^{N-1} w[n]\;x_p[t\,h+n]\;e^{-j2\pi kn/N},\qquad P_t[k]=|X_t[k]|^2,\qquad k=0,\dots,\tfrac{N}{2}
$$

where:

- $x_p$ is the (possibly padded) signal; Lesson 2.2 defines how it is padded;
- $t$ is the frame index and $h$ the hop, so frame $t$ starts at sample $t\,h$ of $x_p$;
- $w[n]$ is the window, $N$ the FFT size, $k$ the frequency bin, with bin $k$ at frequency $k\,f_s/N$;
- $P_t[k]$ is the power spectrum (Whisper uses power, `abs() ** 2`) (**O**, CLM-003).

*Step-by-step reading.*

1. Pick frame $t$: samples $t h,\dots,t h+N-1$ of the padded signal.
2. Multiply sample-by-sample by the window. With Hann, samples near the frame edges are scaled toward 0.
3. Correlate with $N$ complex sinusoids. Bin $k$ measures energy near $k f_s/N$ Hz.
4. Keep bins $0..N/2$; the rest mirror them for real input. That is $N/2+1$ bins.
5. Square the magnitude to get power.

**Mechanism Explanation:**

The time–frequency trade-off is a fixed product: a window of $N$ samples lasts $N/f_s$ seconds and resolves frequencies $f_s/N$ apart, so $\Delta f \cdot (N/f_s) = 1$ (**D**, CLM-010).
- A 25 ms window resolves 40 Hz. That separates harmonics of most voices (fundamentals roughly 80–300 Hz) but smears a 5 ms plosive burst over the frame.
- Speech frontends settled on about 25 ms windows with 10 ms hops: Whisper's paper states "25-millisecond windows with a stride of 10 milliseconds" (**O**, CLM-001), and Conformer uses "80-channel filterbanks features computed from a 25ms window with a stride of 10ms" (**O**, CLM-024).
- The hop sets the frame rate; the frame rate becomes the encoder's sequence length (Lesson 2.7). Halving the hop doubles the frames but adds no frequency resolution.

The window shape is a contract field, not a detail:
- Hann periodic (Whisper via `torch.hann_window`, librosa's default `window="hann"`) and Povey (Kaldi) give different weights to every sample of the frame.
- At a quarter of the frame ($n=100$ of 400), periodic Hann gives 0.5 while Povey gives $0.5020^{0.85}=0.5566$: the same sample enters the FFT about 11% louder (**D**, CLM-010).

Pre-emphasis changes the spectral tilt. With $a=0.97$, the filter's magnitude response is $|1-0.97e^{-j\omega}|$: $0.03$ at DC and $1.97$ at Nyquist, a tilt of $20\log_{10}(1.97/0.03)=36.3$ dB (**D**, CLM-010). Features with and without pre-emphasis differ in every frame and every bin.

**Quantitative Model / Derivation:**

$$
\Delta f=\frac{f_s}{N},\qquad B=\frac{N}{2}+1,\qquad r=\frac{f_s}{h}
$$

where:

- $\Delta f$ is bin spacing in Hz; $B$ is the number of one-sided bins; $r$ is the frame rate in frames per second.

*Step-by-step for the Whisper contract* ($f_s=16{,}000$, $N=400$, $h=160$; constants `N_FFT = 400` and `HOP_LENGTH = 160` in `whisper/audio.py`, **O**, CLM-002):

1. Window duration $400/16{,}000=25$ ms; hop $160/16{,}000=10$ ms.
2. $\Delta f=16{,}000/400=40$ Hz.
3. $B=400/2+1=201$ bins, matching HF's `num_frequency_bins=1 + n_fft // 2` (**O**, CLM-016).
4. $r=16{,}000/160=100$ frames per second.

*Kaldi contrast.* Kaldi frames 25 ms = 400 samples but, with `round_to_power_of_two=True`, zero-extends each frame to a 512-point FFT (**O**, CLM-008). That gives $512/2+1=257$ bins spaced $16{,}000/512=31.25$ Hz apart. The window still lasts 25 ms, so true resolution does not improve; the extra bins interpolate (**D**, CLM-010).

**Break cases:**
- calling `torch.stft` without a `window`: the source documents that `None` means a rectangular window of ones (**O**, CLM-006);
- a symmetric Hann where the reference used periodic (or the reverse);
- pre-emphasis applied in training (Kaldi recipe) but not at serving;
- `win_length < n_fft` in one library and equal in another.

**Worked Example (one 25 ms frame, two windows):**
*Input.* A 400-sample frame, sample index $n=100$ (a quarter of the way in).

*Steps.*
- Periodic Hann at $N=400$ uses the symmetric formula with $N+1=401$: $0.5-0.5\cos(2\pi\cdot100/400)=0.5$.
- Povey uses $N-1=399$ in the cosine and raises to 0.85: $0.5-0.5\cos(2\pi\cdot100/399)=0.5020$, and $0.5020^{0.85}=0.5566$.

*Result.* The same sample is weighted 0.5 by Whisper's window and 0.5566 by Kaldi's. Every frame's spectrum differs before any filter bank is applied.

*Interpretation and limits.* The window difference alone does not tell you how much WER changes; it tells you that parity tests must fix the window before comparing anything downstream.

**Knowledge Check:** Why does zero-extending a 400-sample frame to a 512-point FFT add bins but not frequency resolution?

**Guided Practice:** (a) For $f_s=8{,}000$ (telephony) with the same 25 ms / 10 ms contract, compute $N$, $h$, $\Delta f$, $B$, and $r$. (b) In your installed library, print the first five values of its default Hann window for length 400 and decide whether it is periodic or symmetric.

**Feedback Contract:**
- *Expected Evidence*: (a) $N=200$, $h=80$, $\Delta f=40$ Hz, $B=101$, $r=100$ frames/s. (b) The printed values and the library's `periodic`/`sym` argument named explicitly.
- *Common Failure*: assuming "25 ms window" fixes the FFT size (Kaldi rounds to 512), or assuming all libraries default to the same Hann variant.
- *Diagnostic Hint*: compare `window[1]` between libraries: periodic and symmetric Hann of the same length differ there.
- *Concept to Revisit*: Window function; frequency resolution.

**Learning Outcome:** Predict bins, bin spacing, and frame rate from a frontend contract, and name the window and pre-emphasis fields that make two contracts differ.

*(Effort: 40m instruction, 25m practice)*

### Lesson 2.2 — Padding and Frame-Count Conventions

**Engineering Question:**
For the same clip and the same `n_fft`/hop, why do libraries return different numbers of frames, and which frames carry different values?

**Concepts & Definitions:**

- **Center padding (`center=True`):** pad $N/2$ samples on both ends so frame $t$ is centered on sample $t\,h$ of the original signal.
- **Pad mode:** what the padded samples contain.
  - `"reflect"`: mirror the signal around its first/last sample. Default in `torch.stft`, `torchaudio.transforms.MelSpectrogram`, and HF `audio_utils.spectrogram` (**O**, CLM-006, CLM-013, CLM-016).
  - `"constant"`: zeros. Default in `librosa.stft` at the pinned commit (`pad_mode="constant"`, with `center=True`) (**O**, CLM-007).
- **`snip_edges=True` (Kaldi default):** no padding at all; only frames that fit entirely inside the signal are produced (**O**, CLM-008).
- **Edge frame:** a centered frame whose window reaches into the padded region, so its values depend on the pad mode.

$$
T_{\text{center}} = 1+\left\lfloor \frac{L}{h}\right\rfloor,\qquad
T_{\text{snip}} = 1+\left\lfloor \frac{L-N}{h}\right\rfloor \quad (L\ge N)
$$

where:

- $L$ is the signal length in samples, $N$ the frame/FFT length, $h$ the hop;
- $T$ is the number of frames returned.

The pinned PyTorch source documents exactly these two formulas for `center=True` and `center=False` (**O**, CLM-006).

*Step-by-step derivation.*

1. Without padding, frames start at $0,h,2h,\dots$ and the last start must satisfy $t h + N \le L$, so $t\le (L-N)/h$. Counting $t=0..\lfloor (L-N)/h\rfloor$ gives $T_{\text{snip}}$.
2. Center padding makes the padded length $L+2\lfloor N/2\rfloor = L+N$ for even $N$. Substituting $L+N$ for $L$ in step 1 gives $1+\lfloor L/h\rfloor$.
3. Edge frames at the start: centered frame $t$ covers original samples $t h - N/2$ to $t h + N/2 - 1$. It reads padding when $t h < N/2$, i.e. $t < N/(2h)$. librosa computes this count as `start_k = int(np.ceil(n_fft // 2 / hop_length))` (**O**, CLM-007).
4. Edge frames at the end: frame $t$ reads padding when $t h + N/2 > L$.

**Mechanism Explanation:**

Whisper calls `torch.stft(audio, N_FFT, HOP_LENGTH, window=window, return_complex=True)` without a `center` argument (**O**, CLM-003). At the pinned PyTorch commit, `stft` has `center: bool = True, pad_mode: str = "reflect"` and executes `pad = int(n_fft // 2)` followed by `F.pad(..., [pad, pad], pad_mode)` (**O**, CLM-006). So Whisper's frames are centered and reflect-padded; it then drops the last frame with `stft[..., :-1]` (**O**, CLM-003).

Three conventions therefore coexist:

| Library (pinned) | Default padding | Frames for $L$ samples | Edge-frame content |
|---|---|---|---|
| `torch.stft`, Whisper, HF `WhisperFeatureExtractor`, torchaudio `MelSpectrogram` | center, reflect | $1+\lfloor L/h\rfloor$ (Whisper then drops 1) | mirrored signal |
| `librosa.stft` | center, constant (zeros) | $1+\lfloor L/h\rfloor$ | half signal, half zeros |
| Kaldi / `torchaudio.compliance.kaldi` | `snip_edges=True`, no padding | $1+\lfloor (L-N)/h\rfloor$ | none (no edge frames) |

- librosa and torch agree on the **count** but not on the **values** of the edge frames.
- Kaldi disagrees on the count *and* on the grid: its frame $j$ is centered at sample $j h + N/2$, while centered frame $t$ is at $t h$. With $N/2=200$ and $h=160$ the Kaldi grid is offset by $200/160=1.25$ centered frames (12.5 ms), so no Kaldi frame lines up with any centered frame (**D**, CLM-009).
- Whisper additionally zero-pads every input to 30 s with `pad_or_trim` before the STFT (Speech Module 06 covers windows), so for short clips the reflect padding at the *end* mirrors zeros, not speech.

**Quantitative Model / Derivation:**

*7.3 s clip at 16 kHz, $N=400$, $h=160$* (**D**, CLM-009):

1. $L=7.3\times16{,}000=116{,}800$ samples.
2. Centered (torch, HF, librosa): $T=1+\lfloor116{,}800/160\rfloor=1+730=731$.
3. Kaldi `snip_edges`: $T=1+\lfloor(116{,}800-400)/160\rfloor=1+\lfloor727.5\rfloor=728$.
4. Disagreement: **3 frames** from the padding convention alone.
5. Edge frames under centering: start frames with $160t<200$, i.e. $t\in\{0,1\}$; end frames with $160t+200>116{,}800$, i.e. $t>728.75$, so $t\in\{729,730\}$. **4 of 731 frames** differ between librosa (zeros) and torch (reflect); the other 727 are identical given identical windows and filters.

*30 s Whisper window:* $L=480{,}000$, centered $T=3{,}001$; after `[:-1]`, $3{,}000$ = `N_FRAMES` (**O**, CLM-002; **D**, CLM-009).

**Break cases:**
- frame-level labels (alignments, VAD, diarization) computed on a Kaldi grid and applied to centered features: 3 frames short and 12.5 ms offset;
- word timestamps that assume frame $t$ starts at $t h$ when it is centered there;
- a streaming implementation that pads each chunk (Lesson 2.4 and Speech Module 11);
- utterance-initial and final words, where the 4 edge frames sit, behaving differently between a training library and a serving library (**H**, CLM-028).

**Worked Example (the dossier finding, end to end):**
*Input.* The same 7.3 s, 16 kHz clip through three frontends with $N=400$, $h=160$.

*Steps.*
- `torch.stft` default: 731 frames; frames 0, 1, 729, 730 include mirrored samples.
- `librosa.stft` default: 731 frames; the same four frames include zeros instead. The first frame is half zeros, so its low-energy bins sit near the log floor instead of reflecting speech energy.
- Kaldi `fbank` default: 728 frames, first centered at sample 200, no padded samples anywhere.

*Result.* Shape check passes for torch versus librosa (731 = 731) yet four frames differ; shape check fails for either versus Kaldi (731 ≠ 728).

*Interpretation and limits.* The arithmetic is exact. How much a 4-frame edge difference matters for a given model is an empirical question (**H**, CLM-028); a parity test must at least report edge and interior frames separately so a small global error is not hiding a large edge error.

**Knowledge Check:** Two libraries return the same frame count. List two reasons their matrices can still differ in the first frame.

**Guided Practice:** For a 1.0 s clip at 16 kHz with $N=400$, $h=160$: compute centered and snip-edges frame counts, list the centered edge frames, and state how many interior frames should match exactly between zero and reflect padding.

**Feedback Contract:**
- *Expected Evidence*: $L=16{,}000$; centered $1+100=101$; snip $1+\lfloor15{,}600/160\rfloor=1+97=98$; start edge frames $t\in\{0,1\}$; end edge frames $160t+200>16{,}000\Rightarrow t\ge 99$, so $\{99,100\}$; 97 interior frames identical.
- *Common Failure*: assuming every library centers with the same pad mode, or comparing only shapes.
- *Diagnostic Hint*: diff frame 0 and frame 2 separately. A difference only in frame 0 (and the last frames) is a pad-mode difference; a difference everywhere is upstream (window, scaling) or downstream (filters, log).
- *Concept to Revisit*: Center padding; edge frame.

**Learning Outcome:** Predict frame counts and edge frames for any padding convention and use them to localize a parity failure.

*(Effort: 45m instruction, 25m practice)*

### Lesson 2.3 — Mel Scales and Filter Banks

**Engineering Question:**
Given the same `n_mels`, why do HTK, Kaldi, and Slaney filter banks put their filters in different places with different heights, and how do you prove which one a model was trained with?

**Concepts & Definitions:**

- **Mel scale:** a warping of frequency that spaces filters densely at low frequencies and sparsely at high ones. The perceptual origin is commonly credited to Stevens and Volkmann's pitch-scaling experiments (not read for this module; nothing below depends on it). The MFCC pipeline is credited to Davis and Mermelstein (IEEE Trans. ASSP 28(4), 1980), and librosa's default scale replicates Slaney's Auditory Toolbox (Interval Research technical report, version 2, 1998) (**O**, CLM-027). Neither primary text was read, so the formulas below are taken from the pinned implementations.
- **HTK mel** (librosa `htk=True`): $m=2595\log_{10}(1+f/700)$ (**O**, CLM-011).
- **Kaldi mel:** $m=1127\ln(1+f/700)$, the same curve written with a natural log (**O**, CLM-011).
- **Slaney mel** (librosa default, `htk=False`): linear below 1 kHz, logarithmic above, with `f_sp = 200.0 / 3`, `min_log_hz = 1000.0`, and `logstep = np.log(6.4) / 27.0` (**O**, CLM-011).
- **Triangular filter bank:** $M$ triangles whose $M+2$ edge frequencies are equally spaced on the mel scale between `fmin` and `fmax`.
- **Filter normalization:** `norm="slaney"` multiplies each triangle by $2/(f_{i+2}-f_i)$ ("approx constant energy per channel"); `norm=None` leaves peak height 1 (**O**, CLM-012).

$$
m_{\text{HTK}}(f)=2595\log_{10}\!\left(1+\frac{f}{700}\right)=1127\ln\!\left(1+\frac{f}{700}\right)
$$

$$
m_{\text{Slaney}}(f)=\begin{cases}\dfrac{f}{f_{sp}}, & f<1000\\[2ex] \dfrac{1000}{f_{sp}}+\dfrac{\ln(f/1000)}{\ln(6.4)/27}, & f\ge1000\end{cases}\qquad f_{sp}=\frac{200}{3}
$$

where:

- $f$ is frequency in Hz; $m$ is in mels, but HTK mels and Slaney mels are **different units** (HTK maps 1 kHz to 1000, Slaney to 15);
- $f_{sp}$ is Hz per mel in the linear region, so $1000/f_{sp}=15$ mels at the breakpoint;
- $\ln(6.4)/27$ is the log step per mel above 1 kHz.

*Step-by-step.*

1. $2595\log_{10}(x)=2595\ln(x)/\ln 10=1127.0\ln(x)$, so HTK and Kaldi are one curve with rounded constants.
2. Slaney below 1 kHz: $1000\cdot 3/200=15$.
3. Slaney at 8 kHz: $15+\ln 8/(\ln 6.4/27)=15+2.0794/0.06875=45.25$.
4. HTK at 8 kHz: $2595\log_{10}(1+8000/700)=2840.0$.

**Mechanism Explanation:**

librosa's `filters.mel` (pinned) computes `mel_f = mel_frequencies(n_mels + 2, fmin=fmin, fmax=fmax, htk=htk)` (edges in Hz, equally spaced in mels), builds each triangle by linear interpolation on the FFT bin frequencies, and with `norm == "slaney"` multiplies by `enorm = 2.0 / (mel_f[2 : n_mels + 2] - mel_f[:n_mels])` (**O**, CLM-012). Defaults: `n_mels=128`, `fmax=None` meaning $f_s/2$, `htk=False`, `norm="slaney"` (**O**, CLM-012).

Whisper's filters were saved from `librosa.filters.mel(sr=16000, n_fft=400, n_mels=80)` and `n_mels=128`, with no `htk` or `norm` arguments, so they are Slaney-scale, Slaney-normalized, 0–8 kHz (**O**, CLM-004). HF's reimplementation states it explicitly: `norm="slaney", mel_scale="slaney"`, `min_frequency=0.0`, `max_frequency=8000.0` (**O**, CLM-016).

The defaults that break parity:
- torchaudio `MelSpectrogram` defaults to `mel_scale="htk"`, `norm=None`, `n_mels=128` (**O**, CLM-013).
- Kaldi `fbank` uses the 1127-ln scale, `low_freq=20`, `high_freq=0` (meaning Nyquist), 23 bins by default in the torchaudio port, on a 512-point FFT grid (**O**, CLM-008, CLM-019).
- So "80 mel bins" with torchaudio defaults, librosa defaults, and Kaldi defaults gives three different matrices of filter weights.

**Quantitative Model / Derivation:**

*How much of the scale sits below 1 kHz* (**D**, CLM-014):
- HTK: $1000/2840.0=35.2\%$ of the 0–8 kHz mel range.
- Slaney: $15/45.25=33.2\%$.
- With $M=80$ Slaney filters, 26 filter centers lie below 1 kHz; with $M=128$, 42 do.

*Can the filters resolve on a 40 Hz FFT grid?* With Slaney edges spaced $45.25/(M+1)$ mels apart, the linear region spaces edges $f_{sp}\cdot45.25/(M+1)$ Hz apart (**D**, CLM-014):
- $M=80$: 37.24 Hz between edges, so each low triangle (two edge spacings wide, 74.5 Hz) spans about two FFT bins.
- $M=128$: 23.38 Hz between edges. A low triangle is 46.8 Hz wide on a 40 Hz grid, so it may catch only one bin off its peak.
- Evaluating every Slaney-scale triangle on the bin grid $\{0,40,\dots,8000\}$ Hz: no filter is empty for either $M$ (on the HTK scale, $M=128$ leaves 4 filters empty), but the smallest peak weight is 0.481 for $M=80$ and 0.157 for $M=128$. Several 128-bin low filters are near-copies of one FFT bin. librosa warns about "Empty filters" when any triangle catches no bin (**O**, CLM-012).

*Slaney normalization of the first 80-bin filter:* edges at 0, 37.24, 74.48 Hz, so `enorm` $=2/74.48=0.02685$ (**D**, CLM-014). The normalization is per filter, so narrow low filters are scaled up relative to wide high ones; switching `norm` from `"slaney"` to `None` changes the relative weight of low and high bins.

**Break cases:**
- serving with torchaudio `MelSpectrogram()` defaults for a Whisper checkpoint: HTK scale, no area normalization, 128 bins;
- an 80-bin frontend for `large-v3`: Whisper asserts `n_mels in {80, 128}` and the encoder's first convolution is `Conv1d(n_mels, n_state, kernel_size=3, padding=1)` with `n_mels` from the checkpoint, so a wrong count fails on shape (**O**, CLM-004);
- correct count, wrong scale or norm: runs and degrades (**H**, CLM-029);
- a torchaudio report (issue #3661, open) says `melscale_fbanks` computes bin frequencies with `torch.linspace`, differently from librosa; treat it as a reason to diff filter matrices, not as a measured error size.

**Worked Example (mel spacing on two scales):**
*Input.* HTK and Slaney formulas, 0–8 kHz.

*Steps.*
- HTK: $m(1000)=1000.0$, $m(4000)=2146.1$, $m(8000)=2840.0$.
- Slaney: $m(1000)=15.0$, $m(8000)=45.25$.
- Edges for $M=80$ are equally spaced: HTK every $2840.0/81=35.06$ HTK-mels; Slaney every $45.25/81=0.5586$ Slaney-mels.

*Result.* Both scales devote about a third of the range to 0–1 kHz, yet the edge frequencies differ, so filter $i$ covers a different band in each.

*Interpretation and limits.* Similar shape does not mean similar features: the model's first layer learned weights for one specific set of edges and heights.

**Knowledge Check:** Why does `large-v3` with an 80-bin frontend crash, while `large-v3` with a 128-bin HTK, unnormalized filter bank runs?

**Guided Practice:** (a) Compute the Slaney mel of 2 kHz and 4 kHz. (b) Build an 80-bin Slaney filter bank from the formulas in plain Python, and compare it with your library's matrix (max absolute difference).

**Feedback Contract:**
- *Expected Evidence*: (a) $15+\ln2/0.06875=25.08$ and $15+\ln4/0.06875=35.16$. (b) Max difference near floating-point precision when scale, norm, fmin, fmax, and `n_fft` match; a large difference that disappears when you set `norm="slaney"` or `htk=False`.
- *Common Failure*: comparing HTK mels to Slaney mels numerically as if they were one unit; forgetting `fmax` defaults differ.
- *Diagnostic Hint*: compare the filter-bank matrices before comparing any features. If filters differ, nothing downstream will match.
- *Concept to Revisit*: Mel scale; filter normalization.

**Learning Outcome:** Reconstruct a filter bank from its declared scale, edges, and normalization and identify which of those fields a given library defaults differently.

*(Effort: 45m instruction, 30m practice)*

### Lesson 2.4 — Log Compression, Dynamic-Range Floors, and Normalization

**Engineering Question:**
After the filter bank, which nonlinear steps turn mel energies into model input, and which of them depend on the rest of the clip?

**Concepts & Definitions:**

- **Log compression:** replace energy $E$ by $\log E$ so a wide dynamic range becomes additive. The base matters: $\log_{10}$ (Whisper), $\ln$ (Kaldi), or decibels $10\log_{10}$ (librosa `power_to_db`, torchaudio `AmplitudeToDB`).
- **Absolute floor:** clamp before the log so silence is finite. Whisper clamps at $10^{-10}$ (**O**, CLM-003); Kaldi uses `max(x, epsilon)` with machine epsilon $1.19\times10^{-7}$ (**O**, CLM-008); librosa `power_to_db` uses `amin=1e-10` (**O**, CLM-017).
- **Relative floor (dynamic-range clamp):** clamp to (maximum − constant). Whisper uses `torch.maximum(log_spec, log_spec.max() - 8.0)`, i.e. 80 dB below the loudest value of the whole input (**O**, CLM-003); librosa uses `top_db=80.0` (**O**, CLM-017).
- **Affine scaling:** Whisper maps to roughly $[-1,1]$ with $(x+4)/4$ (**O**, CLM-003). The paper describes this as global scaling "to be between -1 and 1 with approximately zero mean across the pre-training dataset" (**O**, CLM-001).
- **Mean/variance normalization (MVN/CMVN):** subtract a mean and divide by a standard deviation per bin, using training-set, per-utterance, or running statistics.
- **PCEN (per-channel energy normalization):** a learnable alternative to log, combining automatic gain control with root compression (definition below).

Whisper's log-mel output for mel bin $i$ and frame $t$:

$$
\ell_{i,t}=\log_{10}\max(E_{i,t},10^{-10}),\qquad
\tilde\ell_{i,t}=\max\!\left(\ell_{i,t},\ \max_{i',t'}\ell_{i',t'}-8\right),\qquad
y_{i,t}=\frac{\tilde\ell_{i,t}+4}{4}
$$

where:

- $E_{i,t}$ is the mel energy (filter bank times power spectrum);
- $\max_{i',t'}$ runs over **all bins and frames of the input tensor** (one file, or one padded 30 s chunk); the HF batched path takes the maximum per sample (**O**, CLM-016);
- 8 in $\log_{10}$ power units is 80 dB;
- $y$ is the encoder input.

*Step-by-step.*

1. Clamp power at $10^{-10}$, so $\ell\ge-10$.
2. Find the loudest log value $\ell_{\max}$ in the input. Raise every value below $\ell_{\max}-8$ up to it.
3. Shift and scale: a value at the peak maps to $(\ell_{\max}+4)/4$; the floor maps to $(\ell_{\max}-4)/4$. For $\ell_{\max}=0$, outputs lie in $[-1,1]$.

**Mechanism Explanation:**

*Gain.* Multiply the waveform by $g$. Power scales by $g^2$, so every unclamped $\ell$ shifts by $2\log_{10}g$ and $\ell_{\max}$ shifts by the same amount; the relative floor moves with it (**D**, CLM-015).
- A ×10 amplitude change (+20 dB) adds 2 to every $\ell$, so every $y$ rises by $0.5$.
- The log turns gain into an additive offset; Whisper's fixed $(x+4)/4$ does not remove that offset. A per-utterance mean subtraction would.

*The relative floor is a statistic of the input.* $\ell_{\max}$ is computed over the whole tensor (**O**, CLM-003).
- A clip of mostly silence with one loud click raises the floor for every frame.
- Splitting a long recording into chunks gives each chunk its own floor; a streaming buffer gives yet another. The same frame can be clamped in one path and not in another (**H**, CLM-030).

*Decibels versus logs.* $10\log_{10}E=4.343\ln E$ (**D**, CLM-015). Kaldi log-fbank and librosa dB features differ by a factor of 4.343 plus different floors; they are not the same feature with a different label.

*PCEN.* As defined in the original paper (Wang et al., ICASSP 2017, arXiv 1607.05666, Eq. 1–2), with mel energy $E(t,f)$ for frame $t$ and channel $f$ (**O**, CLM-023):

$$
M(t,f)=(1-s)\,M(t-1,f)+s\,E(t,f),\qquad
\mathrm{PCEN}(t,f)=\left(\frac{E(t,f)}{(\epsilon+M(t,f))^{\alpha}}+\delta\right)^{r}-\delta^{r}
$$

where:

- $M$ is a first-order IIR smoothing of the energy (a running loudness estimate) with smoothing coefficient $s$;
- $\alpha\in[0,1]$ sets how strongly the running loudness divides the energy (automatic gain control), $\delta$ and $r$ are the offset and root compression, $\epsilon$ prevents division by zero;
- the fixed version uses $s=0.025$, $\alpha=0.98$, $\delta=2$, $r=0.5$, $\epsilon=10^{-6}$ (Sec. 2 and 4.2), on 40 mel channels with 25 ms windows and 10 ms frames, where $s=0.025$ "translates to a 40-frame time constant" (**O**, CLM-023);
- the trainable version (Sec. 4.3) learns $\alpha$, $\delta$, $r$ per channel and mixes several smoothers ($s\in\{0.015,0.02,0.04,0.08\}$) (**O**, CLM-023).

librosa's `pcen` at the pinned commit defaults to `gain=0.98, bias=2, power=0.5, time_constant=0.400, eps=1e-6`, matching the original, and derives the smoothing coefficient as `b = (sqrt(1 + 4 * T**2) - 1) / (2 * T**2)` with `T = time_constant * sr / hop_length`; its docstring says the defaults match the original publication for a 40-band mel input with audio scaled to $[-2^{31},2^{31})$ (**O**, CLM-022).
- At $f_s=16{,}000$ and hop 160, $T=40$ frames and $b=0.0247\approx s=0.025$. At librosa's own defaults ($f_s=22{,}050$, hop 512), $T=17.2$ and $b=0.0564$: the time constant in seconds is preserved, the per-frame $s$ is not (**D**, CLM-015).
- A 2025 adaptive-PCEN paper restates the same equations with per-channel parameters and initializes $s_0=0.04$, $\alpha_0=0.96$, $\delta_0=2$, $\gamma_0=0.5$, saying it does so "following the original PCEN study" (**O**, CLM-022). The original's fixed values are $s=0.025$ and $\alpha=0.98$, so that attribution is inaccurate for $s$ and $\alpha$: treat 0.04 / 0.96 as that paper's own initialization.

*Why PCEN is gain-robust.* In steady state $M\approx E$, so (for $E\gg\epsilon$) $E/M^{\alpha}\approx E^{1-\alpha}$. Scaling energy by $c$ scales this term by $c^{1-\alpha}$: for $c=100$ (+20 dB) and the original $\alpha=0.98$, only $\times1.0965$ (with the 2025 paper's initial 0.96, $\times1.2023$), before the root compression shrinks it further (**D**, CLM-015). The log-mel offset for the same change is a full $+2$ in $\log_{10}$ units.

**Break cases:**
- natural log in one path and $\log_{10}$ in another (a factor of 2.303 everywhere);
- `top_db` or `max - 8` floors computed per chunk in streaming and per file offline (**H**, CLM-030);
- PCEN defaults designed for int32-scaled audio applied to float audio in $[-1,1]$, as librosa's docstring warns;
- MVN statistics recomputed on the serving population instead of frozen with the model.

**Worked Example (Whisper floor and gain):**
*Input.* A clip whose loudest log10 mel power is $\ell_{\max}=0$.

*Steps.*
- Peak frame: $y=(0+4)/4=1.0$.
- Silence: clamped to $\ell_{\max}-8=-8$, so $y=(-8+4)/4=-1.0$.
- Same clip at +20 dB: $\ell_{\max}=2$, peak $y=1.5$, floor $y=-0.5$; every unclamped value rises by $0.5$.
- An absolute-floor-only value: $\log_{10}10^{-10}=-10$ would map to $-1.5$, but the relative floor overrides it whenever $\ell_{\max}>-2$.

*Result.* Gain is not normalized away. Silence maps to $(\ell_{\max}-4)/4$, which depends on the loudest event in the input.

*Interpretation and limits.* Whisper was trained with this behavior, so reproducing it is correct; the lesson is that offline and streaming paths must compute $\ell_{\max}$ over the same span.

**Knowledge Check:** A file is split into two 15 s chunks; chunk A contains a door slam 30 dB louder than any speech. Which chunk's quiet speech is more likely to hit the floor, and why does that not happen when the file is processed whole as one chunk?

**Guided Practice:** (a) Convert a Kaldi log-fbank value of $\ln E=-2.0$ to $\log_{10}$, to dB, and to a Whisper $y$ assuming $\ell_{\max}=0$. (b) Compute librosa's PCEN smoothing coefficient for $f_s=16{,}000$, hop 160, `time_constant=0.4`.

**Feedback Contract:**
- *Expected Evidence*: (a) $\log_{10}E=-2/2.3026=-0.8686$; dB $=-8.686$; $y=(-0.8686+4)/4=0.7829$. (b) $T=0.4\times100=40$; $b=(\sqrt{1+6400}-1)/3200=0.02469$.
- *Common Failure*: treating dB and log10 as interchangeable, or treating the relative floor as a constant.
- *Diagnostic Hint*: print the minimum of the feature matrix: Whisper's equals $(\ell_{\max}-4)/4$ whenever any value is clamped.
- *Concept to Revisit*: Dynamic-range clamp; PCEN.

**Learning Outcome:** Reproduce a reference log/floor/scale step exactly and predict how gain and chunking change it.

*(Effort: 45m instruction, 25m practice)*

### Lesson 2.5 — MFCC and Cepstral Features

**Engineering Question:**
What does an MFCC add on top of log-mel, and why are two "MFCC" implementations with the same `n_mfcc` not interchangeable?

**Concepts & Definitions:**

- **Cepstrum (here):** a DCT of the log mel energies along the frequency axis of each frame. Low coefficients describe the smooth spectral envelope (vocal-tract shape); high coefficients describe fine detail.
- **DCT-II with orthonormal scaling** (librosa `dct_type=2, norm="ortho"`): an energy-preserving rotation of the $M$ log-mel values (**O**, CLM-017).
- **`n_mfcc`:** how many low coefficients are kept. librosa defaults to 20, torchaudio `MFCC` to 40 (**O**, CLM-017, CLM-013).
- **Liftering:** reweighting coefficient $n$ so higher coefficients are not dwarfed by low ones. librosa's docstring formula is `M[n,:] <- M[n,:] * (1 + sin(pi*(n+1)/lifter) * lifter/2)`, default `lifter=0` (off) (**O**, CLM-017).
- **Log flavor:** librosa's `mfcc` takes `power_to_db` of the mel spectrogram (dB, `ref=1.0`, `amin=1e-10`, `top_db=80.0`); torchaudio `MFCC` defaults to `log_mels=False`, also dB-scaled; Kaldi-style pipelines use natural-log energies (**O**, CLM-017, CLM-013, CLM-008).

$$
c_k=\beta_k\sum_{n=0}^{M-1}x_n\cos\!\left(\frac{\pi k(2n+1)}{2M}\right),\qquad
\beta_0=\sqrt{\tfrac{1}{M}},\ \ \beta_{k>0}=\sqrt{\tfrac{2}{M}}
$$

where:

- $x_n$ is the log mel value of bin $n$ in one frame ($M$ bins);
- $c_k$ is cepstral coefficient $k$; $\beta_k$ makes the transform orthonormal, so $\sum_k c_k^2=\sum_n x_n^2$;
- the formula is the orthonormal DCT-II that librosa's `mfcc` applies with its pinned defaults `dct_type=2, norm="ortho"` (**O**, CLM-017). It is presented as that implementation's transform, not as the exact cosine transform of Davis and Mermelstein (1980), whose body was not read (CLM-027); other toolkits may use a different DCT scaling.

*Step-by-step.*

1. $k=0$: every cosine is 1, so $c_0=\sqrt{1/M}\sum_n x_n$, proportional to the frame's mean log energy.
2. $k=1$: a half-period cosine; $c_1$ measures spectral tilt (low bins versus high bins).
3. Larger $k$: faster oscillations across bins, i.e. finer spectral ripple.
4. Truncating to `n_mfcc` keeps the envelope and discards detail, which is the original reason MFCCs were compact and decorrelated enough for diagonal-covariance GMMs.

**Mechanism Explanation:**

The DCT is linear, so every disagreement in the log-mel input passes straight into the MFCCs, and three more fields are added:
- **Log flavor:** dB values are $10/\ln10=4.343$ times natural-log values (**D**, CLM-015). Since the DCT is linear, dB-based MFCCs are 4.343 times ln-based MFCCs plus the effect of different floors and the `top_db` clip. A librosa feature request (issue #1093, "Log vs dB") records exactly this confusion against `python_speech_features`.
- **Count and order:** 13, 20, and 40 coefficients all occur in practice; whether $c_0$ is replaced by frame energy (Kaldi's `use_energy`) is another field (**O**, CLM-019).
- **Lifter:** with `lifter=22`, coefficient 0 is multiplied by 2.565, coefficient 1 by 4.099, coefficient 2 by 5.570 (**D**, CLM-018). Any model trained on liftered features expects that weighting.

End-to-end neural ASR mostly consumes log-mel directly (Whisper, Conformer, and the encoders in Speech Modules 05–06): a learned first layer can apply any linear map, including a DCT, so truncation only discards information (**D**, CLM-018). MFCCs remain common in speaker and classical pipelines and in small-footprint models.

**Quantitative Model / Derivation:**

*Four-bin example* (**D**, CLM-018): $x=(1,2,3,4)$, $M=4$.
1. $c_0=\tfrac12(1+2+3+4)=5.0$.
2. $c_1=\sqrt{\tfrac12}\sum_n x_n\cos\frac{\pi(2n+1)}{8}=-2.2304$ (rising spectrum gives a negative $c_1$ under this sign convention).
3. $c_2=0$ (the input is a straight line, which has no even ripple), $c_3=-0.1585$.
4. Check energy: $5.0^2+2.2304^2+0+0.1585^2=30.0=1+4+9+16$.

*Gain.* Adding a constant $a$ to every $x_n$ (a gain change in log units) changes only $c_0$, by $a\sqrt{M}$ (**D**, CLM-018). That is why dropping or mean-normalizing $c_0$ gives gain invariance that log-mel lacks.

**Break cases:**
- training on librosa MFCCs (dB, 20 coefficients) and serving with a Kaldi-style pipeline (ln, 13 coefficients, energy in $c_0$);
- comparing `norm=None` DCT outputs to `norm="ortho"` outputs (different $\beta_k$);
- lifter applied in one path only;
- `top_db=80` clipping silence in librosa but not in the other path.

**Worked Example (same audio, two MFCC definitions):**
*Input.* One frame whose natural-log mel energies are $x^{\ln}=(1,2,3,4)$, no floor active.

*Steps.*
- ln-based ortho DCT: $c_0=5.0$, $c_1=-2.2304$.
- dB-based (librosa style): $x^{dB}=4.343\,x^{\ln}$, so $c_0=21.71$, $c_1=-9.687$.

*Result.* Same audio, same `n_mfcc`, same DCT; coefficient values differ by a factor of 4.343.

*Interpretation and limits.* Real pipelines also differ in floors, filters, and windows, so the ratio is not exactly constant; the point is that the label "MFCC" does not fix the numbers.

**Knowledge Check:** Why does adding the same constant to every log-mel bin change only $c_0$?

**Guided Practice:** For $x=(2,2,2,2)$ compute all four orthonormal DCT-II coefficients; then compute the librosa lifter weights for $n=0,1,2$ with `lifter=22`.

**Feedback Contract:**
- *Expected Evidence*: $c=(4,0,0,0)$; lifter weights $2.565, 4.099, 5.570$.
- *Common Failure*: forgetting $\beta_0\ne\beta_{k>0}$, or indexing the lifter from $n$ instead of $n+1$.
- *Diagnostic Hint*: verify $\sum c_k^2=\sum x_n^2$; if it fails, your DCT is not orthonormal.
- *Concept to Revisit*: DCT-II; liftering.

**Learning Outcome:** Compute MFCCs from log-mel and list the fields (log flavor, count, $c_0$ policy, DCT norm, lifter) a contract must pin.

*(Effort: 40m instruction, 20m practice)*

### Lesson 2.6 — Feature-Extractor Parity: Whisper, Hugging Face, torchaudio, Kaldi, librosa

**Engineering Question:**
How do you prove that a serving frontend produces the features a checkpoint was trained on, and how do you localize the first stage where it does not?

**Concepts & Definitions:**

- **Feature contract:** the complete list of fields that determines the matrix: sample rate and scaling, `n_fft`, window and its periodicity, hop, padding mode, pre-emphasis, dither, DC removal, power versus magnitude, mel scale, `fmin`/`fmax`, `n_mels`, filter norm, log base, absolute and relative floors, scaling/MVN, frame trimming, and for MFCC the DCT fields.
- **Reference implementation:** the code the checkpoint was trained with (for Whisper, `whisper/audio.py::log_mel_spectrogram`).
- **Reimplementation:** a second implementation of the same contract, e.g. HF `WhisperFeatureExtractor`, which reproduces the steps with `norm="slaney", mel_scale="slaney"`, `log_mel="log10"`, `log_spec[:, :-1]`, `max - 8.0`, and `(x + 4.0) / 4.0` (**O**, CLM-016).
- **Parity tolerance:** the declared maximum absolute difference. HF's docstring says its NumPy path matches its torch path "with 1e-5 tolerance" (**O**, CLM-016).
- **Stage diff:** compare intermediate arrays (window, padded signal, power spectrum, filter matrix, mel energies, log, output) instead of only the final matrix.

**Mechanism Explanation:**

Parity is two implementations of one contract checked to a tolerance, stage by stage. The defaults at the pinned commits:

| Field | Whisper reference | HF `WhisperFeatureExtractor` | torchaudio `MelSpectrogram` | Kaldi `fbank` (torchaudio port) | librosa `melspectrogram`/`mfcc` |
|---|---|---|---|---|---|
| n_fft / hop | 400 / 160 | 400 / 160 | 400 / **200** (`win_length // 2`) unless set | 25 ms / 10 ms, FFT 512 | 2048 / 512 (`win_length // 4`) unless set |
| Window | Hann periodic | Hann | Hann | Povey | Hann |
| Padding | center, reflect | center, reflect | center, reflect | `snip_edges=True` | center, **constant (zeros)** |
| Pre-emphasis / DC / dither | none / no / none | none / no / `dither=0.0` | none | 0.97 / yes / 0.0 (C++ Kaldi: 1.0) | none |
| Mel scale, norm | Slaney, Slaney | Slaney, Slaney | **HTK, None** | 1127 ln, none, `low_freq=20` | Slaney, Slaney |
| n_mels | 80 or 128 (checkpoint) | `feature_size=80` default | **128** | 23 | 128 |
| Log | $\log_{10}$, clamp 1e-10 | $\log_{10}$ | none (add `AmplitudeToDB`) | $\ln\max(x,\epsilon)$ | dB, `top_db=80` (in `power_to_db`) |
| Range/scale | max−8, $(x+4)/4$ | same | none | none | none |
| Last frame | dropped | dropped | kept | n/a | kept |

Sources: (**O**, CLM-002, CLM-003, CLM-004, CLM-007, CLM-008, CLM-012, CLM-013, CLM-016, CLM-017). The hop defaults are read from the pinned sources: torchaudio `MelSpectrogram` sets `hop_length = win_length // 2` when it is `None`, so 200 samples (12.5 ms at 16 kHz, 50% overlap) at the default `n_fft=400`; librosa's `melspectrogram` defaults to `n_fft=2048, hop_length=512` (its `stft` uses `win_length // 4`) at `sr=22050` (**O**, CLM-007, CLM-013). Neither library defaults to Whisper's 160: the hop must be set explicitly in any Whisper-parity frontend.

*Which checkpoint needs which `n_mels`.* The Hugging Face `config.json` `num_mel_bins` (read 2026-11-30) is 80 for `whisper-tiny` and `whisper-large-v2`, and 128 for `whisper-large-v3` and `whisper-large-v3-turbo` (**O**, CLM-005). Voxtral (2025), which reuses a Whisper large-v3 encoder, describes "128 Mel-bins and 160 hop-length" (**O**, CLM-026). HF's extractor defaults to 80, so loading the extractor from the checkpoint repository (not constructing it with defaults) is part of the contract.

*Loud versus silent failures* (**O**, CLM-004; **H**, CLM-029):
- wrong `n_mels`: Whisper's `mel_filters` asserts `n_mels in {80, 128}` and `conv1` expects the checkpoint's channel count, so the run fails on shape;
- wrong scale, norm, log base, floor, window, or padding: the shapes match and the model runs with degraded accuracy.

*Kaldi compatibility.* The torchaudio paper presents Kaldi compliance as a design goal of `compliance.kaldi` (metadata-level reading, §05), yet an open torchaudio issue (#400, "Fbank features are different from Kaldi Fbank") reports differences. Kaldi's C++ default dither is 1.0 on int16-scaled samples, while the torchaudio port defaults to 0.0 (**O**, CLM-008): random dither makes bit-exactness impossible unless it is disabled or seeded. On float audio in $[-1,1]$, a dither of 1.0 "int16 units" corresponds to $1/32768=3.05\times10^{-5}$ (**D**, CLM-015).

*Performance.* HF's torch path notes in a code comment that the non-contiguous slice `stft[..., :-1]` hits a slow strided matrix multiply "on some CPU backends" ("observed ~8x slower"), and calls `.contiguous()` first (**O**, CLM-016).
- The figure traces to transformers PR #47351, whose author benchmarked one setup (an AMD MI355X ROCm vLLM image): about 43 ms versus 3 ms for the filter-bank matmul on one 30 s window, mean of 20 iterations. The quoted figures give a ratio nearer 14× than 8×, so treat the size as a single-platform, author-reported measurement of one step, not a general CPU figure (**O**, CLM-016).
- Parity work must also check that a reimplementation fits the latency budget on your own hardware.

**Quantitative Model / Derivation:**

Stage-wise error budget. Let $D_s=\max|A_s-B_s|$ be the maximum absolute difference at stage $s$. Because the log maps a relative error $\rho$ in energy to an absolute error $\log_{10}(1+\rho)\approx0.4343\rho$, and Whisper then divides by 4 (**D**, CLM-015):

$$
D_{\text{out}}\approx\frac{0.4343\,\rho_{\text{mel}}}{4}\quad\text{for unclamped values}
$$

where:

- $\rho_{\text{mel}}$ is the maximum relative mel-energy difference between the two implementations;
- $D_{\text{out}}$ is the resulting maximum difference in Whisper's output scale.

*Step-by-step.* A 1% mel-energy difference ($\rho=0.01$) gives $\log_{10}(1.01)=0.00432$ and $D_{\text{out}}=0.00108$, about 100 times HF's $10^{-5}$ parity tolerance. Conversely, a tolerance of $10^{-5}$ in output units bounds relative mel-energy agreement near $9.2\times10^{-5}$. Clamped values hide differences: two inputs both below the floor agree exactly.

**Break cases:**
- comparing only final matrices with a single global max: a 4-frame edge error and a whole-matrix filter error look alike;
- comparing a batched extractor (per-sample max) with an unbatched one on padded batches;
- a runtime that reimplements the frontend in C++ or on GPU without its own parity test;
- dtype changes (float16 STFT) that move small energies across the clamp.

**Worked Example (localizing a divergence):**
*Input.* A team serves `large-v3` with torchaudio `MelSpectrogram(n_mels=128)` plus a hand-written log/clamp/scale, and compares against `whisper.log_mel_spectrogram(audio, n_mels=128)` on a 7.3 s clip.

*Steps.*
- Shapes: torchaudio returns $1+\lfloor116{,}800/200\rfloor=585$ frames, because its default hop is `win_length // 2` = 200, not 160 (**O**, CLM-013). Fix: pass `hop_length=160`.
- Shapes again: torchaudio now returns 731 frames; the reference returns 730 after `[:-1]`. Fix: drop the last frame.
- Padded signal: both reflect, $N/2=200$ per side: stage diff 0.
- Power spectrum: both Hann periodic, power 2: stage diff at float precision.
- Filter matrix: torchaudio HTK/None versus Slaney/Slaney: large diff. Stop here; everything downstream inherits it.
- Fix `mel_scale="slaney", norm="slaney"`, rerun; any remaining filter difference is a construction detail (see torchaudio issue #3661) to measure, not assume.

*Result.* The first divergent stage is the filter bank, not the log step the team was debugging.

*Interpretation and limits.* The procedure is general; the specific residual after fixing scale and norm must be measured in your pinned versions.

**Knowledge Check:** Why can HF's extractor match Whisper to $10^{-5}$ while torchaudio with "the same 128 mel bins" does not?

**Guided Practice:** Write the contract manifest (every field in the table) for the frontend your team serves, and mark each field as *verified against reference*, *default assumed*, or *unknown*.

**Feedback Contract:**
- *Expected Evidence*: a filled manifest with library versions/commits, and stage diffs (padded signal, power, filters, mel, log, output) against the reference on at least three clips including one shorter than 1 s.
- *Common Failure*: "we use 80-bin log-mel" as the whole manifest.
- *Diagnostic Hint*: the earliest stage with a non-trivial diff is the primary suspect; fix it before measuring later stages.
- *Concept to Revisit*: Feature contract; stage diff.

**Learning Outcome:** Build and run a stage-wise parity test that localizes the first divergent field between two frontends.

*(Effort: 50m instruction, 30m practice)*

### Lesson 2.7 — Frame Rate as a Sequence Budget, and the Features as an Augmentation Surface

**Engineering Question:**
How does the 100 frames/s feature grid become the encoder's sequence length, and why are SpecAugment parameters tied to the frontend?

**Concepts & Definitions:**

- **Encoder frame rate:** feature frame rate divided by the subsampling factor of the encoder's convolution stem.
- **Total compression:** input samples per encoder position. Moonshine's paper states that Whisper compresses its input "by 320x—firstly 160x in the Mel spectogram computation, then by a further 2x in the convolution stem", and that Moonshine's learned strides give 384x with no mel frontend (**O**, CLM-024).
- **SpecAugment:** augmentation that acts "on the log mel spectrogram of the input audio, rather than the raw audio itself", with time warping, frequency masking, and time masking (**O**, CLM-020).
- **Learnable frontend:** a trainable layer (SincNet, LEAF, PCEN variants, 2-D convolutions) replacing the fixed STFT/mel/log pipeline.

SpecAugment's masks, as defined in the paper (**O**, CLM-020):

$$
f\sim\mathcal U[0,F],\ f_0\in[0,\nu-f);\qquad t\sim\mathcal U[0,T],\ t_0\in[0,\tau-t),\ \ t\le p\,\tau
$$

where:

- $\nu$ is the number of mel channels and $\tau$ the number of frames;
- $f$ consecutive mel channels $[f_0,f_0+f)$ and $t$ consecutive frames $[t_0,t_0+t)$ are masked;
- $F$, $T$ are the maximum mask widths; $p$ upper-bounds a time mask as a fraction of $\tau$;
- $m_F$, $m_T$ masks of each kind are applied; time warping moves a point by $w\sim\mathcal U[0,W]$;
- Table 1 policies: LB $W{=}80,F{=}27,m_F{=}1,T{=}100,p{=}1.0,m_T{=}1$; LD same with $m_F{=}m_T{=}2$; SM $W{=}40,F{=}15,m_F{=}2,T{=}70,p{=}0.2,m_T{=}2$; SS $W{=}40,F{=}27,m_F{=}2,T{=}70,p{=}0.2,m_T{=}2$.

**Mechanism Explanation:**

*Sequence budget.* Whisper's `N_SAMPLES_PER_TOKEN = HOP_LENGTH * 2` with the comment "the initial convolutions has stride 2" (**O**, CLM-002): 100 frames/s become 50 positions/s, 1,500 per 30 s.
- Conformer: 80-channel filterbanks at 25/10 ms (**O**, CLM-024), with 4× subsampling to 25 Hz (stated as Zipformer's description of the "fixed 25Hz" Conformer).
- Fast Conformer: "increase downsampling to 8x" (12.5 Hz).
- Zipformer: "given the acoustic features with frame rate of 100Hz, ... Conv-Embed first reduces the length by a factor of 2, resulting in a 50Hz" stream (**O**, CLM-024).
- Self-attention cost grows with the square of length, so halving the hop to 5 ms gives $1+480{,}000/80=6{,}001$ frames and $(6001/3001)^2=4.0$× attention cost per 30 s (**D**, CLM-010).

*SpecAugment is defined in frame and channel units.* Its masks are counts of frames and mel channels, not milliseconds and hertz (**D**, CLM-021).
- LB's $T=100$ frames is 1.0 s at a 10 ms hop and 2.0 s at a 20 ms hop.
- $F=27$ covers $27/80=33.75\%$ of an 80-bin input but $27/128=21.1\%$ of a 128-bin input.
- The paper notes the spectrograms "are normalized to have zero mean value, and thus setting the masked value to zero is equivalent to setting it to the mean value" (**O**, CLM-020). Under Whisper's $(x+4)/4$ scaling, zero is not the mean, so a zero mask is a different perturbation.
- Changing the frontend therefore silently changes the augmentation strength. Re-derive mask sizes when you change hop or `n_mels`.

*Frontier: fixed features have not been replaced* (**O**, CLM-025, CLM-026):
- A 2025 study of learnable 2-D convolutional frontends reports "a clear performance degradation when moving from log Mel features to SCF" and that learnable front-ends "fall short of log Mel features", attributing part of the gap to weak regularization (author-reported).
- A companion 2025 paper reports that regularizing the learnable frontend (including STFT-domain masking) brings it "within 0.1% absolute from the best log Mel results", while STFT-domain SpecAugment "is not beneficial for log Mel features" (author-reported).
- A 2026 phonetic analysis reports that without transfer learning "FBank achieves lower PER than the raw waveform CNN on nearly every BPC", while with WSJ transfer the raw-waveform CNN wins on most classes (author-reported).
- A 2026 encoder-free speech-LLM feeds "80-dimensional log-Mel spectrogram features" with training-set MVN directly to an LLM, reporting a 12.5 Hz token rate as best and a 1.57× training speedup over an encoder baseline (author-reported). Log-mel stays the interface even when the speech encoder is removed.

**Break cases:**
- copying a SpecAugment policy from a 10 ms, 80-bin recipe to a 20 ms or 128-bin frontend;
- applying augmentation in an inference path (masking at serving);
- computing a new frame rate budget from the feature hop but forgetting the stem stride (or the reverse);
- claiming "learnable frontends beat mel" from one task or data regime.

**Worked Example (sequence budget for 30 s):**
*Input.* 30 s at 16 kHz = 480,000 samples.

*Steps.*
- Whisper: $480{,}000/160=3{,}000$ frames → $/2=1{,}500$ positions; $480{,}000/1{,}500=320$ samples per position.
- Fast Conformer-style 8×: $3{,}000/8=375$ positions (12.5 Hz), the same rate the encoder-free speech-LLM reports as best.
- Moonshine-style 384×: $480{,}000/384=1{,}250$ positions (41.7 Hz).

*Result.* The same audio costs 1,500, 375, or 1,250 positions depending on frontend plus stem.

*Interpretation and limits.* Fewer positions are cheaper but each must carry more information; accuracy at a given rate is empirical and model-specific.

**Knowledge Check:** A recipe moves from 10 ms to 20 ms hop and keeps SpecAugment LB unchanged. What happened to the maximum time-mask duration, and to the attention cost of the encoder?

**Guided Practice:** For a 128-bin, 10 ms frontend, choose $F$ and $T$ that preserve LB's coverage fraction in frequency and its duration in time; then compute the SM policy's effective maximum time mask for a 3 s utterance.

**Feedback Contract:**
- *Expected Evidence*: $F=0.3375\times128=43.2\approx43$ channels; $T=100$ frames (unchanged at 10 ms). SM: $\tau=300$, $p\tau=60<T=70$, so the bound is 60 frames.
- *Common Failure*: reasoning about masks in seconds while the code counts frames.
- *Diagnostic Hint*: print the hop and `n_mels` next to every augmentation config.
- *Concept to Revisit*: Frame-rate budget; SpecAugment.

**Learning Outcome:** Translate frontend parameters into encoder sequence cost and augmentation strength, and evaluate frontier frontends without over-reading author-reported gains.

*(Effort: 35m instruction, 25m practice)*

## 05 Literature & Production Source Map

Venues and bibliographic details were confirmed on 2026-12-02 from proceedings pages, Crossref, or the arXiv journal reference (**O**, CLM-027); arXiv identifiers, titles, first authors, and v1 dates were verified earlier.

**REFERENCE / BASELINE**

- [Robust Speech Recognition via Large-Scale Weak Supervision (Whisper)](https://arxiv.org/abs/2212.04356) — Alec Radford et al. (ICML 2023, PMLR 202:28492–28518; arXiv Dec 2022). Reading pointer: §2.2, preprocessing (CLM-001). The paper says 80 channels; `large-v3` later uses 128 (CLM-005).
- [SpecAugment](https://arxiv.org/abs/1904.08779) — Daniel S. Park et al. (Interspeech 2019, pp. 2613–2617; arXiv Apr 2019). Reading pointers: §2 (mask definitions) and Table 1 (LB/LD/SM/SS) (CLM-020).
- [Conformer](https://arxiv.org/abs/2005.08100) — Anmol Gulati et al. (Interspeech 2020, pp. 5036–5040; arXiv May 2020). §3.1, 80-channel filterbanks at 25/10 ms (CLM-024).
- [Fast Conformer with Linearly Scalable Attention for Efficient Speech Recognition](https://arxiv.org/abs/2305.05084) — Dima Rekesh et al. (IEEE ASRU 2023; arXiv May 2023). 8× downsampling (CLM-024).
- [Zipformer: A faster and better encoder for automatic speech recognition](https://arxiv.org/abs/2310.11230) — Zengwei Yao et al. (ICLR 2024; arXiv Oct 2023). §3, Conv-Embed 100 Hz → 50 Hz (CLM-024).
- [Moonshine: Speech Recognition for Live Transcription and Voice Commands](https://arxiv.org/abs/2410.15608) — Nat Jeffries et al. (arXiv Oct 2024). §3, 320× versus 384× input compression (CLM-024).
- [TorchAudio: Building Blocks for Audio and Speech Processing](https://arxiv.org/abs/2110.15018) — Yao-Yuan Yang et al. (ICASSP 2022, pp. 6982–6986; arXiv Oct 2021). Kaldi-compliance functions as a design goal; metadata-level reading only.
- [Trainable Frontend For Robust and Far-Field Keyword Spotting](https://arxiv.org/abs/1607.05666) — Yuxuan Wang et al. (ICASSP 2017, pp. 5670–5674). The original PCEN paper: Eq. 1–2, Sec. 4.2 fixed constants, Sec. 4.3 trainable version (CLM-023).
- Steven B. Davis and Paul Mermelstein, "Comparison of parametric representations for monosyllabic word recognition in continuously spoken sentences," *IEEE Trans. Acoustics, Speech, and Signal Processing* 28(4):357–366, Aug. 1980, DOI 10.1109/TASSP.1980.1163420. The MFCC origin; bibliographic record only, body not read, so no formula in this module is attributed to it (CLM-027).
- Malcolm Slaney, *Auditory Toolbox: A MATLAB Toolbox for Auditory Modeling Work*, Technical Report, version 2, Interval Research Corporation, 1998. Cited by librosa's `mel_frequencies` docstring as the behavior its default (Slaney) mel scale replicates; the report itself was not read, and the formulas here are librosa's (CLM-011, CLM-027).

**CURRENT DEFAULT** (the module's recommended baseline, derived from CLM-003, CLM-005, CLM-016; not an industry adoption survey): log-mel features reproduced from the checkpoint's own reference code, with `n_mels` read from the checkpoint config (80 for Whisper tiny/large-v2, 128 for large-v3/turbo), a written contract manifest, and a stage-wise parity test at a declared tolerance before release.

**WORKLOAD-DEPENDENT:** `n_mels`, hop and stem stride (sequence budget), MFCC versus log-mel for small or classical models, PCEN versus log for far-field and gain-varying audio, SpecAugment policy (re-derived in frame/channel units), and MVN statistics.

**FRONTIER / NEWER WORK** (2025–2026; author-reported, not reproduced here):

- [Voxtral](https://arxiv.org/abs/2507.13264) — Alexander H. Liu et al. (Jul 2025, tech report). §2.1: Whisper large-v3 encoder with 128 mel bins, hop 160 (CLM-026).
- [Regularizing Learnable Feature Extraction for Automatic Speech Recognition](https://arxiv.org/abs/2506.09804) — Peter Vieting, Maximilian Kannen, Benedikt Hilmes, Ralf Schlüter, Hermann Ney (Interspeech 2025, pp. 4943–4947; arXiv Jun 2025) (CLM-025).
- [Unified Learnable 2D Convolutional Feature Extraction for ASR](https://arxiv.org/abs/2509.10031) — Peter Vieting, Benedikt Hilmes, Ralf Schlüter, Hermann Ney (ITG Conference on Speech Communication 2025; arXiv Sep 2025). A different, four-author list from 2506.09804 (CLM-025).
- [Adaptive Per-Channel Energy Normalization Front-end for Robust Audio Signal Processing](https://arxiv.org/abs/2510.18206) — Hanyu Meng et al. (ICASSP 2026; arXiv Oct 2025). §2: PCEN restatement, SimpPCEN, neural adaptive controller; its initial $s_0=0.04$, $\alpha_0=0.96$ are its own, not the original's (CLM-022, CLM-023).
- [Phonetic Error Analysis of Raw Waveform Acoustic Models](https://arxiv.org/abs/2606.07030) — Erfan Loweimi et al. (Interspeech 2026; arXiv Jun 2026) (CLM-025).
- [LLM can Read Spectrogram: Encoder-free Speech-Language Modeling](https://arxiv.org/abs/2606.10231) — Ruchao Fan et al. (IEEE SLT 2026; arXiv Jun 2026). §III-B (CLM-026).
- [Should Audio Front-ends be Adaptive? Comparing Learnable and Adaptive Front-ends](https://arxiv.org/abs/2502.03260) — Qiquan Zhang et al. (accepted to IEEE/ACM TASLP; arXiv Feb 2025). Compares an adaptive Gabor front-end (Ada-FE, Q-factors set per frame by a neural feedback controller) against the learnable front-ends LEAF and TD-fbanks on eight audio and speech benchmarks; Ada-FE beats LEAF on every dataset in its Table III (author-reported). The baselines are learnable front-ends, not mel filter banks, so it is evidence about adaptive versus learnable front-ends and says nothing about mel versus learnable (**O**, CLM-031).
- [MELD: Mel-Spectrogram-Based Speech Language Modeling with Discrete Latent Variables](https://arxiv.org/abs/2605.29859) — Sung-Lin Yeh et al. (EMNLP 2026 main; arXiv May 2026). A pointer for mel as a *generation target*: a discrete latent variable model over mel frames trained jointly with an autoregressive Transformer, evaluated on zero-shot TTS and ASR against codec-token baselines, with a HiFi-GAN vocoder; its own limitations note different vocoders across baselines (author-reported, **O**, CLM-031). Mel inversion itself belongs to Speech Module 09.
- What changes for this module: none of these displaces log-mel as the CURRENT DEFAULT for pretrained ASR; they make the frontend a tunable, regularized component in new training runs, and keep log-mel as the interface for speech-LLMs.

**LEGACY / INSUFFICIENT:** "80-bin log-mel, 25/10 ms" as the whole contract; comparing features across libraries by shape only; HTK/no-norm filters for Slaney-trained checkpoints; per-chunk normalization statistics in streaming without an offline comparison; SpecAugment policies copied across hops or bin counts; MFCC values compared across implementations without stating log flavor and DCT norm.

**PRODUCTION SOURCE TRACE** (static reading; nothing executed)

- `openai/whisper@86098128c0b4f24f0e2aa2994de830614b474227`, `whisper/audio.py`: constants L14–22, `mel_filters` L92–107, `log_mel_spectrogram` L110–156; `whisper/model.py` L186 `conv1` (CLM-002, CLM-003, CLM-004). Read 2026-11-30.
- `pytorch/pytorch@26b9b973b2a2dcde7c56036e7d8143eb0f0d8e9d` (main, committed 2026-11-30), `torch/functional.py::stft`: L513–514 `center: bool = True`, `pad_mode: str = "reflect"`; L646 frame-count docstring; L677–678 `pad = int(n_fft // 2)` and `F.pad(..., [pad, pad], pad_mode)`. `torch/_torch_docs.py` L13159 `hann_window(window_length, periodic=True, ...)` (CLM-006). Read 2026-11-30.
- `huggingface/transformers@04497fc3279bd954a65dce1fa2f43bac4dba2abd`, `src/transformers/models/whisper/feature_extraction_whisper.py::WhisperFeatureExtractor` (L95–103 filters, L122–130 NumPy path, L150–165 torch path) and `audio_utils.py::spectrogram` L946 (`center=True`, `pad_mode="reflect"`) (CLM-016). The "~8x slower" comment at L150–154 comes from PR #47351 (merged 2026-07-22), benchmarked on one ROCm setup (CLM-016).
- `pytorch/audio@efaadd2ab0a31d871c9bb6b05262e302d07d4fe8`: `transforms/_transforms.py` `MelSpectrogram.__init__` L565–584 and L596–597 (`win_length // 2` hop default), `AmplitudeToDB` L324–346, `MFCC` L634–697; `functional/functional.py::_hz_to_mel` L425–454; `compliance/kaldi.py` `spectrogram` L233–245, `fbank` L514+ (CLM-008, CLM-013).
- `kaldi-asr/kaldi@e02e35f0254bb033fab73d1df99fc34123e31d56`: `src/feat/mel-computations.h` L57, L82/86; `src/feat/feature-window.cc` L101–106 (`Preemphasize`), L124–125 (Povey) (CLM-011, CLM-019).
- `librosa/librosa@6327f7fe4c7ee0c81e887ed7f92845ddd1c86369`: `core/spectrum.py::stft` L67–73 (`center=True`, `pad_mode="constant"`), L242–243 (`hop_length = int(win_length // 4)`), and the `start_k`/`tail_k` padding logic L278–289; `feature/spectral.py::melspectrogram` L2114–2127 (`sr=22050, n_fft=2048, hop_length=512`); `core/convert.py::mel_frequencies` docstring L1406–1423 (Slaney Auditory Toolbox citation); `core/spectrum.py::power_to_db` L1699–1704; `core/spectrum.py::pcen` L2354–2365 and docstring; `core/convert.py::hz_to_mel` L998–1011; `filters.py::mel` L109 and `enorm` L225; `feature/spectral.py::mfcc` L1910–1921 (CLM-007, CLM-011, CLM-012, CLM-017, CLM-022). Read 2026-11-30; hop-default and docstring lines re-read 2026-12-02.
- Scope: these are reference and library implementations at pinned commits; other runtimes reimplement the frontend and need their own parity test.

### LAYER 2: ENGINEERING PRACTICE LAYER

## 06 Engineering Labs

All labs follow `PREDICT → BUILD → MEASURE → EXPLAIN → BREAK → IMPROVE → FALSIFY`. Hardware: CPU for all labs; a small pretrained ASR checkpoint is used only in LABs C–E.

### LAB A — Frame-Count and Padding Conformance

- **Objective:** predict, then measure, frame counts and edge-frame differences across `torch.stft`, `librosa.stft`, and Kaldi-compatible `fbank` on synthetic and real clips.
- **Pre-Registered Hypothesis:** with identical windows and filters, zero versus reflect padding changes exactly the predicted edge frames (2 at each end for $N=400$, $h=160$) and no interior frame; Kaldi returns $1+\lfloor(L-N)/h\rfloor$ frames on a grid offset by 200 samples.
- **Independent Variables:** clip length (including $L<N$ and $L$ exactly divisible by $h$), pad mode, `center`, `snip_edges`.
- **Dependent Variables:** frame count, per-frame max difference split into edge and interior frames, frame-center times.
- **Break & Falsify:** a 0.3 s clip; a clip starting with a loud onset (edge frames diverge most); any interior-frame difference falsifies the hypothesis and points to another field.
- **Alignment:** Lessons 2.1 and 2.2.
- **Effort Estimate:** 2h.

### LAB B — Rebuild Three Filter Banks

- **Objective:** implement HTK, Kaldi, and Slaney filter banks from their formulas and match each library's matrix.
- **Pre-Registered Hypothesis:** each from-scratch bank matches its library within $10^{-6}$ when scale, norm, `fmin`, `fmax`, and FFT grid match; the 128-bin Slaney bank on a 400-point FFT has its minimum peak weight at 0.157.
- **Independent Variables:** mel scale, norm, `n_mels` (23, 80, 128), `n_fft` (400, 512), `fmin`.
- **Dependent Variables:** max filter-matrix difference, minimum peak weight, number of empty filters, filter centers below 1 kHz.
- **Break & Falsify:** `n_mels=256` at `n_fft=400` (predict empty filters before running); swap Slaney and HTK.
- **Alignment:** Lesson 2.3.
- **Effort Estimate:** 2.5h.

### LAB C — Log, Floor, and Chunking Break Tests

- **Objective:** reproduce Whisper's log/floor/scale exactly, then measure how gain, chunking, and streaming change features and transcripts.
- **Pre-Registered Hypothesis:** a +20 dB gain shifts unclamped outputs by exactly 0.5; chunked processing changes the floor for chunks containing a loud transient (**H**, CLM-030).
- **Independent Variables:** gain, chunk length, presence of a transient, log base, floor rule, PCEN versus log.
- **Dependent Variables:** feature differences versus whole-file processing, fraction of clamped bins per chunk, WER on 20 clips with paired comparison.
- **Break & Falsify:** natural log instead of $\log_{10}$; per-chunk `max - 8`; PCEN with int32 defaults on float audio.
- **Alignment:** Lesson 2.4 and Incident 02.1.
- **Effort Estimate:** 2.5h.

### LAB D — Cross-Library Parity Harness and Checkpoint Contract

- **Objective:** build a stage-wise parity harness (padded signal, window, power, filters, mel, log, output) between the Whisper reference, HF, and a torchaudio pipeline; run it for an 80-bin and a 128-bin checkpoint.
- **Pre-Registered Hypothesis:** HF matches the reference within $10^{-5}$ on unclamped values; torchaudio defaults diverge first at the filter stage; an HTK/no-norm frontend raises WER on `large-v3` versus the reference frontend (**H**, CLM-029).
- **Independent Variables:** implementation, `n_mels`, each contract field toggled one at a time.
- **Dependent Variables:** per-stage max difference, first divergent stage, WER with paired bootstrap interval, extractor latency per second of audio.
- **Break & Falsify:** an 80-bin extractor with `large-v3` (expect a shape error); remove the `[:-1]` frame trim; batched versus single-sample extraction on padded batches.
- **Alignment:** Lessons 2.5 and 2.6.
- **Effort Estimate:** 3h.

### LAB E — Frame Rate and Augmentation Budget

- **Objective:** measure encoder sequence length and attention time against hop and stem stride, and re-derive SpecAugment masks for a changed frontend.
- **Pre-Registered Hypothesis:** halving the hop roughly quadruples self-attention time at 30 s; an unadjusted LB policy on a 20 ms hop masks twice the audio duration.
- **Independent Variables:** hop (5, 10, 20 ms), stem stride, `n_mels`, mask parameters.
- **Dependent Variables:** frames, encoder positions, attention time per layer, masked fraction of time and frequency.
- **Break & Falsify:** apply masks of zeros under Whisper scaling and compare to mean-value masks.
- **Alignment:** Lesson 2.7.
- **Effort Estimate:** 2h.

**Runnable arithmetic check (CPU, synthetic; not a quality experiment):**
```python
import math

# Lesson 2.1: resolution, bins, frame rate, windows, pre-emphasis
assert 16_000 / 400 == 40.0 and 400 // 2 + 1 == 201 and 16_000 // 160 == 100
assert 512 // 2 + 1 == 257 and 16_000 / 512 == 31.25
assert (200, 80, 8_000 / 200, 200 // 2 + 1) == (200, 80, 40.0, 101)
hann_periodic = 0.5 - 0.5 * math.cos(2 * math.pi * 100 / 400)
povey = (0.5 - 0.5 * math.cos(2 * math.pi * 100 / 399)) ** 0.85
assert math.isclose(hann_periodic, 0.5, abs_tol=1e-12)
assert round(povey, 4) == 0.5566 and round(povey / hann_periodic, 2) == 1.11
assert round(20 * math.log10(1.97 / 0.03), 1) == 36.3

# Lesson 2.2: frame counts and edge frames
def centered(L, h): return 1 + L // h
def snip(L, n, h): return 1 + (L - n) // h
L = round(7.3 * 16_000)
assert L == 116_800 and centered(L, 160) == 731 and snip(L, 400, 160) == 728
edge = [t for t in range(centered(L, 160)) if t * 160 < 200 or t * 160 + 200 > L]
assert edge == [0, 1, 729, 730]
assert math.ceil((400 // 2) / 160) == 2 and 200 / 160 == 1.25
assert centered(480_000, 160) == 3_001 and 3_001 - 1 == 3_000 and 3_000 // 2 == 1_500
assert centered(16_000, 160) == 101 and snip(16_000, 400, 160) == 98
assert 400 // 2 == 200 and centered(L, 200) == 585 and 2048 // 4 == 512  # torchaudio / librosa default hops
assert [t for t in range(101) if t * 160 < 200 or t * 160 + 200 > 16_000] == [0, 1, 99, 100]

# Lesson 2.3: mel scales and filter banks
htk = lambda f: 2595 * math.log10(1 + f / 700)
f_sp, logstep = 200 / 3, math.log(6.4) / 27
def slaney(f): return f / f_sp if f < 1000 else 1000 / f_sp + math.log(f / 1000) / logstep
def slaney_inv(m): return m * f_sp if m < 15 else 1000 * math.exp(logstep * (m - 15))
assert round(htk(1000), 1) == 1000.0 and round(htk(4000), 1) == 2146.1 and round(htk(8000), 1) == 2840.0
assert math.isclose(1127 * math.log(1 + 8000 / 700), htk(8000), rel_tol=1e-4)
assert round(slaney(1000), 6) == 15.0 and round(slaney(8000), 2) == 45.25
assert round(slaney(2000), 2) == 25.08 and round(slaney(4000), 2) == 35.16
assert round(1000 / htk(8000), 3) == 0.352 and round(15 / slaney(8000), 3) == 0.332
assert round(htk(8000) / 81, 2) == 35.06 and round(slaney(8000) / 81, 4) == 0.5586
def bank(n_mels):
    top = slaney(8000)
    edges = [slaney_inv(top * i / (n_mels + 1)) for i in range(n_mels + 2)]
    grid = [40 * k for k in range(201)]
    peaks = [max(max(0.0, min((f - lo) / (c - lo), (hi - f) / (hi - c))) for f in grid)
             for lo, c, hi in zip(edges, edges[1:], edges[2:])]
    return edges, peaks
for n, below, spacing, min_peak in ((80, 26, 37.24, 0.481), (128, 42, 23.38, 0.157)):
    e, pk = bank(n)
    assert sum(1 for c in e[1:-1] if c < 1000) == below
    assert round(e[1] - e[0], 2) == spacing
    assert round(min(pk), 3) == min_peak and min(pk) > 0
e80, _ = bank(80)
assert round(2 / (e80[2] - e80[0]), 5) == 0.02685

# Lesson 2.4: log, floor, gain, PCEN
whisper_y = lambda l, lmax: (max(l, lmax - 8) + 4) / 4
assert whisper_y(0, 0) == 1.0 and whisper_y(-20, 0) == -1.0
assert whisper_y(2, 2) == 1.5 and whisper_y(-20, 2) == -0.5
assert math.isclose(whisper_y(-3 + 2 * math.log10(10), 2) - whisper_y(-3, 0), 0.5)
assert round(10 / math.log(10), 3) == 4.343
l10 = -2.0 / math.log(10)
assert round(l10, 4) == -0.8686 and round(10 * l10, 3) == -8.686 and round((l10 + 4) / 4, 4) == 0.7829
T = 0.4 * 16_000 / 160
assert T == 40 and round((math.sqrt(1 + 4 * T**2) - 1) / (2 * T**2), 5) == 0.02469
assert round(100 ** (1 - 0.98), 4) == 1.0965 and round(100 ** (1 - 0.96), 4) == 1.2023
T22 = 0.4 * 22_050 / 512  # librosa's own sr/hop defaults
assert round(T22, 1) == 17.2 and round((math.sqrt(1 + 4 * T22**2) - 1) / (2 * T22**2), 4) == 0.0564
assert round(1 / 0.025) == 40  # s=0.025 <-> the paper's 40-frame time constant (1/s)
assert math.isclose(1 / 32768, 3.0517578125e-05)

# Lesson 2.5: DCT-II (ortho), lifter, dB vs ln
def dct2(x):
    M = len(x)
    return [(math.sqrt(1 / M) if k == 0 else math.sqrt(2 / M))
            * sum(v * math.cos(math.pi * k * (2 * n + 1) / (2 * M)) for n, v in enumerate(x))
            for k in range(M)]
c = dct2([1, 2, 3, 4])
assert round(c[0], 4) == 5.0 and round(c[1], 4) == -2.2304
assert abs(c[2]) < 1e-12 and round(c[3], 4) == -0.1585
assert math.isclose(sum(v * v for v in c), 30.0)
assert [round(v, 6) for v in dct2([2, 2, 2, 2])] == [4.0, 0.0, 0.0, 0.0]
assert [round(1 + math.sin(math.pi * (n + 1) / 22) * 11, 3) for n in range(3)] == [2.565, 4.099, 5.570]
cd = dct2([v * 10 / math.log(10) for v in [1, 2, 3, 4]])
assert round(cd[0], 2) == 21.71 and round(cd[1], 3) == -9.687
shifted = dct2([v + 1.5 for v in [1, 2, 3, 4]])
assert math.isclose(shifted[0] - c[0], 1.5 * 2) and all(math.isclose(a, b, abs_tol=1e-12) for a, b in zip(shifted[1:], c[1:]))

# Lesson 2.6: error budget
assert round(math.log10(1.01), 5) == 0.00432 and round(math.log10(1.01) / 4, 5) == 0.00108
assert round(4e-5 / math.log10(math.e), 6) == 9.2e-05

# Lesson 2.7: sequence budget and SpecAugment units
assert 1 + 480_000 // 80 == 6_001 and round((6_001 / 3_001) ** 2, 1) == 4.0
assert 480_000 // 1_500 == 320 and 3_000 // 8 == 375 and 480_000 / 384 == 1_250
assert 27 / 80 == 0.3375 and round(27 / 128, 3) == 0.211 and round(0.3375 * 128) == 43
assert 100 * 0.010 == 1.0 and 100 * 0.020 == 2.0 and min(70, int(0.2 * 300)) == 60
print("all arithmetic checks passed")
```

## 07 Break / Incident Scenarios

### Incident 02.1 — Accuracy Drops After a "Faster Frontend" Migration

**Incident Symptoms:**
A team replaces the Python Whisper frontend with a torchaudio-based extractor to cut CPU cost, and upgrades its checkpoint from `large-v2` to `large-v3` in the same release. Shapes match after they set `n_mels=128` and `hop_length=160` (torchaudio's default hop is 200 samples). WER on the weekly sample rises from 8% to 11%, concentrated in short clips and in the first and last words of utterances. A streaming deployment of the same release shows worse results on long calls with music on hold. No errors are logged.

**Diagnostic Protocol (Task):**
1. **Form Competing Hypotheses:** mel scale/norm mismatch (HTK/None versus Slaney/Slaney); padding mode or missing `[:-1]` trim; window variant; log base or floor rule; per-chunk `max - 8` in streaming; checkpoint change itself; traffic shift.
2. **Identify Missing Evidence:** contract manifests for old and new paths with library commits; stage-wise diffs on the same clips; edge versus interior frame differences; chunk boundaries and per-chunk maxima in streaming; WER of `large-v3` with the reference frontend.
3. **Design Discriminating Measurements:** cross {old, new frontend} × {large-v2, large-v3} on a fixed clip set; within the new frontend, toggle one field at a time back to the reference; compare whole-file versus chunked features on long calls.
4. **Rank Explanations:** the earliest divergent stage is the primary suspect; edge-word concentration points to padding/trim (**H**, CLM-028); long-call degradation with loud transients points to per-chunk normalization (**H**, CLM-030); a uniform drop with matched features points to the checkpoint.
5. **Intervene:** set `mel_scale="slaney"`, `norm="slaney"`, restore the trim, align padding, compute the floor over the same span as offline, or load the HF extractor from the checkpoint repository; add the parity harness to CI.
6. **Remeasure:** WER with paired intervals by clip length and word position, streaming versus offline feature diff, and extractor CPU time against the original budget.

### LAYER 3: MASTERY / ASSESSMENT LAYER

## 08 Mastery Assessment

### Enterprise Transfer Problem — One Frontend for Three Models

Your platform serves a Whisper `large-v3-turbo` model, a Kaldi-trained keyword spotter, and an in-house Conformer trained with 80-bin librosa features and SpecAugment LD, all on 16 kHz call-center audio, offline and streaming.

**Required Deliverables:**
1. a contract manifest for each model, with every field in Lesson 2.6 and the source commit it came from;
2. hand predictions of frame counts, edge frames, and grid offsets for a 7.3 s and a 0.3 s clip under each contract;
3. filter-bank reconstructions and parity results for each model's scale and norm;
4. a decision on which models can share STFT computation and which cannot, with the stage at which they must diverge;
5. a stage-wise parity harness with declared tolerances and CI integration;
6. a streaming design whose normalization statistics match offline, with a measured feature diff;
7. a re-derived SpecAugment policy if the Conformer's hop or `n_mels` changes;
8. an incident diagnosis following Incident 02.1's protocol on one injected mismatch.

## 09 Required Evidence & Rubric

### Required Artifact: Feature Contract Sheet and Parity Report

Submit the manifests, hand calculations, filter-bank comparisons, stage-wise diffs (edge and interior frames separated), streaming-versus-offline comparison, WER with paired uncertainty for every claimed accuracy effect, and the source-trace lines you relied on.

### Rubric Dimensions

- **Mechanism:** *Insufficient* says "log-mel features". *Competent* traces padding, window, FFT, filters, log, floor, and scale. *Strong* predicts which fields fail loudly and which degrade silently.
- **Mathematics:** *Insufficient* quotes formulas. *Competent* computes frame counts, mel edges, floors, and DCT values. *Strong* uses them to predict stage diffs before measuring.
- **Implementation:** *Insufficient* compares final shapes. *Competent* builds a parity test. *Strong* localizes the first divergent stage and pins every library commit.
- **Evaluation:** *Insufficient* reports one WER. *Competent* uses paired comparisons. *Strong* slices by clip length, word position, and streaming versus offline.
- **Diagnosis:** *Insufficient* guesses. *Competent* toggles one field at a time. *Strong* separates frontend, checkpoint, and traffic causes with a crossed design.
- **Operations:** *Insufficient* changes frontend and model together. *Competent* gates on parity. *Strong* ships parity CI, contract manifests, and rollback.

## 10 Capability Traceability Matrix

| Capability | Taught | Practiced | Assessed | Evidence (artifact reviewers open) |
|---|---|---|---|---|
| STFT resolution and window contract | 2.1 | 2.1 Guided Practice; LAB A | Mastery deliverable 1 | Window values and resolution table in the contract sheet |
| Padding and frame-count conventions | 2.2 | 2.2 Guided Practice; LAB A | Mastery deliverable 2; Incident 02.1 step 4 | Frame counts, edge/interior diffs, grid offsets |
| Mel scales and filter banks | 2.3 | 2.3 Guided Practice; LAB B | Mastery deliverable 3 | Rebuilt filter matrices and max differences |
| Log, floor, and normalization | 2.4 | 2.4 Guided Practice; LAB C | Mastery deliverable 6; Incident 02.1 steps 3–4 | Gain and chunking diffs, streaming-vs-offline report |
| MFCC definitions | 2.5 | 2.5 Guided Practice; LAB D | Mastery deliverable 1 | MFCC manifest fields (log flavor, DCT norm, lifter) |
| Cross-library parity | 2.6 | 2.6 Guided Practice; LAB D | Mastery deliverables 4–5, 8 | Stage-wise parity harness output and CI config |
| Frame-rate budget and augmentation units | 2.7 | 2.7 Guided Practice; LAB E | Mastery deliverable 7 | Sequence-length table and re-derived mask sizes |

## 11 Exit Criteria & Module Wrap-Up

### Exit Criteria

A learner passes when they can write a complete feature contract; predict frame counts, edge frames, and grid offsets for centered (zero or reflect) and `snip_edges` framing; rebuild HTK, Kaldi, and Slaney filter banks; reproduce Whisper's log/floor/scale; compute MFCCs and explain why implementations differ; localize the first divergent stage between two frontends; and translate hop and `n_mels` into sequence cost and SpecAugment strength.

### Module Wrap-Up (Final Mental Model Reconstruction)

A feature frontend is part of the model. Its frame grid is fixed by `n_fft`, hop, and padding; its values by window, filters, log, and floor; its statistics by the span over which maxima and means are computed. Pin every field, prove parity stage by stage, and treat any change to the frontend as a model change.

### Cost & Telemetry Hook

- [Lesson 22.1](../../advanced-ai-engineering/22-ai-economics/README.md): count frontend CPU time per audio second in cost per transcribed hour; a cheaper extractor counts only if it passes parity.
- [Lesson 23.1](../../advanced-ai-engineering/23-observability-reliability/README.md): emit the frontend contract hash, library commits, `n_mels`, frame count, and fraction of clamped bins per request; alert on drift in the clamped fraction, which catches gain and normalization changes before WER reports do.

## 12 Competency Targets

```yaml
competency:
  sfia: 5
  bloom: Analyze -> Evaluate
  solo: Relational
  dreyfus: Competent
```
