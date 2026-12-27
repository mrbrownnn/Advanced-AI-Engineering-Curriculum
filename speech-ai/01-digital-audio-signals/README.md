# Speech Module 01 — Digital Audio Signals

## 00 Why This Module Exists

Every speech model starts from an array of numbers. A recorder, a codec, a decoder, a resampler, a downmix rule, and a level normalizer produced that array, and each of them has parameters that are rarely logged.
- A mismatch in any one of them changes what the model receives, and nothing crashes.
- The waveform can still "sound fine" to a person while being out of distribution for the model.

```mermaid
flowchart LR
    S["source<br/>(mic, phone, web, archive)"] --> C["container + codec<br/>(WAV, FLAC, MP3, Opus)"]
    C --> D["decode to PCM"]
    D --> R["resample to model rate"]
    R --> M["downmix to model channels"]
    M --> L["level / loudness normalize"]
    L --> W["waveform contract<br/>(float array the model sees)"]
```
- Legend: PCM: pulse-code modulation (uncompressed integer or float samples); WAV, FLAC: lossless containers; MP3, Opus: lossy codecs.

This module teaches one knowledge type: **the digital waveform and how it is produced**. It covers sampling, aliasing, quantization and dither, resampling, sample formats and channels, loudness normalization, and the audio data pipeline that turns heterogeneous sources into one waveform contract.
- Windowing, the STFT, mel filter banks, MFCCs, and feature-extractor parity belong to Speech Module 02.
- Self-supervised waveform encoders belong to Speech Module 03; neural audio codecs and token rates belong to Speech Module 04.
- WER normalization and learned quality metrics as evaluation tools belong to Speech Module 12.
- Generic data lineage and contamination belong to core [Module 08](../../advanced-ai-engineering/08-ai-data-engineering/README.md).

**Research cutoff:** 2026-11-29 (dossier 01).
- On 2026-11-30 the author also opened ITU-R BS.1770-5 and EBU R128 V5 from the publishers' PDFs (stdlib text extraction), read the resampy filter docstring and Kaldi `WaveData::Read` at pinned commits, and re-read the pinned Whisper, pyloudnorm, torchaudio, and Kaldi files.
- Nothing in this module decoded real audio; every number is either quoted from a source or recomputed in the Python block in §06.
- The Nyquist and dither results have no primary source in this registry. They are taught as derivations (**D**) with their assumptions stated.
- On 2026-12-01 a verification pass read FFmpeg `libswresample` and librosa at pinned commits (CLM-030) and re-checked the EBU R128 signs against the EBU publication page (CLM-021).
- 2025–2026 papers were read at abstract level only, and their numbers are author-reported.
- Every former open item is now resolved. Two caveats stay open and are stated where used: the ffmpeg CLI's filter-graph negotiation (`fftools`, `libavfilter`) was not read, and the $(L+R)/2$ downmix and the swr tap counts are derived from reading the code, not from running ffmpeg (CLM-031).

**Module Orientation**

- **Engineering problem:** make the model's input waveform reproducible from a raw file, and know what each signal-chain parameter costs in bandwidth, noise, level, and bytes.
- **What you will do:**
  - predict alias frequencies, quantization noise, resampler cost, and loudness gains by hand;
  - trace the pinned Whisper, torchaudio, resampy, Kaldi, pyloudnorm, and Amphion code that implements them;
  - break a pipeline with rate, scale, channel, bandwidth, and level faults;
  - build an ingestion guard that catches those faults from array statistics.
- **Environment:** Python 3.10+, NumPy, `soundfile`, `ffmpeg`, `torchaudio`, `resampy`, `pyloudnorm`, CPU only. A small clip set: clean 16 kHz speech, 8 kHz telephony, 44.1/48 kHz browser or podcast capture, stereo music, and digital silence.
- **Evidence rule:** separate source observations (**O**), derivations (**D**), and hypotheses that need measurement (**H**). Paper numbers stay scoped to the paper's data and model.
- **If You Only Have One Week**: Lessons 1.1, 1.3, and 1.5. They cover the three faults that most often reach production silently: wrong rate, a resampler that changes the band, and a level step that clips or undoes itself.

## 01 Baseline Assumptions

- Core [Module 00](../../advanced-ai-engineering/00-scientific-ai-engineering/README.md): paired comparisons, experimental units, and the observation/derivation/hypothesis split.
- Core [Module 08](../../advanced-ai-engineering/08-ai-data-engineering/README.md): immutable data lineage and manifests.
- Mathematical prerequisites: sine and cosine, periodicity, logarithms and decibels, mean and variance of a uniform distribution. The Fourier transform is named, not derived.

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
  research_connection: SELECTIVE

estimated_effort:
  instruction: 4h
  guided_practice: 2.5h
  labs: 12h
  assessment: 2h
  source_trace: 1h
  total: 21.5h
```

Lesson instruction totals 240m; guided practice totals 150m. LABs A–D total 12h (3h + 3h + 2.5h + 3.5h). The source-trace hour is shared across the six pinned repositories in §05.

The learner must be able to state a complete waveform contract, predict what each signal-chain step does to frequency content, noise, and level, reproduce one resampler and one loudness meter against a hand calculation, and localize a silent ingestion fault from array statistics alone.

### LAYER 1: KNOWLEDGE / INSTRUCTIONAL LAYER

## 03 Knowledge Map

```mermaid
flowchart TD
    SR["<b>Sampling</b><br/>rate f_s, Nyquist f_s/2, aliasing"]
    QZ["<b>Quantization</b><br/>bit depth, SQNR, dither"]
    RS["<b>Resampling</b><br/>gcd ratio, windowed sinc, roll-off"]
    FM["<b>Format + channels</b><br/>int16/float, codec, downmix"]
    LV["<b>Level</b><br/>peak, dBFS, BS.1770 LUFS"]
    PL["<b>Data pipeline</b><br/>standardize, filter, manifest"]
    WC["waveform contract<br/>(hand-off to Speech Module 02)"]

    SR --> RS
    QZ --> FM
    RS --> PL
    FM --> PL
    LV --> PL
    PL --> WC
```
- Legend: SQNR: signal-to-quantization-noise ratio; dBFS: decibels relative to full scale; LUFS: loudness units relative to full scale.

Keep three questions separate when a speech model regresses:

1. **Content question:** is the band the model expects actually present (sampling, resampling, codec)?
2. **Scale question:** are the numbers in the units the model expects (format, dither constant, level)?
3. **Layout question:** is each array element the sample the model expects (rate declaration, channel interleaving, downmix)?

A model is trained against one answer to each. The waveform contract writes those answers down:

| field | example (Whisper reference path) |
|---|---|
| sample rate | 16,000 Hz (**O**, CLM-002) |
| true bandwidth | up to 8 kHz only if the source carried it |
| sample format and scale | float32 in $[-1, 1)$, from int16 divided by 32768 (**O**, CLM-002) |
| channels and downmix | mono via ffmpeg `-ac 1`; for stereo to s16 this is effectively $(L+R)/2$ (**O**, CLM-030; derived from code, CLM-031) |
| level convention | none in `load_audio`; the paper describes a global input scaling after features (**O**, CLM-001) |
| resampler | ffmpeg default `swr`: Kaiser-windowed sinc, $\beta = 9$, `filter_size` 32, `phase_shift` 10, cutoff 0.97 (**O**, CLM-030); no dither on the s16 conversion |
| chunk | 30 s = 480,000 samples (**O**, CLM-002) |

## 04 Lessons

### Lesson 1.1 — Sampling, Nyquist, and Aliasing

**Engineering Question:**
Which frequencies survive sampling at $f_s$, where does everything else go, and how does a wrong rate declaration show up?

**Concepts & Definitions:**

- **Sample rate $f_s$:** samples per second (Hz). Sample $n$ is taken at time $t_n = n/f_s$.
- **Nyquist frequency:** $f_s/2$. Sampled data can represent distinct real tones only in $[0, f_s/2]$.
- **Aliasing:** a tone above $f_s/2$ produces exactly the same samples as a tone inside $[0, f_s/2]$, so after sampling it is indistinguishable from that in-band tone.
- **Anti-alias filter:** a low-pass filter applied *before* sampling or before reducing the rate, so that nothing above the new Nyquist frequency is left to fold.
- **Declared rate:** the rate written in metadata or passed to a loader. It can differ from the rate at which the samples were taken.

**Mechanism Explanation:**

Sampling throws away everything between the sample instants. Any two continuous signals that agree at every $t_n$ become the same array. For sinusoids this happens systematically, and the folding rule below says exactly which tones collide.

An ADC (analog-to-digital converter) includes an analog anti-alias filter, so recorded files are usually clean. Aliasing is mostly created *later*, in software, when a pipeline reduces the rate by dropping samples (`x[::3]`) instead of filtering first, or when a synthetic signal is generated above Nyquist.

**Quantitative Model / Derivation:**

$$
f_a = \left| f - \operatorname{round}\!\left(\frac{f}{f_s}\right) f_s \right|
$$

where:

- $f$ is the frequency of the real tone before sampling (Hz);
- $f_s$ is the sample rate (Hz);
- $\operatorname{round}(\cdot)$ is rounding to the nearest integer;
- $f_a \in [0, f_s/2]$ is the apparent (aliased) frequency in the sampled data (Hz).

*Step-by-step derivation* (**D**, CLM-003).

1. Sampling $\cos(2\pi f t)$ at $t = n/f_s$ gives $x[n] = \cos(2\pi f n / f_s)$.
2. Replace $f$ by $f - k f_s$ for any integer $k$: the argument changes by $2\pi k n$, a whole number of turns, so every sample is unchanged.
3. Cosine is even, so $f$ and $-f$ also give identical samples.
4. Choose $k = \operatorname{round}(f/f_s)$. Then $f - k f_s$ lies in $[-f_s/2, f_s/2]$, and its absolute value is the one in-band frequency that matches.
5. Therefore only $[0, f_s/2]$ is distinguishable. A tone exactly at $f_s/2$ is the edge case and is ignored here.

A wrong rate declaration is a different fault with a related formula. If samples taken at $f_{true}$ are read as if they were taken at $f_{assumed}$:

$$
T_{read} = T \cdot \frac{f_{true}}{f_{assumed}}, \qquad f_{read} = f \cdot \frac{f_{assumed}}{f_{true}}
$$

where:

- $T$ is the true duration (s) and $T_{read}$ the duration implied by the declared rate (s);
- $f$ is a true frequency in the signal (Hz) and $f_{read}$ where it appears after misreading (Hz);
- $f_{true}$ is the rate the samples were taken at and $f_{assumed}$ the rate the loader believes (Hz).

*Derivation* (**D**, CLM-004): the array holds $N = T f_{true}$ samples, so the implied duration is $N / f_{assumed}$. One period of a tone spans $f_{true}/f$ samples, so at the assumed rate it lasts $(f_{true}/f)/f_{assumed}$ seconds, giving the second formula.

**Break cases:**
- decimating 48 kHz to 16 kHz with `x[::3]` and no low-pass;
- synthesizing test tones above Nyquist for a "frequency sweep" fixture;
- a loader that ignores the header rate and assumes 16 kHz;
- a loader that resamples silently, so array shape looks right while duration metadata was never checked.

**Worked Example (aliasing and rate mismatch):**
*Input.* Two alias cases and one declaration fault.

*Steps.*
- 5,000 Hz tone sampled at 8,000 Hz: $\operatorname{round}(5000/8000) = 1$, so $f_a = |5000 - 8000| = 3{,}000$ Hz (**D**, CLM-003).
- 30,000 Hz tone sampled at 44,100 Hz: $\operatorname{round}(0.680) = 1$, so $f_a = |30000 - 44100| = 14{,}100$ Hz, well inside the audible band.
- One second of 44.1 kHz audio read as 16 kHz: 44,100 samples / 16,000 = 2.75625 s.
  - Frequency factor $16000/44100 = 0.3628$, so a 200 Hz voice fundamental appears at 72.56 Hz (**D**, CLM-004).

*Result.* The alias cases put energy where real speech lives (3 kHz is inside every speech band). The declaration fault produces slow, low audio that is 2.76 times too long. None of the three raises an error.

*Interpretation and limits.* The folding rule describes ideal sampling. Real filters have a transition band, so content just above Nyquist is attenuated rather than fully removed (Lesson 1.3).

**Knowledge Check:** Why can no post-processing step remove an alias once it has been sampled, while an anti-alias filter placed *before* decimation can?

**Guided Practice:** (a) Compute $f_a$ for a 7,000 Hz tone at $f_s = 8{,}000$, a 12,000 Hz tone at 16,000, and a 9,000 Hz tone at 16,000. (b) Generate each tone at 48 kHz in NumPy, decimate by plain slicing to the target rate, and confirm the FFT peak lands where you predicted. Then low-pass first and show the peak disappears.

**Feedback Contract:**
- *Expected Evidence*: (a) 1,000 Hz, 4,000 Hz, 7,000 Hz. (b) An FFT peak within one bin of each prediction for the sliced version, and a peak at least 60 dB lower after low-pass filtering.
- *Common Failure*: computing $f - f_s$ without the rounding step, which gives negative or out-of-band answers for tones above $1.5 f_s$.
- *Diagnostic Hint*: if a peak appears where the clip should have no energy, compute $f_a$ for every strong component above the new Nyquist frequency.
- *Concept to Revisit*: Nyquist frequency; anti-alias filter.

**Learning Outcome:** Predict alias frequencies and rate-declaration distortion from first principles, and verify them on synthetic tones.

*(Effort: 40m instruction, 25m practice)*

### Lesson 1.2 — Quantization, SQNR, and Dither

**Engineering Question:**
How much noise does bit depth add, when does requantization need dither, and why do two "Kaldi-compatible" feature extractors disagree on silence?

**Concepts & Definitions:**

- **Quantization:** rounding each sample to one of $2^N$ levels. For $N$-bit signed PCM the integers run from $-2^{N-1}$ to $2^{N-1}-1$; 16-bit is $[-32768, 32767]$.
- **Step $q$:** the spacing between levels. With full scale mapped to $[-1, 1)$, $q = 2^{1-N}$. One **LSB** (least significant bit) equals $q$.
- **Scale convention:** int16 values divided by 32768 give floats in $[-1, 1)$. Whisper's loader does exactly this (**O**, CLM-002).
- **SQNR:** signal-to-quantization-noise ratio, in dB.
- **Dither:** small random noise added *before* rounding so that the rounding error stops depending on the signal. **RPDF** dither is one uniform variable of width $q$; **TPDF** dither is the sum of two independent ones (triangular distribution).
- **Feature-extractor dither:** Kaldi-style frontends also add Gaussian noise to the waveform before computing log energies, so that digital silence never produces $\log 0$.

**Mechanism Explanation:**

For a busy signal many LSBs in amplitude, the rounding error behaves like independent uniform noise on $[-q/2, q/2]$. That model breaks for low-level or periodic signals: the error then follows the signal and shows up as harmonics, and a signal smaller than $q/2$ rounds to zero entirely. Dither restores the noise-like behaviour at a known cost in noise power.

Toolkits add a second kind of dither for a different reason. Kaldi's frame extraction defaults to `dither(1.0)`, `preemph_coeff(0.97)`, `remove_dc_offset(true)`, and `Dither()` adds `RandGauss(&rstate) * dither_value` to each sample (**O**, CLM-007). Kaldi's `WaveData::Read` stores each 16-bit sample as its integer value, so that noise is in int16 units. `torchaudio.compliance.kaldi` defaults to `dither=0.0`, adds `randn * dither` at whatever scale it receives, and its docstring says to set `energy_floor` if dither is off (**O**, CLM-007).

**Quantitative Model / Derivation:**

$$
\mathrm{SQNR}_{dB} = 10\log_{10}\frac{P_{signal}}{P_{noise}} = 10\log_{10}\frac{1/2}{q^2/12} = 10\log_{10}(1.5) + 20N\log_{10}2 \approx 1.76 + 6.02N
$$

where:

- $P_{signal} = 1/2$ is the mean power of a full-scale sine of amplitude 1;
- $P_{noise} = q^2/12$ is the variance of a uniform error on $[-q/2, q/2]$;
- $q = 2^{1-N}$ is the quantization step for full scale $[-1, 1)$;
- $N$ is the bit depth.

*Step-by-step* (**D**, CLM-005).

1. Variance of $U(-q/2, q/2)$ is $\int_{-q/2}^{q/2} e^2\,de / q = q^2/12$.
2. Mean of $\sin^2$ over a period is $1/2$.
3. Ratio $= (1/2)\cdot 12/q^2 = 6/q^2 = 6/(4\cdot 2^{-2N}) = 1.5\cdot 2^{2N}$.
4. In dB: $10\log_{10}1.5 = 1.761$ and $10\log_{10}2^{2N} = 6.0206N$.

Dither cost (**D**, CLM-006). Independent noise variances add:

$$
P_{total} = \frac{q^2}{12} + P_{dither}, \qquad P_{dither}^{RPDF} = \frac{q^2}{12}, \qquad P_{dither}^{TPDF} = 2\cdot\frac{q^2}{12} = \frac{q^2}{6}
$$

where $P_{total}$ is total error power after dithered rounding and $P_{dither}$ is the variance of the added dither. With TPDF, $P_{total} = q^2/4$, three times the undithered $q^2/12$, which is $10\log_{10}3 = 4.77$ dB more noise. In exchange, the standard non-subtractive dither result is that TPDF makes both the mean and the variance of the error independent of the signal (**D**, CLM-006; medium confidence, because no dither-theory paper was opened for this registry).

**Break cases:**
- int16 passed to a model without dividing by 32768: values are 32,768 times too large, $20\log_{10}32768 = +90.31$ dB;
- requantizing a quiet fade-out to 16 bits without dither, producing audible harmonic distortion;
- porting a Kaldi recipe to a float pipeline and keeping `dither=1.0` (see the worked example);
- turning dither off without setting an energy floor, so digital-silence frames give $\log 0$.

**Worked Example (noise floors and dither scale):**
*Input.* 8-, 16-, and 24-bit PCM; speech recorded at $-30$ dBFS RMS; a Kaldi recipe moved to float input.

*Steps.*
- Full-scale SQNR: 16-bit $98.09$ dB, 24-bit $146.26$ dB, 8-bit $49.93$ dB (**D**, CLM-005).
- One 16-bit LSB: $20\log_{10}2^{-15} = -90.31$ dBFS. Undithered noise RMS $q/\sqrt{12}$: $-90.31 - 10.79 = -101.10$ dBFS.
- Speech at $-30$ dBFS RMS over 16-bit noise: $-30 - (-101.10) = 71.10$ dB. Over 8-bit noise ($-52.94$ dBFS): $22.94$ dB.
- A sine of amplitude $0.3q$ never exceeds $q/2$, so undithered rounding outputs all zeros (**D**, CLM-006).
- Dither scale: Kaldi's `dither=1.0` on int16-scale input is noise of 1 LSB RMS, $-90.31$ dBFS. The same `dither=1.0` passed to `torchaudio.compliance.kaldi` with a float waveform in $[-1, 1)$ is noise of RMS 1.0, which is 0 dBFS, as loud as a full-scale signal. The float equivalent of Kaldi's default is $1/32768 = 3.05\times10^{-5}$ (**D**, CLM-008).

*Result.* 16-bit storage is not the bottleneck for speech recorded at sane levels; 8-bit is. The large risk is a unit error in a dither constant, which can bury the signal entirely.

*Interpretation and limits.* SQNR figures assume a full-scale sine and uniform error. Real speech has a crest factor of several dB, so effective SNR is lower. Whether dither on/off measurably changes a model's output is a hypothesis to test: the prediction is that differences concentrate in near-silent frames (**H**, CLM-029).

**Knowledge Check:** Why does adding noise (dither) *reduce* a distortion problem even though it increases total noise power?

**Guided Practice:** (a) Compute the RMS noise floor in dBFS for undithered 12-bit audio, then the SNR of $-30$ dBFS speech over it. (b) Requantize a 440 Hz sine at $-80$ dBFS to 16 bits with no dither, RPDF, and TPDF; plot the error spectrum for each.

**Feedback Contract:**
- *Expected Evidence*: (a) $q = 2^{-11}$, $20\log_{10}(2^{-11}/\sqrt{12}) = -77.02$ dBFS, so SNR $= 47.02$ dB. (b) Harmonic lines at multiples of 440 Hz without dither; a flat error spectrum with TPDF, about 4.8 dB higher in total power than undithered.
- *Common Failure*: using $q = 2^{-N}$ (half the correct step), which shifts every answer by 6.02 dB.
- *Diagnostic Hint*: before comparing two frontends, print the dither constant *and* the input array's max absolute value; together they give the dither level in dBFS.
- *Concept to Revisit*: Scale convention; feature-extractor dither.

**Learning Outcome:** Compute quantization noise for any bit depth, decide when dither is needed, and convert dither constants between int16 and float conventions.

*(Effort: 45m instruction, 30m practice)*

### Lesson 1.3 — Resampling: Ratios, Filters, and Missing Bandwidth

**Engineering Question:**
What does a resampler actually compute, why do two correct resamplers return different arrays, and what can resampling never fix?

**Concepts & Definitions:**

- **Rational resampling:** change the rate by an integer ratio $L:M$ (up by $L$, down by $M$) after dividing both rates by their greatest common divisor.
- **Windowed-sinc interpolation:** each output sample is a weighted sum of nearby input samples, using a sinc low-pass kernel truncated by a window.
- **Roll-off:** where the low-pass starts cutting, as a fraction of the *lower* Nyquist frequency. A roll-off below 1 leaves room for the filter's transition band.
- **Transition band:** the frequency range between full pass and full stop. Content there is partly attenuated, and different resamplers attenuate it differently.
- **Bandwidth mismatch:** audio whose true content stops below the model's expected band, such as 8 kHz telephony fed to a 16 kHz model.

**Mechanism Explanation:**

`torchaudio.functional.resample` at the pinned commit (**O**, CLM-009):

1. Default arguments: `lowpass_filter_width=6`, `rolloff=0.99`, `resampling_method="sinc_interp_hann"`.
2. `gcd = math.gcd(orig_freq, new_freq)`; both rates are divided by it.
3. `base_freq = min(orig_freq, new_freq) * rolloff`. The filter is applied for *both* directions. The code comment says upsampling without it gives edge artifacts, because the signal edge acts like zero padding.
4. `width = math.ceil(lowpass_filter_width * orig_freq / base_freq)`, and the kernel index runs over `arange(-width, width + orig_freq)`, giving one filter per output phase.
5. A Hann-squared window (`cos(t * pi / lowpass_filter_width / 2) ** 2`) multiplies the sinc, and `F.conv1d` applies it with stride `orig_freq`.

`resampy.resample` defaults to `filter="kaiser_best"`. The module docstring lists `kaiser_best` as beta 12.9846, roll 0.917347, 50 zeros, precision 13, attenuation $-120$ dB, and `kaiser_fast` as roll 0.868212, 24 zeros, $-93$ dB (**O**, CLM-011). The two libraries are both "correct" and still keep different amounts of the top of the band.

Whisper does not call either one. `load_audio` asks the ffmpeg CLI for `-ar 16000` and passes no `-af` or resampler options (**O**, CLM-002), so it gets the `libswresample` defaults at the pinned FFmpeg commit (**O**, CLM-030):
- engine `swr` (not soxr), Kaiser window with `kaiser_beta` 9, `filter_size` 32, `phase_shift` 10 (up to $2^{10} = 1024$ polyphase phases), linear interpolation between phases, `exact_rational` on;
- `cutoff` 0 in the option table becomes 0.97 inside `resample_init`, then `factor = min(out * cutoff / in, 1)` and `filter_length = ceil(filter_size / factor)`;
- caveat: these are the library defaults. The ffmpeg CLI inserts the resampler into a filter graph, and that code (`fftools`, `libavfilter`) was not read.

librosa is a third pinned default: `librosa.load` and `librosa.resample` default to `res_type="soxr_hq"`, not resampy `kaiser_best`, which was librosa's older default (**O**, CLM-030). A pipeline that says "resampled with librosa" without a version can mean either filter. The TorchAudio README also states that the project has moved into a maintenance phase, so new pipelines should pin a version rather than assume continued feature work (**O**, CLM-009).

```mermaid
flowchart LR
    X["input at f_in"] --> G["divide rates by gcd<br/>ratio orig:new"]
    G --> K["build new phase kernels<br/>sinc x window, cutoff = rolloff x min/2"]
    K --> C["strided convolution<br/>stride = orig"]
    C --> Y["output at f_out"]
```
- Legend: gcd: greatest common divisor; orig, new: reduced rates; min: the lower of the two original rates.

**Quantitative Model / Derivation:**

$$
g = \gcd(f_{in}, f_{out}),\quad o = \frac{f_{in}}{g},\quad n = \frac{f_{out}}{g},\quad w = \left\lceil \frac{W\, o}{\rho \min(o,n)} \right\rceil,\quad \text{taps} = 2w + o,\quad f_c = \rho\,\frac{\min(f_{in}, f_{out})}{2}
$$

where:

- $f_{in}, f_{out}$ are the input and output rates (Hz);
- $g$ is their greatest common divisor, and $o, n$ the reduced rates;
- $W$ is `lowpass_filter_width` (zero crossings per side, default 6) and $\rho$ is `rolloff` (default 0.99);
- $w$ is the kernel half-width in input samples, and taps is the length of each phase filter;
- $f_c$ is the approximate pass-band edge in Hz.

*Step-by-step for 44.1 kHz to 16 kHz* (**D**, CLM-010).

1. $\gcd(44100, 16000) = 100$, so $o = 441$, $n = 160$: up by 160, down by 441.
2. $\rho\min(o,n) = 0.99 \times 160 = 158.4$.
3. $w = \lceil 6 \times 441 / 158.4 \rceil = \lceil 16.70 \rceil = 17$.
4. Taps per phase $= 2 \times 17 + 441 = 475$; there are 160 phases.
5. Cutoff $f_c = 0.99 \times 8000 = 7{,}920$ Hz.

For resampy `kaiser_best`, if the roll-off is applied relative to the lower Nyquist frequency (as its `min(1.0, sample_ratio)` scaling suggests), the edge is near $0.917347 \times 8000 = 7{,}339$ Hz (**D**, CLM-012).

For ffmpeg's `swr` defaults, read from the code and not run (**D**, CLM-031):

$$
\phi = \min\!\left(\frac{f_{out}\, c}{f_{in}}, 1\right), \qquad L_{swr} = \left\lceil \frac{S}{\phi} \right\rceil, \qquad f_c^{swr} \approx c\,\frac{\min(f_{in}, f_{out})}{2}
$$

where $c = 0.97$ is the effective cutoff, $S = 32$ is `filter_size`, $\phi$ is the filter's frequency scale, and $L_{swr}$ is the taps per phase filter. For 44.1 → 16 kHz: $\phi = 16000 \times 0.97 / 44100 = 0.3519$, $L_{swr} = \lceil 90.93 \rceil = 91$ taps, and the edge is near $0.97 \times 8000 = 7{,}760$ Hz. Kaiser's design rule $\beta = 0.1102(A - 8.7)$ turns $\beta = 9$ into a stop-band attenuation of roughly $A \approx 90$ dB. That is a window-design estimate, not a measurement of this filter.

So for 44.1 → 16 kHz the three pinned defaults put the pass-band edge near 7,920 Hz (torchaudio), 7,760 Hz (ffmpeg `swr`), and 7,339 Hz (resampy `kaiser_best`). The 7.3–7.9 kHz region differs between them. LAB A measures this instead of trusting the estimates.

Upsampling cannot add content. Interpolation is a linear filter applied to the input samples. The output spectrum is the input spectrum times the filter response, so 8 kHz telephony resampled to 16 kHz still has an empty 4–8 kHz band (**D**, CLM-012). A 16 kHz model trained on full-band audio sees an unusual input. The prediction that this raises WER, and that low-passing native audio at 4 kHz reproduces most of the gap, is a hypothesis for LAB D (**H**, CLM-027).

**Break cases:**
- comparing features from torchaudio-resampled and ffmpeg-resampled audio and calling the difference "noise";
- upsampling narrowband audio and labelling it "16 kHz" in the manifest;
- resampling twice through the target rate (48 → 16 → 44.1 → 16 kHz), so two transition bands near 8 kHz stack; 48 → 44.1 → 16 kHz does not stack them, because the first filter acts near 22 kHz;
- assuming a library default stays fixed across versions.

**Worked Example (cost and edge for three common conversions):**
*Input.* torchaudio defaults ($W = 6$, $\rho = 0.99$).

*Steps.*

| conversion | gcd | ratio $o:n$ | $w$ | taps per phase | edge $f_c$ |
|---|---|---|---|---|---|
| 44,100 → 16,000 | 100 | 441:160 | 17 | 475 | 7,920 Hz |
| 48,000 → 16,000 | 16,000 | 3:1 | 19 | 41 | 7,920 Hz |
| 22,050 → 16,000 | 50 | 441:320 | 9 | 459 | 7,920 Hz |

- 48 kHz: $w = \lceil 18/0.99 \rceil = \lceil 18.18\rceil = 19$, taps $= 2\times19+3 = 41$.
- 22.05 kHz: $w = \lceil 2646/316.8 \rceil = \lceil 8.35\rceil = 9$, taps $= 2\times9+441 = 459$.
- ffmpeg `swr` for the same three conversions (**D**, CLM-031): $\phi = 0.3519, 0.3233, 0.7039$, so $L_{swr} = 91, 99, 46$ taps, every edge near 7,760 Hz.

*Result.* The integer-ratio 48 kHz case needs short filters in torchaudio. ffmpeg's filter length depends only on the cutoff scale, not the reduced ratio, so its 48 kHz filter is the longest of the three. The 44.1 kHz family needs long, mostly-zero filters because the reduced ratio is large, which the torchaudio code comment also notes (**O**, CLM-009).

*Interpretation and limits.* Tap count predicts compute and memory, not quality. Quality depends on window, roll-off, and attenuation, which LAB A measures.

**Frontier note.** 2025–2026 work questions "resample everything to one rate":
- Imamura et al. (ICASSP 2026) report degradation when input rate is lower than trained rate and propose noisy-kernel resampling, in music separation (**O**, CLM-013).
- MSR-HuBERT replaces HuBERT's downsampling CNN with a multi-rate one that needs no resampling across 16–48 kHz, and TF-Restormer models decoupled input/output rates (**O**, CLM-014).
- HighRateMOS reports biased quality scores when a predictor trained at one rate sees higher-rate audio (**O**, CLM-015).
- All are abstract-level and author-reported. The CURRENT DEFAULT in §05 does not change, but they make bandwidth a contract field rather than an afterthought.

**Knowledge Check:** Why does torchaudio apply the low-pass when *upsampling*, where no aliasing can occur, and what would you see without it?

**Guided Practice:** (a) Compute gcd, ratio, $w$, taps, and $f_c$ for 32,000 → 16,000 and 16,000 → 8,000 with torchaudio defaults. (b) Resample a 7.6 kHz tone from 44.1 kHz to 16 kHz with torchaudio, resampy `kaiser_best`, and `ffmpeg -ar 16000`; report the output tone level for each.

**Feedback Contract:**
- *Expected Evidence*: (a) 32k→16k: gcd 16,000, ratio 2:1, $w = \lceil 12/0.99\rceil = 13$, taps $= 28$, $f_c = 7{,}920$ Hz. 16k→8k: gcd 8,000, ratio 2:1, $w = 13$, taps $= 28$, $f_c = 3{,}960$ Hz. (b) Three different output levels. If the edge estimates hold, resampy (edge near 7,339 Hz) attenuates the 7.6 kHz tone most, while torchaudio (7,920 Hz) and ffmpeg (7,760 Hz) keep more of it, with ffmpeg closer to its edge. A cutoff is the middle of the transition band, not its start: torchaudio's short default Hann filter already loses about 4 dB at 7.6 kHz. Record library versions.
- *Common Failure*: describing roll-off as a fraction of the *input* Nyquist when downsampling.
- *Diagnostic Hint*: feed a log sweep through each resampler and plot output level against frequency; the knee is the effective edge.
- *Concept to Revisit*: Transition band; bandwidth mismatch.

**Learning Outcome:** Predict a resampler's ratio, cost, and edge before running it, and explain why resampling never restores missing bandwidth.

*(Effort: 45m instruction, 30m practice)*

### Lesson 1.4 — Sample Formats, Channels, Containers, and Codecs

**Engineering Question:**
Which bytes on disk become which samples in the array, and what does a storage choice cost in size and accuracy?

**Concepts & Definitions:**

- **Sample format:** the numeric type per sample: signed int16, int24, int32, float32. Integers need a scale convention to become floats.
- **Channel layout:** number of channels and their order. Multichannel PCM is usually **interleaved**: L, R, L, R, …
- **Downmix:** the rule that turns several channels into one, such as the average $(L+R)/2$ or "take channel 0". It is part of the contract.
- **Container versus codec:** WAV and FLAC store PCM (FLAC losslessly compressed); MP3 and Opus are **lossy codecs** that discard information according to a perceptual model.
- **Data rate:** bits per second of uncompressed audio.

**Mechanism Explanation:**

A decoder reads a header (rate, channels, format), decodes frames, and returns interleaved samples. Every field can be ignored or misread downstream. Whisper's loader asks ffmpeg for `-f s16le -ac 1 -acodec pcm_s16le -ar 16000`, then reads the bytes as int16 and divides by 32768 (**O**, CLM-002). Two consequences:
- any float or 24-bit source is requantized to 16 bits on the way in, with **no dither**: `dither_method` defaults to 0 (none), `swresample.c` applies dither only when a method is set, and Whisper passes no dither option (**O**, CLM-030). A 24-bit fade below half a 16-bit LSB therefore becomes zeros (Lesson 1.2). Whether the conversion rounds or truncates was not checked.
- the downmix rule is ffmpeg's, not the application's. For stereo input, `swr_build_matrix2` sets both mono coefficients to $\sqrt{1/2} = 0.7071$. Because the output is s16, `auto_matrix` uses `maxval = 1.0`, and the row's absolute sum $1.414 > 1$ is divided out, giving $0.5$ each (**O**, CLM-030). Read from the code, not run: Whisper's `-ac 1` is effectively $\text{mono} = (L+R)/2$, which cannot clip (**D**, CLM-031). For float or int32 output the 0.7071 coefficients would not be renormalized, and 5.1 sources use `center_mix_level` and `surround_mix_level` of $\sqrt{1/2}$ with the LFE dropped before the same normalization.

Public corpora fix these choices differently (**O**, CLM-017):
- Common Voice releases mono 16-bit MPEG-3 at 48 kHz, chosen because the corpus is collected through browsers;
- MLS downsamples all audio from 48 kHz to 16 kHz;
- Libri-Light converts downloads to 16 kHz FLAC before filtering.

Lossy storage has a measured but scoped cost. GigaSpeech converts to 16 kHz mono 16-bit, then Opus-compresses. Its Table 3 (M subset, WER %) reports an Opus-trained model at 19.0 (Opus DEV) versus 18.7 (Wav DEV) and 18.5 versus 18.3 on TEST, and a Wav-trained model at 18.8/18.5 DEV and 18.3/18.2 TEST (**O**, CLM-018).

**Quantitative Model / Derivation:**

$$
R = f_s \cdot b \cdot c, \qquad S_{hour} = \frac{3600\, R}{8}
$$

where:

- $R$ is the data rate (bit/s);
- $f_s$ is the sample rate (Hz), $b$ the bits per sample, $c$ the channel count;
- $S_{hour}$ is bytes per hour of uncompressed audio.

*Step-by-step* (**D**, CLM-016).

1. 16 kHz, 16-bit, mono: $R = 256{,}000$ bit/s; $S_{hour} = 115.2$ MB.
2. 44.1 kHz, 16-bit, stereo: $R = 1{,}411{,}200$ bit/s, 5.5125 times more.
3. A Whisper chunk of 30 s at 16 kHz int16 mono: $30 \times 16000 \times 2 = 960{,}000$ bytes.
4. 10,000 h at 16 kHz int16 mono: 1,152 GB.

**Break cases:**
- interleaved stereo read as mono: twice the samples, so at the same declared rate the clip is twice as long and an octave lower (**D**, CLM-016);
- averaging channels that are in antiphase ($R = -L$): the downmix is silence;
- "take channel 0" on a call recording where the customer is on channel 1;
- transcoding MP3 → Opus → MP3 across pipeline stages, stacking codec losses;
- 24-bit WAV read by a reader that returns int32 without a scale note.

**Worked Example (format audit of one ingestion batch):**
*Input.* A batch contains a 30 s stereo 44.1 kHz 16-bit WAV, the same audio as 48 kHz MP3, and a stereo call recording with the agent on L and the customer on R.

*Steps.*
- WAV size: $44100 \times 16 \times 2 \times 30 / 8 = 5{,}292{,}000$ bytes; data rate 1,411.2 kbit/s.
- After Whisper-style ingestion (16 kHz, mono, int16): 960,000 bytes, a 5.5125x reduction.
- The call: an average downmix mixes both speakers at half amplitude each, $20\log_{10}0.5 = -6.02$ dB per speaker. Whisper's `-ac 1` path is exactly this average for stereo s16 output (**D**, CLM-031). A per-channel pipeline transcribes each speaker separately and is the contract a diarization system wants (Speech Module 07).
- The MP3 copy: expect a small WER change on the order GigaSpeech reports for Opus, but measure it; the GigaSpeech numbers are for one codec, bitrate, and model (**O**, CLM-018).

*Result.* The format audit found one size fact, one layout decision with product consequences, and one accuracy risk that needs measurement.

*Interpretation and limits.* Gaps of 0.1–0.5 absolute WER in one table do not establish a general lossy-codec cost. No confidence intervals are given.

**Knowledge Check:** An interleaved stereo file is read as mono at the declared rate. Which two statistics in Lesson 1.1's ingestion check catch it, and which one does not?

**Guided Practice:** (a) Compute the data rate and one-hour size for 8 kHz 8-bit μ-law mono telephony, treating it as 8 bits per sample. (b) Take one stereo clip, read it correctly, as interleaved mono, and with each downmix rule; record sample count, duration, RMS, and peak.

**Feedback Contract:**
- *Expected Evidence*: (a) $R = 64{,}000$ bit/s; 28.8 MB per hour. (b) The interleaved-mono read shows exactly $2\times$ the sample count and duration; downmix RMS differs from each channel's RMS; antiphase content is visible as a downmix RMS far below the channel RMS.
- *Common Failure*: checking only array dtype and shape, which hides both interleaving and downmix errors.
- *Diagnostic Hint*: compare `len(x) / declared_rate` with the container duration; a ratio of exactly 2.0 means interleaved channels.
- *Concept to Revisit*: Channel layout; downmix.

**Learning Outcome:** Translate a container header into an exact array, compute storage and bandwidth, and choose a downmix rule on purpose.

*(Effort: 30m instruction, 20m practice)*

### Lesson 1.5 — Level, Loudness, and Normalization

**Engineering Question:**
Which level measure does a pipeline normalize to, does the step preserve it, and when does it clip?

**Concepts & Definitions:**

- **Peak level:** $\max|x|$, in dBFS as $20\log_{10}\max|x|$. Sample peak can miss inter-sample peaks; a **true peak** meter oversamples first.
- **RMS level:** $\sqrt{\text{mean}(x^2)}$ in dBFS. Silence and pauses lower it.
- **Loudness (LUFS / LKFS):** K-weighted, gated mean-square level per ITU-R BS.1770. One LU is one dB of loudness.
- **Gating:** discarding blocks that are too quiet before averaging, so pauses do not dominate.
- **Clipping:** samples pushed past full scale and saturated. Clipping is a non-linear distortion; gain is not.

**Mechanism Explanation:**

BS.1770-5 (11/2023) defines gated loudness as follows (**O**, CLM-020):
1. K-weight each channel (a high-shelf plus high-pass filter).
2. Cut the signal into gating blocks of $T_g = 400$ ms with 75% overlap.
3. Compute each block's mean square per channel, weight channels (1.0 for L, R, C; 1.41, about +1.5 dB, for surrounds), and convert to block loudness with the constant $-0.691$. Note 1 of the spec says this constant "cancels out the K-weighting gain for 997 Hz".
4. Absolute gate: keep blocks above $-70$ LKFS.
5. Relative gate: compute the loudness of the absolutely gated blocks, subtract 10, and keep only blocks above that too.
6. Integrated loudness is the loudness of the blocks that survive both gates.

EBU R128 V5 (November 2023) then sets the broadcast target: programme loudness normalized to $-23.0$ LUFS, a $\pm1.0$ LU tolerance where the target is not practically achievable (e.g. live), measurement with a BS.1770 meter including gating, and a maximum true peak of $-1$ dBTP in production (**O**, CLM-021). The PDF text extraction drops minus glyphs; the EBU publication page states the $-23$ LUFS target, and $-1$ dBTP follows the same dBTP convention. V5 also adds a $\pm0.2$ LU tolerance for QC and workflow implementations, and its revision table records the V3 (2014) change to $\pm0.5$ LU except for live programmes.

Implementations (**O**, CLM-022):
- `pyloudnorm.Meter` defaults to `block_size=0.400`, `overlap=0.75`, and approximates K-weighting with a 4 dB high shelf at 1500 Hz and a 38 Hz high pass.
- `util.valid_audio` raises unless input is floating point, has at most five channels, and is at least one block long.
- `normalize.peak` and `normalize.loudness` warn "Possible clipped samples in output."
- `torchaudio.functional.loudness` hard-codes the same gate constants and biquad parameters and raises for more than five channels.

Speech-data pipelines often use a different level step. Emilia-Pipe sets 24 kHz mono 16-bit, applies a gain toward $-20$ dBFS clamped to $[-3, +3]$ dB, then divides every sample by the maximum amplitude (**O**, CLM-024).

**Quantitative Model / Derivation:**

$$
l_j = -0.691 + 10\log_{10}\sum_i G_i\, z_{ij}, \qquad
L = -0.691 + 10\log_{10}\sum_i G_i\,\frac{1}{|J|}\sum_{j\in J} z_{ij}
$$

where:

- $z_{ij}$ is the mean square of the K-weighted signal in block $j$ of channel $i$;
- $G_i$ is the channel weight (1.0 or 1.41);
- $l_j$ is the loudness of block $j$ (LKFS);
- $J$ is the set of blocks with $l_j > -70$ and $l_j > \Gamma_r$, where $\Gamma_r$ is the absolutely gated loudness minus 10;
- $L$ is the integrated loudness (LUFS).

*Step-by-step* (**D**, CLM-023).

1. Full-scale 997 Hz sine on one front channel: mean square $0.5$, $10\log_{10}0.5 = -3.01$. The K-filter adds about $+0.691$ dB at 997 Hz and the constant removes it, so the meter reads $-3.01$ LKFS.
2. Block size at 16 kHz: $0.4 \times 16000 = 6{,}400$ samples, hop $1{,}600$ samples. At 48 kHz: 19,200 and 4,800.
3. Number of blocks in 10 s: $(10 - 0.4)/0.1 + 1 = 97$.
4. Gain to reach a target: $\Delta = L_{target} - L_{measured}$ dB, amplitude factor $10^{\Delta/20}$.

Peak-division invariance (**D**, CLM-025):

$$
\frac{g\,x}{\max|g\,x|} = \frac{x}{\max|x|} \quad (g > 0)
$$

where $x$ is the waveform and $g$ any positive gain. So any gain applied before a peak division has no effect on the result except where integer samples saturate. In Emilia's `standardization` the clamped $-20$ dBFS step is therefore a no-op on the returned waveform, which is peak-normalized to 1.0. A clip at $-32$ dBFS and a clip at $-12$ dBFS with the same shape leave identical.

**Break cases:**
- normalizing a clip with a $-6$ dBFS peak up by +8.4 dB, which clips (worked example);
- measuring loudness on a 300 ms utterance: pyloudnorm raises because the clip is shorter than one block (**O**, CLM-022);
- passing int16 arrays to pyloudnorm, which rejects non-float input;
- an ungated RMS target on clips that are 70% silence, which boosts noise and pushes speech into clipping;
- documenting a pipeline as "loudness normalized" when a later step divides by the peak.

**Worked Example (gating changes the answer):**
*Input.* A 10 s clip whose 97 block loudness values are: 30 blocks at $-20$, 20 blocks at $-35$ (breath and room noise), 47 blocks at $-80$ (digital near-silence). Overlap is ignored, so each block counts once.

*Steps* (**D**, CLM-023).
- Absolute gate ($-70$): drop the 47 silent blocks, keep 50.
- Loudness of the kept blocks: $10\log_{10}\big((30\cdot10^{-2} + 20\cdot10^{-3.5})/50\big) = -22.13$ LUFS.
- Relative gate: $-22.13 - 10 = -32.13$. The $-35$ blocks fall below it and are dropped.
- Integrated loudness: only the 30 speech blocks remain, so $L = -20.00$ LUFS.
- Ungated energy mean over all 97 blocks: $-25.01$, 5 dB lower.
- To reach $-23$ LUFS: $\Delta = -3$ dB, factor $0.7079$. Using the ungated value instead would apply $+2$ dB and make the clip 5 dB louder than intended.
- A second clip measures $-31.4$ LUFS with sample peak $-6$ dBFS. Gain to $-23$: $+8.4$ dB, factor $2.630$, new peak $+2.4$ dBFS. It clips. A true-peak limit of $-1$ dBTP would cap the gain at +5 dB unless a limiter is used.

*Result.* Gating moved the measured level by 5 dB, and the same target gain clips a peaky clip.

*Interpretation and limits.* Block values are given, not computed through the K-filter. Whether gain changes of a few dB matter to an ASR model, compared with clipping, is a hypothesis for LAB C (**H**, CLM-028).

**Knowledge Check:** Why does the relative gate exist in addition to the absolute gate, and what would happen to a podcast with long quiet music beds without it?

**Guided Practice:** (a) Recompute the gating example if the 20 noise blocks are at $-29$ instead of $-35$. (b) Run Emilia's `standardization` logic on two copies of one clip that differ by 9 dB, and compare the outputs sample by sample.

**Feedback Contract:**
- *Expected Evidence*: (a) Kept-block loudness $10\log_{10}\big((0.3 + 20\cdot10^{-2.9})/50\big) = -21.87$; relative gate $-31.87$; the $-29$ blocks now pass, so $L = -21.87$ LUFS. Noise that is loud enough enters the measurement. (b) Identical outputs up to int16 rounding, peak exactly 1.0, unless the +3 dB gain saturated the louder copy.
- *Common Failure*: averaging block loudness values in dB instead of averaging energies.
- *Diagnostic Hint*: log measured LUFS, applied gain, sample peak before and after, and clipped-sample count for every clip in a normalization step.
- *Concept to Revisit*: Gating; peak-division invariance.

**Learning Outcome:** Measure gated loudness by hand and with a pinned meter, choose a target with a documented origin, and prove whether a level step preserves it.

*(Effort: 45m instruction, 25m practice)*

### Lesson 1.6 — Audio Data Pipelines and the Waveform Contract

**Engineering Question:**
How do heterogeneous sources become one waveform contract, and which stage removed which hours and which bandwidth?

**Concepts & Definitions:**

- **Standardization stage:** decode, resample, downmix, set format, set level. It defines the contract.
- **Filtering stage:** remove segments by duration, language confidence, quality score, or transcript heuristics. It defines which data survive.
- **Yield:** surviving hours divided by raw hours, reported per stage.
- **Manifest:** a per-file record of source rate, codec, channels, estimated bandwidth, every transform with its library and commit, and the resulting contract.

**Mechanism Explanation:**

Sources are heterogeneous inside a single corpus. The People's Speech reports source hours at 48 kHz (17,733), 44.1 kHz (23,503), 24 kHz (1,084), 22.05 kHz (8,459), 16 kHz (988), 12 kHz (0.5), 11.025 kHz (40), and 8 kHz (182) (**O**, CLM-019). A rate tells you the maximum possible bandwidth, not the real one: a 48 kHz file can contain upsampled telephone audio (**D**, CLM-012).

Whisper's paper states that all audio is resampled to 16,000 Hz before features (**O**, CLM-001). Emilia-Pipe, built for 24 kHz TTS, standardizes and then filters (**O**, CLM-024):
- it keeps segments of 3–30 s, DNSMOS P.835 OVRL above 3.0, and language confidence at least 80%;
- on a ~600 h sample, Table 2 reports 598.87 h raw, 340.54 h (56.86%) after processing without filters, and 176.22 h (29.43%) after filtering.

Learned quality scores used as filters inherit their own rate contract; HighRateMOS reports that such predictors can be biased at rates they were not trained on (**O**, CLM-015).

Recent work treats processing as the main variable. Granary (Interspeech 2025) segments, runs two-pass inference, filters hallucinations, and restores punctuation, and the authors report similar performance with approximately 50% less data. Di Bernardo et al. compare 24 denoising × filtering configurations for an in-the-wild TTS corpus and report trade-offs between size, signal quality, and voice preservation (**O**, CLM-026).

```mermaid
flowchart LR
    RAW["raw sources<br/>(many rates, codecs, layouts)"] --> STD["standardize<br/>rate, mono, format, level"]
    STD --> SEG["segment<br/>(VAD, duration)"]
    SEG --> FIL["filter<br/>(language, quality, transcript)"]
    FIL --> OUT["contract-conformant shards"]
    STD -. "manifest rows" .-> MAN["manifest"]
    SEG -. "hours removed" .-> MAN
    FIL -. "hours removed" .-> MAN
```
- Legend: VAD: voice activity detection (Speech Module 07); shards: training files.

**Quantitative Model / Derivation:**

$$
Y_{stage} = \frac{H_{out}}{H_{in}}, \qquad Y_{total} = \prod_{s} Y_s
$$

where:

- $H_{in}$, $H_{out}$ are hours entering and leaving a stage;
- $Y_{stage}$ is that stage's yield and $Y_{total}$ the product over stages.

*Step-by-step with Emilia Table 2* (**O**, CLM-024 for the inputs; arithmetic recomputed in §06).
1. Processing without filters: $340.54/598.87 = 0.5686$.
2. Filtering: $176.22/340.54 = 0.5175$.
3. Total: $0.5686 \times 0.5175 = 0.2943$, matching the reported 29.43%.

**Break cases:**
- a manifest that stores "16 kHz" but not the source rate, so upsampled narrowband audio is indistinguishable;
- a filter threshold tuned on one rate and applied to all;
- reporting raw hours as training hours;
- changing a resampler or meter library between corpus versions without a parity check.

**Worked Example (planning a mixed-rate corpus):**
*Input.* The People's Speech rate table and a 16 kHz target model.

*Steps.*
- Total hours: $17733 + 23503 + 1084 + 8459 + 988 + 0.5 + 40 + 182 = 51{,}989.5$.
- Hours above 16 kHz, which need downsampling: $50{,}779$, i.e. $97.67\%$.
- Hours below 16 kHz, which would need upsampling and stay narrowband: $222.5$, i.e. $0.43\%$.
- Storage at the target contract (16 kHz int16 mono): $51{,}989.5 \times 115.2$ MB $= 5{,}989.2$ GB (**D**, CLM-016).

*Result.* Almost all audio needs one downsampling step with a pinned resampler, and a small slice needs a bandwidth flag. Rate alone does not tell which high-rate files are actually narrowband; LAB D estimates bandwidth per file.

*Interpretation and limits.* Rates come from source files and say nothing about microphones or codecs upstream.

**Knowledge Check:** Two corpus versions have the same hours and the same "16 kHz mono" label, but a model trained on the newer one regresses. Which manifest fields would you diff first?

**Guided Practice:** (a) Emilia-style processing keeps 56.86% of raw hours and filtering keeps 51.75% of those. How many raw hours do you need for 10,000 filtered hours? (b) Write a manifest schema for your own pipeline and fill it for five files from different sources.

**Feedback Contract:**
- *Expected Evidence*: (a) $10000 / (0.5686 \times 0.5175) = 33{,}985$ raw hours, roughly 34k. (b) Each row names source rate, codec, channels, estimated bandwidth, resampler and meter with commit, applied gain, clipped count, and every filter decision.
- *Common Failure*: multiplying percentages that refer to different denominators.
- *Diagnostic Hint*: compute yield per stage from hour counts, never from reported percentages alone.
- *Concept to Revisit*: Manifest; yield.

**Learning Outcome:** Design a pipeline whose contract, per-stage yield, and per-file lineage are recorded well enough to explain a regression.

*(Effort: 35m instruction, 20m practice)*

## 05 Literature & Production Source Map

**REFERENCE / BASELINE**

- [Robust Speech Recognition via Large-Scale Weak Supervision (Whisper)](https://arxiv.org/abs/2212.04356) — Radford et al. (2022). Reading pointer: §2.2, resampling to 16 kHz and input scaling (CLM-001).
- [Recommendation ITU-R BS.1770-5](https://www.itu.int/rec/R-REC-BS.1770) (11/2023). Reading pointers: Annex 1 equations (2)–(7), Table 3 channel weights, Note 1 on the $-0.691$ constant (CLM-020).
- [EBU R 128](https://tech.ebu.ch/publications/r128) V5 (November 2023). Reading pointers: recommends h), k), m) and the revision table (CLM-021).
- Sampling theorem and dither theory: no primary source was opened for this module. Lessons 1.1 and 1.2 present them as derivations (CLM-003, CLM-006).
- Corpus format choices: [Common Voice](https://arxiv.org/abs/1912.06670), [MLS](https://arxiv.org/abs/2012.03411) §3.1, [Libri-Light](https://arxiv.org/abs/1912.07875) (CLM-017); [GigaSpeech](https://arxiv.org/abs/2106.06909) §2.4 and Table 3 (CLM-018); [The People's Speech](https://arxiv.org/abs/2111.09344) Figure 4 (CLM-019).
- [TorchAudio](https://arxiv.org/abs/2110.15018) — Yang et al. (ICASSP 2022), §4 on I/O backends and SoX effects (CLM-009).
- [Emilia](https://arxiv.org/abs/2407.05361) — He et al. (2024), §2.1 standardization, §2.6 filtering, Table 2 yield (CLM-024).

**CURRENT DEFAULT** (the module's recommended baseline, derived from CLM-002, CLM-009, CLM-020, and CLM-025; not a survey of industry adoption): decode to float32 in $[-1, 1)$ with the scale convention written down; resample once, with a pinned library and version, to the model's training rate; record source rate and estimated bandwidth per file; downmix with a declared rule or keep channels separate; measure BS.1770 gated loudness with a pinned meter and limit gain by true peak; never follow a loudness step with a peak division unless peak normalization is the intended contract.

**WORKLOAD-DEPENDENT:** target rate (16 kHz for most ASR, 24 kHz or higher for TTS per CLM-024), loudness target ($-23$ LUFS is a broadcast target, not a speech-ML standard), resampler choice and roll-off, lossless versus lossy storage, per-channel versus downmix, and filter thresholds.

**FRONTIER / NEWER WORK (2025–2026; abstract-level reading; author-reported, not reproduced here)**

- **Rate-aware models instead of resampling.** [MSR-HuBERT](https://arxiv.org/abs/2603.23048) — Huang et al. (Mar 2026): multi-rate downsampling CNN, 16–48 kHz without resampling, reported gains over HuBERT on ASR and full-band reconstruction. [TF-Restormer](https://arxiv.org/abs/2509.21003) — Shin et al. (Sep 2025, ICML 2026 per arXiv comment): decoupled input/output rates for speech restoration (CLM-014). Effect on Lesson 1.3: bandwidth and rate become explicit model inputs; the default "resample to 16 kHz" stays until such models are the ones you serve.
- **Rate mismatch degrades fixed-rate models.** [Imamura et al.](https://arxiv.org/abs/2601.14684) (ICASSP 2026): degradation when the input rate is below the trained rate, mitigated by noisy-kernel resampling; music separation only (CLM-013). [HighRateMOS](https://arxiv.org/abs/2506.21951) — Ren et al. (2025): rate-biased quality scores and a rate embedding (CLM-015). Effect on Lesson 1.6: quality-score filters need a rate field.
- **Pipelines as the experimental variable.** [Granary](https://arxiv.org/abs/2505.13404) — Koluguri et al. (Interspeech 2025); [Evaluation of preprocessing pipelines for in-the-wild TTS datasets](https://arxiv.org/abs/2510.03111) — Di Bernardo et al. (2025); [Amphion v0.2](https://arxiv.org/abs/2501.15442) — Li et al. (2025), which open-sources Emilia-Pipe (CLM-024, CLM-026).

**LEGACY / INSUFFICIENT:** "16 kHz mono" as the whole contract; slicing arrays to change rate; peak normalization labelled as loudness normalization; ungated RMS targets on clips with long silence; copying a dither constant across scale conventions; quoting a resampler without its library version.

**PRODUCTION SOURCE TRACE** (static reading; nothing executed; re-read 2026-11-30)

- `openai/whisper@86098128c0b4f24f0e2aa2994de830614b474227`, `whisper/audio.py`: `SAMPLE_RATE = 16000`, `CHUNK_LENGTH = 30`, `N_SAMPLES = 480000`; `load_audio` → ffmpeg `-f s16le -ac 1 -acodec pcm_s16le -ar sr` → `np.frombuffer(out, np.int16)... / 32768.0` (CLM-002).
- `pytorch/audio@efaadd2ab0a31d871c9bb6b05262e302d07d4fe8`:
  - `src/torchaudio/functional/functional.py::resample` → `_get_sinc_resample_kernel` (gcd, `base_freq = min * rolloff`, `width = ceil(...)`, Hann-squared window) → `_apply_sinc_resample_kernel` (CLM-009).
  - same file, `loudness`: 0.4 s gate, 0.75 overlap, $-70$, $-0.691$, weights `[1.0, 1.0, 1.0, 1.41, 1.41]` (CLM-020, CLM-022).
  - `src/torchaudio/compliance/kaldi.py`: `dither: float = 0.0`, `strided_input + rand_gauss * dither` (CLM-007).
  - `README.md`: maintenance-phase note (CLM-009).
- `bmcfee/resampy@67263d6fc03028d24b69e775a77d12265c7295d9`: `resampy/core.py::resample` (`filter="kaiser_best"`), `resampy/filters.py` docstring parameters (CLM-011).
- `kaldi-asr/kaldi@e02e35f0254bb033fab73d1df99fc34123e31d56`: `src/feat/feature-window.h` (`dither(1.0)`, `preemph_coeff(0.97)`), `src/feat/feature-window.cc::Dither`, `src/feat/wave-reader.cc::WaveData::Read` (int16 values stored unscaled) (CLM-007).
- `csteinmetz1/pyloudnorm@b8d67bfd3ce5deef872f688fcfa491a0ca69fddd`: `meter.py::Meter.integrated_loudness`, `util.py::valid_audio`, `normalize.py::peak/loudness` (CLM-020, CLM-022).
- `open-mmlab/Amphion@26f6883110181f1dbfe95c70a7c7dbaf4de5f42a`: `preprocessors/Emilia/main.py::standardization` (CLM-024, CLM-025).
- `FFmpeg/FFmpeg@f45a79f62997ee2ee23611a121ec67325e8a7395` (read 2026-12-01):
  - `libswresample/options.c`: engine `swr`, `filter_type` Kaiser, `kaiser_beta` 9, `filter_size` 32, `phase_shift` 10, `cutoff` 0, `dither_method` 0, `rematrix_maxval` 0 (CLM-030).
  - `libswresample/resample.c::resample_init`: `double cutoff = cutoff0? cutoff0 : 0.97;`, `factor`, `filter_length` (CLM-030, CLM-031).
  - `libswresample/rematrix.c::swr_build_matrix2` (`M_SQRT1_2` stereo-to-centre) and `auto_matrix` (normalize by `maxval`, 1.0 for s16 output) (CLM-030, CLM-031).
  - `libswresample/swresample.c`: dither applied only `if(s->dither.method)` (CLM-030).
- `librosa/librosa@955781026f49db10587292bc213653e919c97f63`, `librosa/core/audio.py::load` and `::resample`: `res_type: str = "soxr_hq"` (CLM-030).
- Scope: these are reference implementations and their defaults, not standards. Other runtimes reimplement them and must be checked separately.

### LAYER 2: ENGINEERING PRACTICE LAYER

## 06 Engineering Labs

All labs follow `PREDICT → BUILD → MEASURE → EXPLAIN → BREAK → IMPROVE → FALSIFY`. All run on CPU.

### LAB A — Alias and Resampler Parity

- **Objective:** measure aliasing from naive decimation and the transition-band differences between torchaudio, resampy, and ffmpeg resampling.
- **Pre-Registered Hypothesis:** slicing without a low-pass puts tones at the frequencies $f_a$ predicts; torchaudio keeps more of the 7.3–7.9 kHz band than resampy `kaiser_best` when converting 44.1 → 16 kHz (CLM-012).
- **Independent Variables:** resampler (slice, torchaudio defaults, torchaudio `sinc_interp_kaiser`, resampy `kaiser_best`/`kaiser_fast`, ffmpeg default), source rate (22.05, 44.1, 48 kHz), test signal (tones, log sweep, speech).
- **Dependent Variables:** alias peak locations and levels, measured pass-band edge and stop-band attenuation, max absolute sample difference between resamplers on speech, run time per audio second, library versions.
- **Break & Falsify:** generate a 30 kHz tone at 96 kHz and pick the nearest sample for each 44.1 kHz instant, with no filter (the ratio 320:147 has no exact slice, so jitter lines appear too); resample twice (48 → 44.1 → 16, and 48 → 16 → 44.1 → 16) and compare each with once; upsample 8 kHz speech to 16 kHz and show the empty band. Check ffmpeg's measured edge against the 7,760 Hz read from its source (CLM-031), and confirm that `-ac 1` on a stereo clip with $L = 1$ kHz tone, $R = 0$ gives the tone at half amplitude ($-6.02$ dB).
- **Alignment:** Lessons 1.1 and 1.3.
- **Effort Estimate:** 3h.

### LAB B — Quantization, Dither, and Feature-Dither Parity

- **Objective:** measure SQNR against the formula and test whether dither constants port between Kaldi and torchaudio scale conventions.
- **Pre-Registered Hypothesis:** measured SQNR for a full-scale sine is within 0.5 dB of $1.76 + 6.02N$ for $N \in \{8, 12, 16\}$; Kaldi-compliant fbank features with dither on versus off differ mainly in near-silent frames (**H**, CLM-029).
- **Independent Variables:** bit depth, dither type (none, RPDF, TPDF), signal level ($0$ to $-90$ dBFS), feature dither constant (0, $1/32768$, 1.0) with float input, fixed random seed.
- **Dependent Variables:** SQNR, error spectrum flatness, feature L2 difference binned by frame RMS, count of frames hitting the energy floor.
- **Break & Falsify:** pass int16-scale and float-scale arrays to the same extractor with `dither=1.0`; requantize a $-80$ dBFS sine without dither.
- **Alignment:** Lesson 1.2.
- **Effort Estimate:** 3h.

### LAB C — Loudness Meter Parity and Normalization Safety

- **Objective:** reproduce gated loudness by hand on synthetic block values, compare pyloudnorm and torchaudio on real clips, and build a normalization step that never clips silently.
- **Pre-Registered Hypothesis:** the two meters agree within 0.1 LU on clips longer than 3 s at 48 kHz; ungated RMS targets differ from gated LUFS by more than 3 dB on clips that are more than half silence; gain changes within $\pm6$ dB affect ASR WER less than 1% clipping does (**H**, CLM-028).
- **Independent Variables:** meter library, sample rate (16, 48 kHz), clip duration (0.3–60 s), silence fraction, target ($-23$, $-20$ LUFS), limiter on/off.
- **Dependent Variables:** integrated LUFS per meter, error versus the hand calculation, sample and estimated true peak after gain, clipped-sample count, paired WER for the gain sweep on a small pretrained ASR model.
- **Break & Falsify:** feed a 300 ms clip and an int16 array to pyloudnorm; apply Emilia-style gain plus peak division to two copies of a clip 9 dB apart and confirm identical output (CLM-025).
- **Alignment:** Lesson 1.5.
- **Effort Estimate:** 2.5h.

### LAB D — Ingestion Contract Guard and Release

- **Objective:** build an ingestion guard that detects rate, scale, channel, bandwidth, codec, and level faults from array statistics, and measure what each fault costs a pretrained ASR model.
- **Pre-Registered Hypothesis:** each injected fault is detected by at least one guard statistic with no false alarms on 100 clean clips; upsampled narrowband audio has higher WER than native 16 kHz audio, and 4 kHz low-passing of native audio reproduces most of the gap (**H**, CLM-027).
- **Independent Variables:** injected fault (wrong declared rate, missing /32768, interleaved stereo, antiphase downmix, 8 kHz upsampled, MP3 round trip, +12 dB gain with clipping), source corpus slice.
- **Dependent Variables:** guard statistics (duration ratio against metadata, peak, RMS, clipped fraction, channel count, estimated bandwidth from the spectrum, LUFS), detection and false-alarm rate, paired per-utterance WER with bootstrap intervals.
- **Break & Falsify:** mix sources at the People's Speech rate proportions; change the resampler library version between two "identical" builds and see whether the guard notices.
- **Alignment:** Lessons 1.4 and 1.6; Incident 01.1.
- **Effort Estimate:** 3.5h.

**Runnable arithmetic check (CPU, synthetic; not a quality experiment):**
```python
import math

L10 = math.log10

# Lesson 1.1: aliasing and rate mismatch
alias = lambda f, fs: abs(f - round(f / fs) * fs)
assert alias(5000, 8000) == 3000
assert alias(30000, 44100) == 14100
assert alias(7000, 8000) == 1000 and alias(12000, 16000) == 4000 and alias(9000, 16000) == 7000
assert math.isclose(44100 / 16000, 2.75625)
assert round(16000 / 44100, 4) == 0.3628
assert round(200 * 16000 / 44100, 2) == 72.56

# Lesson 1.2: SQNR, LSB, dither
sqnr = lambda n: 10 * L10(1.5) + 20 * n * L10(2)
assert round(sqnr(16), 2) == 98.09 and round(sqnr(24), 2) == 146.26 and round(sqnr(8), 2) == 49.93
assert round(20 * L10(2 ** -15), 2) == -90.31
floor16 = 20 * L10(2 ** -15 / math.sqrt(12))
floor8 = 20 * L10(2 ** -7 / math.sqrt(12))
floor12 = 20 * L10(2 ** -11 / math.sqrt(12))
assert round(floor16, 2) == -101.10 and round(-30 - floor16, 2) == 71.10
assert round(floor8, 2) == -52.94 and round(-30 - floor8, 2) == 22.94
assert round(floor12, 2) == -77.02 and round(-30 - floor12, 2) == 47.02
q = 2 ** -15
assert all(round(0.3 * q * math.sin(2 * math.pi * k / 37) / q) == 0 for k in range(37))
assert math.isclose((q * q / 12 + q * q / 6) / (q * q / 12), 3.0)
assert round(10 * L10(3), 2) == 4.77
assert round(20 * L10(32768), 2) == 90.31
assert round(1 / 32768, 7) == 3.05e-05

# Lesson 1.3: resampler arithmetic (torchaudio defaults W=6, rolloff=0.99)
def ta_kernel(fin, fout, W=6, rho=0.99):
    g = math.gcd(fin, fout)
    o, n = fin // g, fout // g
    w = math.ceil(W * o / (rho * min(o, n)))
    return g, o, n, w, 2 * w + o, rho * min(fin, fout) / 2
assert ta_kernel(44100, 16000)[:5] == (100, 441, 160, 17, 475)
assert math.isclose(ta_kernel(44100, 16000)[5], 7920.0)
assert ta_kernel(48000, 16000)[:5] == (16000, 3, 1, 19, 41)
assert ta_kernel(22050, 16000)[:5] == (50, 441, 320, 9, 459)
assert ta_kernel(32000, 16000)[:5] == (16000, 2, 1, 13, 28)
assert ta_kernel(16000, 8000)[3:5] == (13, 28) and math.isclose(ta_kernel(16000, 8000)[5], 3960.0)
assert round(0.917347 * 8000) == 7339
# ffmpeg swr defaults (CLM-030), arithmetic derived from resample_init (CLM-031)
def swr(fin, fout, S=32, c=0.97):
    phi = min(fout * c / fin, 1.0)
    return phi, math.ceil(S / phi), c * min(fin, fout) / 2
assert [round(swr(f, 16000)[0], 4) for f in (44100, 48000, 22050)] == [0.3519, 0.3233, 0.7039]
assert [swr(f, 16000)[1] for f in (44100, 48000, 22050)] == [91, 99, 46]
assert math.isclose(swr(44100, 16000)[2], 7760.0)
assert round(9 / 0.1102 + 8.7) == 90

# Lesson 1.4: data rate and storage
assert 16000 * 16 * 1 == 256000 and 44100 * 16 * 2 == 1411200
assert math.isclose(1411200 / 256000, 5.5125)
assert math.isclose(3600 * 16000 * 2 / 1e6, 115.2)
assert 30 * 16000 * 2 == 960000
assert math.isclose(10000 * 3600 * 16000 * 2 / 1e9, 1152.0)
assert 44100 * 16 * 2 * 30 // 8 == 5292000
assert round(20 * L10(0.5), 2) == -6.02
# swr stereo->mono: sqrt(1/2) per channel, row sum > maxval 1.0 for s16, renormalized to 0.5
m = [math.sqrt(0.5)] * 2
m = [v / max(1.0, sum(m)) for v in m]
assert all(math.isclose(v, 0.5) for v in m) and round(sum([math.sqrt(0.5)] * 2), 3) == 1.414
assert 8000 * 8 == 64000 and math.isclose(3600 * 64000 / 8 / 1e6, 28.8)

# Lesson 1.5: loudness
assert round(10 * L10(0.5), 2) == -3.01
assert 0.4 * 16000 == 6400 and 0.1 * 16000 == 1600 and 0.4 * 48000 == 19200 and 0.1 * 48000 == 4800
assert (10000 - 400) // 100 + 1 == 97
def gated(blocks):
    kept = [l for l in blocks if l > -70]
    rel = 10 * L10(sum(10 ** (l / 10) for l in kept) / len(kept)) - 10
    kept2 = [l for l in kept if l > rel]
    return rel + 10, rel, 10 * L10(sum(10 ** (l / 10) for l in kept2) / len(kept2))
blocks = [-20] * 30 + [-35] * 20 + [-80] * 47
abs_l, rel, integ = gated(blocks)
assert len(blocks) == 97 and round(abs_l, 2) == -22.13 and round(rel, 2) == -32.13 and round(integ, 2) == -20.00
assert round(10 * L10(sum(10 ** (l / 10) for l in blocks) / 97), 2) == -25.01
abs_b, rel_b, integ_b = gated([-20] * 30 + [-29] * 20 + [-80] * 47)
assert round(abs_b, 2) == -21.87 and round(rel_b, 2) == -31.87 and round(integ_b, 2) == -21.87
assert round(10 ** (-3 / 20), 4) == 0.7079 and round(10 ** (3 / 20), 4) == 1.4125
assert round(10 ** (8.4 / 20), 3) == 2.630 and math.isclose(-6 + 8.4, 2.4)
x = [0.1, -0.4, 0.25, 0.05]
for g in (0.5, 1.4125, 3.0):
    y = [g * v for v in x]
    m = max(abs(v) for v in y)
    assert all(math.isclose(a / m, b / 0.4) for a, b in zip(y, x))

# Lesson 1.6: pipeline yield and corpus planning
assert round(340.54 / 598.87, 4) == 0.5686 and round(176.22 / 340.54, 4) == 0.5175
assert round(176.22 / 598.87, 4) == 0.2943
assert round(10000 / (0.5686 * 0.5175)) == 33985
hours = [17733, 23503, 1084, 8459, 988, 0.5, 40, 182]
assert sum(hours) == 51989.5
assert sum(hours[:4]) == 50779 and round(sum(hours[:4]) / sum(hours) * 100, 2) == 97.67
assert sum(hours[5:]) == 222.5 and round(sum(hours[5:]) / sum(hours) * 100, 2) == 0.43
assert round(sum(hours) * 115.2 / 1000, 1) == 5989.2
print("all arithmetic checks passed")
```

## 07 Break / Incident Scenarios

### Incident 01.1 — Call-Center WER Jumps After an Ingestion Rewrite

**Incident Symptoms:**
A team replaces a shell-script ingestion step with a Python service. The ASR model, decoder, and evaluation set are unchanged. Weekly WER on call-center audio rises from 11% to 18%; browser-captured audio is unchanged. Average clip duration in the dashboard is unchanged. No errors are logged. The new service uses a different resampling library and a loudness normalizer at $-23$ LUFS followed by a "safety" peak normalization.

**Diagnostic Protocol (Task):**
1. **Form Competing Hypotheses:** stereo calls now averaged instead of split per channel; narrowband 8 kHz audio resampled differently or relabelled; resampler transition band changed; int16/float scale or dither constant changed; loudness gain clipping on quiet calls; peak division undoing the loudness target; a new lossy transcode; a real traffic shift.
2. **Identify Missing Evidence:** per-file source rate, codec, channel count, estimated bandwidth, duration against metadata, peak, RMS, clipped fraction, measured LUFS and applied gain, resampler library and version, for old and new paths on the same files.
3. **Design Discriminating Measurements:** replay 100 identical call files through both paths and diff the waveforms; then swap one stage at a time (channels, resampler, level). A traffic shift predicts identical waveforms for identical files.
4. **Rank Explanations:** the earliest stage where waveforms diverge is the primary suspect. Unchanged average duration rules out interleaving but not downmix. A WER rise only on calls points at channel handling or narrowband treatment before the shared level step.
5. **Intervene:** restore per-channel processing or the declared downmix, pin the resampler, remove the peak division or document peak normalization as the contract, and add true-peak limiting.
6. **Remeasure:** paired WER by source on the same weekly sample with intervals, plus the LAB D guard statistics in production telemetry.

### LAYER 3: MASTERY / ASSESSMENT LAYER

## 08 Mastery Assessment

### Enterprise Transfer Problem — One Ingestion Service for ASR and TTS Data

A company ingests 8 kHz stereo call recordings, 48 kHz browser captures, and 44.1 kHz podcast archives. The same service must feed a 16 kHz ASR model in production and build a 24 kHz TTS training corpus.

**Required Deliverables:**
1. a waveform contract for each consumer (rate, bandwidth flag, format and scale, channels and downmix, level convention and meter, resampler with version);
2. hand calculations for one file of each source: alias risk, resampler ratio, taps and edge, data rate and storage, and the loudness gain with its peak after gain;
3. LAB A and LAB B evidence: resampler edge measurements and a dither-scale decision with parity results;
4. LAB C evidence: meter agreement and a normalization step that is shown not to clip or undo itself;
5. the LAB D guard with detection and false-alarm rates, and paired WER for the bandwidth hypothesis;
6. a manifest schema with per-stage yield for the TTS corpus;
7. a pinned source trace for every library in the path, with `TODO_VERIFY` items listed and handled by measurement;
8. a diagnosis of Incident 01.1 that names the earliest divergent stage.

## 09 Required Evidence & Rubric

### Required Artifact: Waveform Contract Sheet and Ingestion Report

Submit both contracts, the hand calculations, LAB A–D tables, the guard's detection matrix, the manifest with yields, the source trace, and the Incident 01.1 diagnosis.

### Rubric Dimensions

- **Mechanism:** *Insufficient* says "load and resample." *Competent* names every stage and its parameters. *Strong* predicts each stage's effect on band, noise, level, and layout before measuring.
- **Mathematics:** *Insufficient* quotes formulas. *Competent* computes alias frequencies, SQNR, resampler cost, data rate, and gated loudness with stated assumptions. *Strong* checks each prediction against measurement and explains the residual.
- **Implementation:** *Insufficient* relies on library defaults. *Competent* pins versions and defaults. *Strong* demonstrates parity or explains measured differences between libraries.
- **Diagnosis:** *Insufficient* inspects shapes. *Competent* diffs waveforms between paths. *Strong* localizes the first divergent stage and adds a guard statistic for it.
- **Evidence discipline:** *Insufficient* mixes paper numbers with its own. *Competent* scopes paper numbers. *Strong* marks unverified defaults as `TODO_VERIFY` and replaces them with measurement.

## 10 Capability Traceability Matrix

| Capability | Taught | Practiced | Assessed | Evidence (artifact reviewers open) |
|---|---|---|---|---|
| Sampling, aliasing, rate declaration | 1.1 | 1.1 Guided Practice; LAB A | Deliverable 2; Incident 01.1 step 2 | LAB A alias-peak table against predicted $f_a$ |
| Quantization and dither | 1.2 | 1.2 Guided Practice; LAB B | Deliverables 1, 3 | LAB B SQNR table and dither-scale parity by RMS bin |
| Resampling and bandwidth | 1.3 | 1.3 Guided Practice; LAB A, LAB D | Deliverables 2, 3, 5; Incident 01.1 steps 3–4 | Measured edges per resampler with versions; bandwidth WER pair |
| Formats, channels, codecs | 1.4 | 1.4 Guided Practice; LAB D | Deliverables 1, 2, 5; Incident 01.1 step 4 | Guard detection matrix for interleave, downmix, transcode faults |
| Loudness and normalization | 1.5 | 1.5 Guided Practice; LAB C | Deliverables 2, 4; Incident 01.1 step 5 | Meter agreement table, gain/peak/clip log |
| Data pipeline and manifest | 1.6 | 1.6 Guided Practice; LAB D | Deliverables 6, 7, 8 | Manifest with per-stage yield and pinned source trace |

## 11 Exit Criteria & Module Wrap-Up

### Exit Criteria

A learner passes when they can predict alias frequencies and rate-mismatch distortion, compute quantization noise and convert dither constants between scale conventions, predict and measure a resampler's ratio, cost, and edge, translate a container into an exact array, measure gated loudness by hand and with a pinned meter without clipping or undoing the target, and build an ingestion guard that localizes Incident 01.1.

### Module Wrap-Up (Final Mental Model Reconstruction)

A waveform is the output of a chain of decisions, not a fact about a recording. Write down the contract, pin every library that implements it, check content, scale, and layout separately, and measure before trusting a default. Speech Module 02 starts from the contract this module produces.

### Cost & Telemetry Hook

- [Lesson 22.1](../../advanced-ai-engineering/22-ai-economics/README.md): cost per audio hour includes decode, resample, and storage (115.2 MB per hour at 16 kHz int16 mono), not only model time.
- [Lesson 23.1](../../advanced-ai-engineering/23-observability-reliability/README.md): emit source rate, channel count, duration ratio against metadata, peak, clipped fraction, estimated bandwidth, LUFS, and resampler version per request, so Incident 01.1 is visible from telemetry.

## 12 Competency Targets

```yaml
competency:
  sfia: 4
  bloom: Apply -> Analyze
  solo: Relational
  dreyfus: Advanced Beginner -> Competent
```
