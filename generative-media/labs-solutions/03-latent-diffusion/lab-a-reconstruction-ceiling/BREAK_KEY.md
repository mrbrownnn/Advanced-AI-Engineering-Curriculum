# LAB A — Instructor / BREAK Key

Open only after submitting the lab report. All numbers are from the toy autoencoder.

## Planted bug

`starter/bugged_codec.py` fits a new scale factor on **every** `encode` call and `decode` uses the
latest one. The rule it copies (`scale_by_std`) sets the constant once, on the first batch, and
then stores it. The constant belongs to the VAE, not to a request.

Why it hides: encode followed at once by decode multiplies and divides by the same number, so the
round trip is perfect. The latent standard deviation is always exactly 1, which looks healthy. It is
in fact the clue: with one stored constant, single images do not all have a standard deviation of 1.

Eight single-image requests, two per content type (seed 31):

| | Values |
|---|---|
| scale factor held after each encode | 0.1787, 0.2072, 0.2859, 0.2064, 0.2006, 0.1665, 0.2379, 0.2106 |
| PSNR, decoded right after its own encode (dB) | 30.3, 29.9, 22.3, 23.0, 27.7, 25.6, 24.8, 24.5 |
| PSNR, decoded after all eight encodes (dB) | 23.8, 29.9, 18.5, 23.0, 26.8, 19.7, 23.0, 24.5 |

The damage grows with the distance between the two factors. Even without other requests, the
denoiser receives latents in a different unit for every image. Fix: fit only when no factor is
stored yet, or load the constant with the weights.

## Ceiling (medians over 12 images, `--need-db 26`)

| Content, side | Full dB | Crop dB | Best latent, crop dB | Diagnosis |
|---|---|---|---|---|
| photo, 64 | 29.3 | 30.8 | 35.6 | 11 ok, 1 encoder loss |
| text, 64 | 21.7 | 14.2 | 14.7 | 12 decoder range suspected |
| face, 64 | 26.1 | 19.7 | 20.8 | 12 decoder range suspected |
| texture, 64 | 24.7 | 17.8 | 18.4 | 12 decoder range suspected |
| photo, 128 | 35.6 | 37.5 | 43.2 | 12 ok |
| text, 128 | 22.9 | 14.6 | 15.1 | 12 decoder range suspected |
| face, 128 | 29.1 | 21.4 | 22.0 | 12 decoder range suspected |
| texture, 128 | 26.1 | 18.1 | 18.3 | 12 decoder range suspected |

**Hypothesis: the first half held in this toy.** Error concentrates in text, faces, and texture.
This is partly expected from the size alone: 48 pixel values share one latent number, and random
glyphs cannot be compressed that far. The second half (a later generation defect is already in the
round trip) was not tested.

- Control: for targets that are decoded latents, the search raises the crop from 14.1 to 35.6 dB
  (worst image 32.3). So the search works, and its failure on text points to the decoder. It is still a
  local search. Its result is a lower bound on the best reachable PSNR.
- The best latents for text and texture have a standard deviation of about 11 against 5 for encoded
  ones. The search goes far outside the encoded latents a denoiser is trained on, and still fails.
- Full-image PSNR hides the most for text: 7.5 dB at side 64.
- Twice the resolution gives text only 0.4 dB. The strokes are 2 pixels wide but still much smaller
  than an 8-pixel latent cell, and the toy saw only side 64 in training. Do not carry this over to a
  real VAE: measure it there.
- The diagnosis depends on `--need-db`. A learner who picks 15 gets other counts, and that is fine
  if the threshold was committed first.

## Contract breaks (24 images at side 64; original mean level 0.51, contrast 0.20)

| Case | dB | Mean level | Contrast | Seen as |
|---|---|---|---|---|
| contract respected | 25.1 | 0.51 | 0.18 | normal |
| scale factor not undone before decoding | 8.8 | 0.20 | 0.09 | dark and flat |
| undone twice | 7.0 | 0.90 | 0.26 | blown out |
| family_b's factor (0.130 for 0.175) | 16.6 | 0.63 | 0.24 | too bright, too contrasty |
| family_b's decoder | 9.9 | 0.51 | 0.31 | garbage with a normal mean level |

Whether an error is dark or bright depends on the decoder. Contrast is the safer clue.

Tiles at side 128: root-mean-square difference to the full decode, near a tile start / elsewhere.

| Tile, overlap | Near | Elsewhere | Decode ms (one CPU run) |
|---|---|---|---|
| 8, 0 | 0.070 | 0.020 | 9.9 |
| 8, 2 | 0.010 | 0.011 | 22.5 |
| 8, 4 | 0.007 | 0.007 | 22.1 |
| 4, 0 | 0.078 | 0.040 | 16.4 |
| 4, 2 | 0.018 | 0.026 | 54.2 |

The full decode took 7.2 ms. A tile of 8 cuts the largest activation by 4. Overlap removes the seam
and costs extra decoding. Small tiles stay wrong even away from the seams, because each tile lacks
context.

fp16: no overflow up to a gain of 10,000. At 30,000 the check names layer 3, yet the image is unchanged:
only negative values overflowed, and the ReLU turns minus infinity into 0. At 100,000, 75% of the output
values are not finite, all 24 images are hit, and the picture is mostly black, while fp32 is unchanged.
The gain is chosen, so this shows the mechanism and not the size at which a real VAE overflows.
