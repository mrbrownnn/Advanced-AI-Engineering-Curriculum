# LAB A — VAE Reconstruction Ceiling

**Hardware**: CPU
**Effort**: 1.5h

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lessons GM3.1-GM3.2, Incident GM3.1).

## Situation

Users complain about garbled small text. Before anyone retrains the denoiser, you must find out
what the autoencoder alone loses. You will measure the round trip by content type, search for a
better latent to tell encoder loss from a decoder limit, and then break the autoencoder contract
one part at a time.

The autoencoder is a **toy**: f = 8 and c = 4 like Stable Diffusion v1, but tiny, trained with
mean squared error only, on synthetic 64x64 images. Your PSNR values describe this toy. The
method is what transfers.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/latent.py`: latent shapes, the element ratio, attention memory, and the scale factor
   in both directions.
2. `starter/measure.py`: PSNR with a crop box, the latent search, the diagnosis rule, tiled
   decoding with blending, and the fp16 overflow check.

Provided, read it: `toy_vae.py` has the autoencoder and the four content types (photo, text,
face, texture), each with the box of the region that matters. `fixtures/` holds the weights of
two model families. You do not need to retrain them; `fixtures/make_vae.py` did it in 66 seconds
on one CPU thread and stops itself after 120.

Two choices in the toy to keep in mind. All four content types had an equal share of the
training images, so rarity in the training set does not explain a difference. The unit of the
raw latent was set so that its standard deviation is close to the values that the SD v1 and SDXL
scale factors imply.

## BREAK

1. Run `run_contract_breaks.py`. Match each broken contract to what a user would see: too dark,
   too contrasty, garbage, seams, or black.
2. Planted bug: `starter/bugged_codec.py` is the codec of an image service. Its round trip is
   as good as the autoencoder's, and its latents always have unit standard deviation. Users still
   report wrong brightness and contrast on some images, mostly under load. Find the cause by
   measuring: feed it more than one request and log what it holds. Fix it in place.
   `tests/test_break.py` stays red until you do.

## Coverage of the spec

| §06 item | Here | Left for a real checkpoint |
|---|---|---|
| Content type | four synthetic types with crops | real text, faces, textures, photos |
| Resolution 512 and 1024 | sides 64 and 128; the same scene drawn twice as large | 512 and 1024 |
| fp32 and fp16 | fp16 overflow provoked by a chosen gain | does your VAE overflow, and at which size? |
| Full and tiled decoding | yes | seams and memory at 1024 and above |
| PSNR, full and crop | yes | the same |
| Perceptual metric (LPIPS) | not covered | yes |
| Decode time, peak memory | real time of the toy; largest activation by arithmetic | device time and measured peak memory |
| Another family's VAE | second toy family | for example SD v1 and SDXL |
| Latent optimization | yes, with a control | the worst real crop |
| "A defect seen in later labs is already in the round trip" | not covered, there is no generation here | round-trip images that resemble your failed generations |

## Run

```bash
cd 03-latent-diffusion/labs/lab-a-reconstruction-ceiling
python -m pytest tests -q
python experiments/run_ceiling.py              # about 25 s
python experiments/run_contract_breaks.py      # a few seconds
```

Needs CPU `torch`. Results go to `results/<stamp>-*/`.

## Submit

`report.md`, your `starter/` with the repaired codec, and the `results/` directories you cite.
