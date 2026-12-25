import pytest

import accountant as acc


@pytest.mark.parametrize("name,hw,expected", [
    ("llava15", (1080, 1920), 576),
    ("llava_next", (1080, 1920), 1948),
    ("qwen2vl_class_default", (1080, 1920), 1222),
    ("qwen2vl_checkpoint", (1080, 1920), 2691),
    ("blip2", (1080, 1920), 32),
    ("llava_next", (1000, 1000), 2928),
    ("llava_next", (400, 1200), 2328),
    ("llava_next", (1200, 400), 2376),
    ("qwen2vl_class_default", (400, 1200), 602),
    ("qwen2vl_class_default", (1200, 400), 602),
])
def test_lesson_reference_counts(configs, name, hw, expected):
    got = acc.account(*hw, configs[name])["positions"]
    assert got == expected, (f"HINT: {name} {hw}: what exact height and width reach the encoder, and what "
                             "happens to features between encoder and decoder? (Lesson 21.2)")


@pytest.mark.parametrize("positions_at,expected", [(200704, 252), (401408, 480)])
def test_small_pixel_bounds(configs, positions_at, expected):
    cfg = {**configs["qwen2vl_checkpoint"], "max_pixels": positions_at}
    assert acc.account(1080, 1920, cfg)["positions"] == expected, "HINT: see the Lesson 21.6 table."


def test_contract_fields_are_read_from_config(configs):
    cfg = {**configs["llava15"], "strategy": "full"}
    assert acc.account(500, 500, cfg)["positions"] == 577, "HINT: which strategy drops the class token?"
    cfg = {**configs["llava15"], "crop": 448}
    assert acc.account(500, 500, cfg)["positions"] == 1024, "HINT: the crop size is part of the contract."
    assert acc.account(9, 9, {**configs["blip2"], "num_query_tokens": 64})["positions"] == 64, \
        "HINT: the query count comes from the config."


def test_llava_next_breakdown_parts(configs):
    b = acc.llava_next_breakdown(1080, 1920, configs["llava_next"])
    assert (tuple(b["grid"]), b["crops"]) == ((672, 672), 5), "HINT: base image plus 2x2 tiles."
    assert (b["unpadded"], b["newlines"], b["base"]) == (1344, 28, 577), \
        "HINT: 16:9 content in a square grid leaves padding rows that are removed."
    assert b["encoder_patches"] == 5 * 576, "HINT: the encoder sees every crop, padded or not."


def test_crop_counts_for_tile_padding_example(configs):
    got = [acc.llava_next_breakdown(h, w, configs["llava_next"])["crops"]
           for h, w in ((1080, 1920), (400, 1200), (336, 336))]
    assert got == [5, 4, 3], "HINT: Lesson 21.3, worked example 2."


def test_qwen_resize_properties(configs, inputs):
    for name in ("qwen2vl_class_default", "qwen2vl_checkpoint"):
        cfg = configs[name]
        for h, w in inputs["image_sizes_hw"]:
            r = acc.smart_resize(h, w, 28, cfg["min_pixels"], cfg["max_pixels"])
            assert r[0] % 28 == 0 and r[1] % 28 == 0, "HINT: sides are multiples of patch x merge."
            assert cfg["min_pixels"] <= r[0] * r[1] <= cfg["max_pixels"], \
                f"HINT: area out of bounds for {(h, w)}; check both bounds after rounding."


def test_aspect_ratio_guard(configs):
    cfg = configs["qwen2vl_checkpoint"]
    for h, w in ((10, 1990), (10, 2000), (2000, 10)):
        assert acc.account(h, w, cfg)["positions"] > 0, "HINT: 199:1 and exactly 200:1 are accepted."
    for h, w in ((10, 2010), (2010, 10)):
        with pytest.raises(ValueError):
            acc.account(h, w, cfg)


def test_one_pixel_high_image(configs):
    cfg = configs["qwen2vl_checkpoint"]
    h, w = acc.smart_resize(1, 100, 28, cfg["min_pixels"], cfg["max_pixels"])
    assert h >= 28 and w >= 28, "HINT: rounding can give a zero side; which bound repairs it?"


@pytest.mark.parametrize("seconds,real", [(5, 250), (25, 1250), (30, 1500), (31, 1500), (0, 0)])
def test_whisper_contract(seconds, real):
    r = acc.whisper_frontend(seconds)
    assert (r["mel_frames"], r["encoder_positions"], r["samples"]) == (3000, 1500, 480_000), \
        "HINT: the encoder runs on the padded 30 s window."
    assert r["real_positions"] == real, "HINT: 20 ms of audio per encoder position."
    assert r["eta"] == pytest.approx(real / 1500), "HINT: useful over allocated."


def test_long_clip_is_truncated_not_lengthened():
    r = acc.whisper_frontend(31)
    assert (r["dropped_s"], r["chunks"]) == (pytest.approx(1.0), 2), "HINT: what happens to second 31?"


@pytest.mark.parametrize("n,mib", [(576, 72.0), (1948, 243.5), (1222, 152.75), (2691, 336.375), (32, 4.0)])
def test_kv_bytes(inputs, n, mib):
    assert acc.logical_kv_bytes(n, inputs["decoder"]) == mib * 2**20, "HINT: 128 KiB per position here."


def test_kv_bytes_follow_the_decoder():
    d = {"layers": 2, "kv_heads": 3, "head_dim": 5, "elem_bytes": 7}
    assert acc.logical_kv_bytes(11, d) == 11 * 420, "HINT: every factor of the formula matters."
