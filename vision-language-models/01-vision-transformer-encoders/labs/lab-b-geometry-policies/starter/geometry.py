"""Geometry arithmetic (Lesson 1.2): what crop, pad and squash keep, shrink and distort.

You write the bodies. `h`, `w` are the source height and width, `size` the square encoder side S, all in pixels.
policy is "crop", "pad" or "squash". Any other value raises ValueError in `scales`.
Boxes are (top, bottom, left, right) as floats. Do not round: rounding is the library's business.
"""
from __future__ import annotations


def scales(h, w, size, policy):
    """(vertical, horizontal) scale factor: encoder pixels per source pixel."""
    raise NotImplementedError("HINT: Lesson 1.2. Two policies use one factor for both axes. One does not.")


def kept_fraction(h, w, policy):
    """Share of the long side that reaches the encoder."""
    raise NotImplementedError("HINT: only one policy removes source pixels. S cancels.")


def kept_box(h, w, policy):
    """The SOURCE region that reaches the encoder."""
    raise NotImplementedError("HINT: the crop keeps a centred square. How long is its side in source pixels?")


def content_box(h, w, size, policy):
    """The ENCODER region that holds image content. The rest is fill colour."""
    raise NotImplementedError("HINT: only one policy adds a border. The content is centred.")


def to_encoder(y, x, h, w, size, policy):
    """Where the source point (y, x) lands, in encoder pixels. Outside [0, size] means it was cut away."""
    raise NotImplementedError("HINT: subtract the start of the kept box, scale, add the start of the content box.")


def glyph_in_patches(glyph, h, w, size, patch, policy):
    """HEIGHT of a glyph after geometry, in patches. `glyph` is its height in source pixels."""
    raise NotImplementedError("HINT: under squash, which of the two factors acts on a height?")


def distortion(h, w, policy):
    """Larger scale factor divided by the smaller one. 1.0 means shapes keep their proportions."""
    raise NotImplementedError("HINT: you already have both factors.")


def alias_period(period, factor):
    """Period, in OUTPUT pixels, of the pattern you see after downsampling WITHOUT a filter.

    `period`: period of a stripe pattern in source pixels. `factor`: source pixels per output pixel.
    Return float("inf") when the stripes turn into a flat tone.
    """
    raise NotImplementedError("HINT: count stripe cycles per output pixel. Whole cycles between two samples are invisible.")
