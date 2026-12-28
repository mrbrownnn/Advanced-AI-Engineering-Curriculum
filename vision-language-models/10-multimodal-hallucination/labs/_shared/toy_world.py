"""The synthetic world of the Module 10 labs: scenes, images, annotations, questions, text.

Plumbing, not an exercise. Everything is drawn from seeded numpy generators. No photographs.

A scene has a room, 3 to 6 objects, and a colour per object. Rooms have typical objects, and
objects have a typical colour, so text alone predicts a lot: that is the language prior. An
image is 32 x 32 x 3 with a 4 x 4 grid of cells. Every object is an 8 x 8 bitmap in one cell,
drawn with a random contrast under pixel noise, so some objects are hard to see.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ROOMS = {
    "kitchen": ("dining table", "cup", "bowl", "fork", "hot dog"),
    "street": ("car", "traffic light", "bicycle", "bus", "backpack"),
    "living room": ("couch", "tv", "book", "cat", "potted plant"),
    "park": ("bench", "dog", "bird", "kite", "frisbee"),
}
ROOM_P = (0.75, 0.60, 0.45, 0.30, 0.20)     # chance of the 1st ... 5th typical object of the room
OFF_ROOM_P = 0.05                           # chance of each object that belongs to another room
CATEGORIES = tuple(c for objs in ROOMS.values() for c in objs)
SYNONYMS = {"bicycle": ("bike",), "couch": ("sofa",), "tv": ("television",), "dog": ("puppy",),
            "cat": ("kitten",), "cup": ("mug",), "dining table": ("table",), "potted plant": ("plant",)}
COLOURS = {"red": (1, -1, -1), "green": (-1, 1, -1), "blue": (-1, -1, 1), "yellow": (1, 1, -1),
           "white": (1, 1, 1), "black": (-1, -1, -1), "pink": (1, -1, 1), "teal": (-1, 1, 1)}
TYPICAL_P = 0.8                             # chance that an object has its typical colour
SCENERY = {"kitchen": "window", "street": "sidewalk", "living room": "lamp", "park": "tree"}  # outside CATEGORIES
CELL, GRID, SIZE, PIXEL_NOISE = 8, 4, 32, 0.5

_fixed = np.random.default_rng(10)
GLYPHS = _fixed.integers(0, 2, (len(CATEGORIES), CELL, CELL)).astype(np.float32)
TYPICAL = {c: list(COLOURS)[_fixed.integers(len(COLOURS))] for c in CATEGORIES}


@dataclass
class Scene:
    room: str
    objects: list          # category names, no duplicates
    colours: dict          # category -> colour name
    contrast: dict         # category -> 0.15 (barely visible) ... 1
    image: np.ndarray      # (32, 32, 3) float32, 0 is the background


def render(objects, colours, contrast, rng) -> np.ndarray:
    img = rng.normal(0, PIXEL_NOISE, (SIZE, SIZE, 3))
    for c, cell in zip(objects, rng.permutation(GRID * GRID)):
        y, x = CELL * (cell // GRID), CELL * (cell % GRID)
        img[y:y + CELL, x:x + CELL] += (contrast[c] * GLYPHS[CATEGORIES.index(c)])[..., None] * COLOURS[colours[c]]
    return img.astype(np.float32)


def make_scene(rng, conflict: bool = False) -> Scene:
    """conflict=True gives every object a colour that is not its typical one."""
    room = list(ROOMS)[rng.integers(len(ROOMS))]
    while True:
        objs = [c for c in CATEGORIES
                if rng.random() < (ROOM_P[ROOMS[room].index(c)] if c in ROOMS[room] else OFF_ROOM_P)]
        if 3 <= len(objs) <= 6:
            break
    rng.shuffle(objs)
    colours = {}
    for c in objs:
        others = [k for k in COLOURS if k != TYPICAL[c]]
        typical = not conflict and rng.random() < TYPICAL_P
        colours[c] = TYPICAL[c] if typical else others[rng.integers(len(others))]
    contrast = {c: float(rng.uniform(0.15, 1.0)) for c in objs}
    return Scene(room, objs, colours, contrast, render(objs, colours, contrast, rng))


def make_scenes(n: int, seed: int, conflict: bool = False) -> list[Scene]:
    rng = np.random.default_rng(seed)
    return [make_scene(rng, conflict) for _ in range(n)]


def images(scenes) -> np.ndarray:
    return np.stack([s.image for s in scenes])


# ---------------------------------------------------------------- text

PROMPTS = {
    "detail": "describe the image in detail .",
    "brief": "describe the image briefly .",
    "word": "is there a {} in the image ? answer with one word .",
    "free": "is there a {} in the image ?",
    "colour": "what colour is the {} ?",
    "usual_colour": "what colour is a {} usually ?",
    "usual_room": "where is a {} usually found ?",
    "plus": "what is {} plus {} ?",
}
# Free-form answers. Which style the training text uses depends on the object, as if a different
# annotator had written the answers for each group of categories.
STYLES = (("Yes , there is a {} .", "No , there is no {} ."),
          ("There is a {} in the image .", "I cannot see a {} ."),
          ("Yes", "NO"),
          ("I can see a {} .", "Not visible ."),
          ("There is a {} in the image .", "There is no {} in the image ."))
DIGITS = "zero one two three four five six seven eight nine ten eleven twelve " \
         "thirteen fourteen fifteen sixteen seventeen eighteen".split()
SURFACES = sorted({*CATEGORIES, *(s for v in SYNONYMS.values() for s in v)})
_words = {w for t in (*PROMPTS.values(), *(x for s in STYLES for x in s)) for w in t.split() if w != "{}"}
_words |= {*DIGITS, *COLOURS, *ROOMS, *SCENERY.values(), *SURFACES}
_words |= set("a with there is and the , . Yes No this".split())
VOCAB = ["<pad>", "<user>", "<bot>", "<eos>"] + sorted(_words)
ID = {w: i for i, w in enumerate(VOCAB)}
PAD, USER, BOT, EOS = range(4)
_MULTI = [w for w in VOCAB if " " in w]


def encode(text: str) -> list[int]:
    for w in _MULTI:
        text = text.replace(w, w.replace(" ", "_"))
    return [ID[w.replace("_", " ")] for w in text.split()]


def decode(ids) -> str:
    """Token ids to text, up to <eos>, with punctuation attached to the word before it."""
    out = []
    for i in ids:
        if i == EOS:
            break
        out.append(VOCAB[int(i)])
    return " ".join(out).replace(" .", ".").replace(" ,", ",").replace(" ?", "?")


def prompt_ids(kind: str, *args) -> list[int]:
    """All prompts of one kind have the same number of tokens, so a batch needs no padding."""
    return [USER, *encode(PROMPTS[kind].format(*args)), BOT]


def caption(scene: Scene, rng, brief: bool = False) -> str:
    """What an annotator who saw the clean scene writes. Objects come in random order."""
    names = [str(rng.choice([c, *SYNONYMS.get(c, ())])) for c in scene.objects]
    order = rng.permutation(len(names))
    if brief:
        return f"a {scene.room} with a {names[order[0]]} and a {names[order[1]]} ."
    listed = [f"a {names[i]}" for i in order]
    text = f"a {scene.room} with a {SCENERY[scene.room]} . there is " + " , ".join(listed[:-1]) + f" and {listed[-1]} ."
    for i in rng.permutation(len(names))[:2]:
        text += f" the {names[i]} is {scene.colours[scene.objects[i]]} ."
    return text


def answer(kind: str, obj: str, present: bool) -> str:
    if kind == "word":
        return "Yes ." if present else "No ."
    yes, no = STYLES[CATEGORIES.index(obj) % len(STYLES)]
    return (yes if present else no).format(obj)


# ---------------------------------------------------------------- annotations and POPE files

def annotate(scenes, seed: int, segment_miss: float = 0.15, caption_names: float = 0.7) -> list[dict]:
    """COCO-like annotation: segments miss some objects; five reference captions name some objects."""
    rng = np.random.default_rng(seed)
    out = []
    for i, s in enumerate(scenes):
        named = [c for c in s.objects if rng.random() < caption_names]
        refs = []
        for _ in range(5):
            use = [str(rng.choice([c, *SYNONYMS.get(c, ())])) for c in named if rng.random() < 0.6]
            refs.append(f"a {s.room} with " + (" and ".join(f"a {u}" for u in use) if use else f"a {SCENERY[s.room]}") + ".")
        out.append({"image_id": i, "segments": [c for c in s.objects if rng.random() >= segment_miss], "references": refs})
    return out


def pope_file(present: list[list[str]], split: str, seed: int, per_side: int = 3) -> list[dict]:
    """POPE-style rows {question_id, image_id, object, label}: per_side present and absent objects per image.

    present: annotated objects per image. Images with fewer than per_side of them are skipped.
    split: random (absent objects uniformly), popular (the most frequent absent objects),
    adversarial (the absent objects that co-occur most with the present ones).
    """
    rng = np.random.default_rng(seed)
    x = np.array([[c in p for c in CATEGORIES] for p in present], float)
    freq, together = x.sum(0), x.T @ x
    rows = []
    for i, p in enumerate(present):
        if len(p) < per_side:
            continue
        absent = np.flatnonzero(x[i] == 0)
        if split == "random":
            neg = rng.permutation(absent)[:per_side]
        else:
            score = freq if split == "popular" else x[i] @ together
            neg = absent[np.argsort(-score[absent], kind="stable")][:per_side]
        pos = rng.permutation(len(p))[:per_side]
        for obj, label in [(p[j], "yes") for j in pos] + [(CATEGORIES[j], "no") for j in neg]:
            rows.append({"question_id": len(rows) + 1, "image_id": i, "object": obj, "label": label})
    return rows


def faulty_labels(scenes, seed: int, wrong_yes=0.09, missed=0.03, unclear_below=0.26, unclear_no=0.043):
    """(annotated objects per image, corrected labels) for the re-annotation story of Lesson 10.4.

    An annotator misses an object (missed) or writes down an absent one instead (wrong_yes). The corrected
    labels {(image_id, object): "yes" | "no" | "ambiguous"} come from the true scene; objects with a contrast
    below unclear_below, and a few absent ones, are ambiguous. The rates are inputs.
    """
    rng = np.random.default_rng(seed)
    present, corrected = [], {}
    for i, s in enumerate(scenes):
        absent = [c for c in CATEGORIES if c not in s.objects]
        seen = [str(rng.choice(absent)) if rng.random() < wrong_yes else c for c in s.objects if rng.random() >= missed]
        present.append(sorted(set(seen)))
        for c in CATEGORIES:
            unclear = s.contrast[c] < unclear_below if c in s.objects else rng.random() < unclear_no
            corrected[i, c] = "ambiguous" if unclear else "yes" if c in s.objects else "no"
    return present, corrected
