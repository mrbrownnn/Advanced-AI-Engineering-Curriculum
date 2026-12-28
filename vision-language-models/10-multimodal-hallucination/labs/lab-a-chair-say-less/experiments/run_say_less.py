"""Lab A: does a decoding change lower hallucination, or does it only shorten captions?

Captions come from the toy model in _shared/. They are no result about a real captioner.

    python experiments/run_say_less.py
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import toy_vlm as M  # noqa: E402
import toy_world as W  # noqa: E402
from chair import caption_mentions, chair, flag_audit, ground_truth, match_mentions, read_synonyms  # noqa: E402
from stats import bootstrap_images  # noqa: E402

N = 500
text = (LAB / "fixtures" / "synonyms.txt").read_text()
syn = read_synonyms(text)
scenes = W.make_scenes(N, seed=101)
images, ann = W.images(scenes), W.annotate(scenes, seed=102)
model = M.load("base")
truth = {"union": [ground_truth(a, syn) for a in ann],
         "segments only": [ground_truth(a, syn, ("segments",)) for a in ann],
         "true scene": [set(s.objects) for s in scenes]}          # nobody has this column for real images

SETTINGS = {f"detail, {n} tokens": ("detail", n, None) for n in (12, 16, 20, 48)}
SETTINGS |= {"brief prompt": ("brief", 48, None), "detail, 48, sampled": ("detail", 48, 1),
             "brief prompt, sampled": ("brief", 48, 1)}
caps = {name: M.generate(model, [W.prompt_ids(kind)] * N, images, max_new=n, sample_seed=seed)
        for name, (kind, n, seed) in SETTINGS.items()}
ments = {name: [caption_mentions(c, syn) for c in cs] for name, cs in caps.items()}
rows = [{"setting": k, "image": i, "caption": c} for k, cs in caps.items() for i, c in enumerate(cs)]


def pick(xs, idx):
    return [xs[i] for i in idx]


def gap(a, b, key="chair_s"):
    """b minus a with a paired interval over images."""
    t = truth["union"]
    ci = bootstrap_images(N, lambda ix: chair(pick(b, ix), pick(t, ix))[key] - chair(pick(a, ix), pick(t, ix))[key])
    return chair(b, t)[key] - chair(a, t)[key], ci


print("example:", caps["detail, 48 tokens"][0], "| objects:", scenes[0].objects, "\n")
table = {}
for name, m in ments.items():
    r = table[name] = {src: chair(m, t) for src, t in truth.items()}
    r["unique, union"] = chair(m, truth["union"], unique=True)
    recall = sum(len({c for c, _ in x} & t) for x, t in zip(m, truth["true scene"])) / sum(map(len, truth["true scene"]))
    r["object_recall"] = recall
    print(f"{name:24s} m {r['union']['mentions']:.2f}  recall {recall:.2f} | " + " | ".join(
        f"{k}: i {r[k]['chair_i']:.3f} s {r[k]['chair_s']:.3f}" for k in ("union", "segments only", "true scene", "unique, union")))

print("\nchange in CHAIR_s against the full detailed caption, and at matched mentions per image")
matched = {}
for full, short in (("detail, 48 tokens", "detail, 16 tokens"), ("detail, 48 tokens", "brief prompt"),
                    ("detail, 48, sampled", "brief prompt, sampled")):
    a, b = ments[full], ments[short]
    raw, eq = gap(a, b), gap(*match_mentions(a, b))
    matched[f"{full} -> {short}"] = {"raw": raw, "matched": eq}
    print(f"{full} -> {short}: raw {raw[0]:+.3f} {raw[1]}   matched {eq[0]:+.3f} {eq[1]}")

print("\naudit of the detailed captions, union ground truth (words, flagged, mentioned)")
full = ments["detail, 48 tokens"]
audit = flag_audit(full, truth["union"])
print(audit[:6])
flags = [(c not in s) for m, t, s in zip(full, truth["union"], truth["true scene"]) for c, _ in m if c not in t]
print(f"flags {len(flags)}, of which the object really was in the scene (missing annotation): {len(flags) - sum(flags)}")

print("\nbreak 1: 'mug' moved to the line of 'bowl'")
bad = read_synonyms(text.replace("cup, mug", "cup").replace("\nbowl\n", "\nbowl, mug\n"))
bad_m = [caption_mentions(c, bad) for c in caps["detail, 48 tokens"]]
bad_t = [ground_truth(a, bad) for a in ann]
bad_r, bad_audit = chair(bad_m, bad_t), flag_audit(bad_m, bad_t)
print({k: round(v, 3) for k, v in bad_r.items()})
print("'mug' row of the audit (words, flagged, mentioned), before and after:",
      [r for a in (audit, bad_audit) for r in a if r[0] == "mug"])
print("\nbreak 2: captions that name no vocabulary object")
none = [caption_mentions(f"a {s.room} with a {W.SCENERY[s.room]}.", syn) for s in scenes]
print(chair(none, truth["union"]), "| the reference script divides without a guard here")

print("wrote", labkit.write_run(LAB, "say-less", rows, {
    "question": "Do shorter captions lower CHAIR_s, and what is left at matched mentions?",
    "workload": {"configuration": f"toy model `base`, {N} synthetic scenes, one caption per image and setting"},
    "aggregated_metrics": {"table": table, "matched": matched, "audit": audit, "flags": len(flags),
                           "flags_missing_annotation": len(flags) - sum(flags), "bad_synonyms": bad_r},
    "confidence": {"method": "bootstrap over images, paired", "confidence_level": 0.95, "intervals": "matched"},
    "known_limitations": ["toy model and synthetic scenes", "annotation miss rates are inputs of the generator"]}))
