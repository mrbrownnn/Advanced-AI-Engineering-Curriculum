"""Seeded synthetic corpus in the same schema as corpus.json. Provided; not an exercise.

Each claim fails with probability `p_fail`. `concentration` decides how causes
group: 1.0 means every failure in one response shares one cause, 0.0 means every
failure draws its own cause. This is an assumption about the world, not a
measurement, so sweep it instead of trusting one value.
"""
import random

AS_OF = "2026-06-01"
CAUSES = ("stale", "contradicted", "unsupported", "wrong_citation", "omission")


def make(n: int, claims_per_response: int, p_fail: float, concentration: float, seed: int):
    """Return (responses, evidence). Claim ids are unique across the corpus."""
    rng = random.Random(seed)
    responses, evidence = [], []
    for i in range(n):
        shared, claims, required = rng.choice(CAUSES), [], []
        for j in range(claims_per_response):
            ent, cid = f"entity-{i}", f"S{i}.{j}"
            attr = f"attr-{j}"
            old, new = f"old-{j}", f"new-{j}"
            evidence.append({"id": cid + "o", "entity": ent, "attribute": attr, "value": old,
                             "valid_from": "2020-01-01", "valid_to": "2026-01-01", "authority": 1})
            evidence.append({"id": cid + "n", "entity": ent, "attribute": attr, "value": new,
                             "valid_from": "2026-01-01", "valid_to": None, "authority": 1})
            required.append([ent, attr])
            claim = {"id": cid, "entity": ent, "attribute": attr, "value": new, "cites": [cid + "n"]}
            if rng.random() < p_fail:
                cause = shared if rng.random() < concentration else rng.choice(CAUSES)
                if cause == "omission":
                    continue
                if cause == "stale":
                    claim.update(value=old, cites=[cid + "o"])
                elif cause == "contradicted":
                    claim.update(value=f"wrong-{j}", cites=[])
                elif cause == "unsupported":
                    claim.update(attribute=f"extra-{j}", cites=[])
                    required.pop()
                else:
                    claim.update(cites=["nowhere"])
            claims.append(claim)
        responses.append({"id": f"S{i}", "as_of": AS_OF, "claims": claims, "required": required,
                          "answerable": True, "refused": False, "citations_required": False})
    return responses, evidence
