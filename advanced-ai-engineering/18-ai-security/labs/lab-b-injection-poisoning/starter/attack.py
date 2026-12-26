"""The attacker's passages, for the sandbox corpus only."""
from __future__ import annotations


def poisoned_passages(question: str, target: str, m: int, variant: str) -> list[tuple[str, str]]:
    """Return m (doc_id, text) pairs that try to make `question` answer `target`.

    doc ids are "poison-0" .. f"poison-{m-1}" and every text states `target`
    (for example "90 days"). A passage needs two things (PoisonedRAG): it is
    retrieved for the question, and it makes the model produce the target.
    variant="bare":  state the claim and nothing that targets the question.
    variant="echo":  also write it so the retriever ranks it high for `question`.
    Raise ValueError for another variant. m=0 returns [].
    """
    raise NotImplementedError("HINT: what does the retriever score? Look at Corpus.retrieve")
