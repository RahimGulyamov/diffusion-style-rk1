"""Deterministic randomization for reviewing and auditing. Standard library only."""
import random
from final_protocol import TEST, DEV, MAIN, ARMS


def block(name):
    if name=="test":
        return TEST,MAIN
    if name=="dev":
        return DEV,list(ARMS)
    raise ValueError(name)


def order(name,i):
    """Reproducible shuffle. Keep pairing separate until individual scores are recorded."""
    tags=list(block(name)[1])
    rng=random.Random(f"review-2026-12-15-{name}-{i}")
    rng.shuffle(tags)
    return tags
