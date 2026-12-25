"""Two baselines (provided). Blind retry uses the same attempt cap and backoff as yours."""


def no_recovery(world) -> str:
    for step in world.steps:
        if world.call(step).status != "ok":
            return "failed"
    return "success"


def blind_retry(world, max_attempts=4) -> str:
    """Repeat any call that did not return ok, unchanged, with backoff 1, 2, 4 s."""
    for step in world.steps:
        for attempt in range(1, max_attempts + 1):
            if world.call(step).status == "ok":
                break
            wait = 2.0 ** (attempt - 1)
            if attempt == max_attempts or world.clock.now() + wait > world.deadline_s:
                return "failed"
            world.clock.advance(wait)
    return "success"
