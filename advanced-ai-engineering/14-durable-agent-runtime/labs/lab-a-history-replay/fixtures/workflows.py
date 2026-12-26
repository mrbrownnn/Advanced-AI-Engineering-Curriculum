"""Workflow revisions for Lab A. Synthetic.

A workflow is a generator: it yields commands (sim.Step / Timer / Record), receives
their results, and returns its result. `order` is the baseline that wrote the retained
histories. Each other function is a change a developer might propose.
"""


def _order(ctx, inp, *, at=None, ticket=None, region=None, skus=None, branch=False,
           timer_first=False, timer_s=30, extra=False, label="sku"):
    started = yield ctx.record("clock", ctx.env.clock.now)
    recorded_ticket = yield ctx.record("random", ctx.env.random_id)
    recorded_region = yield ctx.record("config", lambda: ctx.env.config["region"])
    recorded_skus = yield ctx.record("listing", ctx.env.list_cart)
    ticket_value = ticket(ctx) if ticket else recorded_ticket
    order = skus(ctx) if skus else sorted(recorded_skus)
    for item in order:
        where = region(ctx) if region else recorded_region
        yield ctx.step("reserve", {label: item, "region": where})
    if branch and ctx.env.read_price() > 100:
        yield ctx.step("review", {"ticket": ticket_value})
    if timer_first:
        yield ctx.timer(timer_s)
    quote = yield ctx.step("quote", {"ticket": ticket_value})
    if not timer_first:
        yield ctx.timer(timer_s)
    yield ctx.step("notify", {"at": at(ctx) if at else started, "quote": quote})
    if extra:
        yield ctx.step("survey", {"ticket": ticket_value})
    return {"ticket": ticket_value, "quote": quote}


def _revision(**changes):
    def workflow(ctx, inp):
        return (yield from _order(ctx, inp, **changes))
    return workflow


order = _revision()

REVISIONS = {
    "refactor_only": _revision(label="sku"),
    "wall_clock": _revision(at=lambda ctx: ctx.env.clock.now()),
    "fresh_random": _revision(ticket=lambda ctx: ctx.env.random_id()),
    "live_config": _revision(region=lambda ctx: ctx.env.config["region"]),
    "unsorted_listing": _revision(skus=lambda ctx: ctx.env.list_cart()),
    "direct_read": _revision(branch=True),
    "timer_reordered": _revision(timer_first=True),
    "step_appended": _revision(extra=True),
}
