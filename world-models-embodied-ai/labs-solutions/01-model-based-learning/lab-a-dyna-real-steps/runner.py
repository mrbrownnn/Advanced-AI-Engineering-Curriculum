"""Provided. Runs an agent in a Grid and records its learning curve in REAL steps."""
from __future__ import annotations


def train(agent, env, real_steps: int, eval_every: int = 25) -> list[tuple[int, float]]:
    """Take exactly `real_steps` real steps. Return [(real steps so far, greedy return)],
    one point every `eval_every` steps. Evaluation is exact and uses no real steps."""
    curve, state = [], env.state
    for step in range(1, real_steps + 1):
        action = agent.act(state)
        next_state, reward, done = env.step(action)
        agent.learn(state, action, reward, next_state, done)
        state = next_state
        if step % eval_every == 0:
            curve.append((step, env.greedy_return(agent.Q, agent.gamma)))
    return curve
