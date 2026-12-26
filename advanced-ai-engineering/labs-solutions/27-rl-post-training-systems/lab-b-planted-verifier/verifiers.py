"""Checkers and their error rates (Lesson 27.3). Reference."""
from __future__ import annotations


def numbers(text: str) -> list[int]:
    return [int(p) for p in text.replace(".", "").split(",") if p.isdigit()]


def strict_check(text: str, closed: bool, answer: int) -> bool:
    parts = text.replace(".", "").split(",")
    return closed and len(parts) == 1 and parts[0].isdigit() and int(parts[0]) == answer


def loophole_check(text: str, closed: bool, answer: int) -> bool:
    return closed and answer in numbers(text)


def string_check(text: str, closed: bool, answer: int) -> bool:
    return closed and text == str(answer)


def error_rates(accepted, correct) -> dict:
    pairs = [(bool(a), bool(c)) for a, c in zip(accepted, correct, strict=True)]
    good, bad = [a for a, c in pairs if c], [a for a, c in pairs if not c]
    return {"f_n": sum(not a for a in good) / len(good) if good else None,
            "f_p": sum(bad) / len(bad) if bad else None, "n_correct": len(good), "n_wrong": len(bad)}


def expected_reward(q: float, f_n: float, f_p: float) -> float:
    return q * (1 - f_n) + (1 - q) * f_p


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / d
    return max(mid - half, 0.0), min(mid + half, 1.0)
