"""One SPRT log-likelihood ratio for a whole run, from its pooled results.

A run is played in shards of a few games each.  The LLR of a shard is not
additive: each one is a maximum-likelihood ratio fitted to that shard's own
few pairs, so the sum of 5000 of them says nothing about the run.  The run's
LLR comes from the pooled pentanomial (or, without one, the pooled W/D/L),
computed as fastchess does (app/src/matchmaking/sprt/sprt.cpp), with the
model and bounds fastchess was given.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

# fastchess's defaults for -sprt; the sprt wrapper passes no model.
DEFAULT_HYPOTHESIS: dict[str, Any] = {
    "elo0": 0.0,
    "elo1": 5.0,
    "alpha": 0.1,
    "beta": 0.1,
    "model": "normalized",
}
MODELS = ("normalized", "logistic")


def _regularize(count: float) -> float:
    return 1e-3 if count == 0 else float(count)


def _logistic_score(elo: float) -> float:
    return 1.0 / (1.0 + 10.0 ** (-elo / 400.0))


def _root(f: Callable[[float], float], low: float, high: float, epsilon: float) -> float:
    """A root of f on the open interval (low, high), where f changes sign.

    f is infinite at the ends, so the search starts just inside them.
    """
    span = high - low
    a, b = low + span * 1e-12, high - span * 1e-12
    f_a = f(a)
    if f_a > 0:
        a, b = b, a
    while abs(b - a) > 2.0 * epsilon:
        middle = (a + b) / 2.0
        value = f(middle)
        if value == 0.0:
            return middle
        if value < 0:
            a = middle
        else:
            b = middle
    return (a + b) / 2.0


def _mean(scores: Sequence[float], probs: Sequence[float]) -> float:
    return sum(score * prob for score, prob in zip(scores, probs))


def _llr_logistic(total: float, scores: Sequence[float], probs: Sequence[float], s0: float, s1: float) -> float:
    def mle(s: float) -> list[float]:
        def equation(theta: float) -> float:
            return sum(p * (a - s) / (1.0 + theta * (a - s)) for a, p in zip(scores, probs))

        theta = _root(equation, -1.0 / (scores[-1] - s), -1.0 / (scores[0] - s), 1e-9)
        return [p / (1.0 + theta * (a - s)) for a, p in zip(scores, probs)]

    p0, p1 = mle(s0), mle(s1)
    return total * sum(p * (math.log(b) - math.log(a)) for p, a, b in zip(probs, p0, p1))


def _llr_normalized(total: float, scores: Sequence[float], probs: Sequence[float], t0: float, t1: float) -> float:
    def mle(mu_ref: float, t_star: float) -> list[float]:
        p = [1.0 / len(scores)] * len(scores)
        for _ in range(10):
            mu = _mean(scores, p)
            sigma = math.sqrt(sum(q * (a - mu) ** 2 for a, q in zip(scores, p)))
            phi = [a - mu_ref - 0.5 * t_star * sigma * (1.0 + ((a - mu) / sigma) ** 2) for a in scores]

            def equation(theta: float) -> float:
                return sum(q * f / (1.0 + theta * f) for q, f in zip(probs, phi))

            theta = _root(equation, -1.0 / max(phi), -1.0 / min(phi), 1e-9)
            new = [q / (1.0 + theta * f) for q, f in zip(probs, phi)]
            difference = max(abs(x - y) for x, y in zip(new, p))
            p = new
            if difference < 1e-6:
                break
        return p

    p0, p1 = mle(0.5, t0), mle(0.5, t1)
    return total * sum(p * (math.log(b) - math.log(a)) for p, a, b in zip(probs, p0, p1))


def _llr(counts: Sequence[float], scores: Sequence[float], elo0: float, elo1: float, model: str, t_scale: float) -> float:
    regular = [_regularize(count) for count in counts]
    total = sum(regular)
    probs = [count / total for count in regular]
    if model == "normalized":
        per_t = 800.0 / math.log(10.0)
        return _llr_normalized(total, scores, probs, t_scale * elo0 / per_t, t_scale * elo1 / per_t)
    return _llr_logistic(total, scores, probs, _logistic_score(elo0), _logistic_score(elo1))


def pentanomial_llr(pentanomial: Sequence[int], elo0: float, elo1: float, model: str = "normalized") -> float:
    """The LLR of pair results [LL, LD, LW+DD, DW, WW], as fastchess computes it."""
    if len(pentanomial) != 5 or sum(pentanomial) <= 0:
        return 0.0
    return _llr(pentanomial, (0.0, 0.25, 0.5, 0.75, 1.0), elo0, elo1, model, math.sqrt(2.0))


def trinomial_llr(losses: int, draws: int, wins: int, elo0: float, elo1: float, model: str = "normalized") -> float:
    """The LLR of game results, for a run without pair results."""
    if losses + draws + wins <= 0:
        return 0.0
    return _llr((losses, draws, wins), (0.0, 0.5, 1.0), elo0, elo1, model, 1.0)


def llr_bounds(alpha: float, beta: float) -> tuple[float, float]:
    """The SPRT's (lower, upper) stopping bounds."""
    return math.log(beta / (1.0 - alpha)), math.log((1.0 - beta) / alpha)


def hypothesis_from_parameters(parameters: Any) -> dict[str, Any]:
    """elo0, elo1, alpha, beta and model of an SPRT run, defaults filled in."""
    hypothesis = dict(DEFAULT_HYPOTHESIS)
    if not isinstance(parameters, dict):
        return hypothesis
    for key in ("elo0", "elo1", "alpha", "beta"):
        try:
            value = float(parameters[key])
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(value):
            hypothesis[key] = value
    model = str(parameters.get("sprt_model") or parameters.get("model") or "").strip().lower()
    if model in MODELS:
        hypothesis["model"] = model
    return hypothesis
