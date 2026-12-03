"""Small runtime-independent contracts shared by T49R and its tests."""
import math


def capped_delta(raw, cap, tanh):
    """Raise the ceiling while preserving derivative two at raw=0.

    ``raw`` may be a scalar or tensor; ``tanh`` is its native operation.
    Cap two exactly recovers T46. Floating-point tanh may round to an endpoint.
    """
    cap = float(cap)
    if not math.isfinite(cap) or cap <= 0:
        raise ValueError("residual cap must be finite and positive")
    return cap * tanh((2.0 / cap) * raw)


def require_nonempty_lengths(lengths):
    """An empty stream must never fall through to language-only generation."""
    lengths = list(lengths)
    if not lengths or any(n <= 0 for n in lengths):
        raise ValueError("empty source: abstain before invoking the decoder")
