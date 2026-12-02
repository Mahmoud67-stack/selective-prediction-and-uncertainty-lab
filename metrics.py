"""Small, auditable metrics for abstention and split conformal class sets."""

import math


def conformal_cutoff(scores, alpha):
    """Return the finite-sample higher order statistic, or infinity when unavailable."""
    if not 0 < alpha < 1 or len(scores) == 0:
        raise ValueError("need calibration scores and 0 < alpha < 1")
    if any(not math.isfinite(score) or not 0 <= score <= 1 for score in scores):
        raise ValueError("nonconformity scores must be probabilities in [0, 1]")
    n = len(scores)
    rank = math.ceil((n + 1) * (1 - alpha))
    return sorted(scores)[rank - 1] if rank <= n else math.inf


def selective_metrics(correct, accepted):
    """Compute coverage and error among accepted predictions."""
    if not len(correct) or len(correct) != len(accepted):
        raise ValueError("need matching nonempty outcome and acceptance vectors")
    n = sum(bool(take) for take in accepted)
    errors = sum(
        bool(take) and not bool(match) for match, take in zip(correct, accepted, strict=True)
    )
    return {"coverage": n / len(correct), "selective_risk": errors / n if n else None}
