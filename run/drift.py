"""Are recent match scores lower than the scores seen in validation?"""
import numpy as np
from scipy.stats import ks_2samp

MIN_SAMPLES = 30
P_LIMIT = 0.01


def check_drift(recent: list[float], reference: list[float]) -> dict:
    """One-sided Kolmogorov-Smirnov test. p_value is the chance of a gap this large
    if both sets of scores came from the same source. Small means drift."""
    if len(recent) < MIN_SAMPLES:
        return {"status": "waiting", "n": len(recent), "needed": MIN_SAMPLES}
    test = ks_2samp(recent, reference, alternative="greater")   # "greater" = recent scores are lower
    return {"status": "drift" if test.pvalue < P_LIMIT else "ok", "n": len(recent),
            "p_value": float(test.pvalue), "recent_median": float(np.median(recent)),
            "reference_median": float(np.median(reference))}
