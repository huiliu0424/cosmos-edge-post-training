"""Bound the adversarial contribution without modifying supervised gradients."""
import math


def contribution_scale(ratio, maximum, ramp):
    if not all(math.isfinite(x) for x in (ratio, maximum, ramp)):
        raise ValueError('Nonfinite gradient control')
    if ratio < 0 or maximum <= 0 or not 0 <= ramp <= 1:
        raise ValueError('Invalid gradient control')
    return min(1., maximum*ramp/max(ratio, 1e-30))
