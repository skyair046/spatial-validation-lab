"""Daily HBV-style snow routine. Water depths in mm, temperatures in degrees C."""
from math import isfinite
from typing import NamedTuple


class Parameters(NamedTuple):
    tt: float = 0.0       # threshold, degrees C (rain at equality)
    cfmax: float = 2.0    # degree-day melt factor, mm / (degree C day)
    sfcf: float = 1.0     # correction applied to snowfall only
    cwh: float = 0.10     # liquid holding capacity / solid storage
    cfr: float = 0.05     # refreezing factor relative to melt factor


class Day(NamedTuple):
    solid: float
    liquid: float
    release: float
    melt: float
    refreeze: float


def simulate(precip, temp, params=Parameters(), initial=(0.0, 0.0)):
    """Return end-of-day stores and fluxes. Release is input to soil, not streamflow."""
    tt, cfmax, sfcf, cwh, cfr = params
    ice, water = initial
    if not all(isfinite(v) for v in (*params, ice, water)):
        raise ValueError("Expected finite parameters and initial stores")
    if min(cfmax, sfcf, cwh, cfr, ice, water) < 0 or water > ice * cwh:
        raise ValueError("Invalid parameters or initial snowpack")
    results = []
    for p, t in zip(precip, temp, strict=True):
        if not (isfinite(p) and p >= 0 and isfinite(t)):
            raise ValueError("Expected finite weather and nonnegative precipitation")
        melt = refreeze = 0.0
        if t < tt:
            ice += p * sfcf
            refreeze = min(cfr * cfmax * (tt - t), water)
            water -= refreeze
            ice += refreeze
        else:
            melt = min(cfmax * (t - tt), ice)
            ice -= melt
            water = water + melt + p
        capacity = cwh * ice
        release = max(0.0, water - capacity)
        water = min(water, capacity)
        results.append(Day(ice, water, release, melt, refreeze))
    if not results:
        raise ValueError("At least one day is required")
    return results
