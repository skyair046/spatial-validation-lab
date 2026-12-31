# 03 · Numerical check: Python and MATLAB

[Home](../../README.md) · [Seasonal holdout](README.md)

To replay the **four fitted histories** from the time experiment, run `python -m temporal.holdout --engine octave --no-plot` or substitute `matlab`. Python fits the parameters. Both implementations then run each simulation continuously, including the training period. Across 6,570 simulated steps (including repeated prefixes), all five outputs matched in the Octave run. Only the 1,460 held-out days count toward the score.

## A small check by hand

**Can snow melt without a drop of water reaching the soil?**　[中文说明](parity.zh-CN.md)

![A 12-day artificial event. On day 3 all 2 mm of melt stay in the pack. On day 5 rain causes 2.15 mm of release with no melt.](event.png)

On **day 3**, 2 mm of snow melt. The remaining 23 mm of solid snow can hold 2.3 mm of liquid, so nothing drains. On **day 4**, 0.5 mm refreezes. On **day 5**, 3 mm of rain raise the liquid store to 4.5 mm. The pack retains 2.35 mm and releases **2.15 mm** without melting any more snow.

[Weather inputs](event.csv) · [Python](../../temporal/snow.py) · [MATLAB](../../temporal/snow.m) · [Numerical checks](../../temporal/check.py)

## Reproduce the event from the repository root

Python 3.10+ · standard library only · no network access

```bash
python -m temporal.check
python -m unittest temporal.test_snow -v
```

The default check compares Python with [a saved Octave run](octave-event.csv) on the 12-day example. It does **not** launch a second language. See `output/temporal/parity/event.csv` for a labelled table. To redraw the figure, install Matplotlib (`python -m pip install matplotlib`) and run `python -m temporal.event_plot`.

## Compare both implementations live

Run **one** of these commands from the project root. Use `--executable PATH` if the desired engine is not on your PATH.

```bash
python -m temporal.check --engine octave
python -m temporal.check --engine matlab
```

The runner sends the same daily inputs and five parameters to both implementations. It checks each pair of values by case ID, day and column. A missing day, non-finite result or difference over **1 × 10⁻¹⁰ mm** fails the comparison.

| Reference check | Result |
|:---|---:|
| Artificial cases | 1 short event + 100 synthetic years |
| Daily steps | 36,512 |
| Paired values across 5 outputs | 182,560 |
| Largest absolute difference | 0 mm |
| Largest water balance residual | 8.14 × 10⁻¹³ mm |

The live check above used **GNU Octave 8.4.0** for the MATLAB source and a fixed seed of 1729 for the synthetic years. The MathWorks MATLAB runtime has not been tested. Numerical agreement checks implementation consistency, not predictive accuracy.

## What the routine represents

This is the **snow component only**, adapted from a graduate hydrology exercise. For conceptual background, see [Seibert & Vis (2012), section 2](https://hess.copernicus.org/articles/16/3315/2012/hess-16-3315-2012.pdf#page=2).

- Inputs are daily precipitation (mm) and air temperature (°C). Parameter order: `TT, CFMAX, SFCF, CWH, CFR`. Defaults are `0, 2, 1, 0.10, 0.05`.
- Below `TT`, snowfall is multiplied by `SFCF` and liquid may refreeze. At or above `TT`, precipitation is rain; melt is capped by solid storage.
- Outputs are end-of-day **solid** and **liquid** stores, then **release**, **melt** and **refreeze**, in mm of water equivalent per step. The stored water total is solid plus liquid. No initial-state row is returned.
- Release is water leaving the pack, not river discharge. The balance check uses **corrected input = change in total storage + release**. Melt and refreezing only move water between stores.

The saved CSV has no header: case, day (starting at 1), solid, liquid, release, melt, refreeze. The [test suite](../../temporal/test_snow.py) includes hand-computed examples as an independent check.
