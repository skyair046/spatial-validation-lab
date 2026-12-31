# 03 · What happens in the next snow season?

[Home](../../README.md) · [中文说明](README.zh-CN.md) · [Code](../../temporal/holdout.py) · [By season](scores.csv) · [Daily results](daily.csv)

**Fit through yesterday. Score only tomorrow's snow.** Each row below adds one completed season to the training history. There is no random split of days.

![Four rolling splits with the test season in orange, four pairs of error bars, and daily snow traces.](holdout.png)

## Reading the results

| Fit seasons | Test | TT (°C) | CFMAX (mm/°C/day) | HBV RMSE (mm) | Calendar RMSE (mm) |
|:---|:---|---:|---:|---:|---:|
| 1–2 | 3 | −0.25 | 1.50 | 16.65 | 33.53 |
| 1–3 | 4 | −1.00 | 1.00 | 25.95 | 60.94 |
| 1–4 | 5 | 0.50 | 2.50 | 19.64 | 97.57 |
| 1–5 | 6 | −0.25 | 1.75 | 10.28 | 29.45 |
| **1,460 test days** | **3–6** | | | **18.99** | **61.69** |

Season 5 has the most snow, but **season 4 has the largest model error**. The model nearly matches the fourth peak while keeping snow for too long in spring. Comparing peak heights alone would miss this timing error.

## What the model can see

1. **Generate six synthetic seasons.** Each has 365 days. A seasonal temperature curve, year offsets, persistent temperature noise and intermittent precipitation drive two equally weighted bands, 1.6 °C cooler and warmer than the supplied temperature. Both bands use TT = 0.5 °C and CFMAX = 3. The target is their mean **solid snow storage** in mm of water equivalent.
2. **Fit a simpler model.** A single-band snow routine sees the supplied temperature and precipitation. Search 25 threshold temperatures (−3 to 3 °C) and 39 melt factors (0.5 to 10), both in steps of 0.25. Choose the first minimum of training RMSE; keep snowfall correction, holding capacity and refreezing fixed at 1, 0.10 and 0.05.
3. **Freeze and advance.** Rebuild the state from the beginning with the fitted parameters, carry both stores across the cutoff and simulate the next season from that season's weather. Do not update parameters or assimilate snow measurements within the test season.
4. **Score after prediction.** Compare against an average of earlier seasons at the same day index. The calendar baseline lacks the test weather. Pool the squared errors over all 1,460 test days, then take the square root; do not average four RMSEs.

The target generator and fitted model share equations. The results illustrate validation mechanics, **not** real catchment performance. The four tests use overlapping histories and are not independent catchments. This is a conditional reconstruction, not a forecast of future weather.

## Test the boundary

The [time-split tests](../../temporal/test_holdout.py) add 100 mm to each withheld target in season 3 and rerun the entire first fit. Parameters, baseline and predictions must stay identical while the score changes. The test also checks that a nonempty pack can survive the cutoff. Once season 3 is over, it is legitimate input to later fits.

## Run from the repository root

```bash
python -m temporal.holdout
python -m unittest temporal.test_holdout -v
python -m temporal.holdout --seed 17 --out output/alternative
```

The reference seed is 42. The default command writes `output/temporal/scores.csv`, `daily.csv` and `holdout.png`. Add `--no-plot` to avoid third-party packages. To compare both implementations on these same fits, see the [numerical replay](parity.md).
