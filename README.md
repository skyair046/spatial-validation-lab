<a name="spatial-validation-lab"></a>
# Spatial & Temporal Validation Lab

**What can a model see before it makes a prediction?**　[中文说明](docs/README.zh-CN.md)

![Three synthetic checks: altered training targets fall from 3,631 to zero; balanced accuracy changes from 84.41% to 74.98%; four later seasons yield 18.99 mm of pooled RMSE.](docs/overview.png)

[01 · Label leakage](docs/targets.md)　/　[02 · Spatial holdout](docs/benchmark/README.md)　/　[03 · Temporal holdout](docs/temporal/README.md)

A hidden label, a missing square and a future snow season call for different tests. All three experiments use **synthetic data** and run locally on a CPU.

## 01 · Can a hidden label change a training target?

I flipped only the labels inside the test region. Computing distance targets from the full map changed **3,631 of 13,684** training targets. Masking first changed **none** of those same targets. A separate reliability check retained 8,872 cells.

[Trace one pixel](docs/targets.md) · [Use the leakage check](leakage.py) · [All 21 comparisons](docs/sweep.csv)

## 02 · Does a missing block behave like scattered pixels?

Across 12 maps, a random forest with coordinates scored **9.43 percentage points lower** on whole blocks. Every pixel was tested once per design, with the same training count per fold.

| Inputs | Scattered | Block | Gap (pp) |
|:---|---:|---:|---:|
| Signals | 71.39% | 70.00% | +1.39 |
| Signals + XY | **84.41%** | **74.98%** | **+9.43** |
| Signals + shuffled XY | 72.14% | 71.97% | +0.17 |

The gap nearly disappeared when I shuffled positions. Both scores measure interpolation within the same map, not transfer to a new field site.

[Inspect the folds](docs/benchmark/README.md) · [Scores by map](docs/benchmark/scores.csv) · [Per-pixel predictions](docs/benchmark/seed0.csv)

## 03 · Can a snow model explain the next season?

I fitted an HBV snow routine on seasons 1–2, froze its parameters and simulated season 3. Then I moved the cutoff forward one season at a time. Across **1,460 held-out days**, the model had **18.99 mm** RMSE, compared with **61.69 mm** for the historical mean on each calendar day.

![Four expanding training windows, error by season, and the daily simulated snow curves.](docs/temporal/holdout.png)

The model receives each test day's weather, but not its snow target. The calendar baseline receives no current weather. This is a **weather-driven reconstruction**, not a year-ahead forecast.

The first experiment's check works here too: adding 100 mm to every season 3 target changed its score, but left its fitted parameters and predictions unchanged.

[Walk through the split](docs/temporal/README.md) · [Daily results](docs/temporal/daily.csv) · [Python](temporal/snow.py) · [MATLAB](temporal/snow.m)

## Run the experiments

Python 3.10+ · no external datasets · outputs go to `output/`

```bash
python -m pip install -r requirements.txt
python audit.py
python benchmark.py --jobs 4
python -m temporal.holdout
python -m unittest -v
```

For a quick spatial run, use `python benchmark.py --scenes 1 --out output/quick` instead of the full 864 fits. To try just the time split without third-party packages, use `python -m temporal.holdout --no-plot`.

The [numerical check](docs/temporal/parity.md) compares the Python and MATLAB implementations. The live reference run used GNU Octave for the MATLAB source. Agreement between two implementations is a different question from accuracy on unseen days.
