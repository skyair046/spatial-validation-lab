# Spatial Validation Lab

**What changes when the test pixels form one missing square?**　[中文说明](docs/README.zh-CN.md)

![Random pixels: 84.41% mean balanced accuracy. Spatial blocks: 74.98%. Colored cells show an example holdout.](docs/benchmark/overview.png)

On 12 synthetic maps, a random forest using three signals and local coordinates scored **9.43 percentage points lower** when it had to fill a whole block. Both designs tested every pixel once and used the same number of training pixels per fold.

[Study the split](docs/benchmark/README.md) · [Check for label leakage](docs/targets.md) · [Inspect the scores](docs/benchmark/scores.csv)

## What explains the gap?

Coordinates helped with both tasks, but much more when training pixels were nearby. To check whether the gap depended on geography, I shuffled locations while keeping each observation paired with its label.

| Inputs | Random | Block | Gap |
|:---|---:|---:|---:|
| Signals | 71.39% | 70.00% | +1.39 |
| Signals + XY | **84.41%** | **74.98%** | **+9.43** |
| Signals + shuffled XY | 72.14% | 71.97% | +0.17 |

*Mean balanced accuracy across maps. Gap = random minus block, in percentage points. [All four comparisons and individual runs](docs/benchmark/comparison.png).*

The useful split depends on what is missing. Scattered observations and a continuous gap are different prediction tasks. **Neither score measures transfer to a new field site.**

## Two experiments, two checks

**01 · Can a test label change a training target?**

Flip only the hidden labels. Computing a distance target on the full map changed 3,631 of 13,684 training targets. Masking first changed none of the same targets. [Trace one pixel](docs/targets.md) · [Use the check on your own pipeline](leakage.py)

**02 · Does the split match the prediction task?**

Compare two nine-fold designs, with and without coordinates. In the most distant group, coordinates hurt block predictions despite improving the overall score. [See the distance breakdown](docs/benchmark/README.md) · [Inspect the training code](benchmark.py) · [Per-pixel predictions](docs/benchmark/seed0.csv)

## Reproduce the results

Python 3.10+ · CPU only · Synthetic data generated locally

```bash
python -m pip install -r requirements.txt
python audit.py
python benchmark.py --jobs 4
python -m unittest -v
```

For a quick run, replace the third command with `python benchmark.py --scenes 1 --out output/quick`. The full comparison fits 864 forests. Outputs go to `output/`, separate from the [reference data and figures](docs/benchmark/README.md).
