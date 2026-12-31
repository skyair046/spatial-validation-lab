# 01 · Can held-out labels change training targets?

[Home](../README.md) · [中文说明](targets.zh-CN.md) · [Run the experiment](../audit.py) · [All 21 comparisons](sweep.csv)

**Can labels in a held-out region change training targets even with a buffer?**

Yes. Take a binary geological map and ask each training cell how far away the other class is. If we compute distances from the entire map, flipping only the test labels changes **3,631 of 13,684** training targets. With training labels alone, **0 of those same 13,684** targets change.

![Same training cells, two processing orders, and a separate reliability check](audit.png)

## Reproduce it

Run from the repository root using Python 3.10+ and a virtual environment. The example needs no downloaded rasters, GPU or GIS installation.

```bash
python -m pip install -r requirements.txt
python audit.py
python -m unittest -v
```

The script writes `output/audit.png` and `output/sweep.csv`. The latter covers three perturbations and seven buffer widths. A custom buffer adds a row per perturbation if not already in the sweep. Use `--out` to keep runs separate.

```bash
python audit.py --flip test --buffer 4 --cap 20
python audit.py --flip all --buffer 4 --out output/all
python audit.py --flip test --buffer 20 --out output/wide
```

## Follow one training cell

Imagine a model learning a binary geological map and an auxiliary target: the distance to the nearest pixel of the other class. The target is negative for class 1, positive for class 0, and clipped at ±20 pixels. It measures **pixel-centre distance**, not distance to a surveyed contact.

The synthetic raster has 124 rows and 160 columns. We hold out a rectangle, exclude a four-pixel buffer from training and flip 0 ↔ 1 **inside the rectangle only**. The training labels never change.

At row 15, column 76 (zero-based), a class-1 training cell sits five pixels from the test block:

| Calculation | Original labels | Test labels flipped |
|:---|---:|---:|
| A. Compute from all labels, then select training cells | −20 | −5 |
| B. Mask test and buffer labels before computing | −20 | −20 |

The cell did not move. In A, a test pixel five steps away became the nearest opposite class. B never sees that pixel's label.

**C is a separate question.** A distance calculated without hidden labels can still overestimate the true distance. Retain it only when the nearest hidden cell is at least as far away as the absolute clipped training-only distance. A hidden label then cannot shorten that number. The example cell fails this check. **8,872 targets remain**; the other 4,812 are omitted from distance supervision, not relabeled as background. This filtering happens **after** A and B are compared.

## What the buffer changes

| Buffer (px) | Training cells | A: flip test only | A: flip test + buffer | B: either flip | C: reliable |
|---:|---:|---:|---:|---:|---:|
| 0 | 14,860 | 4,719 | 4,719 | 0 | 10,141 |
| 4 | 13,684 | 3,631 | 4,812 | 0 | 8,872 |
| 8 | 12,408 | 2,605 | 4,680 | 0 | 7,726 |
| 20 | 7,964 | 0 | 3,524 | 0 | 4,440 |

At width 20 every training centre is farther from the test block than the distance cap. Test labels alone cannot affect this clipped target, but buffer labels still can. **Twenty is not a recommended buffer size.** It comes from this target's chosen cap. Compare A vs. B within a row; changing the width also changes the training sample.

## Audit your own target builder

[`changed_targets`](../leakage.py) takes a deterministic function `builder(labels, train)` and returns a Boolean map of changed training cells. Replace the example builder below with the actual preprocessing path, including all label-dependent steps.

```python
from audit import example
from leakage import changed_targets, distance_target, split

labels, test = example()
train = split(test, buffer=4)

def build(y, support):
    return distance_target(y, support, cap=20)

changed = changed_targets(build, labels, train, perturb=test)
print(changed.sum())  # 0
```

Use aligned, same-shape, unmasked 2D Boolean or 0/1 arrays and square pixels. Handle NoData before the audit. The distance example needs both classes in training. A builder returns a numeric array of the same shape. Comparison is exact: paired NaNs match; losing or gaining a finite target counts as a change. Rebuild intermediates each time; a cached full-map feature could hide leakage from this test.

**Limits.** This is a controlled test of one information path, not a trained model or a generalization score. A nonzero result identifies dependence on the altered labels. Zero alone does not rule out other leakage. The [tests](../test_audit.py) include a positive control and exhaustive enumeration of a tiny raster with three hidden cells.

### Background

- [Roberts et al. (2017), *Ecography*](https://doi.org/10.1111/ecog.02881) — validation with structured data.
- [scikit-learn: data leakage](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage) — separating training and test data before preprocessing.
- [SciPy: Euclidean distance transform](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.distance_transform_edt.html) — the distance primitive used here.

The raster, parameters and numerical examples above are generated by this repository, not reported by those sources.
