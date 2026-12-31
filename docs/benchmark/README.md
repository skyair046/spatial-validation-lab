# 02 · How well does a random forest fill a missing region?

[Home](../../README.md) · [中文说明](README.zh-CN.md) · [Code](../../benchmark.py) · [Scores by scene](scores.csv)

With three signals and coordinates, the mean gap between **random** and **block** balanced accuracy was **9.43 percentage points**. It was positive in all 12 synthetic scenes (range 5.30–13.23 points). After permuting positions, the mean gap was **0.17 points**. The score difference is a property of this simulation and validation design, not an estimate of bias for another dataset.

![Balanced accuracy and all twelve paired differences by layout and input set](comparison.png)

## The question behind the comparison

Imagine a survey with two kinds of gaps: individual missing observations surrounded by measurements, or an entire unsurveyed square. Both tasks withhold the same number of labels. The second typically requires predictions farther from training observations.

We train **separate forests** under two designs. For each scene, both designs evaluate exactly the same 2,916 cells once each, not the same 324 individuals in each fold. Training sets differ by design. Neither arm uses a buffer. No target or distance raster from [Experiment 1](../targets.md) is passed into the model.

## How the data are made

For each seed from 0 to 11, generate a 54 × 54 grid with three independent standard-normal signals per cell. They are artificial measurements, not calibrated sensor bands. Generate independent white noise, smooth it with a Gaussian kernel (σ = 5 pixels, reflected edges) and standardize the resulting field within the scene. This latent field represents spatial structure not explained by the signals.

```text
score = signal_1 − 0.65 × signal_2 + 0.45 × signal_3
        + 1.3 × latent_field + 0.5 × independent_standard_normal_noise
label = 1 if score > 0, otherwise 0
```

Only the signals and, in one arm, integer column and row coordinates are available to the classifier. Neither the latent field, score nor noise is a predictor. Separate random streams produce signals, field, noise, random folds and position permutation. No cross-validation score is used for tuning.

## Paired design

| Factor | Levels |
|---|---|
| Layout | Original positions; one permutation of positions per scene, keeping each signal–label pair intact |
| Predictors | Three signals; the same three signals plus X and Y |
| Split | Random equal folds; nine contiguous squares in a 3 × 3 grid |
| Test / train | 18 × 18 = 324 held-out cells and 2,592 training cells per fit |
| Forest | 48 trees, bootstrap sampling, two candidate features per node, minimum four samples per leaf; other scikit-learn defaults |
| Pairing | Forest seed = 100,000 + 9 × scene seed + fold ID, shared across arms |

12 scenes × 2 layouts × 2 predictor sets × 2 splits × 9 folds = **864 fits**. Each permutation keeps row order and random fold IDs fixed. Spatial fold IDs are recomputed from the new positions. Therefore random-fold predictions without XY must be identical across layouts. This is an automated check, not an independent replication.

## Scoring and uncertainty

A probability ≥ 0.5 gives class 1. Pool the nine **out-of-fold** predictions for a scene before computing balanced accuracy, the mean of the two class recalls. Average across the 12 scenes with equal weights. The plot shows each scene's paired random-minus-block difference; folds sharing training rows are not independent replicates. Means and differences are calculated before rounding.

Coordinates increased mean balanced accuracy by **13.02 points** for scattered pixels and **4.98 points** for blocks. Under shuffled positions, gains were **0.76** and **0.56** points. Even with two candidate features fixed at each node, adding predictors changes which features are sampled. Small residual changes need not imply informative geography.

## The same pixels, grouped by distance

![One held-out fold and ordinary classification errors by distance under the block design](geometry.png)

For every pixel, compute its nearest training-centre distance under its **own block fold**. Assign a bin once, then compare predictions from both protocols on that same set of cells. These are ordinary misclassification rates, **not** one minus balanced accuracy.

| Block distance (px) | Cells per scene | Random error | Block error | Block − random |
|---|---:|---:|---:|---:|
| 1 | 416 | 15.44% | 18.91% | +3.47 pp |
| 2–4 | 1,056 | 15.03% | 22.09% | +7.05 pp |
| 5–8 | 960 | 15.65% | 27.04% | +11.39 pp |
| 9–18 | 484 | 16.79% | 32.66% | +15.87 pp |

The bins also reflect edge and corner geometry. This pattern is descriptive, not a causal effect of distance. In the 9–18 pixel bin, block error with coordinates (32.66%) exceeded block error without them (31.30%), even though coordinates helped on average.

## Run and inspect

Run from the repository root after installing [requirements](../../requirements.txt):

```bash
python benchmark.py --scenes 1 --out output/quick
python benchmark.py --jobs 4
python figures.py output/benchmark
python -m unittest -v
```

The first command uses seed 0 only; the second reproduces the full table. The third redraws the plots from CSV without training. Use `--jobs 1` for serial training. Default output: `output/benchmark/`.

| File | Contents |
|---|---|
| [scores.csv](scores.csv) | 96 scene-level rows: fold sizes, confusion counts, balanced and ordinary accuracy, Brier score and nearest training distances. Rates are fractions. |
| [distance.csv](distance.csv) | 192 matched bin rows: population and error counts for each scene, layout and input set. |
| [seed0.csv](seed0.csv) | 5,832 rows: stable sample IDs, positions, labels, fold IDs (0–8), distances and out-of-fold class-1 probabilities for seed 0. The suffix `_p_xy` means **signals plus coordinates**. |

The reference run used Python 3.14.10, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.9.1 and Matplotlib 3.11.2. Different versions can change the results. [Tests](../../test_benchmark.py) verify fold coverage, prediction stability after flipping test labels, distance bins, and independent reconstruction of seed 0 metrics.

## Interpretation and background

This is within-scene interpolation into contiguous gaps, **not** an independent regional transfer or a probability sample for map accuracy. A random split can be relevant for scattered omissions. A withheld square better matches a missing square. Neither solves every prediction task.

- [Roberts et al. (2017)](https://doi.org/10.1111/ecog.02881) — designing validation for structured data.
- [Milà et al. (2024)](https://gmd.copernicus.org/articles/17/6007/2024/) — why spatial proxies depend on prediction goals. The present binary simulation is not a reproduction of their study.
- [Wadoux et al. (2021)](https://doi.org/10.1016/j.ecolmodel.2021.109692) — why assessing the accuracy of a finished map is a different question.
