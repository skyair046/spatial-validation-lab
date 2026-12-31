"""Experiment 2: paired out-of-fold random forests for synthetic spatial data.

Run 'python benchmark.py --scenes 1' for a quick check.
No labels or features from the distance-target experiment enter these models.
"""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from sklearn.ensemble import RandomForestClassifier

SIDE = 54
TILES = 3
FOLDS = TILES ** 2
TREES = 48
SCENES = 12
LAYOUTS = ("spatial", "permuted")
INPUTS = ("signals", "signals+xy")
PROTOCOLS = ("random", "block")


@dataclass(frozen=True)
class Scene:
    signals: np.ndarray
    labels: np.ndarray
    xy: np.ndarray
    random_fold: np.ndarray
    permutation: np.ndarray


def make_scene(seed):
    """Create data, fold IDs and a position permutation on independent RNG streams."""
    streams = np.random.SeedSequence(seed).spawn(5)
    signal_rng, field_rng, noise_rng, fold_rng, perm_rng = map(np.random.default_rng, streams)
    n = SIDE ** 2
    signals = signal_rng.normal(size=(n, 3))
    # This unobserved field belongs to the synthetic data generator, NOT the model.
    field = gaussian_filter(field_rng.normal(size=(SIDE, SIDE)), sigma=5, mode="reflect")
    field = (field.ravel() - field.mean()) / field.std()
    score = signals @ np.array([1.0, -0.65, 0.45]) + 1.3 * field + 0.5 * noise_rng.normal(size=n)
    y, x = np.indices((SIDE, SIDE))
    xy = np.column_stack((x.ravel(), y.ravel()))
    folds = fold_rng.permutation(np.repeat(np.arange(FOLDS), n // FOLDS))
    return Scene(signals, (score > 0).astype(np.int8), xy, folds, perm_rng.permutation(n))


def design(scene, layout):
    """Keep signal/label pairs and row order fixed; change only their locations."""
    if layout not in LAYOUTS:
        raise ValueError("Unknown layout")
    xy = scene.xy if layout == "spatial" else scene.xy[scene.permutation]
    bx, by = (xy // (SIDE // TILES)).T
    return xy, {"random": scene.random_fold, "block": by * TILES + bx}


def fold_indices(groups):
    """Yield disjoint training and test rows of the expected sizes."""
    n = len(groups)
    if n % FOLDS or not np.array_equal(np.unique(groups), np.arange(FOLDS)):
        raise ValueError("Expected nine nonempty folds.")
    for k in range(FOLDS):
        tr = np.flatnonzero(groups != k)
        te = np.flatnonzero(groups == k)
        if len(te) != n // FOLDS:
            raise ValueError("All folds must have equal size.")
        yield k, tr, te


def nearest_distance(xy, groups):
    """Euclidean distance from each out-of-fold cell to the closest training centre."""
    nearest = np.empty(len(xy), dtype=float)
    for _, tr, te in fold_indices(groups):
        nearest[te] = cKDTree(xy[tr]).query(xy[te], k=1)[0]
    return nearest


def predict_oof(features, labels, groups, seed, trees=TREES):
    """One out-of-fold probability per cell; no tuning, fitting or scaling on test data."""
    proba = np.full(len(labels), np.nan)
    for k, tr, te in fold_indices(groups):
        if np.unique(labels[tr]).size != 2:
            raise ValueError("Both classes must be present in the training fold.")
        model = RandomForestClassifier(
            n_estimators=trees, min_samples_leaf=4, max_features=2,
            random_state=100_000 + FOLDS * seed + k, n_jobs=1,
        )
        model.fit(features[tr], labels[tr])
        proba[te] = model.predict_proba(features[te])[:, 1]
    if not np.isfinite(proba).all():
        raise RuntimeError("Missing out-of-fold predictions.")
    return proba


def metrics(labels, proba):
    """Pool all held-out predictions per scene before computing balanced accuracy."""
    pred = (proba >= 0.5).astype(np.int8)
    tn, fp, fn, tp = map(int, np.bincount(2 * labels + pred, minlength=4))
    if not (tn + fp and fn + tp):
        raise ValueError("Balanced accuracy needs both classes.")
    return dict(tn=tn, fp=fp, fn=fn, tp=tp,
                balanced_accuracy=0.5 * (tn / (tn + fp) + tp / (tp + fn)),
                accuracy=(tp + tn) / len(labels),
                brier=float(np.mean((proba - labels) ** 2)))


def evaluate_scene(seed, trees=TREES):
    scene = make_scene(seed)
    scores, maps = [], {}
    for layout in LAYOUTS:
        xy, splits = design(scene, layout)
        for protocol, groups in splits.items():
            dist = nearest_distance(xy, groups)
            for inputs in INPUTS:
                X = scene.signals
                if inputs == "signals+xy":
                    X = np.column_stack((X, xy))
                p = predict_oof(X, scene.labels, groups, seed, trees)
                scores.append(dict(
                    seed=seed, layout=layout, inputs=inputs, split=protocol,
                    train_per_fold=len(p) * (FOLDS - 1) // FOLDS,
                    test_per_fold=len(p) // FOLDS, trees=trees,
                    mean_dist_px=float(dist.mean()), p90_dist_px=float(np.quantile(dist, .9)),
                    **metrics(scene.labels, p),
                ))
                maps[(layout, protocol, inputs)] = (groups, dist, p)
    return scores, maps


def distance_breakdown(seed, maps):
    """Compare the very same cells, grouped by distance under the block split.

    Positions of the three-by-three squares give integer distances 1 through 18.
    Keep counts and errors so this check does not silently reweight rare classes.
    """
    labels = make_scene(seed).labels
    for layout in LAYOUTS:
        block_dist = maps[layout, "block", "signals"][1]
        for lo, hi in ((1, 1), (2, 4), (5, 8), (9, SIDE // TILES)):
            use = (block_dist >= lo) & (block_dist <= hi)
            for inputs in INPUTS:
                counts = {}
                for protocol in PROTOCOLS:
                    pred = maps[layout, protocol, inputs][2][use] >= 0.5
                    counts[protocol + "_errors"] = int(np.sum(pred != labels[use]))
                yield dict(seed=seed, layout=layout, inputs=inputs, min_px=lo, max_px=hi,
                           cells=int(use.sum()), **counts)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: format(v, ".10f") if isinstance(v, float) else v
                             for k, v in row.items()})


def seed_zero_rows(maps):
    """One record per location and layout, with all four out-of-fold predictions."""
    scene = make_scene(0)
    for layout in LAYOUTS:
        xy, _ = design(scene, layout)
        for i, (x, y) in enumerate(xy):
            row = dict(layout=layout, cell_id=i, x=int(x), y=int(y), label=int(scene.labels[i]))
            for protocol in PROTOCOLS:
                groups, distance, _ = maps[layout, protocol, "signals"]
                row[f"{protocol}_fold"] = int(groups[i])
                row[f"{protocol}_dist_px"] = float(distance[i])
                for inputs, suffix in zip(INPUTS, ("signals", "xy")):
                    row[f"{protocol}_p_{suffix}"] = float(maps[layout, protocol, inputs][2][i])
            yield row


def paired(rows, layout, inputs, metric="balanced_accuracy"):
    """Rows are independent scenes, columns are matched validation protocols."""
    records = {(int(r["seed"]), r["split"]): float(r[metric]) for r in rows
               if r["layout"] == layout and r["inputs"] == inputs}
    seeds = sorted({int(r["seed"]) for r in rows})
    return np.array([[records[s, p] for p in PROTOCOLS] for s in seeds])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=int, default=SCENES, help="seeds 0 through N-1")
    parser.add_argument("--jobs", type=int, default=1, help="independent scene workers")
    parser.add_argument("--out", type=Path, default=Path("output/benchmark"))
    args = parser.parse_args()
    if min(args.scenes, args.jobs) < 1:
        parser.error("--scenes and --jobs must be positive integers")
    if args.jobs > 1:
        with ProcessPoolExecutor(max_workers=min(args.jobs, args.scenes)) as pool:
            results = list(pool.map(evaluate_scene, range(args.scenes)))
    else:
        results = [evaluate_scene(seed) for seed in range(args.scenes)]

    rows = [row for scores, _ in results for row in scores]
    bins = [row for seed, (_, maps) in enumerate(results)
            for row in distance_breakdown(seed, maps)]
    demo = list(seed_zero_rows(results[0][1]))
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "scores.csv", rows)
    write_csv(args.out / "seed0.csv", demo)
    write_csv(args.out / "distance.csv", bins)
    print(f"{args.scenes} scene(s) | {len(rows) * FOLDS} fits | pooled OOF balanced accuracy")
    print("Layout      Inputs       Random    Block     Paired gap (pp)")
    for layout in LAYOUTS:
        for inputs in INPUTS:
            a, b = paired(rows, layout, inputs).T * 100
            print(f"{layout:11} {inputs:12} {a.mean():6.2f}%  {b.mean():6.2f}%   "
                  f"{(a - b).mean():+6.2f}")
    from figures import render
    render(args.out)
    print(f"Results written to {args.out}")


if __name__ == "__main__":
    main()
