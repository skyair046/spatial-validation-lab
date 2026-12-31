"""Check whether held-out binary labels can change training targets."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt as edt


def binary(values, name):
    """Avoid bitwise inversion of 0/1 integer rasters and silent NoData conversion."""
    if np.ma.is_masked(values):
        raise ValueError(f"{name} contains masked cells. Handle NoData before auditing.")
    arr = np.asarray(values)
    if arr.ndim != 2 or not arr.size or not np.isin(arr, (0, 1)).all():
        raise ValueError(f"{name} must be a non-empty 2D raster of 0/1 or bool values.")
    return arr.astype(bool, copy=False)


def split(test, buffer):
    """Buffer width is the inclusive Euclidean distance between pixel centres."""
    test = binary(test, "test")
    if not test.any() or not np.isfinite(buffer) or buffer < 0:
        raise ValueError("Provide a nonempty test region and a finite nonnegative buffer.")
    train = edt(~test) > buffer
    if not train.any():
        raise ValueError("The split leaves no training cells.")
    return train


def distance_target(labels, known, cap=20):
    """Signed distance to a known cell of the other class, clipped to ±cap.

    Positive for class 0 and negative for class 1. The unknown region is a
    query mask, never a source of class-0 or class-1 pixels. Unit: one pixel.
    """
    labels = binary(labels, "labels")
    known = binary(known, "known")
    if labels.shape != known.shape:
        raise ValueError("labels and known must have the same shape.")
    if not np.isfinite(cap) or cap <= 0:
        raise ValueError("cap must be finite and positive.")
    one, zero = known & labels, known & ~labels
    if not one.any() or not zero.any():
        raise ValueError("Both classes must be present on the known support.")
    signed = np.where(one, -edt(~zero), edt(~one))
    return np.where(known, np.clip(signed, -cap, cap), np.nan)


def changed_targets(builder, labels, train, perturb):
    """Run a deterministic builder(labels, train) before and after a label flip.

    Return a Boolean map on the original grid. A change to/from NaN counts
    as a change. The builder must recompute all label-dependent intermediates.
    """
    labels = binary(labels, "labels")
    train = binary(train, "train")
    perturb = binary(perturb, "perturb")
    if labels.shape != train.shape or labels.shape != perturb.shape:
        raise ValueError("All input rasters must have the same shape.")
    if not train.any() or (train & perturb).any():
        raise ValueError("Training cells must exist and be disjoint from the flip mask.")

    def evaluate(x):
        values = np.array(builder(x, train.copy()), dtype=float, copy=True)
        if values.shape != train.shape or np.isinf(values).any():
            raise ValueError("Return a same-shape array of finite numbers or NaNs.")
        return values

    before = evaluate(labels.copy())
    after = evaluate(labels ^ perturb)
    unchanged = (before == after) | (np.isnan(before) & np.isnan(after))
    return train & ~unchanged


@dataclass(frozen=True)
class Audit:
    train: np.ndarray
    test: np.ndarray
    full_changed: np.ndarray
    masked_changed: np.ndarray
    reliable: np.ndarray

    def counts(self):
        return {
            "train": int(self.train.sum()),
            "full_changed": int(self.full_changed.sum()),
            "masked_changed": int(self.masked_changed.sum()),
            "reliable": int(self.reliable.sum()),
            "excluded": int((self.train & ~self.reliable).sum()),
        }


def audit(labels, test, *, buffer=4, cap=20, flip="test"):
    """Compare two pipelines on identical training cells, THEN check reliability."""
    labels = binary(labels, "labels")
    test = binary(test, "test")
    if labels.shape != test.shape:
        raise ValueError("labels and test must have the same shape.")
    train = split(test, buffer)
    masks = {"test": test, "buffer": ~train & ~test, "all": ~train}
    if flip not in masks:
        raise ValueError("flip must be 'test', 'buffer', or 'all' (test + buffer).")
    perturb = masks[flip]

    def full_map(y, support):
        return distance_target(y, np.ones_like(support), cap)

    def train_only(y, support):
        return distance_target(y, support, cap)

    full_changed = changed_targets(full_map, labels, train, perturb)
    masked_changed = changed_targets(train_only, labels, train, perturb)

    # An unknown pixel cannot shorten the clipped distance if it is no
    # closer than the known answer. A tie cannot change the scalar distance.
    masked = train_only(labels, train)
    reliable = train & (edt(train) >= np.abs(masked))
    return Audit(train, test, full_changed, masked_changed, reliable)
