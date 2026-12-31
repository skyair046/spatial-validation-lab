"""Experiment 03: roll forward by one snow season without seeing its snow targets.

Run from the repository root: python -m temporal.holdout
The test weather is supplied. This is a conditional hindcast, not a weather forecast.
"""
import argparse
import csv
from dataclasses import dataclass
from math import cos, fsum, isfinite, pi, sqrt
from pathlib import Path
from random import Random

from .snow import Parameters, simulate

DAYS = 365
SEASONS = 6
SEED = 42
ROOT = Path(__file__).resolve().parents[1]
GRID = tuple(Parameters(i / 4, j / 4) for i in range(-12, 13) for j in range(2, 41))


@dataclass(frozen=True)
class Series:
    precip: tuple
    temp: tuple
    target: tuple

    def __post_init__(self):
        n = len(self.precip)
        if not n or len(self.temp) != n or len(self.target) != n or n % DAYS:
            raise ValueError("Expected equal vectors of complete 365-day seasons.")
        if not all(isfinite(v) for v in self.target):
            raise ValueError("Targets must be finite.")

    def before(self, end):
        return Series(self.precip[:end], self.temp[:end], self.target[:end])


def synthetic(seed=SEED):
    """The target mixes two temperature bands; the fitted model has only one."""
    rng = Random(seed)
    p, t = [], []
    anomaly = 0.
    for _ in range(SEASONS):
        offset = rng.uniform(-2, 2)
        for day in range(DAYS):
            anomaly = .76 * anomaly + rng.gauss(0, 2.2)
            cycle = 5 - 12 * cos(2 * pi * (day - 144) / DAYS)
            t.append(round(cycle + offset + anomaly, 2))
            wet = rng.random() < .37
            p.append(round(rng.gammavariate(1.6, 3.4), 2) if wet else 0.)
    bands = [simulate(p, [v + shift for v in t], Parameters(.5, 3.))
             for shift in (-1.6, 1.6)]
    y = tuple((a.solid + b.solid) / 2 for a, b in zip(*bands, strict=True))
    return Series(tuple(p), tuple(t), y)


def rmse(y, pred):
    return sqrt(fsum((a - b)**2 for a, b in zip(y, pred, strict=True)) / len(y))


def fit(past, grid=GRID):
    """Minimize daily RMSE on a training prefix only. First grid entry wins a tie."""
    def error(params):
        days = simulate(past.precip, past.temp, params)
        return rmse(past.target, (d.solid for d in days))

    return min(grid, key=error)


def predict(past, future_p, future_t, grid=GRID):
    """Receive future weather only, never the snow targets used for scoring."""
    par = fit(past, grid)
    history = simulate(past.precip, past.temp, par)
    state = history[-1][:2]  # solid and liquid stores continue across the cutoff
    test = simulate(future_p, future_t, par, initial=state)
    # Mean solid storage on this calendar day in the earlier seasons.
    baseline = [fsum(past.target[d::DAYS]) / (len(past.target) // DAYS) for d in range(DAYS)]
    return par, baseline, history, test


def evaluate(series, grid=GRID):
    """Refit at each origin. Seasons 1 and 2 are the initial calibration period."""
    if len(series.target) < 3 * DAYS:
        raise ValueError("Need two past seasons and one later season.")
    scores, daily, cases = [], [], []
    for start in range(2 * DAYS, len(series.target), DAYS):
        stop = start + DAYS
        k = start // DAYS + 1
        future_p, future_t = series.precip[start:stop], series.temp[start:stop]
        past = series.before(start)
        par, baseline, history, test = predict(past, future_p, future_t, grid)
        # This is the first access to targets in the test season.
        target = series.target[start:stop]
        hbv = [d.solid for d in test]
        scores.append(dict(test_season=k, training_days=start, test_days=DAYS,
                           tt_c=par.tt, cfmax=par.cfmax,
                           train_rmse_mm=rmse(past.target, [d.solid for d in history]),
                           hbv_rmse_mm=rmse(target, hbv), calendar_rmse_mm=rmse(target, baseline)))
        for i, (p, t, obs, sim, ref) in enumerate(
                zip(future_p, future_t, target, hbv, baseline, strict=True), 1):
            daily.append(dict(season=k, day=i, precip_mm=p, temperature_c=t,
                              target_mm=obs, hbv_mm=sim, calendar_mm=ref))
        cases.append((series.precip[:stop], series.temp[:stop], par))
    return scores, daily, cases


def save(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        for row in rows:
            out.writerow({k: format(v, ".12g") if isinstance(v, float) else v for k, v in row.items()})


def pooled(daily):
    truth = [r["target_mm"] for r in daily]
    return tuple(rmse(truth, [r[key] for r in daily]) for key in ("hbv_mm", "calendar_mm"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "output" / "temporal")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--engine", choices=["octave", "matlab"], help="Optional: replay fitted models in .m")
    ap.add_argument("--executable", help="Path to the chosen runtime")
    ap.add_argument("--no-plot", action="store_true", help="Use only the Python standard library")
    args = ap.parse_args()
    series = synthetic(args.seed)
    scores, daily, cases = evaluate(series)
    args.out.mkdir(parents=True, exist_ok=True)
    save(args.out / "scores.csv", scores)
    save(args.out / "daily.csv", daily)
    print(f"Seed {args.seed}: 4 expanding windows, {len(GRID)} candidates per fit")
    for r in scores:
        print(f"S{r['test_season']}: TT={r['tt_c']}, CFMAX={r['cfmax']} | "
              f"HBV {r['hbv_rmse_mm']:.2f}, calendar {r['calendar_rmse_mm']:.2f} mm")
    print("Pooled RMSE: HBV %.2f mm | calendar %.2f mm" % pooled(daily))
    if args.engine:
        from .check import compare, run_engine
        other = run_engine(cases, args.engine, args.executable)
        gaps, balance, replays = compare(cases, other)
        for i, replay in enumerate(replays):
            # Only the held-out tail contributes to the predictive score.
            tail = daily[i * DAYS:(i + 1) * DAYS]
            if any(a.solid != b["hbv_mm"] for a, b in zip(replay[-DAYS:], tail, strict=True)):
                raise ValueError("Continuous and resumed predictions differ")
        print(f"Replayed {len(other)} steps including prefixes. Max gap {max(gaps):g} mm; "
              f"balance residual {balance:.3g} mm.")
    if not args.no_plot:
        from .plot import draw
        draw(scores, daily, args.out / "holdout.png")


if __name__ == "__main__":
    main()
