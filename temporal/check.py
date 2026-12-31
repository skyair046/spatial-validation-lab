"""Run the snow routines on identical forcing, comparing every day and column."""
import argparse
import csv
import math
from pathlib import Path
import random
import shutil
import subprocess
from tempfile import TemporaryDirectory

from .snow import Day, Parameters, simulate

MODULE = Path(__file__).resolve().parent
ROOT = MODULE.parent
DOCS = ROOT / "docs" / "temporal"
TOL = 1e-10  # absolute, mm
HEADER = ("case", "day", *Day._fields)


def event():
    with (DOCS / "event.csv").open(encoding="utf-8", newline="") as stream:
        data = list(csv.DictReader(stream))
    if [int(row["day"]) for row in data] != list(range(1, len(data) + 1)):
        raise ValueError("Days must start at one and be consecutive")
    return ([float(r["precip_mm"]) for r in data],
            [float(r["temp_c"]) for r in data], Parameters())


def samples():
    """A readable event, then 100 repeatable artificial years, each starting empty."""
    yield event()
    rng = random.Random(1729)
    for i in range(100):
        params = Parameters(tt=rng.randint(-8, 8) / 4, cfmax=rng.randint(4, 20) / 4,
                            sfcf=(.8, 1., 1.2)[i % 3], cwh=(0., .05, .1, .2)[i % 4],
                            cfr=(0., .05, .1)[(i // 4) % 3])
        precip = [rng.randint(1, 160) / 10 if rng.random() < .42 else 0. for _ in range(365)]
        temp = [round(12 * math.cos(2 * math.pi * d / 365) + rng.uniform(-7, 7), 1)
                for d in range(365)]
        temp[120] = params.tt
        yield precip, temp, params


def validate_stores(p, t, params, days):
    """Check daily and cumulative mass residuals independently of the other language."""
    previous = 0.
    residuals = []
    for rain, temp, state in zip(p, t, days, strict=True):
        if not all(math.isfinite(v) and v >= 0 for v in state):
            raise ValueError("Non-finite or negative state or flux")
        if state.liquid > params.cwh * state.solid + TOL:
            raise ValueError("Liquid holding capacity exceeded")
        supplied = rain * params.sfcf if temp < params.tt else rain
        stored = state.solid + state.liquid
        residuals.append((previous + supplied) - (stored + state.release))
        previous = stored
    worst = max(max(map(abs, residuals)), abs(math.fsum(residuals)))
    if worst > TOL:
        raise ValueError(f"Water balance error: {worst:g} mm")
    return worst


def numeric_output(file):
    with file.open(encoding="utf-8", newline="") as stream:
        return [(int(r[0]), int(r[1]), Day(*map(float, r[2:]))) for r in csv.reader(stream)]


def run_engine(cases, engine, executable=None):
    """A fresh work directory prevents stale outputs and excludes local research files."""
    exe = executable or shutil.which(engine) or (shutil.which("octave-cli") if engine == "octave" else None)
    if not exe:
        raise SystemExit(f"Cannot find {engine}; install it or use --executable PATH.")
    with TemporaryDirectory(prefix="snow-check-") as folder:
        work = Path(folder)
        for name in ("snow.m", "run_cases.m"):
            shutil.copyfile(MODULE / name, work / name)
        with (work / "forcing.txt").open("w", encoding="ascii", newline="\n") as stream:
            for k, (p, t, params) in enumerate(cases):
                for i, (precip, temp) in enumerate(zip(p, t, strict=True), 1):
                    row = (k, i, precip, temp, *params)
                    stream.write(" ".join(format(v, ".17g") for v in row) + "\n")
        args = ["-sd", str(work), "-batch", "run_cases"] if engine == "matlab" else ["-qf", "--eval", "run_cases"]
        subprocess.run([exe, *args], cwd=work, check=True)
        return numeric_output(work / "m_output.csv")


def compare(cases, other):
    max_gap = [0.] * len(Day._fields)
    balance = 0.
    results = []
    offset = 0
    for k, (p, t, par) in enumerate(cases):
        rows = simulate(p, t, par)
        m_rows = []
        for i, row in enumerate(rows, 1):
            if offset >= len(other) or other[offset][:2] != (k, i):
                raise ValueError(f"Missing or misaligned case {k}, day {i}")
            m = other[offset][2]
            m_rows.append(m)
            for j, (left, right) in enumerate(zip(row, m, strict=True)):
                gap = abs(left - right)
                if not math.isfinite(gap) or gap > TOL:
                    raise ValueError(f"Case {k}, day {i}, {Day._fields[j]}: {gap:g} mm")
                max_gap[j] = max(max_gap[j], gap)
            offset += 1
        balance = max(balance, validate_stores(p, t, par, rows), validate_stores(p, t, par, m_rows))
        results.append(rows)
    if offset != len(other):
        raise ValueError("Unexpected extra rows")
    return max_gap, balance, results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--engine", choices=["reference", "matlab", "octave"], default="reference")
    ap.add_argument("--executable", help="Path to the requested MATLAB or Octave executable")
    args = ap.parse_args()
    if args.engine == "reference":
        cases = [event()]
        other = numeric_output(DOCS / "octave-event.csv")
        print("Reading the frozen Octave example; no second runtime started.")
    else:
        cases = list(samples())
        other = run_engine(cases, args.engine, args.executable)
    gaps, balance, results = compare(cases, other)
    out = ROOT / "output" / "temporal" / "parity"
    out.mkdir(exist_ok=True)
    with (out / "event.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(HEADER)
        for i, row in enumerate(results[0], 1):
            w.writerow([0, i, *(format(x, ".12g") for x in row)])
    print(f"PASS: {len(cases)} cases; {len(other):,} days; {len(other) * len(gaps):,} comparisons")
    print("Maximum absolute gaps (mm):", dict(zip(Day._fields, gaps)))
    print(f"Largest water balance residual (mm): {balance:.3g}; tolerance: {TOL:g}")


if __name__ == "__main__":
    main()
