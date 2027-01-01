"""Recompute the manuscript's terminal implied-volatility table from saved runs."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr


MODELS = (("bergomi", "Bergomi"), ("capped", "Capped Bergomi"))
ESTIMATORS = ("1.0", "0.08", "-1.0")
SIZES = ((10000, r"10^4"), (40000, r"4\times10^4"),
         (160000, r"1.6\times10^5"), (640000, r"6.4\times10^5"))


def put_price(strike, volatility):
    d1 = -np.log(strike) / volatility + volatility / 2
    return strike * ndtr(volatility - d1) - ndtr(-d1)


def call_price(strike, volatility):
    d1 = -np.log(strike) / volatility + volatility / 2
    return ndtr(d1) - strike * ndtr(d1 - volatility)


def diagnostics(data_dir, model, n, estimator):
    pattern = f"{model}_lam{estimator}_N{n}_e0.2_nh*_s*.json"
    runs = [json.loads(path.read_bytes()) for path in sorted(data_dir.glob(pattern))]
    if not runs:
        raise FileNotFoundError(pattern)
    target = np.array(runs[0]["iv"])[[0, 3, 6]]
    values = np.array([row for run in runs for row in run["vals"]])
    implied = values[:, [0, 3, 6]].copy()
    if not np.all(np.isfinite(implied)) or not np.all(np.isfinite(values[:, 9])):
        raise ValueError(f"Run data contain missing values for {pattern}")
    # Reconstruct the run's actual call premiums, then apply empirical parity.
    strike = 0.7
    puts = call_price(strike, implied[:, 0]) - values[:, 9] + strike
    implied[:, 0] = [
        brentq(lambda vol: put_price(strike, vol) - premium, 1e-4, 4)
        for premium in puts
    ]
    squared = ((implied - target) * 1e4) ** 2
    rmse = np.sqrt(squared.mean(axis=0))
    mcse = squared.std(axis=0, ddof=1) / (2 * rmse * np.sqrt(len(values)))
    return rmse, mcse


def make_rows(data_dir):
    lines = []
    for model, label in MODELS:
        if lines:
            lines.append(r"\midrule")
        lines.append(r"\multicolumn{10}{@{}l}{" + label + r"}\\")
        for n, n_label in SIZES:
            results = [diagnostics(data_dir, model, n, estimator) for estimator in ESTIMATORS]
            cells = [
                rf"\IVerror{{{rmse[strike]:.1f}}}{{{mcse[strike]:.1f}}}"
                for strike in range(3)
                for rmse, mcse in results
            ]
            lines.append(f"${n_label}$ & " + " & ".join(cells) + r"\\")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    output = make_rows(args.data) + "\n"
    if args.out:
        args.out.write_text(output, encoding="utf-8")
    else:
        print(output, end="")
