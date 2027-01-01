"""Rebuild leverage diagnostics, option errors and table timings against new references."""
from argparse import ArgumentParser
import importlib.util
import json
from pathlib import Path
import numpy as np


MODELS = ("bergomi", "capped", "capped1", "rough")
LABELS = ("Bergomi", "Capped Bergomi", r"Capped Bergomi, $\rho=-1$", "Rough Bergomi")
SIZES = (10_000, 40_000, 160_000, 640_000)
ESTIMATORS = ("1.0", "0.08", "-1.0")
DATE_INDEX = np.arange(2, 11)
GRID = np.linspace(-0.6, 0.45, 106)
TEX_N = (r"10^4", r"4\times10^4", r"1.6\times10^5", r"6.4\times10^5")
FINE = {m: (3200 if m == "rough" else 6400) for m in MODELS}


def loads(pattern):
    return [json.loads(p.read_bytes()) for p in sorted(pattern)]


def market_weights(source):
    spec = importlib.util.spec_from_file_location("particle", source / "code" / "particle.py")
    particle = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(particle)
    particle.sig = particle.sig.py_func
    x, p = particle.density(100, 1.0)
    weights = []
    for j in DATE_INDEX:
        probability = p[10*j - 1]
        lower, upper = np.interp([0.01, 0.99], np.cumsum(probability), x)
        values = np.interp(GRID, x, probability) * ((GRID >= lower) & (GRID <= upper))
        weights.append(values / values.sum() / 9)
    return np.array(weights)


def old_reference(data, model):
    n = 640_000 if model == "rough" else 2_560_000
    items = loads(data.glob(f"{model}_lam1.0_N{n}_e0.1_nh*_s*.json"))
    nh = items[0]["nh"]
    profiles = np.array([profile for item in items for profile in item["curves"]])
    market_x = np.arange(1, 11) / 10 - 1/nh
    values = np.array([run for item in items for run in item["vals"]])
    def at(nh_run):
        sums = profiles.sum(axis=0)
        ref = sums[:, 2] / np.maximum(sums[:, 1], 1e-300)
        points = DATE_INDEX/10 - 1/nh_run
        return np.array([np.interp(points, market_x, ref[:, x]) for x in range(len(GRID))]).T
    return at, values[:, [7, 8]]


def fine_reference(directory, model, steps, seeds):
    n = 640_000 if model == "rough" else 2_560_000
    paths = [directory / f"{model}_N{n}_nh{steps}_seed{seed}.json" for seed in seeds]
    items = [json.loads(path.read_bytes()) for path in paths]
    assert all(item["model"] == model and item["N"] == n and item["nh"] == steps
               and item["seed"] == seed for item, seed in zip(items, seeds))
    def pooled(indices, items=items):
        parts = np.array([[item["profiles"][str(idx)] for idx in indices] for item in items])
        masses = parts[:, :, 1].sum(axis=0)
        weighted = parts[:, :, 2].sum(axis=0)
        return np.divide(weighted, masses, out=np.zeros_like(weighted), where=masses > 0)
    def at(nh_run, select=items):
        indices = [int(j * steps // 10) - steps // nh_run for j in DATE_INDEX]
        if steps % nh_run:
            raise ValueError(f"{steps} must be a multiple of recording mesh {nh_run}")
        return pooled(indices, select)
    stats = np.array([[item["stats"]["forward_start"], item["stats"]["up_out"]] for item in items])
    return at, pooled, stats, items


def load_runs(data, model, estimator, n, eps0=0.2):
    entries = loads(data.glob(f"{model}_lam{estimator}_N{n}_e{eps0}_nh*_s*.json"))
    if not entries:
        return None
    nh = entries[0]["nh"]
    assert all(item["nh"] == nh for item in entries)
    j = np.array([curve for item in entries for curve in item["curves"]])[:, 1:, 0]
    with np.errstate(divide="ignore"):
        value = 1/j
    prices = np.array([run for item in entries for run in item["vals"]])[:, [7, 8]]
    return nh, value, prices


def rmse(weights, estimates, reference):
    mask = weights > 0
    if np.any(~np.isfinite(reference[mask])) or np.any(reference[mask] <= 0):
        raise ValueError("Invalid reference at an active diagnostic site")
    if np.any(~np.isfinite(estimates[..., mask])):
        raise ValueError("Empty estimator at an active diagnostic site")
    rel = estimates[..., mask] / reference[mask] - 1
    return 100 * float(np.sqrt(np.mean(np.sum(rel**2 * weights[mask], axis=-1))))


def formatted(data, g="%.4g"):
    return " ".join(f"({g % x},{g % y})" for x, y in data)


def target_time(errors, raw_times, target):
    if errors[0] <= target:
        return "$<$" + f"{raw_times[0]:.2g}"
    for i in range(1, len(errors)):
        if errors[i] <= target < errors[i - 1]:
            fraction = np.log(target / errors[i - 1]) / np.log(errors[i] / errors[i - 1])
            return f"{(raw_times[i - 1] * (raw_times[i] / raw_times[i - 1])**fraction):.2g}"
    return "---"


def calculate(source, references, seeds):
    data = source / "data"
    weights = market_weights(source)
    result = {"series": {}, "calibration": {}, "smile": {}, "bandwidth": {}, "options": {}}
    raw_timing = json.loads((data / "timing.json").read_bytes())
    for model in MODELS:
        steps = FINE[model]
        ref, profiles, values, objects = fine_reference(references, model, steps, seeds)
        old, old_values = old_reference(data, model)
        nh_compare = 400 if model == "rough" else 800
        coarse_ref, _, coarse_values, _ = fine_reference(references, model, steps//2, seeds)
        fine_eval = ref(nh_compare)
        half = len(seeds)//2
        diff = values - coarse_values
        result["calibration"][model] = dict(
            steps=steps,
            old_shift=rmse(weights, old(nh_compare), fine_eval),
            paired_shift=rmse(weights, coarse_ref(nh_compare), fine_eval),
            half_disagreement=100 * float(np.sqrt(np.sum(
                weights[weights > 0] * (
                    (ref(nh_compare, objects[:half]) - ref(nh_compare, objects[half:]))[weights > 0]
                    / fine_eval[weights > 0]
                )**2
            ))),
            fine_option_se=(values.std(axis=0, ddof=1)/np.sqrt(len(values))).tolist(),
            time_option_shift=diff.mean(axis=0).tolist(),
            time_option_se=(diff.std(axis=0, ddof=1)/np.sqrt(len(diff))).tolist(),
            old_option=old_values.mean(axis=0).tolist(),
            fine_option=values.mean(axis=0).tolist(),
        )
        result["series"][model] = {}
        result["options"][model] = {}
        for estimator in ESTIMATORS:
            available = []
            for n in SIZES:
                run = load_runs(data, model, estimator, n)
                if run is None:
                    continue
                nh, estimate, prices = run
                error = rmse(weights, estimate, ref(nh))
                old_error = rmse(weights, estimate, old(nh))
                intermediate_error = rmse(weights, estimate, coarse_ref(nh))
                option = 1e4*np.sqrt(((prices-values.mean(axis=0))**2).mean(axis=0))
                available.append(dict(n=n, error=error, old_error=old_error, intermediate_error=intermediate_error, option=option.tolist()))
            if available:
                observed_n = [x["n"] for x in available]
                new_slope = np.polyfit(np.log(observed_n), np.log([x["error"] for x in available]), 1)[0]
                old_slope = np.polyfit(np.log(observed_n), np.log([x["old_error"] for x in available]), 1)[0]
                intermediate_slope = np.polyfit(np.log(observed_n), np.log([x["intermediate_error"] for x in available]), 1)[0]
                result["series"][model][estimator] = dict(
                    points=available, new_slope=new_slope, old_slope=old_slope,
                    intermediate_slope=intermediate_slope,
                )
        if model == "capped":
            result["timing"] = {}
            for estimator in ESTIMATORS:
                errors = [x["error"] for x in result["series"][model][estimator]["points"]]
                times = [raw_timing[estimator][str(n)] for n in SIZES]
                result["timing"][estimator] = [target_time(errors, times, t) for t in (4,2,1)]
            for estimator in ("1.0", "-1.0"):
                series = []
                for eps0 in (0.025, 0.05, 0.1, 0.2, 0.4, 0.8):
                    nh, estimate, _ = load_runs(data, model, estimator, 40000, eps0)
                    series.append((eps0 * 40000**(-0.2), rmse(weights, estimate, ref(nh))))
                result["bandwidth"][estimator] = series
            for j in (5, 10):
                estimate = profiles([steps*j//10])[0]
                show = (GRID > -.551) & (GRID < .4)
                result["smile"][str(j)] = [(x, y) for x, y in zip(GRID[show], estimate[show])]
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("references", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(5100, 5108)))
    args = parser.parse_args()
    response = calculate(args.source, args.references, args.seeds)
    args.output.write_text(json.dumps(response, indent=2, allow_nan=False), encoding="utf-8")
    for model, stats in response["calibration"].items():
        print(model, stats)
        for estimator, summary in response["series"][model].items():
            print(estimator, formatted([(p["n"], p["error"]) for p in summary["points"]]),
                  f'{summary["old_slope"]:.5f} -> {summary["new_slope"]:.5f}')
