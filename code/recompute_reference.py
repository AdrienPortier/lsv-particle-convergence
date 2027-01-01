"""Fine-time LSV reference simulations. Requires CuPy with a working CUDA runtime."""
from argparse import ArgumentParser
import gc
import json
import math
import os
from pathlib import Path
import tempfile
import time

os.environ.setdefault("CUPY_ACCELERATORS", "cub")

import cupy as cp
import numpy as np


MODELS = {
    "bergomi": (False, 2.0, 1.0, -0.7, 0.0, 1e9),
    "capped": (False, 2.5, 1.0, -0.7, 0.1, 10.0),
    "capped1": (False, 2.5, 1.0, -1.0, 0.1, 10.0),
    "rough": (True, 1.5, 0.1, -0.7, 0.0, 1e9),
}
THREADS = 256
GRID = np.linspace(-0.6, 0.45, 106)
STRIKES = (0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3)
KERNEL_NAMES = ("fill_rough_noise", "diagnostic_normals", "deposit", "reduce_nodes", "advance")


def kernels():
    code = Path(__file__).with_name("reference_kernels.cu").read_text(encoding="utf-8-sig")
    module = cp.RawModule(code=code, options=("--std=c++14",), name_expressions=KERNEL_NAMES)
    return {name: module.get_function(name) for name in KERNEL_NAMES}


def blocks_for(n):
    return ((n + THREADS - 1) // THREADS,)


def rough_weights(steps, hurst):
    dt = 1.0 / steps
    edges = np.arange(steps + 1, dtype=np.float64) * dt
    exponent = hurst + 0.5
    return np.sqrt(2 * hurst) * np.diff(edges**exponent) / (exponent * dt)


def rough_projection(kernel, offset, batch, steps, stride, seed, rho, kernel_fft):
    sqrt_h = np.float32(math.sqrt(1 / steps))
    rho2 = np.float32(math.sqrt(1 - rho**2))
    fft_size = 2 * steps
    innovations = cp.empty((batch, fft_size), dtype=cp.float32)
    kernel(
        blocks_for(batch * fft_size), (THREADS,),
        (
            innovations, np.int32(batch), np.int32(steps), np.int32(fft_size), np.int32(offset),
            np.int32(stride), np.uint32(seed), np.float32(rho), rho2, sqrt_h,
        ),
    )
    transform = cp.fft.rfft(innovations, axis=1)
    transform *= kernel_fft[None, :]
    return cp.fft.irfft(transform, n=fft_size, axis=1)[:, :steps]


def fill_rough_file(data, library, count, steps, stride, seed, rho, weights):
    kernel_fft = cp.fft.rfft(cp.asarray(weights, dtype=cp.float32), n=2 * steps)
    # The file stores single-precision rough log factors, not truncated volatilities.
    # Batches of paths keep the FFT working set bounded independently of N.
    batch_size = min(8192, max(256, (2**24 // (2 * steps)) // 256 * 256))
    for offset in range(0, count, batch_size):
        batch = min(batch_size, count - offset)
        panel = rough_projection(library["fill_rough_noise"], offset, batch, steps, stride, seed, rho, kernel_fft)
        data[:, offset : offset + batch] = cp.asnumpy(panel.T, order="C")
    data.flush()
    cp.fft.config.get_plan_cache().clear()
    cp.get_default_memory_pool().free_all_blocks()


def saved_step_indices(steps):
    anchors = {round(j * steps / 10) for j in range(1, 11)}
    indices = set(anchors)
    indices.update(max(0, k - 1) for k in anchors)
    for count in (100, 200, 400, 800):
        if steps % count == 0:
            indices.update(j * steps // 10 - steps // count for j in range(1, 11))
    return indices


def simulate_price(
    library, count, steps, stride, seed, model, eps, rough_data=None, full_trace=False,
):
    is_rough, beta, rate_or_hurst, rho, lower, upper = MODELS[model]
    rho2 = math.sqrt(1 - rho**2)
    power = 1 / steps
    sqrt_h = math.sqrt(power)
    center = math.ceil(2.4 / eps)
    nodes = 2 * center + 2
    deposition_blocks = min(384, max(1, (count + 511) // 512))
    x = cp.zeros(count, dtype=cp.float32)
    variance = cp.ones_like(x)
    ou = cp.zeros_like(x)
    x_half = cp.zeros_like(x)
    max_x = cp.zeros_like(x)
    masses = cp.zeros(nodes, dtype=cp.float64)
    weighted = cp.zeros_like(masses)
    reciprocal = cp.zeros(nodes, dtype=cp.float32)
    partial = cp.empty((deposition_blocks, 2 * nodes), dtype=cp.float32)
    nodal_x = (np.arange(nodes) - center) * eps
    save = saved_step_indices(steps)
    h32 = np.float32(power)
    sig_shift = np.asarray(0.05 * np.exp(-4 * (np.arange(steps) + 0.5) * power), dtype=np.float32)
    if is_rough:
        factor_variances = np.cumsum(rough_weights(steps, rate_or_hurst)**2) * power
    else:
        factor_variances = -np.expm1(-2 * rate_or_hurst * (np.arange(steps) + 1) * power) / (2 * rate_or_hurst)
    variance_shift = np.asarray(0.5 * beta**2 * factor_variances, dtype=np.float32)
    persist = np.float32(math.exp(-rate_or_hurst * power))
    innovation = np.float32(math.sqrt(-math.expm1(-2 * rate_or_hurst * power) / (2 * rate_or_hurst)))
    rough_chunk_start = -1
    rough_chunk = cp.empty(1, dtype=cp.float32)
    rough_block_length = 96
    profiles = {}

    for k in range(steps + 1):
        if k != 0:
            library["deposit"](
                (deposition_blocks,), (THREADS,),
                (x, variance, partial, np.int32(count), np.int32(center), np.int32(nodes), np.float32(1 / eps)),
                shared_mem=2 * nodes * 4,
            )
            library["reduce_nodes"](
                blocks_for(nodes), (THREADS,),
                (partial, reciprocal, masses, weighted, np.int32(count), np.int32(nodes), np.int32(deposition_blocks)),
            )
        if k in save:
            j_data, a_data, b_data = [cp.asnumpy(y) for y in (reciprocal, masses, weighted)]
            if not np.all(np.isfinite(b_data)) or abs(a_data.sum() - 1) > 2e-6:
                raise ArithmeticError(f"Invalid nodal mass at step {k}")
            profiles[k] = [np.interp(GRID, nodal_x, arr).tolist() for arr in (j_data, a_data, b_data)]
        if k == steps:
            break

        if is_rough and (k % rough_block_length == 0):
            rough_chunk_start = k
            rough_chunk = cp.asarray(rough_data[k : min(k + rough_block_length, steps)])
        library["advance"](
            blocks_for(count), (THREADS,),
            (
                x, variance, ou, max_x, x_half, reciprocal, rough_chunk,
                np.int32(count), np.int32(center), np.int32(nodes), np.float32(1 / eps),
                np.int32(k), np.int32(stride), np.uint32(seed), np.int32(is_rough),
                np.int32(k - rough_chunk_start if is_rough else 0),
                np.int32(k + 1 == steps // 2), np.int32((k + 1) % (steps // 10) == 0),
                np.float32(rho), np.float32(rho2), np.float32(sqrt_h), h32,
                sig_shift[k], persist, innovation, np.float32(beta),
                variance_shift[k], np.float32(lower), np.float32(upper),
            ),
        )

    if full_trace:
        return cp.asnumpy(x), cp.asnumpy(variance), cp.asnumpy(x_half), cp.asnumpy(max_x), profiles

    spot = cp.exp(x.astype(cp.float64))
    payoff = cp.maximum(spot - 1, 0)
    forward_start = cp.maximum(cp.expm1(x.astype(cp.float64) - x_half), 0).mean()
    up_out = (payoff * (max_x < float(math.log(1.25)))).mean()
    call_prices = [float(cp.maximum(spot - strike, 0).mean()) for strike in STRIKES]
    stats = {
        "call_prices": call_prices,
        "forward_start": float(forward_start),
        "up_out": float(up_out),
        "mean_spot": float(spot.mean()),
    }
    return stats, profiles


def validate(library):
    count = 768
    steps = 80
    stride = 2
    seed = 5599
    for model in ("bergomi", "capped1", "rough"):
        rough, beta, rate_or_hurst, rho, lower, upper = MODELS[model]
        rho2 = math.sqrt(1 - rho**2)
        price = cp.empty((steps, count), dtype=cp.float32)
        factor = cp.empty_like(price)
        library["diagnostic_normals"](
            blocks_for(steps * count), (THREADS,),
            (price, factor, np.int32(count), np.int32(steps), np.int32(stride),
             np.uint32(seed), np.float32(rho), np.float32(rho2)),
        )
        price, factor = price.get().astype(np.float64), factor.get().astype(np.float64)
        if rough:
            weights = rough_weights(steps, rate_or_hurst)
            expected_rough = np.stack([
                np.convolve(factor[:, j] / math.sqrt(steps), weights)[:steps]
                for j in range(count)
            ], axis=1)
            kernel_fft = cp.fft.rfft(cp.asarray(weights, dtype=cp.float32), n=2 * steps)
            actual_rough = rough_projection(
                library["fill_rough_noise"], 0, count, steps, stride, seed, rho, kernel_fft
            ).T.get()
            err = np.max(np.abs(actual_rough - expected_rough))
            np.testing.assert_allclose(actual_rough, expected_rough, atol=3e-6, rtol=2e-6)
            print(f"rough factor: max absolute FFT-vs-direct discrepancy {err:.3g}", flush=True)
            fixed_variances = np.cumsum(weights**2) / steps
        else:
            actual_rough = None
            fixed_variances = -np.expm1(-2 * rate_or_hurst * (np.arange(steps) + 1) / steps) / (2 * rate_or_hurst)

        eps = 0.2 * count**(-0.2)
        result = simulate_price(library, count, steps, stride, seed, model, eps, actual_rough, full_trace=True)
        dx, da, dx_half, dx_max, gpu_profiles = result
        x = np.zeros(count)
        a = np.ones(count)
        z = np.zeros(count)
        x_max = np.zeros(count)
        center = math.ceil(2.4 / eps)
        nodes = 2 * center + 2
        for k in range(steps + 1):
            u = np.clip(x / eps + center, 0.0, nodes - 1.001)
            j = u.astype(int)
            f = u - j
            mass = np.bincount(j, 1-f, nodes) + np.bincount(j + 1, f, nodes)
            weighted = np.bincount(j, a*(1-f), nodes) + np.bincount(j + 1, a*f, nodes)
            reciprocal = np.divide(mass, weighted, out=np.zeros_like(mass), where=weighted > 0)
            if k in gpu_profiles:
                nodal_x = (np.arange(nodes) - center) * eps
                rg, ag, bg = np.asarray(gpu_profiles[k])
                np.testing.assert_allclose(ag, np.interp(GRID, nodal_x, mass/count), atol=1e-6, rtol=3e-4)
                np.testing.assert_allclose(bg, np.interp(GRID, nodal_x, weighted/count), atol=3e-6, rtol=4e-4)
            if k == steps:
                break
            sigma = 0.2 * (1 - 0.5 * np.tanh(2*x)) + 0.05 * np.exp(-4 * (k + 0.5) / steps)
            g = (1 - f) * reciprocal[j] + f * reciprocal[j + 1]
            c = sigma**2 * g * a
            x += np.sqrt(c / steps) * price[k] - c / (2 * steps)
            if rough:
                z = expected_rough[k]
            else:
                persistence = np.exp(-rate_or_hurst / steps)
                innovation = np.sqrt(-np.expm1(-2 * rate_or_hurst / steps) / (2 * rate_or_hurst))
                z = persistence * z + innovation * factor[k]
            a = np.clip(np.exp(beta*z - 0.5*beta**2*fixed_variances[k]), lower, upper)
            if (k + 1) % (steps // 10) == 0:
                x_max = np.maximum(x_max, x)
            if k + 1 == steps // 2:
                x_half = x.copy()
        np.testing.assert_allclose(dx, x, atol=4e-6, rtol=1e-5)
        np.testing.assert_allclose(da, a, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(dx_half, x_half, atol=4e-6, rtol=1e-5)
        np.testing.assert_allclose(dx_max, x_max, atol=4e-6, rtol=1e-5)
        print(f"{model}: max price-path discrepancy {np.max(np.abs(dx-x)):.3g}", flush=True)


def run_one(library, model, count, steps, fine_steps, seed, output):
    stride = fine_steps // steps
    filename = output / f"{model}_N{count}_nh{steps}_seed{seed}.json"
    if filename.exists():
        existing = json.loads(filename.read_text(encoding="utf-8"))
        if existing["fine_steps"] != fine_steps:
            raise ValueError(f"Conflicting Gaussian clock for {filename}")
        print(f"Found complete {filename.name}", flush=True)
        return
    eps = 0.1 * count**(-0.2)
    ref_time = time.perf_counter()
    noise_time = 0.0
    is_rough, _, hurst, rho, _, _ = MODELS[model]
    print(f"Starting {model} N={count} steps={steps} seed={seed}", flush=True)
    if is_rough:
        # Use a job-specific disk backing store. It is closed and removed after the run.
        with tempfile.TemporaryDirectory(prefix="rough-", dir=output) as temp:
            path = Path(temp) / "projection.float32"
            projection = np.memmap(path, dtype=np.float32, mode="w+", shape=(steps, count))
            try:
                fill_rough_file(projection, library, count, steps, stride, seed, rho, rough_weights(steps, hurst))
                noise_time = time.perf_counter() - ref_time
                print(f"  rough projection ready in {noise_time:.1f} s", flush=True)
                stats, curves = simulate_price(library, count, steps, stride, seed, model, eps, projection)
            finally:
                cp.cuda.get_current_stream().synchronize()
                projection._mmap.close()
                del projection
    else:
        stats, curves = simulate_price(library, count, steps, stride, seed, model, eps)

    elapsed = time.perf_counter() - ref_time
    result = {
        "model": model, "N": count, "nh": steps, "fine_steps": fine_steps, "eps": eps,
        "seed": seed, "xs": GRID.tolist(), "stats": stats, "profiles": curves,
        "wall_seconds": elapsed, "rough_projection_seconds": noise_time,
    }
    temporary = filename.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    os.replace(temporary, filename)
    cp.get_default_memory_pool().free_all_blocks()
    gc.collect()
    print(f"  complete in {elapsed:.1f} s, forward={stats['forward_start']:.6f}, barrier={stats['up_out']:.6f}", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, nargs="+")
    parser.add_argument("--sizes", type=int, nargs="+", required=False)
    parser.add_argument("--steps", type=int, nargs="+")
    parser.add_argument("--clock", type=int)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "reference-runs")
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    library = kernels()
    if args.validate:
        validate(library)
    if not args.model:
        return
    if not args.steps or not args.clock or not args.seeds:
        parser.error("--steps, --clock and --seeds are needed for reference runs")
    if any(nh % 10 or args.clock % nh for nh in args.steps):
        parser.error("step counts must be multiples of ten and divide the common Gaussian clock")
    if args.sizes and len(args.sizes) != len(args.model):
        parser.error("--sizes must give one particle count for each model")
    args.output.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        for i, model in enumerate(args.model):
            count = args.sizes[i] if args.sizes else (640000 if model == "rough" else 2560000)
            for steps in args.steps:
                run_one(library, model, count, steps, args.clock, seed, args.output)


if __name__ == "__main__":
    main()
