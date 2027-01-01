# Convergence of the Particle Method for Calibrated Local-Stochastic Volatility Models

**Adrien Portier** · Master's student in Actuarial Science, UCLouvain, Belgium

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/lsv-particle-convergence.pdf)
[![Hexagon](https://img.shields.io/badge/Hexagon-2701.00245v1-0d7a72.svg)](https://hexagonmath.org/2701.00245v1)
[![Zenodo](https://zenodo.org/badge/DOI/10.5281/zenodo.25858454.svg)](https://doi.org/10.5281/zenodo.25858454)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0008--5975--0419-A6CE39.svg)](https://orcid.org/0009-0008-5975-0419)
[![Code license: Apache-2.0](https://img.shields.io/badge/Code-Apache--2.0-blue.svg)](LICENSE)
[![Paper license: CC BY 4.0](https://img.shields.io/badge/Paper_license-CC_BY_4.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

The [paper](paper/lsv-particle-convergence.pdf) proves particle approximation for calibrated local-stochastic volatility models whose prescribed stochastic variance may be unbounded or arbitrarily close to zero. The particle count, time step and bandwidth are taken to their limits with fixed variance bounds. Removing both bounds in a second limit gives approximation of the calibrated laws for the original variance. Both limits allow non-Markovian variance and every correlation $\rho\in[-1,1]$ between the price Brownian motion and the designated Brownian motion of the variance scenario, including $\rho=\pm1$.

Particles deposit mass at price nodes and interpolate the squared leverage with the same weights. The resulting nodal variance flux and a compensated-compactness argument identify the conditional-variance estimate in the particle limit.

## Two companion papers

| Paper | Question | Result | Preprint |
| :--- | :--- | :--- | :--- |
| **This paper:** Convergence of the Particle Method | Does a solution exist, and does the particle method find it? | Solutions exist, and the method converges to the set of all solutions. | [Hexagon](https://hexagonmath.org/2701.00245v1)<br>[Zenodo](https://doi.org/10.5281/zenodo.25858454) |
| [Uniqueness in Law](https://github.com/AdrienPortier/lsv-uniqueness-in-law) | Is there only one solution? | Yes, for a volatility updated at fixed dates, and in continuous time after a first period with deterministic volatility, under the conditions of the paper. | [Hexagon](https://hexagonmath.org/2701.00240v1)<br>[Zenodo](https://doi.org/10.5281/zenodo.25858559) |

In the cases of the uniqueness paper, the calibrated model therefore exists, is unique, depends continuously on the market local volatility, and is the limit of the particle method. Both papers assume a known initial price and a market local volatility that is Hölder continuous, bounded and bounded away from zero, and both allow a volatility that is not Markovian.

## Scope of the results

| Regime | Conclusion |
| :--- | :--- |
| Standard matched-weight nodal scheme | The capped model is recovered along subsequences when the ratio of variance bounds is strictly below $9+6\sqrt{3}$, the number of particles per bandwidth grows, and the time step is small compared with the squared bandwidth. |
| Density-corrected nodal scheme | For every finite variance ratio, an admissible exponent gives calibrated subsequential limits when the density-ratio cap diverges at the rate in Theorem 1.1. The experiments at a fixed cap of 10 are exploratory. |
| Unique calibrated path law (proved in the companion paper in two cases) | The leverage converges locally in measure, and empirical prices converge for bounded, almost surely continuous path payoffs. |
| Unbounded variance | The empirical laws approach the set of calibrated laws when the variance bounds are removed after the capped particle limit. The target variance must be càdlàg, positive almost everywhere in time and probability, and integrable in time and expectation. |

In both limits the initial spot is deterministic, and the market local volatility is Hölder continuous, bounded and uniformly positive. The usual direct kernel estimator is a comparison method outside the convergence theorem.

## Numerical results

The refined references use eight seeds per grid. Each OU model uses 2.56 million paths and 6,400 steps. Rough Bergomi uses 640,000 paths and 3,200 steps. Each model is also run at half this time resolution with paired innovations.

| Standard nodal estimator | Old fitted slope | Refined fitted slope | Change under paired time refinement |
| :--- | ---: | ---: | ---: |
| Bergomi | −0.395 | −0.392 | 0.09% |
| Capped Bergomi | −0.391 | −0.391 | 0.15% |
| Capped Bergomi, correlation −1 | −0.417 | −0.426 | 0.01% |
| Rough Bergomi | −0.372 | −0.353 | 0.74% |

The final column measures the relative change in the reference leverage denominator when the time step is halved. The slopes are descriptive of the joint test grids. See [Figure 3](paper/lsv-particle-convergence.pdf#page=27), [Table 2](paper/lsv-particle-convergence.pdf#page=28) and the [numerical diagnostics](data/reference-metrics.json).

## Reproduce the results

From the repository root, use Python 3.12 for the data reduction.

~~~bash
python -m pip install -r code/requirements.txt
python code/refresh_reference_figures.py . data/reference-runs rebuilt-reference-metrics.json
python code/recompute_otm_table.py data --out rebuilt-otm-table.tex
~~~

The first command after installation regenerates the coordinates and fitted slopes for the leverage figures, the reference comparisons, and the exotic-price and matched-error timing summaries. The second reconstructs the implied-volatility table, using empirical put–call parity at the low strike.

For fresh GPU simulations, use a separate Python environment with CUDA 12 and a compatible NVIDIA driver.

~~~bash
python -m pip install -r code/requirements-reference-gpu.txt
python code/recompute_reference.py --validate
python code/recompute_reference.py --model bergomi capped capped1 --steps 3200 6400 --clock 6400 --seeds 5100 5101 5102 5103 5104 5105 5106 5107
python code/recompute_reference.py --model rough --steps 1600 3200 --clock 3200 --seeds 5100 5101 5102 5103 5104 5105 5106 5107
~~~

The rough simulation computes the discrete Volterra convolution by zero-padded FFT. It can use about 8.2 GB of temporary storage. Complete runs already present in the output directory are reused. Pass the same alternate directory to the simulation and reduction commands to keep fresh runs separate.

- [paper/](paper/) contains the compiled PDF and standalone LaTeX source. Run pdfLaTeX twice to resolve cross-references.
- [code/](code/) contains the particle simulator, the CUDA reference simulator and the data-reduction scripts. The original aggregation scripts are retained for the historical baseline.
- [data/](data/) contains the original per-run diagnostics, the fine-reference records and the derived metrics. All experiments use a synthetic market.

## Related papers

- [Constructive Existence of Calibrated Local-Stochastic Volatility Models](https://github.com/AdrienPortier/constructive-existence-of-calibrated-local-stochastic-volatility-models)
- [Exact Calibration of Local-Stochastic Volatility Models for Every Correlation](https://github.com/AdrienPortier/exponential-clock-lsv-calibration)

## Use of AI

This paper was written with extensive help from AI tools: Claude Opus (Anthropic) and Codex (OpenAI). They assisted with the proofs, the programs and the text. The author directed the work and is responsible for its content. The author has checked and understood some parts of the paper, but not all of them. The paper has not been peer reviewed, and corrections are welcome as issues in this repository.

## Citation

```bibtex
@misc{portier2027particle,
  title  = {Convergence of the Particle Method for Calibrated Local-Stochastic Volatility Models},
  author = {Portier, Adrien},
  year   = {2027},
  note   = {Preprint, Hexagon 2701.00245v1},
  doi    = {10.5281/zenodo.25858454},
  url    = {https://hexagonmath.org/2701.00245v1}
}
```

## License

The paper is available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and the code under the [Apache License 2.0](LICENSE).
