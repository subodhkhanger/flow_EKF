# Conditional flow and EKF for nonlinear robot localisation

This project studies a synthetic four-dimensional tracking problem with observations `z = [x², y] + noise`. It includes an EKF and a conditional RealNVP density estimator. Sign ambiguity in the observation can produce multiple posterior modes, depending on the prior and observation history. The architecture's capacity to represent those modes must be verified experimentally.

The corrected flow is **conditioned on a recursive EKF**, not a standalone flow filter. At every step its 16-dimensional input contains:

1. The EKF predicted state mean (4 values).
2. The upper triangle of the EKF predicted covariance in NumPy row-major triangular order (10 values).
3. The current observation (2 values).

The same `filtering.run_reference_filter` implementation constructs training and evaluation inputs. It only reads controls, observations, the initial distribution and model parameters. It never reads true states or stored simulator priors. True states are supervised targets and evaluation labels. The flow's moments do not feed back into the reference EKF.

## Run a held-out experiment

Use Python 3.10 or later. CPU reproducibility is checked on Python 3.12; exact numerical results may vary across devices and library versions.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py --simulate --num-sequences 128 --sequence-length 150 --seed 7
python prepare_data.py --dataset data/simulation.npz --output-dir data/splits --seed 17
python train_flow.py --dataset data/splits/train.npz --validation-dataset data/splits/validation.npz --epochs 60 --seed 17 --threads 1
python evaluate.py --dataset data/splits/test.npz --samples 512 --seed 101 --threads 1
python plot_results.py
```

`prepare_data.py` partitions complete trajectories into training, validation and test sets. It rejects duplicate source trajectories and existing output split files. Default fractions are 70% training, 15% validation and 15% test, subject to integer rounding.

Training rejects overlapping training/validation trajectories. Feature normalisation uses training data only. The checkpoint with the lowest validation negative log density is selected, and its epoch, configuration, seeds, dataset hashes and trajectory fingerprints are recorded.

Evaluation rejects both training and validation trajectories by default, including renamed copies. `--allow-seen-data` permits an explicitly labelled diagnostic run with `held_out: false`; it is not a test benchmark. Model parameters must match the training configuration. Disjoint independently generated datasets with matching parameters are also accepted.

For a bounded repeated-seed experiment with fixed settings:

```bash
python run_benchmark.py --output-dir results/benchmark
```

This records all run settings and results. It does not tune on the test split or claim that the flow should outperform the EKF.

## Recorded benchmark

The [technical report](docs/technical_report.pdf) and [machine-readable evidence](docs/benchmark_2026-09-05/README.md) report a fixed experiment with 68 training, 14 validation and 14 test trajectories of 100 steps each. Training seeds are 17, 23 and 41. All runs share the test set.

| Estimator | Position coordinate RMSE | Mean full-state log density |
| --- | ---: | ---: |
| EKF | 0.07131 | 4.50549 |
| Flow, seed 17 | 0.09991 | 2.86949 |
| Flow, seed 23 | 0.09344 | 2.96821 |
| Flow, seed 41 | 0.10324 | 2.89365 |

The EKF performs better on both measures. This result does not establish a benefit from the learned density, calibration or recovery of separate posterior modes. The three seeds reflect training randomness on one split, not independent simulation replications.

## What is saved

- `models/flow_filter.pt`: selected model, schema and training provenance.
- `models/flow_filter.training.json`: training history and selected epoch.
- `results/evaluation.npz`: estimates, covariances, exact inference contexts, per-step sample seeds, state log densities, per-trajectory squared errors and provenance.
- `results/metrics.json`: aggregate metrics, split status, environment and timing details.
- `plots/`: trajectories, posterior samples and error curves.

The plotting code samples the recorded context with the recorded seed. With the same sample count it reproduces the evaluated flow mean. A different count samples the same conditional model, but changes Monte Carlo error. Supplying a different checkpoint is rejected. Old evaluation archives lacking context provenance must be regenerated.

## Metrics

Position **coordinate RMSE** is `sqrt(mean((estimate[..., :2] - truth[..., :2])**2))`, averaging over trajectories, time and the two coordinates. The per-step plot uses the same convention, averaging over trajectories and coordinates before taking the square root. Radial RMSE would be larger by a factor of `sqrt(2)`.

Mean log density scores the full four-dimensional state in its original units. Both methods are scored under the same observed information. The flow score uses precisely the contexts used for its samples. State normalisation includes its Jacobian correction. Log scores can be positive for continuous densities.

The true posterior mean minimises expected squared-error loss, even for a multimodal posterior. RMSE therefore cannot establish whether a model has recovered separate modes. Log density, calibrated region coverage and mode mass against a numerical reference answer different questions. Covariance ellipses display second moments and are not automatically calibrated probability regions for a non-Gaussian distribution.

Timing metadata separates the shared EKF context stage from flow sampling and scoring. The hybrid estimator requires both stages, so its cost must include the EKF work. The simple timers are diagnostic and are not a synchronised GPU latency benchmark.

## Visualisations

```bash
python plot_results.py --results-dir results --flow-checkpoint models/flow_filter.pt --samples 512
python animate_posterior_heatmap.py --results results/evaluation.npz --flow-checkpoint models/flow_filter.pt --samples 512 --output plots/posterior.gif
python animate_results.py --output plots/trajectory.gif
python animate_uncertainty_ellipses.py --output plots/ellipses.gif
```

GIF output uses Pillow; MP4 requires FFmpeg. The posterior heatmap uses the saved contexts and includes sampled support when setting plot bounds. Both panels share a colour scale fixed across frames.

## Corrections from the original implementation

The original revision trained on truth-derived priors, evaluated flow means recursively, and scored flow likelihood using those privileged priors again. Posterior plots used inconsistent inputs, and error plots labelled mean Euclidean error as RMSE. The quickstart also reused training data for evaluation.

The corrected pipeline replaces that comparison with a shared causal EKF context, adds prior covariance, saves and reuses inference contexts, enforces trajectory separation, selects weights using validation data, and makes training and sampling seeds explicit. Training now includes incomplete final batches, so a dataset smaller than the batch size actually trains. The EKF gain uses a linear solve and its Joseph covariance is symmetrised after updating.

**Retrain existing models.** The context changed from 6 to 16 values. Legacy checkpoints and evaluation archives are rejected rather than silently interpreted as compatible. The old privileged-prior evaluation option now raises an explanatory error.

## Tests

```bash
python -m unittest discover -s tests -v
```

Regression coverage includes absence of target-state and future-observation leakage, covariance context construction, disjoint splits, training-only normalisation, identical training/evaluation contexts, score/context consistency, reproducible posterior samples, legacy and mismatched artifact rejection, small-batch training and flow inversion.

## Limitations

This is synthetic, low-dimensional research software. A Gaussian EKF prior is still a compressed description of the observation history. Adding its covariance does not preserve a full multimodal prior. Conditional RealNVP capacity does not guarantee learned mode recovery, calibration, improved RMSE or generalisation under noise/model shifts. A particle or grid reference with convergence checks is needed for distributional accuracy claims.

## References

- Dinh, Sohl-Dickstein and Bengio. [Density estimation using Real NVP](https://arxiv.org/abs/1605.08803). ICLR, 2017.
- Julier and Uhlmann. [Unscented filtering and nonlinear estimation](https://doi.org/10.1109/JPROC.2003.823141). Proceedings of the IEEE, 2004.
- Gneiting and Raftery. [Strictly proper scoring rules, prediction, and estimation](https://doi.org/10.1198/016214506000001437). JASA, 2007.
