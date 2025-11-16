# Flow-Based Multi-Modal State Estimation for 2D Robot Localization

This project demonstrates how normalizing flows can model multi-modal state
posteriors for 2D robot localization. It reproduces the workflow described in
the accompanying project summary PDF by simulating ambiguous measurements,
training a conditional RealNVP flow, and comparing its performance against a
classical Extended Kalman Filter (EKF).

## Features
- 2D constant-velocity simulator with nonlinear, ambiguous measurements
- Baseline EKF implementation for Gaussian state estimation
- Conditional RealNVP normalizing flow trained to approximate the posterior
- Evaluation utilities computing RMSE and log-likelihood comparisons
- Plotting script for trajectory, posterior, and error visualizations

## Project Structure
```
flowbased_project_kit/
├─ simulation/            # Robot simulator and dataset generation
├─ filters/               # EKF baseline
├─ flows/                 # Normalizing flow model and filter wrapper
├─ data/                  # Generated datasets (after simulation)
├─ models/                # Saved flow checkpoints (after training)
├─ results/               # Evaluation artefacts (after evaluation)
├─ plots/                 # Visualisations (after plotting)
├─ main.py                # Simulation and evaluation entry point
├─ train_flow.py          # Flow training script
├─ evaluate.py            # Evaluation-only entry point
├─ plot_results.py        # Plotting utility
└─ README.md
```

## Setup
1. Ensure you have Python 3.9+ and pip available locally. If you want GPU support,
   install the matching PyTorch build from the [official instructions](https://pytorch.org/get-started/locally/).
2. (Optional but recommended) Create and activate a virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Quickstart
Follow these commands from the project root (`flowbased_project_kit/`):

1. **Generate synthetic training/evaluation data**
   ```bash
   python main.py --simulate --num-sequences 128 --sequence-length 150
   ```
   This creates `data/simulation.npz` containing trajectories, controls, and measurements.

2. **Train the normalizing flow**
   ```bash
   python train_flow.py --dataset data/simulation.npz --epochs 80 --device cpu
   ```
   The trained weights land in `models/flow_filter.pt`. Use `--device cuda` if a GPU build of PyTorch is available.

3. **Evaluate EKF vs. flow**
   ```bash
   python main.py --evaluate --dataset data/simulation.npz --flow-checkpoint models/flow_filter.pt
   ```
   This saves statistics, posterior trajectories, and RMSEs under `results/evaluation.npz`.

4. **Generate plots**
   ```bash
   python plot_results.py --dataset data/simulation.npz --results-dir results --flow-checkpoint models/flow_filter.pt
   ```
   The script produces figures in `plots/` (trajectory comparison, posterior samples, error curves).

## Additional Commands
- Evaluate without re-running the full pipeline:
  ```bash
  python evaluate.py --dataset data/simulation.npz --flow-checkpoint models/flow_filter.pt
  ```
- Regenerate plots with a different trajectory or timestep:
  ```bash
  python plot_results.py --sequence-index 2 --time-index 80 --samples 3000
  ```
- Inspect available CLI options:
  ```bash
  python main.py --help
  python train_flow.py --help
  python evaluate.py --help
  python plot_results.py --help
  ```

## Animation Scripts
- Trajectory + errors (great for summaries):
  ```bash
  python animate_results.py --sequence-index 0 --fps 15 --output plots/trajectory_animation.mp4
  ```
- Posterior heatmap timeline (shows how the flow keeps both modes):
  ```bash
  python animate_posterior_heatmap.py --sequence-index 0 --samples 2500 --output plots/posterior_heatmap_animation.mp4
  ```
- Uncertainty ellipse comparison (contrasts EKF vs flow covariance size/orientation):
  ```bash
  python animate_uncertainty_ellipses.py --sequence-index 0 --output plots/uncertainty_ellipses_animation.mp4
  ```
Swap `--output` to `.gif` for a social-media-friendly GIF. Adjust `--fps`, `--samples`, and `--sequence-index` as needed before posting.


## Configuration Notes
- The simulator uses a constant-velocity motion model with stochastic
  accelerations and a nonlinear measurement `z = [x², y]`, producing bimodal
  posteriors in the x-dimension.
- The EKF relies on analytic Jacobians derived from this model.
- The flow is conditioned on the EKF-style prior mean and current measurement,
  and is trained by maximising the likelihood of the ground-truth states.

## Mathematical Perspective: EKF vs. Flow-Based Filter

### Extended Kalman Filter (EKF) [1]
The EKF linearises nonlinear dynamics around the current estimate and assumes Gaussian noise.  
Given dynamics

$$
x_t = f(x_{t-1}, u_t) + w_t,\qquad w_t \sim \mathcal{N}(0, Q)
$$

and measurement model

$$
z_t = h(x_t) + v_t,\qquad v_t \sim \mathcal{N}(0, R)
$$

the EKF prediction step propagates the mean and covariance as

$$
\mu_t^- = f(\mu_{t-1}, u_t), \qquad
P_t^- = F_t P_{t-1} F_t^\top + Q
$$

where $F_t = \left.\frac{\partial f}{\partial x}\right|_{\mu_{t-1},u_t}$.

During the update step, the filter forms a Gaussian posterior by linearising the measurement function,

$$
H_t = \left.\frac{\partial h}{\partial x}\right|_{\mu_t^-},\qquad
S_t = H_t P_t^- H_t^\top + R
$$

and computing the Kalman gain

$$
K_t = P_t^- H_t^\top S_t^{-1}
$$

The state estimate and covariance become

$$
\mu_t = \mu_t^- + K_t\bigl(z_t - h(\mu_t^-)\bigr),\qquad
P_t = (I - K_t H_t) P_t^- (I - K_t H_t)^\top + K_t R K_t^\top
$$

Because the posterior is forced to remain Gaussian, the EKF can only represent a single mode and inherits any linearisation biases. In the simulator, the measurement $z_x = x^2$ is symmetric in $x$, so the true posterior often contains two modes with similar probability mass—an EKF collapses both possibilities into a single Gaussian, typically centred between the two modes, which hurts both RMSE and likelihood.

### Conditional RealNVP Flow [2]
The flow-based filter learns a flexible density \(p_\theta(x_t \mid c_t)\), where the context \(c_t\) concatenates the prior mean and the observation. RealNVP constructs an invertible transformation \(g_\theta\) that maps a standard Gaussian latent \(z \sim \mathcal{N}(0, I)\) to the state:

$$
x_t = g_\theta(z; c_t), \qquad z = g_\theta^{-1}(x_t; c_t)
$$

By the change-of-variables formula, the conditional log-density is

$$
\log p_\theta(x_t \mid c_t)
= \log \mathcal{N}\bigl(g_\theta^{-1}(x_t; c_t); 0, I\bigr)
  + \log \left|\det \frac{\partial g_\theta^{-1}}{\partial x_t}\right|
$$

Training maximises the likelihood of ground-truth states sampled from the simulator, so the model directly learns the non-Gaussian posterior structure induced by the $x^2$ measurement. During inference we draw samples

$$
x_t^{(k)} = g_\theta(z^{(k)}; c_t),\qquad z^{(k)} \sim \mathcal{N}(0, I)
$$

and compute empirical moments, enabling multi-modal uncertainty and long tails to be captured without linearisation.

### Why the Flow Can Outperform the EKF
- **Expressiveness**: The flow represents the full posterior, including multiple modes and skewness; the EKF is confined to a single Gaussian mode.
- **Measurement Handling**: Nonlinear, ambiguous measurements (like $x^2$) violate EKF assumptions. A learned flow incorporates these nonlinearities through data rather than a local linear approximation.
- **Likelihood Alignment**: Training by maximum likelihood encourages the flow to place probability mass where the simulator produces states, improving log-probability metrics relative to the EKF’s analytic but misspecified posterior.
- **Sample-Based Decisions**: Downstream tasks (e.g., risk-aware planning) can exploit diverse samples from the flow, while the EKF only returns a mean and covariance that may underestimate true uncertainty.

In practice, the flow matches the EKF when the posterior is nearly Gaussian but retains accuracy when the distribution becomes strongly multimodal—precisely the regime this project is designed to highlight.

## Extending the Project
- Swap in richer motion/measurement models within `simulation/robot_simulator.py`.
- Experiment with different flow architectures by editing
  `flows/flow_filter.py`.
- Add additional metrics or experiment tracking inside `main.py` or
  `evaluate.py`.

## References
1. S. Thrun, W. Burgard, D. Fox. *Probabilistic Robotics*. MIT Press, 2005.
2. L. Dinh, J. Sohl-Dickstein, S. Bengio. “Density Estimation Using Real NVP.” *International Conference on Learning Representations (ICLR)*, 2017.
