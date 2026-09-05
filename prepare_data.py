"""Split complete trajectories before fitting normalisation or model weights."""
import argparse
from experiment_data import split_dataset

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="data/simulation.npz")
    parser.add_argument("--output-dir", default="data/splits")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--validation-fraction", type=float, default=.15)
    parser.add_argument("--test-fraction", type=float, default=.15)
    a = parser.parse_args()
    print(split_dataset(a.dataset, a.output_dir, a.validation_fraction, a.test_fraction, a.seed))
