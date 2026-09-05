"""Fixed, held-out experiment; no model selection using test results."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import torch
from simulation import SimulationConfig, RobotSimulator
from experiment_data import split_dataset
from train_flow import train
from main import evaluate_dataset


def run(output_dir):
    root = Path(output_dir)
    if root.exists():
        raise FileExistsError("Use a new output directory to avoid reusing experiment artifacts.")
    root.mkdir(parents=True)
    torch.set_num_threads(1)
    protocol = dict(sequences=96, steps=100, simulation_seed=7, split_seed=17,
                    training_seeds=[17,23,41], epochs=30, hidden_dim=64, coupling_layers=4,
                    batch_size=256, lr=.001, posterior_samples=256, sampling_seed=101, device="cpu", threads=1)
    (root/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    raw=root/'simulation.npz'
    RobotSimulator(SimulationConfig(sequence_length=100),seed=7).generate_dataset(96,raw)
    sizes=split_dataset(raw,root/'splits',seed=17)
    summary=dict(protocol=protocol,split_sizes=sizes,runs=[])
    for seed in protocol['training_seeds']:
        directory=root/f'seed_{seed}'
        checkpoint=directory/'model.pt'
        model=train(root/'splits/train.npz',root/'splits/validation.npz',checkpoint,
                    epochs=30,hidden_dim=64,num_coupling=4,batch_size=256,seed=seed)
        metrics=evaluate_dataset(root/'splits/test.npz',checkpoint,directory/'evaluation',samples=256,seed=101)
        row=dict(training_seed=seed,selected_epoch=model.training_metadata['selected_epoch'],**metrics)
        summary['runs'].append(row)
        (root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        print(json.dumps(row),flush=True)
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',default='results/benchmark')
    run(parser.parse_args().output_dir)
