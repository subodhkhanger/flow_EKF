"""Load posterior visualisation inputs from the recorded evaluation only."""
import numpy as np
from experiment_data import file_sha256
from filtering import CONTEXT_SCHEMA


def load_evaluation(path, checkpoint=None):
    with np.load(path, allow_pickle=False) as archive:
        result = {key: archive[key] for key in archive.files}
    if int(result.get("format_version", 0)) != 2 or str(result.get("context_schema")) != CONTEXT_SCHEMA:
        raise ValueError("Legacy evaluation lacks causal contexts. Re-run evaluate.py.")
    if checkpoint is not None and str(result["checkpoint_sha256"]) != file_sha256(checkpoint):
        raise ValueError("Checkpoint differs from the evaluated model. Use its original checkpoint or re-evaluate.")
    if "flow_contexts" not in result or "sampling_seeds" not in result:
        raise ValueError("Evaluation is missing recorded inference contexts or sampling seeds.")
    return result


def posterior_samples(model, result, sequence, timestep, samples):
    return model.sample(result["flow_contexts"][sequence, timestep], num_samples=samples,
                        seed=int(result["sampling_seeds"][sequence, timestep]))
