import contextlib
import io
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch

from simulation import SimulationConfig, RobotSimulator
from filtering import run_reference_filter, CONTEXT_SCHEMA
from experiment_data import load_dataset, split_dataset, trajectory_fingerprints
from train_flow import train, load_training_data
from main import evaluate_dataset
from flows import FlowBasedFilter, FlowConfig
from metrics import coordinate_rmse_per_step
from evaluation_artifacts import load_evaluation, posterior_samples


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.raw = cls.root / 'raw.npz'
        RobotSimulator(SimulationConfig(sequence_length=12), seed=17).generate_dataset(12, cls.raw)
        cls.splits = cls.root / 'splits'
        split_dataset(cls.raw, cls.splits, .25, .25, seed=11)
        cls.training = cls.splits / 'train.npz'
        cls.validation = cls.splits / 'validation.npz'
        cls.test = cls.splits / 'test.npz'
        cls.checkpoint = cls.root / 'model.pt'
        with contextlib.redirect_stdout(io.StringIO()):
            cls.model = train(cls.training, cls.validation, cls.checkpoint, epochs=2,
                              hidden_dim=16, num_coupling=2, batch_size=256, seed=19)
        cls.results = cls.root / 'results'
        cls.metrics = evaluate_dataset(cls.test, cls.checkpoint, cls.results, samples=32, seed=29)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_truth_states_and_stored_priors_are_not_inputs(self):
        original = load_dataset(self.test)
        altered = {k: v.copy() for k, v in original.items()}
        altered['states'][:] = 1e9
        altered['priors'][:] = -1e9
        first = run_reference_filter(original)
        second = run_reference_filter(altered)
        for a,b in zip(first, second):
            np.testing.assert_array_equal(a,b)

    def test_future_observations_do_not_change_past_contexts(self):
        original = load_dataset(self.test)
        altered = {k:v.copy() for k,v in original.items()}
        altered['measurements'][:, 7:] += 10
        first = run_reference_filter(original)
        second = run_reference_filter(altered)
        for a,b in zip(first, second):
            np.testing.assert_array_equal(a[:, :7], b[:, :7])

    def test_context_contains_predicted_covariance(self):
        data = load_dataset(self.test)
        contexts,_,_ = run_reference_filter(data)
        F,G = SimulationConfig().motion_matrix()
        expected = F @ data['init_state_cov'] @ F.T + data['process_noise_cov']
        np.testing.assert_allclose(contexts[0,0,4:14], expected[np.triu_indices(4)])
        np.testing.assert_allclose(contexts[0,0,:4], F @ data['init_state_mean'] + G @ data['controls'][0,0])
        np.testing.assert_array_equal(contexts[0,0,14:], data['measurements'][0,0])

    def test_splits_disjoint_and_cover_all_trajectories(self):
        groups = [set(trajectory_fingerprints(load_dataset(x))) for x in (self.training,self.validation,self.test)]
        self.assertFalse(groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
        self.assertEqual(set.union(*groups), set(trajectory_fingerprints(load_dataset(self.raw))))
        self.assertEqual([len(x) for x in groups],[6,3,3])

    def test_training_normalisation_uses_training_only(self):
        states,contexts = load_training_data(self.training)
        np.testing.assert_allclose(self.model.config.state_mean, states.mean(0), rtol=1e-6)
        np.testing.assert_allclose(self.model.config.context_mean, contexts.mean(0), rtol=1e-6)
        self.assertEqual(self.model.config.context_schema, CONTEXT_SCHEMA)

    def test_training_and_evaluation_contexts_match(self):
        _, contexts = load_training_data(self.test)
        result = load_evaluation(self.results/'evaluation.npz',self.checkpoint)
        np.testing.assert_array_equal(contexts, result['flow_contexts'].reshape(-1,16))

    def test_density_scores_use_saved_inference_contexts(self):
        result = load_evaluation(self.results/'evaluation.npz', self.checkpoint)
        lp = self.model.log_prob(result['ground_truth'].reshape(-1,4), result['flow_contexts'].reshape(-1,16))
        np.testing.assert_allclose(lp, result['flow_log_densities'].reshape(-1), rtol=1e-6)
        self.assertAlmostEqual(float(lp.mean()), self.metrics['flow_log_prob'], places=6)
        self.assertTrue(self.metrics['held_out'])

    def test_visualisation_samples_reproduce_estimated_means(self):
        result = load_evaluation(self.results/'evaluation.npz', self.checkpoint)
        samples = posterior_samples(self.model,result,1,3,32)
        np.testing.assert_array_equal(samples.mean(0),result['flow_means'][1,3])

    def test_evaluation_reproducible(self):
        other = self.root/'repeat'
        metrics = evaluate_dataset(self.test,self.checkpoint,other,samples=32,seed=29)
        self.assertEqual(metrics,self.metrics)
        old,new = load_evaluation(self.results/'evaluation.npz'),load_evaluation(other/'evaluation.npz')
        for key in ('flow_means','flow_covs','flow_log_densities'):
            np.testing.assert_array_equal(old[key],new[key])

    def test_rejects_seen_test_data(self):
        for dataset in (self.training,self.validation):
            with self.assertRaisesRegex(ValueError,'overlaps'):
                evaluate_dataset(dataset,self.checkpoint,self.root/'invalid')

    def test_seen_data_override_is_labelled(self):
        result = evaluate_dataset(self.training,self.checkpoint,self.root/'diagnostic',samples=4,allow_seen_data=True)
        self.assertFalse(result['held_out'])

    def test_rejects_train_validation_overlap(self):
        with self.assertRaisesRegex(ValueError,'overlap'):
            train(self.training,self.training,self.root/'invalid.pt',epochs=1)

    def test_rejects_privileged_prior_mode(self):
        with self.assertRaisesRegex(ValueError,'Truth-derived'):
            evaluate_dataset(self.test,self.checkpoint,self.root/'invalid',use_dataset_priors=True)

    def test_rejects_legacy_checkpoint(self):
        path = self.root/'legacy.pt'
        torch.save({'config':asdict(FlowConfig(4,6)),'state_dict':{}}, path)
        with self.assertRaisesRegex(ValueError,'Legacy checkpoint'):
            FlowBasedFilter.load(path)

    def test_rejects_mismatched_visualisation_checkpoint(self):
        path = self.root/'other.pt'
        path.write_bytes(b'not the evaluated checkpoint')
        with self.assertRaisesRegex(ValueError,'differs'):
            load_evaluation(self.results/'evaluation.npz',path)

    def test_rejects_legacy_evaluation(self):
        path = self.root/'legacy.npz'
        np.savez(path,ground_truth=np.zeros((1,2,4)))
        with self.assertRaisesRegex(ValueError,'Legacy evaluation'):
            load_evaluation(path)

    def test_plot_metric_is_coordinate_rmse(self):
        truth=np.zeros((2,1,4)); estimate=truth.copy()
        estimate[0,0,:2]=[3,4]; estimate[1,0,:2]=[6,8]
        per_step=coordinate_rmse_per_step(estimate,truth)
        self.assertAlmostEqual(float(per_step[0]),np.sqrt(125/4))
        self.assertNotAlmostEqual(float(per_step[0]),7.5)

    def test_small_training_dataset_updates_parameters(self):
        torch.manual_seed(21)
        model=FlowBasedFilter(FlowConfig(4,16,hidden_dim=8,num_coupling_layers=2,batch_size=256))
        rng=np.random.default_rng(21)
        states=rng.normal(size=(3,4)).astype(np.float32); contexts=rng.normal(size=(3,16)).astype(np.float32)
        before=[x.detach().clone() for x in model.flow.parameters()]
        with contextlib.redirect_stdout(io.StringIO()):
            fit=model.fit(states,contexts,epochs=1)
        self.assertTrue(any(not torch.equal(a,b) for a,b in zip(before,model.flow.parameters())))
        self.assertTrue(np.isfinite(fit['history'][0]['train_nll']))

    def test_flow_inverse_and_determinants(self):
        torch.manual_seed(17)
        z=torch.randn(32,4); c=torch.randn(32,16)
        x,ld=self.model.flow.fwd(z,c); recovered,ild=self.model.flow.inv(x,c)
        torch.testing.assert_close(recovered,z,atol=2e-5,rtol=2e-5)
        torch.testing.assert_close(ld+ild,torch.zeros_like(ld),atol=2e-5,rtol=0)

    def test_gpu_checkpoint_can_be_loaded_on_cpu(self):
        payload=torch.load(self.checkpoint,weights_only=True)
        payload['config']['device']='cuda'
        path=self.root/'gpu_metadata.pt'
        torch.save(payload,path)
        restored=FlowBasedFilter.load(path)
        self.assertEqual(str(restored.device),'cpu')

    def test_trajectory_animation_uses_evaluated_ground_truth(self):
        from animate_results import load_data
        result=load_evaluation(self.results/'evaluation.npz')
        states,means,flow,dt=load_data(self.results/'evaluation.npz',1)
        np.testing.assert_array_equal(states,result['ground_truth'][1])
        np.testing.assert_array_equal(means,result['ekf_means'][1])
        self.assertEqual(dt,float(result['dt']))

    def test_integer_targets_do_not_truncate_filter_outputs(self):
        data=load_dataset(self.test)
        data['states']=data['states'].astype(int)
        path=self.root/'integer.npz'
        np.savez(path,**data)
        self.assertEqual(load_dataset(path)['states'].dtype,np.float64)

    def test_invalid_sample_count(self):
        with self.assertRaises(ValueError):
            self.model.posterior_statistics(np.zeros(16),num_samples=1)


if __name__ == '__main__':
    unittest.main()
