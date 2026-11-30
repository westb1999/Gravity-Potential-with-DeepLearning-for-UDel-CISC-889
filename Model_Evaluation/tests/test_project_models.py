import unittest
import numpy as np
try:
    import torch
except ImportError:
    raise unittest.SkipTest("Optional PyTorch is not installed")
import project_models as pm
from evaluate import checked, truth


class ProjectModelTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(0).normal(size=(9, 3))

    def test_notebook_checkpoint_loads(self):
        out = checked(pm.original_notebook, self.x)
        self.assertEqual(out['gradient'].shape, (9, 3))

    def test_adapter_matches_torch_forward(self):
        import potential_torch
        model = potential_torch.PhiNN(3, 3, 128)
        model.load_state_dict(torch.load(pm.NOTEBOOK_CHECKPOINT, map_location='cpu', weights_only=True))
        expected = model.double()(torch.tensor(self.x)).detach().numpy().ravel()
        np.testing.assert_allclose(pm.original_notebook(self.x)['potential'], expected, rtol=1e-12)

    def test_team_groups_load(self):
        for group in pm.GROUPS:
            seeds = pm.available_seeds(group)
            self.assertTrue(seeds, f'no checkpoints for {group}')
            out = checked(getattr(pm, f'{group}_seed{seeds[0]}'), self.x)
            self.assertEqual(out['density'].shape, (9,))

    def test_best_and_final_differ(self):
        best = pm.predictor('ours', None, 'best')(self.x)['potential']
        final = pm.predictor('ours', None, 'final')(self.x)['potential']
        self.assertFalse(np.allclose(best, final))

    def test_paired_groups_share_seeds(self):
        self.assertEqual(pm.available_seeds('original'), pm.available_seeds('ours'))
        self.assertEqual(pm.available_seeds('original_12k'), pm.available_seeds('ours_12k'))

    def test_unknown_model_rejected(self):
        with self.assertRaises(AttributeError):
            getattr(pm, 'not_a_model')
        with self.assertRaises(ValueError):
            pm.checkpoint_path('bogus')


if __name__ == '__main__':
    unittest.main()
