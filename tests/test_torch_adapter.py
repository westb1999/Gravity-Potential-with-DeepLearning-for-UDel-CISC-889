import unittest
import numpy as np
try:
    import torch
except ImportError:
    raise unittest.SkipTest("Optional PyTorch is not installed")
from evaluate try:
    import torch
except ImportError:
    raise unittest.SkipTest("Optional PyTorch is not installed")_adapter, truth
class TorchAdapterTests(unittest.TestCase):
    def test_derivatives_match_plummer(self):
        class Plummer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.mass=torch.nn.Parameter(torch.tensor(1.,dtype=torch.float64))
            def forward(self,x):return -self.mass/torch.sqrt(1+(x*x).sum(dim=1))
        x=np.random.default_rng(4).normal(size=(17,3))
        actual=torch_adapter(Plummer(),batch_size=5)(x)
        expected=truth(x)
        for key in expected:np.testing.assert_allclose(actual[key],expected[key],rtol=1e-10,atol=1e-12)
if __name__=='__main__':unittest.main()
