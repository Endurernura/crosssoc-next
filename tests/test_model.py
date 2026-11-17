import unittest

import torch

from model.next import build_next
from exp.ablations.variants import VARIANTS, build, training_flags

N_PARAMETERS = 327_313   # 294,288 encoder/mixer + 33,025 scalar head


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_main_contract(self):
        torch.manual_seed(42)
        m = build_next()
        self.assertEqual(sum(p.numel() for p in m.parameters()), N_PARAMETERS)
        x = torch.randn(2, 4200)
        z = m(x)
        self.assertEqual(tuple(z.shape), (2,))
        z.square().mean().backward()
        self.assertTrue(bool(torch.isfinite(z).all()))
        self.assertIsNotNone(m.patch_embed.conv[0].weight.grad)

    def test_single_output_head(self):
        m = build_next()
        self.assertEqual(m.head[-1].out_features, 1)
        self.assertEqual(m.head[-1].in_features, 128)

    def test_variant_shared_initialization(self):
        torch.manual_seed(42)
        base = build_next().state_dict()
        for variant in VARIANTS:
            torch.manual_seed(42)
            m = build(variant)
            sd = m.state_dict()
            for key in set(base) & set(sd):
                if key.startswith("patch_embed.") and variant == "linear_patch20":
                    continue
                if base[key].shape == sd[key].shape:
                    self.assertTrue(torch.equal(base[key], sd[key]), (variant, key))
            with torch.no_grad():
                z = m.eval()(torch.randn(2, 4200))
            self.assertEqual(tuple(z.shape), (2,))
            self.assertTrue(bool(torch.isfinite(z).all()))

    def test_ablations_change_only_their_own_part(self):
        full = build("full")
        no_norm = build("no_bandnorm")
        self.assertIsInstance(no_norm.patch_embed.band_norm, torch.nn.Identity)
        self.assertEqual(sum(p.numel() for p in no_norm.parameters()),
                         N_PARAMETERS - 2 * 4200)
        no_mix = build("no_token_mixer")
        for block in no_mix.blocks:
            self.assertNotIn("token_mixer", block)
        self.assertLess(sum(p.numel() for p in no_mix.parameters()),
                        sum(p.numel() for p in full.parameters()))

    def test_budget_flags(self):
        self.assertEqual(training_flags("no_schedule_clip"),
                         dict(use_schedule=False, use_clip=False))
        self.assertEqual(training_flags("full"),
                         dict(use_schedule=True, use_clip=True))


if __name__ == "__main__":
    unittest.main()
