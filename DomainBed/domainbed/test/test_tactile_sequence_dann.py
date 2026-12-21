import unittest
from unittest.mock import patch

import torch

from domainbed import tactile_sequence_baseline as BL


class TestFullSequenceDANN(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.shape = (32, 2, 1, 2)
        self.kwargs = dict(feature_dim=8, hidden_dim=4, temporal_stride=2,
                           duration_dim=4, use_duration=True, dropout=0.)
        self.x = torch.randn(4, *self.shape)
        self.duration = torch.tensor([2., 3., 4., 5.])
        self.y = torch.tensor([0, 1, 0, 1])

    def make_dann(self):
        return BL.make_full_sequence_dann(
            self.shape, 2, ["S1", "S2", "S3"], "TactileSelfAction",
            self.kwargs, {"lr_g": 1e-3, "lr_d": 1e-3,
                          "mlp_width": 8, "mlp_depth": 2})

    def test_packed_input_preserves_pressure_and_duration(self):
        model = self.make_dann().eval()
        packed = model.pack(self.x, self.duration)
        torch.testing.assert_close(packed[:, :-1].reshape_as(self.x), self.x)
        with torch.no_grad():
            expected = model.featurizer(self.x, self.duration)
            actual = model.featurizer(packed)
            torch.testing.assert_close(expected, actual)
            torch.testing.assert_close(model(self.x, self.duration),
                                       model.classifier(expected))

    def test_same_backbone_and_initial_task_predictions_as_erm(self):
        # Initialize imports before resetting the model seed.
        self.make_dann()
        torch.manual_seed(19)
        erm = BL.FullSequenceClassifier(self.shape, 2, **self.kwargs).eval()
        torch.manual_seed(19)
        dann = self.make_dann().eval()
        with torch.no_grad():
            torch.testing.assert_close(erm(self.x, self.duration),
                                       dann(self.x, self.duration))
        self.assertFalse(dann.config()["target_data_used_for_adaptation"])
        self.assertEqual(dann.config()["alignment"],
                         "whole_full_sequence_feature_vector")

    def test_original_dann_alternation_and_stable_domain_indices(self):
        model = self.make_dann()
        domain = torch.tensor([0, 2, 0, 2])
        original_d = [p.detach().clone() for p in model.discriminator.parameters()]
        original_g = [p.detach().clone() for p in model.featurizer.parameters()]
        with patch.object(model, "update", wraps=model.update) as update:
            first = model.update_source(self.x, self.y, self.duration, domain)
            batches = update.call_args.args[0]
            self.assertEqual([len(x) for x, _ in batches], [2, 0, 2])
        self.assertIn("gen_loss", first)
        self.assertTrue(any(not torch.equal(a, b) for a, b in
                            zip(original_g, model.featurizer.parameters())))
        self.assertTrue(all(torch.equal(a, b) for a, b in
                            zip(original_d, model.discriminator.parameters())))
        after_g = [p.detach().clone() for p in model.featurizer.parameters()]
        second = model.update_source(self.x, self.y, self.duration, domain)
        self.assertIn("disc_loss", second)
        self.assertTrue(all(torch.equal(a, b) for a, b in
                            zip(after_g, model.featurizer.parameters())))
        self.assertTrue(any(not torch.equal(a, b) for a, b in
                            zip(original_d, model.discriminator.parameters())))
        self.assertEqual((model.generator_steps, model.discriminator_steps), (1, 1))

    def test_unknown_domain_is_rejected(self):
        model = self.make_dann()
        with self.assertRaises(ValueError):
            model.update_source(self.x, self.y, self.duration,
                                torch.tensor([0, 1, 2, 3]))


if __name__ == "__main__":
    unittest.main()
