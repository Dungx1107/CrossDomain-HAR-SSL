"""Regression checks for TC inputs/horizons and CrossHAR's shared objectives."""

import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from datasets.crosshar_dataset import (
    CrossHARPretrainDataset, ContrastiveViewGenerator, channel_instance_norm,
)
from engines.pretrain_ssl.crosshar.crosshar_sequential_trainer import _stage_config
from engines.transfer.model_builder import build_transfer_model
from models.encoders.builder import build_encoder
from utils.checkpoint_paths import ssl_checkpoint_path
from models.ssl.tstcc.settings import resolve_tc_timesteps
from models.ssl.tstcc.ts_tcc_model import TSTCCModel
from models.ssl.hybrid.tstcc_swav.tstcc_swav_model import TSTCCSwAVModel
from models.ssl.hybrid.tstcc_pcl.tstcc_pcl_model import TSTCCPCLModel
from models.ssl.hybrid.crosshar.crosshar_model import CrossHARPretrainModel
from models.ssl.hybrid.crosshar.mask_generator import SegmentMaskGenerator


class FixedMask(nn.Module):
    def forward(self, x):
        mask = torch.zeros_like(x, dtype=torch.bool)
        mask[..., :19] = True
        return mask


class SSLProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.original_threads)

    def test_horizon_policy_and_probe_preserves_encoder_state(self):
        expected = {
            'standard': 3, 'tstcc': 6, 'cnn_lstm': 3, 'cnn_lstm_il': 3,
            'vit_1d': 3, 'cnn_transformer': 51, 'tstcc_lstm': 6,
        }
        for backbone, horizon in expected.items():
            with self.subTest(backbone=backbone):
                encoder = build_encoder(backbone)
                before = {k: v.clone() for k, v in encoder.state_dict().items()}
                rng = torch.get_rng_state().clone()
                self.assertEqual(resolve_tc_timesteps(encoder), horizon)
                self.assertTrue(encoder.training)
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                self.assertTrue(all(torch.equal(v, before[k]) for k, v in encoder.state_dict().items()))
                self.assertEqual(resolve_tc_timesteps(encoder, 2), 2)
                with self.assertRaises(ValueError):
                    resolve_tc_timesteps(encoder, 1000)

    def test_normalized_tc_inputs_and_finite_gradients_for_entire_family(self):
        x, other = torch.randn(4, 6, 128), torch.randn(4, 6, 128)
        for backbone, horizon in [('standard', 3), ('tstcc', 6)]:
            for model_class, tc_type in [
                (TSTCCModel, 'transformer'), (TSTCCModel, 'lstm'),
                (TSTCCSwAVModel, 'transformer'), (TSTCCSwAVModel, 'lstm'),
                (TSTCCPCLModel, None),
            ]:
                with self.subTest(backbone=backbone, model=model_class.__name__, tc=tc_type):
                    kwargs = {'tc_type': tc_type} if tc_type else {}
                    model = model_class(encoder=build_encoder(backbone), **kwargs)
                    seen = []
                    def capture(module, args):
                        seen.extend(args[:2])
                    handle = model.tc.register_forward_pre_hook(capture)
                    loss = model(x, other)[0]
                    handle.remove()
                    self.assertEqual(model.timesteps, horizon)
                    self.assertEqual(len(seen), 4)
                    for z in seen:
                        norms = z.norm(dim=1)
                        self.assertTrue(torch.allclose(norms[norms > 0], torch.ones_like(norms[norms > 0]), atol=1e-5))
                    loss.backward()
                    gradients = [p.grad for p in model.encoder.parameters() if p.grad is not None]
                    self.assertTrue(gradients)
                    self.assertTrue(all(torch.isfinite(g).all() for g in gradients))

    def test_pcl_clustering_also_uses_normalized_features(self):
        model = TSTCCPCLModel(encoder=build_encoder('standard')).eval()
        seen = []
        handle = model.tc.seq_transformer.register_forward_pre_hook(lambda module, args: seen.append(args[0]))
        embedding = model.context_embed(torch.randn(4, 6, 128))
        handle.remove()
        norms = seen[0].norm(dim=-1)
        self.assertTrue(torch.allclose(norms[norms > 0], torch.ones_like(norms[norms > 0]), atol=1e-5))
        self.assertTrue(torch.allclose(embedding.norm(dim=1), torch.ones(4), atol=1e-5))

    def test_crosshar_reconstructs_both_views_and_reuses_masked_features(self):
        model = CrossHARPretrainModel(backbone_type='standard', mask_prob=1.0)
        model.mask_generator = FixedMask()
        views = [torch.randn(4, 6, 128) for _ in range(3)]
        encoded, projected, reconstructed = [], [], []
        handles = [
            model.encoder.register_forward_hook(lambda module, args, output: encoded.append((args[0], output))),
            model.proj_head.register_forward_pre_hook(lambda module, args: projected.append(args[0])),
            model.decoder.register_forward_hook(lambda module, args, output: reconstructed.append(output)),
        ]
        out = model(*views)
        for handle in handles:
            handle.remove()
        self.assertEqual(len(encoded), 2)  # no third clean/raw encoder pass
        self.assertEqual(len(projected), 2)
        self.assertEqual(len(reconstructed), 2)
        for i, target in enumerate(views[1:]):
            self.assertTrue(torch.equal(encoded[i][0][..., :19], torch.zeros_like(target[..., :19])))
            self.assertTrue(torch.equal(encoded[i][0][..., 19:], target[..., 19:]))
            self.assertIs(encoded[i][1], projected[i])
        expected_msm = sum((r[..., :19] - x[..., :19]).square().mean()
                           for r, x in zip(reconstructed, views[1:])) / 2
        self.assertTrue(torch.allclose(out['loss_m'], expected_msm))
        self.assertTrue(torch.allclose(out['loss_total'], 6 * expected_msm + out['loss_r']))
        out['loss_total'].backward()
        for component in (model.encoder, model.decoder, model.proj_head):
            grads = [p.grad for p in component.parameters() if p.grad is not None]
            self.assertTrue(grads)
            self.assertTrue(all(torch.isfinite(g).all() for g in grads))
            self.assertGreater(sum(g.abs().sum().item() for g in grads), 0)

    def test_warmup_only_reconstruction_and_reference_stage_weight(self):
        model = CrossHARPretrainModel(backbone_type='standard')
        x = torch.randn(4, 6, 128)
        _, alpha, beta = _stage_config(1, 1)
        self.assertEqual((alpha, beta), (1., 0.))
        out = model(x, x, x, alpha=alpha, beta=beta)
        self.assertTrue(torch.equal(out['loss_total'], out['loss_m']))
        out['loss_total'].backward()
        self.assertTrue(all(p.grad is None for p in model.proj_head.parameters()))
        self.assertEqual(_stage_config(2, 1)[1:], (6., 1.))

    def test_reference_mask_replacement_is_one_decision_per_sample(self):
        model = CrossHARPretrainModel(backbone_type='standard').eval()
        model.mask_generator = FixedMask()
        x = torch.ones(64, 6, 128)
        seen = []
        handle = model.encoder.register_forward_pre_hook(lambda module, args: seen.append(args[0]))
        with torch.no_grad():
            for probability in (0.0, 1.0, 0.8):
                model.mask_prob = probability
                torch.manual_seed(42)
                _, targets = model._masked_encode(x)
                # Loss target mask does not shrink when positions stay visible.
                self.assertTrue(torch.equal(targets, FixedMask()(x)))
        handle.remove()
        self.assertTrue(torch.equal(seen[0], x))
        self.assertTrue((seen[1][..., :19] == 0).all())
        selected = seen[2][..., :19].reshape(64, -1)
        all_zero = (selected == 0).all(dim=1)
        all_kept = (selected == 1).all(dim=1)
        self.assertTrue((all_zero | all_kept).all())  # no elementwise 80/20 mask
        self.assertGreater(all_zero.sum().item(), 0)
        self.assertGreater(all_kept.sum().item(), 0)
        self.assertTrue((seen[2][..., 19:] == 1).all())

    def test_views_use_raw_first_and_norm_matches_instance_norm(self):
        x = torch.randn(6, 131) * 7 + 12
        self.assertTrue(torch.allclose(channel_instance_norm(x), nn.InstanceNorm1d(6)(x), atol=1e-5))
        captured = []
        dataset = CrossHARPretrainDataset(x.unsqueeze(0))
        class Recorder:
            def generate_views(self, raw):
                captured.append(raw.clone())
                return raw, raw
        dataset.view_gen = Recorder()
        dataset[0]
        self.assertTrue(torch.equal(captured[0], x))
        weak, strong = ContrastiveViewGenerator().generate_views(x)
        self.assertEqual(weak.shape, x.shape)
        self.assertEqual(strong.shape, x.shape)  # non-divisible lengths retain tail
        self.assertTrue(torch.isfinite(strong).all())

    def test_mask_count_and_transfer_encoder_checkpoint_compatibility(self):
        for length in (4, 128, 131):
            mask = SegmentMaskGenerator()(torch.randn(4, 6, length))
            self.assertTrue((mask[:, 0].sum(-1) == max(1, round(length * .15))).all())
            self.assertTrue(torch.equal(mask[:, 0], mask[:, 5]))
        with tempfile.TemporaryDirectory() as folder:
            encoder = build_encoder('standard')
            path = Path(folder) / 'crosshar_standard_encoder_pretrained_test.pt'
            torch.save(encoder.state_dict(), path)
            model = build_transfer_model(path, encoder=build_encoder('standard'), device='cpu').eval()
            canonical_path = ssl_checkpoint_path(folder, "crosshar", "uci_har", "standard")
            canonical_path.parent.mkdir(parents=True)
            torch.save(encoder.state_dict(), canonical_path)
            self.assertTrue(build_transfer_model(canonical_path, encoder=build_encoder("standard")).normalize_input)
            x = torch.randn(4, 6, 128) * 5 + 20
            self.assertTrue(model.normalize_input)
            self.assertTrue(torch.allclose(model(x), model.classifier(model.encoder(channel_instance_norm(x))), atol=1e-5))
            for key, tensor in encoder.state_dict().items():
                self.assertTrue(torch.equal(tensor, model.encoder.state_dict()[key]))


if __name__ == '__main__':
    unittest.main()
