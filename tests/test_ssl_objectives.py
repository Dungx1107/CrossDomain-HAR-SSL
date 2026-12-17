"""Reference checks on synthetic embeddings; no HAR dataset required."""
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from engines.pretrain_ssl.tstcc_swav.tstcc_swav_trainer import _train_one_epoch
from losses.pcl_loss import ProtoNCELoss, prototype_nce
from losses.swav_loss import SwAVLoss, sinkhorn
from models.encoders.builder import build_encoder
from models.ssl.hybrid.tstcc_pcl.tstcc_pcl_model import TSTCCPCLModel
from models.ssl.hybrid.tstcc_swav.tstcc_swav_model import TSTCCSwAVModel
from models.ssl.pcl.clustering import compute_density, run_kmeans
from models.ssl.swav.swav_model import SwAVModel
from models.ssl.tstcc.augmentations import TS_TCC_FFT_Augmentation, permutation
from models.ssl.tstcc.ts_tcc_model import TSTCCModel


class ObjectiveTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(27)

    def test_collapsed_clusters_and_partial_zero_spread(self):
        x = torch.eye(3).repeat(4, 1)
        r = run_kmeans(x, [3])[0]
        torch.testing.assert_close(r.density, torch.full((3,), 0.2))
        phi = compute_density(torch.tensor([0, 0, 1, 1]), torch.tensor([0., 0., 1., 1.]),
                              2, 0.2, 10, clamp_percentiles=None)
        self.assertTrue((phi > 0).all())
        self.assertAlmostEqual(phi.mean().item(), 0.2)
        q = x.requires_grad_()
        loss, _ = prototype_nce(q, [r.centroids], [r.assignments], [r.density])
        loss.backward()
        self.assertTrue(torch.isfinite(loss) and torch.isfinite(q.grad).all())

    def test_best_restart_and_reproducibility(self):
        x = torch.eye(2).repeat(3, 1)
        with patch('models.ssl.pcl.clustering.kmeans',
                   side_effect=[torch.zeros(2, 2), torch.eye(2)] + [torch.ones(2, 2)] * 3) as fit:
            result = run_kmeans(x, [2])[0]
        self.assertEqual(fit.call_count, 5)
        torch.testing.assert_close(result.centroids, torch.eye(2))
        x = torch.randn(24, 5)
        a, b = (run_kmeans(x, [4], seed=12)[0] for _ in range(2))
        torch.testing.assert_close(a.assignments, b.assignments)

    def test_reference_duplicates_full_and_sampled_negatives(self):
        q = torch.randn(3, 4, requires_grad=True)
        c, ids = torch.eye(4), torch.tensor([1, 1, 3])
        phi = torch.tensor([.1, .2, .3, .4])
        for mode, limit, columns, target in [
            ('reference', 50, [1, 1, 3, 0, 2], torch.arange(3)),
            ('reference', 1, [1, 1, 3, 2], torch.arange(3)),
            ('full', 1, [0, 1, 2, 3], ids),
        ]:
            with patch('torch.randperm', return_value=torch.tensor([1, 0])):
                actual, _ = prototype_nce(q, [c], [ids], [phi], mode, limit)
            expected = F.cross_entropy((q / phi)[:, columns], target)
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(torch.autograd.grad(actual, q)[0],
                                       torch.autograd.grad(expected, q)[0])

    def test_pcl_instance_warmup_and_multilevel(self):
        q, k, queue = (F.normalize(torch.randn(n, 4), dim=1) for n in (3, 3, 5))
        criterion = ProtoNCELoss()
        inst = F.cross_entropy(torch.cat(((q*k).sum(1, keepdim=True), q @ queue.T), 1) / .2,
                               torch.zeros(3, dtype=torch.long))
        torch.testing.assert_close(criterion(q, k, queue)[0], inst)
        ids = [torch.tensor([0, 0, 1]), torch.tensor([0, 1, 2])]
        cs = [torch.eye(4)[:2], torch.eye(4)[:3]]
        phis = [torch.full((len(c),), .2) for c in cs]
        expected = sum(F.cross_entropy(q @ c[i].T / .2, torch.arange(3))
                       for c, i in zip(cs, ids)) / 2
        torch.testing.assert_close(criterion(q, k, queue, cs, ids, phis)[0], inst + expected)

    def test_independent_cutoffs_and_hybrid_losses(self):
        x, y = torch.randn(4, 6, 128), torch.randn(4, 6, 128)
        for cls in (TSTCCModel, TSTCCSwAVModel, TSTCCPCLModel):
            model = cls(encoder=build_encoder('standard')).eval()
            calls = []
            model.tc.register_forward_hook(lambda mod, args, out: calls.append(out))
            ids = torch.tensor([0, 0, 1, 2])
            c = torch.eye(3, 32)
            extra = ([c], [ids], [torch.full((3,), .2)]) if cls is TSTCCPCLModel else ()
            draws = [torch.tensor([0]), torch.tensor([2])] if cls is TSTCCModel else [torch.tensor([0, 2])]
            with patch('torch.randint', side_effect=draws):
                total, tc, aux, *rest = model(x, y, *extra)
            self.assertEqual([out[2] for out in calls], [0, 2])
            torch.testing.assert_close(tc, calls[0][0] + calls[1][0])
            if cls is TSTCCPCLModel:
                proto = sum(F.cross_entropy(F.normalize(out[1]) @ c[ids].T / .2, torch.arange(4))
                            for out in calls) / 2
                torch.testing.assert_close(rest[0], proto)
                torch.testing.assert_close(total, tc + .7 * aux + proto)
            elif cls is TSTCCSwAVModel:
                scores = [F.normalize(out[1]) @ F.normalize(model.prototypes).T for out in calls]
                expected = SwAVLoss(model.tau, model.epsilon, model.sinkhorn_iters)(*scores)[0]
                torch.testing.assert_close(aux, expected)
                torch.testing.assert_close(total, model.lambda_tc * tc + model.lambda_swav * aux)
            else:
                torch.testing.assert_close(total, tc + .7 * aux)
            total.backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

    def test_zou_shared_cutoff_and_future_window_loss(self):
        model = TSTCCModel(
            encoder=build_encoder("tstcc_lstm"), tc_type="contrastive_transformer",
        ).eval()
        x, y = torch.randn(4, 6, 128), torch.randn(4, 6, 128)
        features = []
        calls = []
        predictions = []
        model.encoder.register_forward_hook(lambda _module, _args, out: features.append(out))
        model.tc.register_forward_hook(lambda _module, args, out: calls.append((args, out)))
        model.tc.out_proj.register_forward_hook(lambda _module, _args, out: predictions.append(out))

        with patch("torch.randint", return_value=torch.tensor([2])) as draw:
            loss, temporal, contextual = model(x, y)

        draw.assert_called_once_with(0, 16 - model.timesteps, (1,))
        self.assertEqual([out[2] for _, out in calls], [2, 2])
        self.assertEqual(model.timesteps, 6)
        stages = []
        feature = x
        with torch.no_grad():
            for stage in (model.encoder.stage1, model.encoder.stage2, model.encoder.stage3):
                feature = stage(feature)
                stages.append(tuple(feature.shape[1:]))
        self.assertEqual(stages, [(32, 64), (64, 32), (128, 16)])

        for prediction, feature, (args, result) in zip(predictions, features, calls):
            self.assertIs(args[0], feature)  # Eq. (3) uses raw latents here.
            target = feature.transpose(1, 2)[:, 3:3 + model.timesteps]
            expected = -sum(
                (pred @ latents.T).log_softmax(dim=1).diag().sum()
                for pred, latents in zip(prediction, target)
            ) / (len(x) * model.timesteps)
            torch.testing.assert_close(result[0], expected)

        torch.testing.assert_close(temporal, calls[0][1][0] + calls[1][1][0])
        torch.testing.assert_close(loss, temporal + .7 * contextual)
        loss.backward()
        for module in (model.encoder, model.tc.encoder, model.tc.decoder):
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                for p in module.parameters()))

    def test_fft_permutation_only_splits_at_interior_cut_points(self):
        x = np.arange(6).reshape(1, 6)
        with (
            patch("numpy.random.randint", return_value=np.array([2])),
            patch("numpy.random.choice", return_value=np.array([2])) as choose,
            patch("numpy.random.permutation", return_value=np.array([1, 0])),
        ):
            result = permutation(x, max_segments=8, nonempty_segments=True)
        np.testing.assert_array_equal(choose.call_args.args[0], np.arange(1, 6))
        np.testing.assert_array_equal(result, [[2, 3, 4, 5, 0, 1]])
        with patch('models.ssl.tstcc.augmentations.permutation', return_value=x) as permute:
            TS_TCC_FFT_Augmentation().fft_transform(x)
        permute.assert_called_once_with(x, max_segments=8, nonempty_segments=True)
        for length in (127, 128):
            weak, fft = TS_TCC_FFT_Augmentation()(torch.randn(6, length))
            self.assertEqual(weak.shape, fft.shape)
            self.assertEqual(tuple(fft.shape), (6, length))
            self.assertTrue(torch.isfinite(fft).all())

    def test_swav_projection_and_swapped_targets(self):
        model = SwAVModel(build_encoder('standard'), 128, 8, 3)
        model.encoder.eval()  # Recompute the same embeddings without dropout.
        x = torch.randn(4, 6, 128)
        with torch.no_grad():
            model.prototypes.mul_(3)
        a, b = model(x, -x)
        torch.testing.assert_close(model.prototypes.norm(dim=1), torch.ones(3))
        grad = torch.autograd.grad(a.sum(), model.prototypes, retain_graph=True)[0]
        torch.testing.assert_close(grad, model.embed(x).sum(0).expand_as(grad))
        qa, qb = sinkhorn(a), sinkhorn(b)
        self.assertFalse(qa.requires_grad)
        torch.testing.assert_close(qa.sum(1), torch.ones(4))
        expected = -(qa * F.log_softmax(b/.1, 1) + qb * F.log_softmax(a/.1, 1)).sum(1).mean()/2
        torch.testing.assert_close(SwAVLoss()(a, b)[0], expected)

    def test_hybrid_freeze_then_update(self):
        model = TSTCCSwAVModel(encoder=build_encoder('standard'), num_prototypes=3)
        opt = torch.optim.SGD(model.parameters(), lr=.01)
        batch = [(torch.randn(4, 6, 128), torch.randn(4, 6, 128))]
        initial = model.prototypes.detach().clone()
        _train_one_epoch(model, batch, opt, 'cpu', freeze_prototypes=True)
        torch.testing.assert_close(model.prototypes, initial)
        self.assertIsNone(model.prototypes.grad)
        _train_one_epoch(model, batch, opt, 'cpu')
        self.assertFalse(torch.allclose(model.prototypes, initial))

    def test_pcl_trainers_from_warmup_to_em(self):
        from engines.pretrain_ssl.pcl import pcl_trainer as pcl
        from engines.pretrain_ssl.tstcc_pcl import tstcc_pcl_trainer as hybrid

        x = torch.randn(8, 6, 128)
        batch = [(x[:4], x[:4] + .1, torch.arange(4))]
        for trainer, model, args in [
            (pcl, pcl._build_model('standard', 6, 12, 'cpu'), (ProtoNCELoss(),)),
            (hybrid, hybrid._build_model('standard', 6, 128, 'cpu'), ()),
        ]:
            opt = torch.optim.AdamW(model.parameters(), lr=.0003)
            warm = trainer._train_one_epoch(model, *args, batch, opt, 'cpu', None)
            self.assertEqual(warm['loss_proto'], 0)
            clusters = trainer._e_step(model, x, [2, 4], 'cpu', 42)
            metrics = trainer._train_one_epoch(model, *args, batch, opt, 'cpu', clusters)
            self.assertTrue(torch.isfinite(torch.tensor(metrics['loss_total'])))
            self.assertGreater(metrics['loss_proto'], 0)
            if trainer is pcl:
                self.assertEqual(model.queue_ptr.item(), 8)
                self.assertTrue(all(p.grad is None for p in model.encoder_k.parameters()))
