"""不依赖数据下载的核心功能测试。"""

import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch import nn

from src.analysis import GradCAM
from src.data import build_transforms, stratified_limit, stratified_split_indices
from src.engine import (
    EarlyStopping,
    compute_classification_metrics,
    evaluate_tta_multiview,
    expected_calibration_error,
    fit_temperature,
    load_checkpoint,
)
from src.models import build_model


class DataSplitTests(unittest.TestCase):
    def test_stratified_split_is_disjoint_and_complete(self):
        targets = np.repeat(np.arange(10), 100)
        train, val = stratified_split_indices(targets, val_size=200, seed=42)
        self.assertEqual(len(train), 800)
        self.assertEqual(len(val), 200)
        self.assertEqual(len(np.intersect1d(train, val)), 0)
        self.assertEqual(len(np.union1d(train, val)), 1000)
        limited = stratified_limit(train, targets, limit=500, seed=42)
        counts = np.bincount(targets[limited], minlength=10)
        np.testing.assert_array_equal(counts, np.full(10, 50))

    def test_all_augmentation_transforms_can_be_built(self):
        for augmentation in ("none", "basic", "strong"):
            with self.subTest(augmentation=augmentation):
                train_transform, eval_transform, _, _ = build_transforms(augmentation)
                self.assertIsNotNone(train_transform)
                self.assertIsNotNone(eval_transform)


class ModelTests(unittest.TestCase):
    def test_all_models_forward_shape(self):
        cases = (
            ("small_cnn", 32),
            ("small_cnn_se", 32),
            ("resnet18", 32),
            ("mobilenet_v3_small", 64),
        )
        for name, size in cases:
            with self.subTest(model=name):
                model = build_model(name, pretrained=False).eval()
                with torch.no_grad():
                    output = model(torch.randn(2, 3, size, size))
                self.assertEqual(tuple(output.shape), (2, 10))

    def test_gradcam_is_finite_and_normalized(self):
        model = build_model("small_cnn_se", pretrained=False)
        generator = GradCAM(model, model.target_layer)
        try:
            cam, class_index = generator.generate(torch.randn(1, 3, 32, 32))
        finally:
            generator.close()
        self.assertEqual(cam.shape, (32, 32))
        self.assertTrue(np.isfinite(cam).all())
        self.assertGreaterEqual(float(cam.min()), 0.0)
        self.assertLessEqual(float(cam.max()), 1.0)
        self.assertTrue(0 <= class_index < 10)


class OptimizationTests(unittest.TestCase):
    def test_label_smoothing_loss_changes_objective(self):
        logits = torch.tensor([[2.0, 0.5, -1.0]], requires_grad=True)
        target = torch.tensor([0])
        plain = nn.CrossEntropyLoss(label_smoothing=0.0)(logits, target)
        smoothed = nn.CrossEntropyLoss(label_smoothing=0.1)(logits, target)
        self.assertTrue(torch.isfinite(smoothed))
        self.assertNotAlmostEqual(plain.item(), smoothed.item())
        smoothed.backward()
        self.assertIsNotNone(logits.grad)

    def test_early_stopping_and_best_weight_restore(self):
        monitor = EarlyStopping(patience=2)
        self.assertTrue(monitor.step(1.0, epoch=1))
        self.assertFalse(monitor.step(1.1, epoch=2))
        self.assertFalse(monitor.step(1.2, epoch=3))
        self.assertTrue(monitor.stopped)
        self.assertEqual(monitor.best_epoch, 1)

        model = nn.Linear(2, 1)
        expected = model.weight.detach().clone()
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "best.pt"
            torch.save({"model_state": model.state_dict()}, checkpoint)
            with torch.no_grad():
                model.weight.fill_(99)
            load_checkpoint(model, checkpoint, torch.device("cpu"))
        torch.testing.assert_close(model.weight, expected)


class MetricTests(unittest.TestCase):
    def test_accuracy_per_class_and_confusion_total(self):
        targets = np.array([0, 0, 1, 1, 2, 2])
        predictions = np.array([0, 1, 1, 1, 2, 0])
        metrics = compute_classification_metrics(targets, predictions)
        self.assertAlmostEqual(metrics["test_accuracy"], 4 / 6)
        self.assertEqual(np.asarray(metrics["confusion_matrix"]).sum(), len(targets))
        self.assertEqual(metrics["per_class"]["0"]["support"], 2)
        self.assertAlmostEqual(metrics["per_class"]["1"]["recall"], 1.0)


class CalibrationTests(unittest.TestCase):
    def test_ece_matches_confidence_gap(self):
        probabilities = np.full((10, 10), 0.01)
        targets = np.arange(10)
        for label in range(10):
            probabilities[label, label] = 0.91
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        # 全部预测正确但平均置信度约 0.91，ECE 应约等于 0.09
        ece = expected_calibration_error(targets, probabilities)
        self.assertGreaterEqual(ece, 0.0)
        self.assertLessEqual(ece, 1.0)
        self.assertAlmostEqual(ece, 0.09, places=2)

    def test_temperature_grows_for_overconfident_predictions(self):
        rng = np.random.default_rng(0)
        logits = rng.normal(size=(500, 10)) * 6.0
        targets = rng.integers(0, 10, size=500)
        temperature, nll = fit_temperature(logits, targets)
        self.assertGreater(temperature, 1.2)
        self.assertTrue(np.isfinite(nll))

    def test_multiview_tta_covers_all_samples(self):
        model = build_model("small_cnn", pretrained=False, dropout=0.0).eval()
        images = torch.randn(6, 3, 32, 32)
        targets = torch.arange(6) % 10
        result = evaluate_tta_multiview(model, [(images, targets)], torch.device("cpu"))
        self.assertEqual(len(result["predictions"]), 6)
        self.assertTrue(np.all((result["predictions"] >= 0) & (result["predictions"] < 10)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
