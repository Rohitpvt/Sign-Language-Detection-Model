"""Behavioral regression tests for Sign Language Detection Model core & API."""

import asyncio
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import server
from config import LANDMARK_FEATURE_DIM, load_class_names
from fuzzy_gate import evaluate_fuzzy_gate
from landmark_utils import _encode_single_hand
from models_def import GestureAutoencoder, LandmarkBiLSTM, LandmarkMLP, build_mobilenetv2
from sequence_emergency import (
    compute_sequence_attention,
    contextualize_emergency_message,
    get_emergency_suggestions,
)


def _fake_hand(offset_x: float = 0.0, offset_y: float = 0.0, scale: float = 1.0):
    rng = np.random.default_rng(123)
    pts = rng.uniform(0.1, 0.4, size=(21, 3))
    pts[0] = [0.2, 0.2, 0.0]
    pts = pts * scale + np.array([offset_x, offset_y, 0.0])
    return [SimpleNamespace(x=float(x), y=float(y), z=float(z)) for x, y, z in pts]


class TestFuzzyGate(unittest.TestCase):
    def test_high_confidence_and_streak_auto_appends(self):
        score, decision = evaluate_fuzzy_gate(confidence=0.95, streak_ratio=1.0)
        self.assertEqual(decision, "AUTO_APPEND")
        self.assertGreater(score, 0.70)

    def test_low_confidence_rejects(self):
        score, decision = evaluate_fuzzy_gate(confidence=0.15, streak_ratio=0.1)
        self.assertEqual(decision, "REJECT")
        self.assertLess(score, 0.40)

    def test_monotonic_with_confidence(self):
        low_score, _ = evaluate_fuzzy_gate(confidence=0.30, streak_ratio=0.5)
        high_score, _ = evaluate_fuzzy_gate(confidence=0.90, streak_ratio=0.5)
        self.assertGreater(high_score, low_score)


class TestSequenceEmergency(unittest.TestCase):
    def test_attention_weights_sum_to_one(self):
        attn = compute_sequence_attention("HELP")
        self.assertEqual(len(attn), 4)
        self.assertAlmostEqual(sum(w for _, w in attn), 1.0, places=3)

    def test_prefix_suggestions_include_help(self):
        suggestions = get_emergency_suggestions("HE")
        self.assertIn("HELP", suggestions)

    def test_offline_contextualizer_returns_bilingual_alert(self):
        ctx = contextualize_emergency_message("HELP", api_key=None)
        self.assertIn(ctx["severity"], {"CRITICAL", "HIGH", "MEDIUM", "LOW"})
        self.assertTrue(len(ctx["english"]) > 0)
        self.assertTrue(len(ctx["hindi"]) > 0)


class TestLandmarksAndModels(unittest.TestCase):
    def test_encode_single_hand_translation_and_scale_invariant(self):
        base = _encode_single_hand(_fake_hand(offset_x=0.0, offset_y=0.0, scale=1.0))
        shifted_scaled = _encode_single_hand(_fake_hand(offset_x=0.35, offset_y=-0.12, scale=2.4))
        self.assertEqual(base.shape, (LANDMARK_FEATURE_DIM // 2,))
        np.testing.assert_allclose(base, shifted_scaled, atol=1e-5)

    def test_model_architectures_forward_shapes(self):
        num_classes = len(load_class_names())
        mnet = build_mobilenetv2(num_classes, weights=None)
        mnet.eval()
        out_cnn = mnet(torch.randn(2, 3, 224, 224))
        self.assertEqual(out_cnn.shape, (2, num_classes))

        ae = GestureAutoencoder()
        ae.eval()
        out_ae = ae(torch.rand(2, 3, 64, 64))
        self.assertEqual(out_ae.shape, (2, 3, 64, 64))
        self.assertTrue((out_ae >= 0.0).all() and (out_ae <= 1.0).all())

        mlp = LandmarkMLP(LANDMARK_FEATURE_DIM, num_classes)
        mlp.eval()
        self.assertEqual(mlp(torch.randn(2, LANDMARK_FEATURE_DIM)).shape, (2, num_classes))

        bilstm = LandmarkBiLSTM(LANDMARK_FEATURE_DIM, 64, num_classes)
        bilstm.eval()
        self.assertEqual(bilstm(torch.randn(2, 8, LANDMARK_FEATURE_DIM)).shape, (2, num_classes))


class TestServerAPI(unittest.TestCase):
    def test_overview_and_samples(self):
        ov = server.get_overview()
        self.assertEqual(len(ov["classes"]), 26)

        smp = server.get_samples(letter="H", limit=3)
        self.assertEqual(smp["letter"], "H")
        self.assertTrue(len(smp["files"]) > 0)

    def test_predict_sample_returns_valid_top3(self):
        smp = server.get_samples(letter="H", limit=1)
        fname = smp["files"][0]["name"]
        body = asyncio.run(
            server.api_predict(
                file=None,
                sample_letter="H",
                sample_name=fname,
                streak_ratio=1.0,
                enable_ood=True,
                with_gradcam=True,
                with_skeleton=False,
                require_hands=False,
            )
        )
        self.assertIn("pred_label", body)
        self.assertEqual(len(body["top3"]), 3)
        self.assertIn(body["fuzzy_decision"], {"AUTO_APPEND", "HOLD_VERIFY", "REJECT"})
        if not body["is_ood"]:
            self.assertIn("gradcam_b64", body)

    def test_composite_gradcam_preserves_full_frame_no_zoom(self):
        base = np.zeros((224, 224, 3), dtype=np.uint8)
        patch = np.full((64, 64, 3), 200, dtype=np.uint8)
        out = server._composite_gradcam_on_frame(base, patch, bbox=(50, 60, 150, 160), alpha=1.0)
        self.assertEqual(out.shape, (224, 224, 3))
        self.assertEqual(int(out[10, 10].sum()), 0)
        self.assertEqual(int(out[100, 100, 0]), 200)

    def test_emergency_and_text_to_isl(self):
        em = asyncio.run(server.api_emergency(message="HELP", api_key=None))
        self.assertIn("context", em)

        t2s = server.api_text_to_isl(text="HELP")
        cards = t2s["cards"]
        self.assertEqual([c["char"] for c in cards], ["H", "E", "L", "P"])


if __name__ == "__main__":
    unittest.main()
