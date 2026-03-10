from __future__ import annotations

import os
import sys
import types
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(REPO_ROOT, "src")
sys.path.insert(0, SRC_DIR)

from models.hf_at import HFAudioTextModel  # noqa: E402


class _DummyAudioEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=4)

    def forward(self, input_values: torch.Tensor, attention_mask: torch.Tensor | None = None) -> SimpleNamespace:
        hidden = input_values.to(dtype=torch.float32).unsqueeze(-1).repeat(1, 1, 4)
        return SimpleNamespace(last_hidden_state=hidden)

    def _get_feat_extract_output_lengths(self, input_lengths: torch.Tensor) -> torch.Tensor:
        return input_lengths


class _DummyTextEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=4)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> SimpleNamespace:
        hidden = input_ids.to(dtype=torch.float32).unsqueeze(-1).repeat(1, 1, 4)
        return SimpleNamespace(last_hidden_state=hidden)


class _DummyAutoModel:
    @staticmethod
    def from_pretrained(name: str) -> nn.Module:
        if "audio" in str(name):
            return _DummyAudioEncoder()
        return _DummyTextEncoder()

    @staticmethod
    def from_config(config: SimpleNamespace) -> nn.Module:
        if "audio" in str(getattr(config, "model_name", "")):
            return _DummyAudioEncoder()
        return _DummyTextEncoder()


class _DummyAutoConfig:
    @staticmethod
    def from_pretrained(name: str) -> SimpleNamespace:
        return SimpleNamespace(model_name=str(name))


class TestHFAudioTextTrace(unittest.TestCase):
    def test_trace_returns_expected_contract(self) -> None:
        fake_transformers = types.ModuleType("transformers")
        fake_transformers.AutoModel = _DummyAutoModel
        fake_transformers.AutoConfig = _DummyAutoConfig

        with mock.patch.dict(sys.modules, {"transformers": fake_transformers}):
            model = HFAudioTextModel(
                audio_model="dummy_audio",
                text_model="dummy_text",
                n_classes=3,
                hidden_dim=8,
                num_layers=2,
                num_heads=2,
                ffn_mult=2,
                pool_audio="mean",
                pool_text="cls",
                modalities=["A", "T"],
            ).cpu()

        batch = {
            "audio_input_values": torch.randn(2, 5),
            "audio_attention_mask": torch.ones((2, 5), dtype=torch.bool),
            "text_input_ids": torch.tensor([[1, 2, 3], [4, 5, 0]], dtype=torch.long),
            "text_attention_mask": torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.bool),
            "label": torch.tensor([0, 1], dtype=torch.long),
        }

        trace = model.trace(batch)
        self.assertEqual(trace.token_order, ("CLS", "audio", "text"))
        self.assertEqual(tuple(trace.logits.shape), (2, 3))
        self.assertIsNotNone(trace.audio_pooled)
        self.assertIsNotNone(trace.text_pooled)
        self.assertIsNotNone(trace.audio_shared)
        self.assertIsNotNone(trace.text_shared)
        self.assertIsNotNone(trace.attn_weights)
        assert trace.audio_pooled is not None
        assert trace.text_pooled is not None
        assert trace.audio_shared is not None
        assert trace.text_shared is not None
        assert trace.attn_weights is not None
        self.assertEqual(tuple(trace.audio_pooled.shape), (2, 4))
        self.assertEqual(tuple(trace.text_pooled.shape), (2, 4))
        self.assertEqual(tuple(trace.audio_shared.shape), (2, 8))
        self.assertEqual(tuple(trace.text_shared.shape), (2, 8))
        self.assertEqual(tuple(trace.attn_weights.shape), (2, 2, 2, 3, 3))

    def test_trace_supports_random_init_backbones(self) -> None:
        fake_transformers = types.ModuleType("transformers")
        fake_transformers.AutoModel = _DummyAutoModel
        fake_transformers.AutoConfig = _DummyAutoConfig

        with mock.patch.dict(sys.modules, {"transformers": fake_transformers}):
            model = HFAudioTextModel(
                audio_model="dummy_audio",
                text_model="dummy_text",
                audio_pretrained=False,
                text_pretrained=False,
                n_classes=3,
                hidden_dim=8,
                num_layers=2,
                num_heads=2,
                ffn_mult=2,
                pool_audio="mean",
                pool_text="cls",
                modalities=["A", "T"],
            ).cpu()

        batch = {
            "audio_input_values": torch.randn(2, 5),
            "audio_attention_mask": torch.ones((2, 5), dtype=torch.bool),
            "text_input_ids": torch.tensor([[1, 2, 3], [4, 5, 0]], dtype=torch.long),
            "text_attention_mask": torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.bool),
            "label": torch.tensor([0, 1], dtype=torch.long),
        }

        trace = model.trace(batch)
        self.assertEqual(trace.token_order, ("CLS", "audio", "text"))
        self.assertEqual(tuple(trace.logits.shape), (2, 3))


if __name__ == "__main__":
    unittest.main()
