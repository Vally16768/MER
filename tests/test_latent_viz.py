from __future__ import annotations

import csv
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(REPO_ROOT, "src")
sys.path.insert(0, SRC_DIR)

from data.hf_manifest_collate import ManifestCollator  # noqa: E402
from latent_viz import (  # noqa: E402
    CollectedLatentData,
    VisualizationConfig,
    build_export_info,
    build_stratified_subset_indices,
    resolve_visualization_config,
    update_training_latent_series,
    write_latent_visualizations,
)
from models.robust_at import LatentTrace  # noqa: E402
from train_loop import _move_batch_to_device  # noqa: E402


class _FakeAudioProcessor:
    def __call__(self, wavs, sampling_rate: int, return_tensors: str, padding: bool, return_attention_mask: bool):
        max_len = max(len(w) for w in wavs)
        values = torch.zeros((len(wavs), max_len), dtype=torch.float32)
        mask = torch.zeros((len(wavs), max_len), dtype=torch.long)
        for idx, wav in enumerate(wavs):
            arr = torch.as_tensor(wav, dtype=torch.float32)
            values[idx, : arr.shape[0]] = arr
            mask[idx, : arr.shape[0]] = 1
        return {"input_values": values, "attention_mask": mask}


class _FakeTokenizer:
    def __call__(self, texts, return_tensors: str, truncation: bool, max_length: int, padding: bool):
        max_len = max(len(text.split()) for text in texts)
        input_ids = torch.zeros((len(texts), max_len), dtype=torch.long)
        mask = torch.zeros((len(texts), max_len), dtype=torch.long)
        for idx, text in enumerate(texts):
            tokens = text.split()
            input_ids[idx, : len(tokens)] = torch.arange(1, len(tokens) + 1, dtype=torch.long)
            mask[idx, : len(tokens)] = 1
        return {"input_ids": input_ids, "attention_mask": mask}


class _TraceDataset(torch.utils.data.Dataset):
    def __init__(self) -> None:
        self.samples = [
            {
                "id": "sample_1",
                "dataset": "ACTED",
                "speaker_id": "spk_a",
                "label_name": "anger",
                "label": torch.tensor(0, dtype=torch.long),
            },
            {
                "id": "sample_2",
                "dataset": "ACTED",
                "speaker_id": "spk_b",
                "label_name": "joy",
                "label": torch.tensor(1, dtype=torch.long),
            },
            {
                "id": "sample_3",
                "dataset": "ACTED",
                "speaker_id": "spk_c",
                "label_name": "anger",
                "label": torch.tensor(0, dtype=torch.long),
            },
            {
                "id": "sample_4",
                "dataset": "ACTED",
                "speaker_id": "spk_d",
                "label_name": "joy",
                "label": torch.tensor(1, dtype=torch.long),
            },
        ]
        self.labels = [0, 1, 0, 1]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        return dict(self.samples[idx])


def _trace_collate(batch: list[dict]) -> dict:
    return {
        "id": [str(item["id"]) for item in batch],
        "dataset": [str(item["dataset"]) for item in batch],
        "speaker_id": [str(item["speaker_id"]) for item in batch],
        "label_name": [str(item["label_name"]) for item in batch],
        "label": torch.stack([item["label"] for item in batch], dim=0),
    }


class _FakeTraceModel:
    def __init__(self) -> None:
        self.training = True
        self.offset = 0.0

    def eval(self):
        self.training = False
        return self

    def train(self):
        self.training = True
        return self

    def trace(self, batch: dict) -> LatentTrace:
        labels = batch["label"].to(dtype=torch.float32)
        bsz = int(labels.shape[0])
        base = torch.arange(bsz * 4, dtype=torch.float32).reshape(bsz, 4)
        audio = base + float(self.offset)
        text = base + 10.0 + float(self.offset)
        logits = torch.stack([1.0 - labels, labels + float(self.offset)], dim=1)
        attn = torch.full((2, bsz, 3, 3, 3), 1.0 / 3.0, dtype=torch.float32)
        return LatentTrace(
            logits=logits,
            token_order=("CLS", "audio", "text"),
            audio_shared=audio,
            text_shared=text,
            attn_weights=attn,
        )


class TestLatentVisualizationUtils(unittest.TestCase):
    def test_manifest_collator_preserves_metadata(self) -> None:
        collator = ManifestCollator(
            audio_model="dummy_audio",
            text_model="dummy_text",
            modalities=["A", "T"],
            text_max_tokens=8,
        )
        batch = [
            {
                "id": "sample_1",
                "dataset": "MELD",
                "speaker_id": "spk_a",
                "transcript": "hello there",
                "label_name": "joy",
                "wav": torch.tensor([0.1, 0.2], dtype=torch.float32),
                "label": torch.tensor(3, dtype=torch.long),
            },
            {
                "id": "sample_2",
                "dataset": "MELD",
                "speaker_id": "spk_b",
                "transcript": "general kenobi",
                "label_name": "anger",
                "wav": torch.tensor([0.3, 0.4, 0.5], dtype=torch.float32),
                "label": torch.tensor(0, dtype=torch.long),
            },
        ]

        with mock.patch("data.hf_manifest_collate._load_processors", return_value=(_FakeAudioProcessor(), _FakeTokenizer())):
            out = collator(batch)

        self.assertEqual(out["id"], ["sample_1", "sample_2"])
        self.assertEqual(out["dataset"], ["MELD", "MELD"])
        self.assertEqual(out["speaker_id"], ["spk_a", "spk_b"])
        self.assertEqual(out["label_name"], ["joy", "anger"])
        moved = _move_batch_to_device(out, torch.device("cpu"))
        self.assertEqual(moved["id"], ["sample_1", "sample_2"])
        self.assertEqual(tuple(moved["audio_input_values"].shape), (2, 3))
        self.assertEqual(tuple(moved["text_input_ids"].shape), (2, 2))

    def test_subset_selection_is_deterministic_and_stratified(self) -> None:
        labels = [0, 0, 0, 1, 1, 1, 2, 2, 2]
        first = build_stratified_subset_indices(labels, subset_size=5, seed=7)
        second = build_stratified_subset_indices(labels, subset_size=5, seed=7)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 5)
        selected_labels = {labels[idx] for idx in first}
        self.assertEqual(selected_labels, {0, 1, 2})

    def test_visualization_config_backwards_compatible_and_validated(self) -> None:
        cfg_old = resolve_visualization_config({"split": "val"}, seed=42)
        self.assertEqual(cfg_old.splits, ("val",))
        cfg_new = resolve_visualization_config({"splits": ["testA", "testB"]}, seed=42)
        self.assertEqual(cfg_new.splits, ("testA", "testB"))
        with self.assertRaises(ValueError):
            resolve_visualization_config({"split": "val", "splits": ["testA"]}, seed=42)

    def test_writer_creates_expected_artifacts_with_export_info(self) -> None:
        rows = [
            {
                "id": f"sample_{idx}",
                "dataset": "MELD",
                "speaker_id": f"spk_{idx}",
                "true_label": idx % 2,
                "true_label_name": "joy" if idx % 2 else "anger",
                "pred_label": idx % 2,
                "pred_label_name": "joy" if idx % 2 else "anger",
            }
            for idx in range(4)
        ]
        data = CollectedLatentData(
            token_order=("CLS", "audio", "text"),
            metadata_rows=rows,
            audio_shared=np.asarray(
                [
                    [0.1, 0.2, 0.3, 0.4],
                    [0.2, 0.3, 0.4, 0.5],
                    [0.3, 0.4, 0.5, 0.6],
                    [0.4, 0.5, 0.6, 0.7],
                ],
                dtype=np.float32,
            ),
            text_shared=np.asarray(
                [
                    [1.1, 1.2, 1.3, 1.4],
                    [1.2, 1.3, 1.4, 1.5],
                    [1.3, 1.4, 1.5, 1.6],
                    [1.4, 1.5, 1.6, 1.7],
                ],
                dtype=np.float32,
            ),
            attn_weights=np.full((2, 4, 3, 3, 3), 1.0 / 3.0, dtype=np.float32),
        )
        export_info = build_export_info(
            source="final_eval",
            checkpoint_name="best.pt",
            checkpoint_epoch=4,
            epoch=4,
            split="testB",
            subset_mode="full_split",
            projection_scope="single_snapshot",
            epochs_in_projection=[4],
            data=data,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            write_latent_visualizations(
                data=data,
                out_dir=tmp_dir,
                cfg=VisualizationConfig(enabled=True, random_state=11, splits=("testB",)),
                export_info=export_info,
            )
            expected = [
                "metadata.csv",
                "shared_tokens.npz",
                "attention_summary.csv",
                "attention_grid.png",
                "tsne_points.csv",
                "tsne_by_modality.png",
                "tsne_by_emotion.png",
                "export_info.json",
            ]
            for name in expected:
                self.assertTrue(os.path.isfile(os.path.join(tmp_dir, name)), name)

            with open(os.path.join(tmp_dir, "tsne_points.csv"), newline="", encoding="utf-8") as handle:
                tsne_rows = list(csv.DictReader(handle))
            self.assertTrue(all(row["split"] == "testB" for row in tsne_rows))
            self.assertTrue(all(row["epoch"] == "4" for row in tsne_rows))

            with open(os.path.join(tmp_dir, "attention_summary.csv"), newline="", encoding="utf-8") as handle:
                attention_rows = list(csv.DictReader(handle))
            self.assertIn("epoch", attention_rows[0])
            self.assertIn("split", attention_rows[0])
            self.assertEqual(attention_rows[0]["split"], "testB")

    def test_training_series_materializes_joint_tsne_epochs(self) -> None:
        cfg = VisualizationConfig(
            enabled=True,
            splits=("testA", "testB"),
            subset_size=4,
            random_state=5,
            projection_mode="joint_tsne",
            caption_style="embedded",
        )
        model = _FakeTraceModel()
        loader = DataLoader(_TraceDataset(), batch_size=4, shuffle=False, collate_fn=_trace_collate)

        with tempfile.TemporaryDirectory() as tmp_dir:
            update_training_latent_series(
                model=model,
                dataloader=loader,
                device=torch.device("cpu"),
                class_names=["anger", "joy"],
                series_root=tmp_dir,
                cfg=cfg,
                split="testA",
                epoch=0,
                checkpoint_name="init_ckpt",
                checkpoint_epoch=0,
            )
            model.offset = 50.0
            update_training_latent_series(
                model=model,
                dataloader=loader,
                device=torch.device("cpu"),
                class_names=["anger", "joy"],
                series_root=tmp_dir,
                cfg=cfg,
                split="testA",
                epoch=2,
                checkpoint_name="in_memory",
                checkpoint_epoch=2,
            )

            epoch0_dir = os.path.join(tmp_dir, "testA", "epoch_000")
            epoch2_dir = os.path.join(tmp_dir, "testA", "epoch_002")
            self.assertTrue(os.path.isdir(epoch0_dir))
            self.assertTrue(os.path.isdir(epoch2_dir))

            with open(os.path.join(epoch0_dir, "export_info.json"), encoding="utf-8") as handle:
                info = json.load(handle)
            self.assertEqual(info["projection_scope"], "joint_tsne_over_epochs")
            self.assertEqual(info["epochs_in_projection"], [0, 2])

            with open(os.path.join(epoch2_dir, "tsne_points.csv"), newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertTrue(rows)
            self.assertTrue(all(row["split"] == "testA" for row in rows))
            self.assertTrue(all(row["epoch"] == "2" for row in rows))


if __name__ == "__main__":
    unittest.main()
