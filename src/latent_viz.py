from __future__ import annotations

import csv
import os
import random
import textwrap
from collections import Counter
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader, Subset

from logging_utils import ensure_dir, read_json, write_json
from models.robust_at import LatentTrace


@dataclass(frozen=True)
class VisualizationConfig:
    enabled: bool = False
    every_n_epochs: int = 1
    splits: tuple[str, ...] = ("val",)
    subset_size: int = 256
    attention_enabled: bool = True
    tsne_enabled: bool = True
    random_state: int = 42
    out_dir_name: str = "latent_viz"
    projection_mode: str = "joint_tsne"
    caption_style: str = "embedded"


@dataclass(frozen=True)
class CollectedLatentData:
    token_order: tuple[str, ...]
    metadata_rows: list[dict[str, Any]]
    audio_shared: np.ndarray
    text_shared: np.ndarray
    attn_weights: np.ndarray


@dataclass(frozen=True)
class ExportInfo:
    source: str
    checkpoint_name: str
    checkpoint_epoch: int | None
    epoch: int | None
    split: str
    dataset_counts: dict[str, int]
    n_samples: int
    subset_mode: str
    projection_scope: str
    epochs_in_projection: tuple[int, ...]
    token_order: tuple[str, ...]
    created_at_utc: str


@dataclass(frozen=True)
class LatentSnapshot:
    export_info: ExportInfo
    data: CollectedLatentData


def _normalize_splits(raw: Any) -> tuple[str, ...]:
    if raw is None:
        return tuple()
    if isinstance(raw, str):
        items = [raw]
    elif isinstance(raw, (list, tuple)):
        items = list(raw)
    else:
        raise ValueError(f"visualization split(s) must be a string or list, got {type(raw)!r}")
    normalized = tuple(str(item).strip() for item in items if str(item).strip())
    return normalized


def resolve_visualization_config(raw_cfg: dict[str, Any] | None, *, seed: int) -> VisualizationConfig:
    cfg = dict(raw_cfg or {})
    attn_cfg = dict(cfg.get("attention", {}) or {})
    tsne_cfg = dict(cfg.get("tsne", {}) or {})

    raw_split = _normalize_splits(cfg.get("split", None))
    raw_splits = _normalize_splits(cfg.get("splits", None))
    if raw_split and raw_splits and raw_split != raw_splits:
        raise ValueError("visualization.split and visualization.splits disagree")
    splits = raw_splits or raw_split or ("val",)
    if len(set(splits)) != len(splits):
        raise ValueError(f"visualization.splits contains duplicates: {splits!r}")

    projection_mode = str(cfg.get("projection_mode", "joint_tsne") or "joint_tsne").strip().lower()
    if projection_mode not in {"joint_tsne"}:
        raise ValueError(f"Unsupported visualization.projection_mode: {projection_mode!r}")

    caption_style = str(cfg.get("caption_style", "embedded") or "embedded").strip().lower()
    if caption_style not in {"embedded"}:
        raise ValueError(f"Unsupported visualization.caption_style: {caption_style!r}")

    return VisualizationConfig(
        enabled=bool(cfg.get("enabled", False)),
        every_n_epochs=max(1, int(cfg.get("every_n_epochs", 1) or 1)),
        splits=splits,
        subset_size=max(1, int(cfg.get("subset_size", 256) or 256)),
        attention_enabled=bool(attn_cfg.get("enabled", True)),
        tsne_enabled=bool(tsne_cfg.get("enabled", True)),
        random_state=int(cfg.get("random_state", seed) or seed),
        out_dir_name=str(cfg.get("out_dir_name", "latent_viz") or "latent_viz"),
        projection_mode=projection_mode,
        caption_style=caption_style,
    )


def build_stratified_subset_indices(labels: Sequence[int], *, subset_size: int, seed: int) -> list[int]:
    total = len(labels)
    if total == 0:
        raise ValueError("labels must be non-empty")

    target = min(total, max(1, int(subset_size or total)))
    if target >= total:
        return list(range(total))

    buckets: dict[int, list[int]] = {}
    for idx, label in enumerate(labels):
        buckets.setdefault(int(label), []).append(int(idx))

    rng = random.Random(int(seed))
    for idxs in buckets.values():
        rng.shuffle(idxs)

    selected: list[int] = []
    ordered_labels = sorted(buckets)
    while len(selected) < target:
        progressed = False
        for label in ordered_labels:
            idxs = buckets[label]
            if not idxs:
                continue
            selected.append(idxs.pop())
            progressed = True
            if len(selected) >= target:
                break
        if not progressed:
            break

    selected.sort()
    return selected


def build_visualization_loader(
    *,
    dataset: Any,
    collate_fn: Any,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    loader_kwargs: dict[str, Any] | None,
    subset_size: int,
    seed: int,
) -> DataLoader:
    labels = getattr(dataset, "labels", None)
    if labels is None:
        raise ValueError("Visualization subset requires dataset.labels")

    indices = build_stratified_subset_indices(labels, subset_size=int(subset_size), seed=int(seed))
    subset = Subset(dataset, indices)
    viz_batch_size = max(1, min(int(batch_size), len(indices)))
    return DataLoader(
        subset,
        batch_size=viz_batch_size,
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=bool(pin_memory),
        collate_fn=collate_fn,
        **dict(loader_kwargs or {}),
    )


def _move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in batch.items():
        out[key] = value.to(device) if isinstance(value, torch.Tensor) else value
    return out


def _label_name(index: int, class_names: Sequence[str] | None) -> str:
    idx = int(index)
    if class_names is not None and 0 <= idx < len(class_names):
        return str(class_names[idx])
    return str(index)


def _dataset_counts(rows: Sequence[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(str(row.get("dataset", "")).strip() for row in rows if str(row.get("dataset", "")).strip())
    return {key: int(val) for key, val in sorted(counts.items())}


@torch.no_grad()
def collect_latent_traces(
    *,
    model: Any,
    dataloader: DataLoader,
    device: torch.device,
    class_names: Sequence[str] | None,
) -> CollectedLatentData:
    metadata_rows: list[dict[str, Any]] = []
    audio_chunks: list[np.ndarray] = []
    text_chunks: list[np.ndarray] = []
    attn_chunks: list[np.ndarray] = []
    token_order: tuple[str, ...] | None = None

    for batch in dataloader:
        batch_dev = _move_batch_to_device(batch, device)
        trace = model.trace(batch_dev)
        if not isinstance(trace, LatentTrace):
            raise TypeError(f"model.trace must return LatentTrace, got {type(trace)!r}")
        if trace.audio_shared is None or trace.text_shared is None:
            raise ValueError("Latent visualization requires both audio_shared and text_shared")
        if trace.attn_weights is None:
            raise ValueError("Latent visualization requires attn_weights")

        if token_order is None:
            token_order = tuple(trace.token_order)
        elif tuple(trace.token_order) != token_order:
            raise ValueError(f"Inconsistent token_order across batches: {trace.token_order!r} != {token_order!r}")

        logits = trace.logits.detach()
        preds = torch.argmax(logits, dim=1).cpu().numpy().tolist()
        labels_t = batch["label"].detach().cpu().numpy().tolist()

        batch_ids = [str(x) for x in batch.get("id", [])]
        batch_datasets = [str(x) for x in batch.get("dataset", [])]
        batch_speakers = [str(x) for x in batch.get("speaker_id", [])]
        batch_true_names = [str(x) for x in batch.get("label_name", [])]

        for idx, true_label in enumerate(labels_t):
            pred_label = int(preds[idx])
            true_label_name = (
                str(batch_true_names[idx])
                if idx < len(batch_true_names) and str(batch_true_names[idx]).strip()
                else _label_name(int(true_label), class_names)
            )
            metadata_rows.append(
                {
                    "id": batch_ids[idx] if idx < len(batch_ids) else "",
                    "dataset": batch_datasets[idx] if idx < len(batch_datasets) else "",
                    "speaker_id": batch_speakers[idx] if idx < len(batch_speakers) else "",
                    "true_label": int(true_label),
                    "true_label_name": true_label_name,
                    "pred_label": pred_label,
                    "pred_label_name": _label_name(pred_label, class_names),
                }
            )

        audio_chunks.append(trace.audio_shared.detach().cpu().numpy())
        text_chunks.append(trace.text_shared.detach().cpu().numpy())
        attn_chunks.append(trace.attn_weights.detach().cpu().numpy())

    if token_order is None:
        raise RuntimeError("No latent traces collected")

    return CollectedLatentData(
        token_order=token_order,
        metadata_rows=metadata_rows,
        audio_shared=np.concatenate(audio_chunks, axis=0),
        text_shared=np.concatenate(text_chunks, axis=0),
        attn_weights=np.concatenate(attn_chunks, axis=1),
    )


def build_export_info(
    *,
    source: str,
    checkpoint_name: str,
    checkpoint_epoch: int | None,
    epoch: int | None,
    split: str,
    subset_mode: str,
    projection_scope: str,
    epochs_in_projection: Sequence[int] | None,
    data: CollectedLatentData,
) -> ExportInfo:
    epochs = tuple(int(val) for val in (epochs_in_projection or []) if val is not None)
    return ExportInfo(
        source=str(source),
        checkpoint_name=str(checkpoint_name),
        checkpoint_epoch=int(checkpoint_epoch) if checkpoint_epoch is not None else None,
        epoch=int(epoch) if epoch is not None else None,
        split=str(split),
        dataset_counts=_dataset_counts(data.metadata_rows),
        n_samples=int(len(data.metadata_rows)),
        subset_mode=str(subset_mode),
        projection_scope=str(projection_scope),
        epochs_in_projection=epochs,
        token_order=tuple(data.token_order),
        created_at_utc=datetime.now(tz=timezone.utc).isoformat(),
    )


def _write_csv(path: str, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def _write_metadata_csv(path: str, data: CollectedLatentData, export_info: ExportInfo) -> None:
    rows: list[dict[str, Any]] = []
    for row in data.metadata_rows:
        out_row = dict(row)
        out_row["split"] = export_info.split
        rows.append(out_row)
    _write_csv(
        path,
        rows,
        ["id", "dataset", "speaker_id", "split", "true_label", "true_label_name", "pred_label", "pred_label_name"],
    )


def _write_attention_summary(path: str, data: CollectedLatentData, export_info: ExportInfo) -> None:
    mean_weights = data.attn_weights.mean(axis=1)
    rows: list[dict[str, Any]] = []
    for layer_idx in range(mean_weights.shape[0]):
        for head_idx in range(mean_weights.shape[1]):
            matrix = mean_weights[layer_idx, head_idx]
            for src_idx, src_token in enumerate(data.token_order):
                for dst_idx, dst_token in enumerate(data.token_order):
                    rows.append(
                        {
                            "epoch": export_info.epoch if export_info.epoch is not None else "",
                            "split": export_info.split,
                            "n_samples": export_info.n_samples,
                            "layer": int(layer_idx),
                            "head": int(head_idx),
                            "from_token": str(src_token),
                            "to_token": str(dst_token),
                            "mean_weight": float(matrix[src_idx, dst_idx]),
                        }
                    )
    _write_csv(path, rows, ["epoch", "split", "n_samples", "layer", "head", "from_token", "to_token", "mean_weight"])


def _tsne_perplexity(n_points: int) -> float:
    if n_points < 4:
        return 1.0
    return float(max(1, min(30, (n_points - 1) // 3)))


def _compute_tsne(features: np.ndarray, *, random_state: int) -> np.ndarray:
    if features.ndim != 2 or features.shape[0] == 0:
        raise ValueError(f"Expected 2D features with at least one sample, got shape={features.shape}")
    n_points = int(features.shape[0])
    if n_points < 4:
        coords = np.zeros((n_points, 2), dtype=np.float32)
        coords[:, 0] = np.arange(n_points, dtype=np.float32)
        return coords

    tsne = TSNE(
        n_components=2,
        init="pca",
        learning_rate="auto",
        perplexity=_tsne_perplexity(n_points),
        random_state=int(random_state),
    )
    return tsne.fit_transform(features).astype(np.float32, copy=False)


def _build_tsne_rows_from_coords(data: CollectedLatentData, coords: np.ndarray, export_info: ExportInfo) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    count = len(data.metadata_rows)
    for idx, meta in enumerate(data.metadata_rows):
        for modality, coord in (
            ("audio", coords[idx]),
            ("text", coords[count + idx]),
        ):
            row = dict(meta)
            row["split"] = export_info.split
            row["epoch"] = export_info.epoch if export_info.epoch is not None else ""
            row["modality"] = modality
            row["x"] = float(coord[0])
            row["y"] = float(coord[1])
            rows.append(row)
    return rows


def _build_tsne_rows(data: CollectedLatentData, *, random_state: int, export_info: ExportInfo) -> list[dict[str, Any]]:
    features = np.concatenate([data.audio_shared, data.text_shared], axis=0)
    coords = _compute_tsne(features, random_state=int(random_state))
    return _build_tsne_rows_from_coords(data, coords, export_info)


def _caption_header(export_info: ExportInfo) -> str:
    epoch_label = export_info.epoch if export_info.epoch is not None else "final"
    ckpt_epoch = export_info.checkpoint_epoch if export_info.checkpoint_epoch is not None else "n/a"
    dataset_summary = ", ".join(f"{name}={count}" for name, count in export_info.dataset_counts.items()) or "unknown"
    return (
        f"source={export_info.source}; checkpoint={export_info.checkpoint_name}; checkpoint_epoch={ckpt_epoch}; "
        f"snapshot_epoch={epoch_label}; split={export_info.split}; samples={export_info.n_samples}; datasets={dataset_summary}"
    )


def _caption_lines_for_tsne(export_info: ExportInfo) -> list[str]:
    projection_label = (
        f"joint t-SNE over epochs {list(export_info.epochs_in_projection)} for this split"
        if export_info.projection_scope == "joint_tsne_over_epochs"
        else "single-snapshot t-SNE for this export"
    )
    return [
        _caption_header(export_info),
        f"subset_mode={export_info.subset_mode}; projection_scope={projection_label}; each utterance contributes two points: audio and text.",
        "Interpretation: nearby points indicate similar shared-token representations; compare epochs only within the same split because projections are split-specific.",
    ]


def _caption_lines_for_attention(export_info: ExportInfo) -> list[str]:
    return [
        _caption_header(export_info),
        f"subset_mode={export_info.subset_mode}; values are mean attention weights over {export_info.n_samples} samples; token_order={list(export_info.token_order)}.",
        "Interpretation: rows are query tokens, columns are attended tokens; stronger cells indicate higher average attention paid to that target token.",
    ]


def _caption_text(lines: Sequence[str], *, width: int = 110) -> str:
    wrapped = [textwrap.fill(str(line), width=width) for line in lines]
    return "\n".join(wrapped)


def _make_color_handles(title_map: dict[str, str]) -> list[Line2D]:
    return [
        Line2D([0], [0], marker="o", linestyle="None", markerfacecolor=color, markeredgecolor=color, color="none", label=label, markersize=8)
        for label, color in title_map.items()
    ]


def _make_marker_handles(marker_map: dict[str, str]) -> list[Line2D]:
    return [
        Line2D([0], [0], marker=marker, linestyle="None", color="#444444", label=label, markersize=8)
        for label, marker in marker_map.items()
    ]


def _plot_tsne(path: str, rows: list[dict[str, Any]], *, color_by: str, export_info: ExportInfo) -> None:
    color_label = str(color_by)
    if color_label == "modality":
        color_key = "modality"
        color_values = {"audio": "#1f77b4", "text": "#ff7f0e"}
        marker_values = {
            "anger": "o",
            "disgust": "s",
            "fear": "^",
            "joy": "D",
            "neutral": "P",
            "sadness": "X",
            "surprise": "v",
        }
        marker_key = "true_label_name"
        color_title = "Color = modality"
        marker_title = "Marker = emotion"
    else:
        color_key = "true_label_name"
        palette = ["#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#7f7f7f", "#1f77b4", "#17becf"]
        emotions = sorted({str(row["true_label_name"]) for row in rows})
        color_values = {emotion: palette[idx % len(palette)] for idx, emotion in enumerate(emotions)}
        marker_values = {"audio": "o", "text": "^"}
        marker_key = "modality"
        color_title = "Color = emotion"
        marker_title = "Marker = modality"

    grouped: dict[tuple[str, str], dict[str, list[float]]] = {}
    for row in rows:
        key = (str(row[color_key]), str(row[marker_key]))
        entry = grouped.setdefault(key, {"x": [], "y": []})
        entry["x"].append(float(row["x"]))
        entry["y"].append(float(row["y"]))

    fig, ax = plt.subplots(figsize=(11, 8))
    for (color_value, marker_value), coords in grouped.items():
        ax.scatter(
            coords["x"],
            coords["y"],
            c=color_values.get(color_value, "#333333"),
            marker=marker_values.get(marker_value, "o"),
            alpha=0.78,
            s=34,
            linewidths=0.0,
        )

    ax.set_title(f"t-SNE colored by {color_label}")
    ax.set_xlabel("dim_1")
    ax.set_ylabel("dim_2")
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.4)

    color_handles = _make_color_handles(color_values)
    marker_handles = _make_marker_handles(marker_values)
    legend_color = ax.legend(handles=color_handles, title=color_title, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=True)
    ax.add_artist(legend_color)
    ax.legend(handles=marker_handles, title=marker_title, loc="upper left", bbox_to_anchor=(1.01, 0.45), frameon=True)

    fig.subplots_adjust(left=0.08, right=0.72, top=0.90, bottom=0.22)
    if export_info and export_info.token_order:
        fig.text(0.08, 0.06, _caption_text(_caption_lines_for_tsne(export_info), width=112), ha="left", va="bottom", fontsize=8)
    ensure_dir(os.path.dirname(path))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _plot_attention_grid(path: str, data: CollectedLatentData, export_info: ExportInfo) -> None:
    mean_weights = data.attn_weights.mean(axis=1)
    n_layers, n_heads = mean_weights.shape[:2]
    fig = plt.figure(figsize=(max(8.0, 2.2 * n_heads + 2.4), max(6.0, 2.0 * n_layers + 2.4)))
    gs = fig.add_gridspec(
        n_layers,
        n_heads,
        left=0.08,
        right=0.84,
        top=0.90,
        bottom=0.22,
        wspace=0.45,
        hspace=0.55,
    )

    image = None
    for layer_idx in range(n_layers):
        for head_idx in range(n_heads):
            ax = fig.add_subplot(gs[layer_idx, head_idx])
            image = ax.imshow(mean_weights[layer_idx, head_idx], vmin=0.0, vmax=1.0, cmap="viridis")
            ax.set_title(f"L{layer_idx} H{head_idx}", fontsize=8)
            ax.set_xticks(range(len(data.token_order)))
            ax.set_yticks(range(len(data.token_order)))
            ax.set_xticklabels(data.token_order, rotation=45, ha="right", fontsize=7)
            ax.set_yticklabels(data.token_order, fontsize=7)

    if image is not None:
        colorbar_ax = fig.add_axes([0.86, 0.28, 0.02, 0.50])
        fig.colorbar(image, cax=colorbar_ax)

    fig.text(0.08, 0.06, _caption_text(_caption_lines_for_attention(export_info), width=112), ha="left", va="bottom", fontsize=8)
    ensure_dir(os.path.dirname(path))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def write_latent_visualizations(
    *,
    data: CollectedLatentData,
    out_dir: str,
    cfg: VisualizationConfig,
    export_info: ExportInfo,
    tsne_rows: list[dict[str, Any]] | None = None,
) -> None:
    ensure_dir(out_dir)
    np.savez_compressed(
        os.path.join(out_dir, "shared_tokens.npz"),
        audio_shared=data.audio_shared,
        text_shared=data.text_shared,
    )
    _write_metadata_csv(os.path.join(out_dir, "metadata.csv"), data, export_info)
    write_json(os.path.join(out_dir, "export_info.json"), export_info)

    if cfg.attention_enabled:
        _write_attention_summary(os.path.join(out_dir, "attention_summary.csv"), data, export_info)
        _plot_attention_grid(os.path.join(out_dir, "attention_grid.png"), data, export_info)

    if cfg.tsne_enabled:
        rows = tsne_rows if tsne_rows is not None else _build_tsne_rows(data, random_state=int(cfg.random_state), export_info=export_info)
        _write_csv(
            os.path.join(out_dir, "tsne_points.csv"),
            rows,
            ["id", "dataset", "speaker_id", "split", "epoch", "true_label", "true_label_name", "pred_label", "pred_label_name", "modality", "x", "y"],
        )
        _plot_tsne(os.path.join(out_dir, "tsne_by_modality.png"), rows, color_by="modality", export_info=export_info)
        _plot_tsne(os.path.join(out_dir, "tsne_by_emotion.png"), rows, color_by="emotion", export_info=export_info)


def _cache_epoch_dir(series_root: str, split: str, epoch: int) -> str:
    return os.path.join(series_root, ".cache", split, f"epoch_{int(epoch):03d}")


def _write_snapshot_cache(series_root: str, snapshot: LatentSnapshot) -> None:
    epoch = snapshot.export_info.epoch
    if epoch is None:
        raise ValueError("Training snapshot cache requires export_info.epoch")
    cache_dir = _cache_epoch_dir(series_root, snapshot.export_info.split, epoch)
    ensure_dir(cache_dir)
    np.savez_compressed(
        os.path.join(cache_dir, "raw_snapshot.npz"),
        audio_shared=snapshot.data.audio_shared,
        text_shared=snapshot.data.text_shared,
        attn_weights=snapshot.data.attn_weights,
    )
    write_json(os.path.join(cache_dir, "export_info.json"), snapshot.export_info)
    write_json(os.path.join(cache_dir, "metadata.json"), snapshot.data.metadata_rows)


def _load_snapshot_cache(series_root: str, split: str) -> list[LatentSnapshot]:
    split_dir = os.path.join(series_root, ".cache", split)
    if not os.path.isdir(split_dir):
        return []

    snapshots: list[LatentSnapshot] = []
    for name in sorted(os.listdir(split_dir)):
        cache_dir = os.path.join(split_dir, name)
        if not os.path.isdir(cache_dir):
            continue
        info_obj = read_json(os.path.join(cache_dir, "export_info.json"))
        metadata_rows = read_json(os.path.join(cache_dir, "metadata.json"))
        raw = np.load(os.path.join(cache_dir, "raw_snapshot.npz"))
        export_info = ExportInfo(
            source=str(info_obj["source"]),
            checkpoint_name=str(info_obj["checkpoint_name"]),
            checkpoint_epoch=int(info_obj["checkpoint_epoch"]) if info_obj.get("checkpoint_epoch") is not None else None,
            epoch=int(info_obj["epoch"]) if info_obj.get("epoch") is not None else None,
            split=str(info_obj["split"]),
            dataset_counts={str(k): int(v) for k, v in dict(info_obj.get("dataset_counts", {})).items()},
            n_samples=int(info_obj["n_samples"]),
            subset_mode=str(info_obj["subset_mode"]),
            projection_scope=str(info_obj["projection_scope"]),
            epochs_in_projection=tuple(int(v) for v in info_obj.get("epochs_in_projection", [])),
            token_order=tuple(str(v) for v in info_obj["token_order"]),
            created_at_utc=str(info_obj["created_at_utc"]),
        )
        data = CollectedLatentData(
            token_order=tuple(export_info.token_order),
            metadata_rows=[dict(row) for row in metadata_rows],
            audio_shared=np.asarray(raw["audio_shared"]),
            text_shared=np.asarray(raw["text_shared"]),
            attn_weights=np.asarray(raw["attn_weights"]),
        )
        snapshots.append(LatentSnapshot(export_info=export_info, data=data))

    snapshots.sort(key=lambda snap: (-1 if snap.export_info.epoch is None else snap.export_info.epoch))
    return snapshots


def _compute_joint_tsne_rows_for_snapshots(
    snapshots: Sequence[LatentSnapshot],
    *,
    random_state: int,
) -> dict[int, list[dict[str, Any]]]:
    if not snapshots:
        return {}

    features: list[np.ndarray] = []
    sizes: list[int] = []
    for snapshot in snapshots:
        epoch_features = np.concatenate([snapshot.data.audio_shared, snapshot.data.text_shared], axis=0)
        features.append(epoch_features)
        sizes.append(int(epoch_features.shape[0]))

    coords_all = _compute_tsne(np.concatenate(features, axis=0), random_state=int(random_state))
    rows_by_epoch: dict[int, list[dict[str, Any]]] = {}
    offset = 0
    for snapshot, size in zip(snapshots, sizes, strict=False):
        epoch = snapshot.export_info.epoch
        if epoch is None:
            raise ValueError("Joint training series requires epoch ids")
        coords = coords_all[offset : offset + size]
        rows_by_epoch[int(epoch)] = _build_tsne_rows_from_coords(snapshot.data, coords, snapshot.export_info)
        offset += size
    return rows_by_epoch


def update_training_latent_series(
    *,
    model: Any,
    dataloader: DataLoader,
    device: torch.device,
    class_names: Sequence[str] | None,
    series_root: str,
    cfg: VisualizationConfig,
    split: str,
    epoch: int,
    checkpoint_name: str = "in_memory",
    checkpoint_epoch: int | None = None,
) -> None:
    if cfg.projection_mode != "joint_tsne":
        raise ValueError(f"Unsupported training visualization projection mode: {cfg.projection_mode!r}")

    was_training = bool(getattr(model, "training", False))
    model.eval()
    try:
        data = collect_latent_traces(model=model, dataloader=dataloader, device=device, class_names=class_names)
    finally:
        if was_training:
            model.train()
    snapshot = LatentSnapshot(
        export_info=build_export_info(
            source="training_monitor",
            checkpoint_name=str(checkpoint_name),
            checkpoint_epoch=int(checkpoint_epoch) if checkpoint_epoch is not None else int(epoch),
            epoch=int(epoch),
            split=str(split),
            subset_mode="fixed_subset",
            projection_scope="joint_tsne_over_epochs",
            epochs_in_projection=[int(epoch)],
            data=data,
        ),
        data=data,
    )
    _write_snapshot_cache(series_root, snapshot)

    snapshots = _load_snapshot_cache(series_root, split)
    epochs_in_projection = tuple(
        int(s.export_info.epoch) for s in snapshots if s.export_info.epoch is not None
    )
    rows_by_epoch = _compute_joint_tsne_rows_for_snapshots(snapshots, random_state=int(cfg.random_state)) if cfg.tsne_enabled else {}

    for cached_snapshot in snapshots:
        cached_epoch = cached_snapshot.export_info.epoch
        if cached_epoch is None:
            continue
        export_info = replace(
            cached_snapshot.export_info,
            projection_scope="joint_tsne_over_epochs",
            epochs_in_projection=epochs_in_projection,
            created_at_utc=datetime.now(tz=timezone.utc).isoformat(),
        )
        out_dir = os.path.join(series_root, split, f"epoch_{int(cached_epoch):03d}")
        write_latent_visualizations(
            data=cached_snapshot.data,
            out_dir=out_dir,
            cfg=cfg,
            export_info=export_info,
            tsne_rows=rows_by_epoch.get(int(cached_epoch)),
        )


def export_latent_visualizations(
    *,
    model: Any,
    dataloader: DataLoader,
    device: torch.device,
    class_names: Sequence[str] | None,
    out_dir: str,
    cfg: VisualizationConfig,
    split: str,
    checkpoint_name: str,
    checkpoint_epoch: int | None = None,
    source: str = "final_eval",
    subset_mode: str = "full_split",
) -> CollectedLatentData:
    was_training = bool(getattr(model, "training", False))
    model.eval()
    try:
        data = collect_latent_traces(model=model, dataloader=dataloader, device=device, class_names=class_names)
    finally:
        if was_training:
            model.train()

    export_info = build_export_info(
        source=source,
        checkpoint_name=checkpoint_name,
        checkpoint_epoch=checkpoint_epoch,
        epoch=checkpoint_epoch,
        split=split,
        subset_mode=subset_mode,
        projection_scope="single_snapshot",
        epochs_in_projection=[checkpoint_epoch] if checkpoint_epoch is not None else [],
        data=data,
    )
    write_latent_visualizations(data=data, out_dir=out_dir, cfg=cfg, export_info=export_info)
    return data
