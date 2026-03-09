from __future__ import annotations

import pathlib
import sys

import torch
from torch.utils.data import DataLoader, Dataset


REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from train_loop import train_val_loop


class _ToyDataset(Dataset):
    def __len__(self) -> int:
        return 4

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "features": torch.zeros(2, dtype=torch.float32),
            "label": torch.tensor(0, dtype=torch.long),
        }


class _ToyModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(2, 2, bias=False)
        torch.nn.init.zeros_(self.proj.weight)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.proj(batch["features"])


def test_train_loop_resume_continues_epoch_numbers_and_patience() -> None:
    dataset = _ToyDataset()
    loader = DataLoader(dataset, batch_size=2, shuffle=False)
    model = _ToyModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    criterion = torch.nn.CrossEntropyLoss()
    seen_epochs: list[int] = []

    result = train_val_loop(
        model=model,
        train_loader=loader,
        val_loader=loader,
        optimizer=optimizer,
        criterion=criterion,
        device=torch.device("cpu"),
        epochs=5,
        best_metric_name="accuracy",
        patience=2,
        start_epoch=3,
        initial_best_epoch=2,
        initial_best_metric=1.0,
        initial_epochs_since_improve=1,
        on_epoch_end=lambda epoch, train_row, val_row: seen_epochs.append(epoch),
    )

    assert seen_epochs == [3]
    assert [row["epoch"] for row in result.history_train] == [3]
    assert [row["epoch"] for row in result.history_val] == [3]
    assert result.best_epoch == 2
    assert result.best_metric == 1.0
    assert result.stopped_early is True
