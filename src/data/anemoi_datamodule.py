from typing import Any, Dict, Optional, Tuple

import torch
from lightning import LightningDataModule
from torch.utils.data import ConcatDataset, DataLoader, Dataset, random_split
from torchvision.transforms import transforms
from anemoi.datasets import open_dataset

from src.data.components.anemoi_dataset import AnemoiDataset

class AnemoiDataModule(LightningDataModule):
    def __init__(
        self,
        splits: Dict,
        data_dir: str,
        batch_size: int,
        num_workers: int = 0
    ) -> None:
        super().__init__()

        self.save_hyperparameters(logger=False)

        self.data_train: Optional[Dataset] = None
        self.data_val: Optional[Dataset] = None
        self.data_test: Optional[Dataset] = None

    def setup(self, stage: Optional[str] = None):
        if not self.data_train and not self.data_val and not self.data_test:
            self.data_train = AnemoiDataset(
                self.hparams.data_dir,
                start=self.hparams.splits['train']['start'],
                end=self.hparams.splits['train']['end'],
                thinning=self.hparams.splits['train']['thinning'],
                nan_value=-1.
            )
            self.data_val = AnemoiDataset(
                self.hparams.data_dir,
                start=self.hparams.splits['val']['start'],
                end=self.hparams.splits['val']['end'],
                thinning=self.hparams.splits['val']['thinning'],
                nan_value=-1.
            )
            self.data_test = AnemoiDataset(
                self.hparams.data_dir,
                start=self.hparams.splits['test']['start'],
                end=self.hparams.splits['test']['end'],
                thinning=self.hparams.splits['test']['thinning'],
                nan_value=-1.
            )

    def train_dataloader(self):
        return DataLoader(
            self.data_train,
            batch_size=self.hparams.batch_size,
            shuffle=True,
            num_workers=self.hparams.num_workers
        )

    def val_dataloader(self):
        return DataLoader(
            self.data_val,
            batch_size=self.hparams.batch_size,
            shuffle=True,
            num_workers=self.hparams.num_workers
        )

    def test_dataloader(self):
        return DataLoader(
            self.data_test,
            batch_size=self.hparams.batch_size,
            shuffle=True,
            num_workers=self.hparams.num_workers
        )