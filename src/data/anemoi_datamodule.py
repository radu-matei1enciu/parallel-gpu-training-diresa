from typing import Dict, Optional
from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset
from src.data.components.anemoi_dataset import AnemoiDataset

class AnemoiDataModule(LightningDataModule):
    def __init__(
        self,
        splits: Dict,
        batch_size: int,
        num_workers: int = 0,
        **kwargs
    ) -> None:
        super().__init__()

        self.save_hyperparameters(logger=False)

        self.data_train: Optional[Dataset] = None
        self.data_val: Optional[Dataset] = None
        self.data_test: Optional[Dataset] = None

    def setup(self, stage: Optional[str] = None):
        if not self.data_train and not self.data_val and not self.data_test:
            self.data_train = AnemoiDataset(
                config=self.hparams.splits['train'],
                nan_value=-1
            )
            self.data_val = AnemoiDataset(
                config=self.hparams.splits['val'],
                nan_value=-1

            )
            self.data_test = AnemoiDataset(
                config=self.hparams.splits['test'],
                nan_value=-1

            )

    def train_dataloader(self):
        return DataLoader(
            self.data_train,
            batch_size=self.hparams.batch_size,
            shuffle=True,
            num_workers=self.hparams.num_workers,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=2
        )

    def val_dataloader(self):
        return DataLoader(
            self.data_val,
            batch_size=self.hparams.batch_size,
            shuffle=True,
            num_workers=self.hparams.num_workers,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=2
        )

    def test_dataloader(self):
        return DataLoader(
            self.data_test,
            batch_size=self.hparams.batch_size,
            shuffle=True,
            num_workers=self.hparams.num_workers,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=2
        )