from typing import Dict, List, Optional

from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset

from src.data.components.netcdf_dataset import NetCDFDataset


class NetCDFDataModule(LightningDataModule):

    def __init__(
        self,
        data_dir: str,
        variables: List[str],
        patterns: Dict[str, str],
        scale: Dict[str, float],
        splits: Dict[str, Dict[str, int]],
        batch_size: int = 512,
        num_workers: int = 0,
        **kwargs
    ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False)

        self.data_train: Optional[Dataset] = None
        self.data_val: Optional[Dataset] = None
        self.data_test: Optional[Dataset] = None


    def setup(self, stage: Optional[str] = None) -> None:
        if self.data_train and self.data_val and self.data_test:
            return

        self.data_train = NetCDFDataset(
            data_dir=self.hparams.data_dir,
            variables=self.hparams.variables,
            patterns=self.hparams.patterns,
            scale=self.hparams.scale,
            start=self.hparams.splits["train"]["start"],
            end=self.hparams.splits["train"]["end"],
        )
        self.data_val = NetCDFDataset(
            data_dir=self.hparams.data_dir,
            variables=self.hparams.variables,
            patterns=self.hparams.patterns,
            scale=self.hparams.scale,
            start=self.hparams.splits["val"]["start"],
            end=self.hparams.splits["val"]["end"],
        )
        self.data_test = NetCDFDataset(
            data_dir=self.hparams.data_dir,
            variables=self.hparams.variables,
            patterns=self.hparams.patterns,
            scale=self.hparams.scale,
            start=self.hparams.splits["test"]["start"],
            end=self.hparams.splits["test"]["end"],
        )


    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.data_train,
            batch_size=self.hparams.batch_size,
            shuffle=True,
            num_workers=self.hparams.num_workers,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.data_val,
            batch_size=self.hparams.batch_size,
            shuffle=True,
            num_workers=self.hparams.num_workers,
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.data_test,
            batch_size=self.hparams.batch_size,
            shuffle=True,
            num_workers=self.hparams.num_workers,
        )
