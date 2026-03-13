from typing import Dict, List, Optional

from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset

import logging
import numpy as np
import netCDF4 as nc


def read_nc(
        directory,
        dataset,
        variables=("psl", "zg500"),
        input_shape=(2, 32, 64),
        scale=None,
):
    """
    Reads a nc files for each variable depending on a pattern with source_id and variants
    :param directory: location of nc files
    :param dataset: train, val or test
    :param variables: each variable corresponds to a set of nc files
    :param input_shape: shape of a sample in the dataset (should be the same for all variables)
    :param scale: dictionary with minimum and maximum for each variable
    :return: dataset
    """
    if input_shape[0] != len(variables):
        logging.error("Nbr of channels in input_shape should match the nbr of variables")
        exit(1)

    for i, variable in enumerate(variables):
        pattern = variable + "_pattern"
        minimum = variable + "_min"
        maximum = variable + "_max"
        files = [directory +
                 dataset[pattern].replace("{source_id}", source["source_id"]).replace("{variant}", variant)
                 for source in dataset["pattern_values"] for variant in source["variants"]]

        # concat files
        var = np.empty((0, *input_shape[1:]))
        for file in files:
            var_file_data = np.array(nc.Dataset(file)[variable])
            var = np.append(var, var_file_data, axis=0)

        # slicing
        if "range" in dataset:
            var = var[dataset["range"][0]:dataset["range"][1]]

        # scaling
        if scale is not None:
            var = (var - scale[minimum]) / (scale[maximum] - scale[minimum])

        # adding variable as channel to data
        if input_shape[1] != var.shape[1] or input_shape[2] != var.shape[2]:
            logging.error("Input shape does not match the shape of ", variable)
            exit(1)
        if i == 0:
            data = np.zeros((var.shape[0], input_shape[0], input_shape[1], input_shape[2]), dtype=np.float32)
        data[:, i, :, :] = var.astype(np.float32)

    return data

class NetCDFDataModule(LightningDataModule):

    def __init__(
        self,
        data_dir: str,
        variables: List[str],
        input_shape: tuple,
        scale: Dict,
        splits: Dict,
        batch_size: int = 512,
        num_workers: int = 0,
        **kwargs
    ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False)

        self.data_train: Optional[np.ndarray] = None
        self.data_val: Optional[np.ndarray] = None
        self.data_test: Optional[np.ndarray] = None


    def setup(self, stage: Optional[str] = None) -> None:
        if self.data_train is not None and self.data_val is not None and self.data_test is not None:
            return

        self.data_train = read_nc(directory=self.hparams.data_dir,
                                              dataset=self.hparams.splits["train"],
                                              variables=self.hparams.variables,
                                              input_shape=self.hparams.input_shape,
                                              scale=self.hparams.scale
                                              )
        self.data_val= read_nc(directory=self.hparams.data_dir,
                                              dataset=self.hparams.splits["val"],
                                              variables=self.hparams.variables,
                                              input_shape=self.hparams.input_shape,
                                              scale=self.hparams.scale
                                          )
        self.data_test = read_nc(directory=self.hparams.data_dir,
                                              dataset=self.hparams.splits["test"],
                                              variables=self.hparams.variables,
                                              input_shape=self.hparams.input_shape,
                                              scale=self.hparams.scale
                                            )


    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.data_train,
            batch_size=self.hparams.batch_size,
            shuffle=True,
            num_workers=self.hparams.num_workers,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=2
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.data_val,
            batch_size=self.hparams.batch_size,
            shuffle=True,
            num_workers=self.hparams.num_workers,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=2
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.data_test,
            batch_size=self.hparams.batch_size,
            shuffle=True,
            num_workers=self.hparams.num_workers,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=2
        )