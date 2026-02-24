#!/usr/bin/env python3
#
# Reading anemoi zarr datasets
# License: MIT
#

import numpy as np
from torch.utils.data import Dataset
from anemoi.datasets import open_dataset


class AnemoiDataset(Dataset):
    def __init__(
        self,
        data_path: str,
        start: str,
        end: str,
        thinning: int,
        scale: bool=True,
        reverse_lat: bool=True,
        nan_value: float=None
    ):
        self.scale = scale
        self.reverse_lat = reverse_lat
        self.nan_value = nan_value
        self.ds = open_dataset(
            data_path,
            start=start,
            end=end,
            thinning=thinning)

        if thinning is not None:
            self.field_shape = [axis // thinning for axis in self.ds.field_shape]
        else:
            self.field_shape = self.ds.field_shape

    def __len__(self):
        # exclude last, otherwise error??
        return len(self.ds) - 1

    def __getitem__(self, idx):
        data = self.ds[idx, :, 0, :].reshape([self.ds.shape[1], self.field_shape[0], self.field_shape[1]])
        if self.reverse_lat:
            data = data[:, ::-1, :]
        if self.scale:
            for i in range(self.ds.shape[1]):
                data[i, :, :] = (data[i, :, :] - self.ds.statistics['minimum'][i]) / (
                        self.ds.statistics['maximum'][i] - self.ds.statistics['minimum'][i])
        if self.nan_value is not None:
            data = np.nan_to_num(data, nan=self.nan_value)
        return data
