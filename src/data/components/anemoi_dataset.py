#!/usr/bin/env python3
#
# Reading anemoi zarr datasets
# License: MIT
#

import numpy as np
from torch.utils.data import Dataset
from anemoi.datasets import open_dataset


class AnemoiDataset(Dataset):
    def __init__(self, dataset, config, scale=True, reverse_lat=True, nan_value=None):
        self.scale = scale
        self.reverse_lat = reverse_lat
        self.nan_value = nan_value
        self.ds = open_dataset(**config[dataset])
        # check if thinning is used
        if "thinning" in config[dataset]:
            self.field_shape = [axis // config[dataset]["thinning"] for axis in self.ds.field_shape]
        else:
            self.field_shape = self.ds.field_shape

    def __len__(self):
        # exclude last, otherwise error??
        return len(self.ds) - 1

    def __getitem__(self, idx):
        data = self.ds[idx, :, 0, :].reshape([1, 48, 96])
        if self.reverse_lat:
            data = data[:, ::-1, :]
        if self.scale:
            for i in range(self.ds.shape[1]):
                data[i, :, :] = (data[i, :, :] - self.ds.statistics['minimum'][i]) / (
                        self.ds.statistics['maximum'][i] - self.ds.statistics['minimum'][i])
        if self.nan_value is not None:
            data = np.nan_to_num(data, nan=self.nan_value)
        return data
