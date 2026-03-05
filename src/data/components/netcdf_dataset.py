from typing import Dict, List, Optional

import netCDF4 as nc
import numpy as np
from torch.utils.data import Dataset


class NetCDFDataset(Dataset):

    def __init__(
        self,
        data_dir: str,
        variables: List[str],
        patterns: Dict[str, str],
        scale: Optional[Dict[str, float]] = None,
        start: Optional[int] = None,
        end: Optional[int] = None,
    ) -> None:
        super().__init__()

        arrays: List[np.ndarray] = []

        for var in variables:
            filepath = data_dir.rstrip("/") + "/" + patterns[var]
            _nc = nc.Dataset(filepath)
            try:
                raw: np.ndarray = np.array(_nc[var])
            finally:
                _nc.close()

            raw = raw[start:end]
            if scale is not None:
                v_min: float = scale[f"{var}_min"]
                v_max: float = scale[f"{var}_max"]
                raw = (raw - v_min) / (v_max - v_min)

            arrays.append(raw.astype(np.float32))

        self.data: np.ndarray = np.stack(arrays, axis=1)


    def __len__(self) -> int:
        return self.data.shape[0]

    def __getitem__(self, idx: int) -> np.ndarray:
        """Return one sample of shape (C, H, W) as float32."""
        return self.data[idx]
