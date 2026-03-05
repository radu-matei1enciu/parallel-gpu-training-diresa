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

        self.data_dir = data_dir.rstrip("/")
        self.variables = variables
        self.patterns = patterns
        self.scale = scale
        self.start = start if start is not None else 0

        first_var = variables[0]
        first_path = f"{self.data_dir}/{patterns[first_var]}"
        _meta = nc.Dataset(first_path)
        try:
            total_timesteps, self.height, self.width = _meta[first_var].shape
        finally:
            _meta.close()

        self.end = min(end, total_timesteps) if end is not None else total_timesteps
        self._length = self.end - self.start
        self._handles: Optional[Dict[str, nc.Dataset]] = None


    def _open_handles(self) -> None:

        self._handles = {
            var: nc.Dataset(f"{self.data_dir}/{self.patterns[var]}")
            for var in self.variables
        }

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, idx: int) -> np.ndarray:

        # Open file handles on first access within this worker process
        if self._handles is None:
            self._open_handles()

        global_idx = self.start + idx
        channels: List[np.ndarray] = []

        for var in self.variables:
            # Read a single time step: result shape is (H, W)
            frame: np.ndarray = np.array(
                self._handles[var][var][global_idx, :, :]
            ).astype(np.float32)

            # Per-variable min-max normalisation to [0, 1]
            if self.scale is not None:
                v_min: float = self.scale[f"{var}_min"]
                v_max: float = self.scale[f"{var}_max"]
                frame = (frame - v_min) / (v_max - v_min)

            channels.append(frame)

        # Stack along new channel axis: (C, H, W)
        return np.stack(channels, axis=0)

    def __del__(self) -> None:
        if self._handles is not None:
            for handle in self._handles.values():
                try:
                    handle.close()
                except Exception:
                    pass
