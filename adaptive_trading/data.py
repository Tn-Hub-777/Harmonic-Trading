from __future__ import annotations

from pathlib import Path

import pandas as pd

from trading.marketdata import load_mt5_csv

from .config import DataConfig


def load_market_data(config: DataConfig, repo_root: Path) -> dict[str, pd.DataFrame]:
    """Load + validate every timeframe. Frames carry time (server open), close_time, time_utc, spread."""
    repo_root = Path(repo_root)
    frames: dict[str, pd.DataFrame] = {}

    for timeframe in config.timeframes:
        path = repo_root / config.data_dir / config.file_map[timeframe]
        frames[timeframe] = load_mt5_csv(path, timeframe=timeframe)

    if config.max_master_rows:
        master_df = frames[config.master_timeframe].tail(config.max_master_rows).copy()
        master_start = master_df["time"].iloc[0] - pd.Timedelta(days=3)
        master_end = master_df["close_time"].iloc[-1]

        frames[config.master_timeframe] = master_df.reset_index(drop=True)
        for timeframe, frame in list(frames.items()):
            if timeframe == config.master_timeframe:
                continue
            mask = (frame["time"] >= master_start) & (frame["close_time"] <= master_end)
            frames[timeframe] = frame.loc[mask].reset_index(drop=True)

    return frames
