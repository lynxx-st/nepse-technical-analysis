from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import pandas as pd

try:
    import tkinter as tk
    from tkinter import filedialog
except Exception:
    tk = None
    filedialog = None


REQUIRED_KEYS = ("t", "o", "h", "l", "c", "v")


def select_json_file() -> Optional[Path]:
    if filedialog is None or tk is None:
        raw = input("Enter full path to NEPSE JSON file: ").strip().strip('"')
        return Path(raw) if raw else None

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    selected = filedialog.askopenfilename(
        title="Select NEPSE stock JSON file",
        filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
    )
    root.destroy()
    return Path(selected) if selected else None


def load_json_ohlcv(file_path: Path) -> pd.DataFrame:
    with file_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    missing = [key for key in REQUIRED_KEYS if key not in data]
    if missing:
        raise ValueError(f"Missing required keys: {missing}")

    lengths = {key: len(data[key]) for key in REQUIRED_KEYS}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"Mismatched array lengths: {lengths}")

    frame = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(data["t"], unit="s"),
            "open": pd.to_numeric(data["o"], errors="coerce"),
            "high": pd.to_numeric(data["h"], errors="coerce"),
            "low": pd.to_numeric(data["l"], errors="coerce"),
            "close": pd.to_numeric(data["c"], errors="coerce"),
            "volume": pd.to_numeric(data["v"], errors="coerce"),
        }
    )
    frame = frame.dropna().sort_values("timestamp").reset_index(drop=True)
    if frame.empty:
        raise ValueError("No valid OHLCV rows found.")
    if len(frame) < 60:
        raise ValueError("At least 60 rows are required for analysis.")
    return frame
