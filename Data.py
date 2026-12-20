"""Entrada NDT, unidades originais e partição temporal."""
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / "ndt_tests_corrigido.csv"
CSV = Path(os.getenv("NDT_CSV", LOCAL if LOCAL.exists() else ROOT.parent / LOCAL.name))
OUT = ROOT / "resultados"
VARIABLES = ["download_throughput_bps", "upload_throughput_bps",
             "rtt_download_sec", "rtt_upload_sec", "packet_loss_percent"]


def load(path=CSV):
    frame = pd.read_csv(path)
    frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True, errors="raise")
    if frame[["timestamp", "client", "server"]].isna().any().any():
        raise ValueError("Medição sem data, cliente ou servidor")
    for key in VARIABLES:
        values = pd.to_numeric(frame[key], errors="coerce")
        valid = values.between(0, 100) if key == "packet_loss_percent" else values > 0
        frame[key] = values.where(valid & np.isfinite(values))
    return frame


def split_chronological(frame):
    ordered = frame.sort_values("timestamp", kind="stable")
    cutoff = ordered.timestamp.iloc[len(ordered)*7//10]
    before = ordered.timestamp < cutoff
    if not before.any():
        raise ValueError("Datas insuficientes para o corte temporal")
    return ordered[before], ordered[~before]


def loss_counts(percent, packets=1000):
    values = np.asarray(percent, dtype=float)
    if not np.all(np.isfinite(values) & (values >= 0) & (values <= 100)):
        raise ValueError("Perda fora de 0 a 100%")
    return np.rint(values * (packets / 100.0)).astype(np.int64)
