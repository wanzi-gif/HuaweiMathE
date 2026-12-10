# -*- coding: utf-8 -*-
"""上传文件推理：读取振动信号 → 预处理 → 15 维 legacy 特征 → Q3 DANN 预测。

由统一后端以子进程方式调用，使用 pytorch_dl 环境。
支持 .mat（CWRU 常见变量名）、.npy、单列/多列 .csv。
"""
import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.io import loadmat
from sklearn.preprocessing import StandardScaler

CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE))

import common as C  # noqa: E402
from models import DANN1DCNN  # noqa: E402

CLASSES = ["B", "IR", "N", "OR"]
OUTPUT = Path(C.OUTPUT_DIR)


def load_signal(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        return np.asarray(np.load(path), dtype=np.float64).ravel()
    if suffix == ".csv":
        arr = np.genfromtxt(path, delimiter=",", dtype=np.float64)
        if arr.ndim == 1:
            return arr
        arr = np.nan_to_num(arr)
        if arr.shape[1] == 1:
            return arr[:, 0]
        # 若第一列是递增索引，先去掉
        if arr.shape[0] > 2 and np.allclose(np.diff(arr[:, 0]), 1):
            arr = arr[:, 1:]
        # 选择方差最大的列作为振动信号
        return arr[:, int(np.argmax(arr.std(axis=0)))]
    if suffix == ".mat":
        mat = loadmat(path)
        keys = [key for key in mat if not key.startswith("__")]
        if not keys:
            raise ValueError("mat 文件中没有可用变量")
        key = next((k for k in keys if k.upper().endswith("_DE_TIME")), None)
        key = key or next((k for k in keys if k.upper().endswith("_FE_TIME")), None)
        key = key or keys[0]
        return np.asarray(mat[key], dtype=np.float64).ravel()
    raise ValueError("仅支持 .mat / .npy / .csv 文件")


def infer_rate_and_rpm(path: Path, sr: int, rpm: float):
    name = path.name.lower()
    if "12k" in name:
        sr = 12000
    elif "48k" in name:
        sr = 48000
    match = re.search(r"\((\d+(?:\.\d+)?)\s*rpm\)", path.name, re.IGNORECASE)
    if match:
        rpm = float(match.group(1))
    return sr, rpm


def build_features(signal: np.ndarray, sr: int, rpm: float) -> np.ndarray:
    segments = C.preprocess_signal(signal, sr)
    if len(segments) == 0:
        raise ValueError("信号长度不足一个 4096 点窗口")
    # legacy 特征在 Q1 中是对每个窗口先做 Z-score 再提取的
    segments = C.zscore_segments(segments)
    rows = [C.extract_features_legacy(seg, rpm, C.TARGET_BEARING) for seg in segments]
    return np.asarray(
        [[float(row[name]) for name in C.FEATURE_NAMES_LEGACY] for row in rows],
        dtype=np.float32,
    )


def similar_cases(upload_features: np.ndarray, top_k: int = 6):
    src_path = OUTPUT / "source_features_legacy.csv"
    meta_path = OUTPUT / "source_features_meta.csv"
    if not src_path.exists() or not meta_path.exists():
        return []
    src = pd.read_csv(src_path, encoding="utf-8-sig")
    meta = pd.read_csv(meta_path, encoding="utf-8-sig")
    if len(src) != len(meta):
        return []
    src["source_path"] = meta["source_path"].values
    src["sensor"] = meta["sensor"].values
    features = C.FEATURE_NAMES_LEGACY
    grouped = src.groupby("source_path")[features].median()
    labels = src.groupby("source_path")["label"].first()
    sensors = src.groupby("source_path")["sensor"].first()
    scaler = StandardScaler().fit(grouped.values)
    matrix = scaler.transform(grouped.values)
    center = scaler.transform(np.median(upload_features, axis=0, keepdims=True))[0]
    distances = np.linalg.norm(matrix - center, axis=1)
    order = np.argsort(distances)[:top_k]
    cases = []
    for idx in order:
        key = grouped.index[idx]
        cases.append({
            "file": Path(str(key)).name,
            "path": str(key),
            "label": str(labels.loc[key]),
            "sensor": str(sensors.loc[key]),
            "distance": float(distances[idx]),
        })
    return cases


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", required=True)
    parser.add_argument("--sr", type=int, default=32000)
    parser.add_argument("--rpm", type=float, default=600.0)
    parser.add_argument("--out", required=True)
    parser.add_argument("--id", required=True)
    args = parser.parse_args()

    path = Path(args.path)
    sr, rpm = infer_rate_and_rpm(path, args.sr, args.rpm)
    signal = load_signal(path)
    features = build_features(signal, sr, rpm)

    checkpoint = torch.load(OUTPUT / "q3_dann_best.pt", map_location="cpu")
    model = DANN1DCNN(
        num_classes=int(checkpoint.get("num_classes", 4)),
        input_length=int(checkpoint.get("input_length", features.shape[1])),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    scaler = joblib.load(OUTPUT / "q3_target_scaler.joblib")
    scaled = scaler.transform(features).astype(np.float32)
    with torch.no_grad():
        logits, _, _ = model(torch.from_numpy(scaled))
        proba = torch.softmax(logits, dim=1).numpy()

    predicted = proba.argmax(axis=1)
    total = int(len(predicted))
    counts = {name: int((predicted == idx).sum()) for idx, name in enumerate(CLASSES)}
    top = max(counts, key=counts.get)
    confidence = counts[top] / total * 100.0
    probs = [value / total for value in counts.values() if value > 0]
    entropy = -sum(p * np.log2(p) for p in probs)
    ordered = sorted(counts.values(), reverse=True)
    margin = (ordered[0] - ordered[1]) / total if len(ordered) > 1 else 0.0
    candidates = sorted(counts, key=counts.get, reverse=True)[:2]

    result = {
        "id": args.id,
        "name": path.name,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "sample_rate": sr,
        "rpm": rpm,
        "segments": total,
        "prediction": top,
        "confidence": round(confidence, 2),
        "mean_prob_confidence": round(float(proba.max(axis=1).mean() * 100), 2),
        "counts": counts,
        "entropy": round(float(entropy), 6),
        "entropy_norm": round(float(entropy / 2.0), 6),
        "margin": round(float(margin), 6),
        "candidates": candidates,
        "similar_cases": similar_cases(features),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "prediction": top, "confidence": result["confidence"],
        "segments": total, "entropy_norm": result["entropy_norm"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
