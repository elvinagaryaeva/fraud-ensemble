#!/usr/bin/env python3
"""Разбор scalers.pkl: извлекает mean_/scale_/components_/cluster_centers_
и сохраняет в scalers_dump.json (только числа, без sklearn-объектов)."""

import argparse
import json
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np

# sklearn 1.2.2 -> 1.7.x выдаёт InconsistentVersionWarning;
# нам это не мешает, глушим шум.
warnings.filterwarnings("ignore", message="Trying to unpickle estimator")


def extract(obj, prefix=""):
    """Рекурсивно вытаскивает numpy-атрибуты из объекта."""
    out = {}
    for attr in (
        "mean_", "scale_", "components_", "cluster_centers_",
        "explained_variance_", "explained_variance_ratio_",
        "singular_values_", "feature_names_in_",
        "n_components", "n_clusters", "n_features_in_",
    ):
        if hasattr(obj, attr):
            val = getattr(obj, attr)
            key = f"{prefix}{attr}"
            if isinstance(val, np.ndarray):
                out[key] = val.tolist()
                print(f"  {key}: shape={val.shape}, dtype={val.dtype}")
            else:
                out[key] = val
                print(f"  {key}: {val}")
    return out


def main():
    parser = argparse.ArgumentParser(description="Dump scalers.pkl to JSON")
    parser.add_argument(
        "pickle_path", nargs="?", default="scalers.pkl",
        help="путь к scalers.pkl (по умолчанию: ./scalers.pkl)",
    )
    parser.add_argument(
        "-o", "--output", default=None,
        help="куда сохранить JSON (по умолчанию: рядом с pickle)",
    )
    args = parser.parse_args()

    pickle_path = Path(args.pickle_path).resolve()
    if not pickle_path.exists():
        print(f"ERROR: файл не найден: {pickle_path}", file=sys.stderr)
        sys.exit(1)

    output_path = Path(args.output) if args.output else pickle_path.with_name("scalers_dump.json")

    print(f"Loading {pickle_path} ...")
    with open(pickle_path, "rb") as f:
        scalers = pickle.load(f)

    if not isinstance(scalers, dict):
        print(f"WARNING: ожидался dict, получен {type(scalers).__name__}", file=sys.stderr)

    print(f"Keys: {list(scalers.keys())}\n")

    result = {}
    for name, obj in scalers.items():
        print(f"=== {name}: {type(obj).__name__} ===")
        result[name] = extract(obj, prefix=f"{name}.")
        print()

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"Saved: {output_path}")
    print(f"Size:  {output_path.stat().st_size} bytes")


if __name__ == "__main__":
    main()