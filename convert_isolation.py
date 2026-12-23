#!/usr/bin/env python3
"""Конвертирует IsolationForest из scalers.pkl в isolation.onnx
через skl2onnx.to_onnx (target_opset ai.onnx.ml = 2)
и проверяет совпадение выхода ONNX с decision_function."""

import argparse
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import onnxruntime as ort
from skl2onnx import to_onnx

warnings.filterwarnings("ignore", message="Trying to unpickle estimator")


def main():
    parser = argparse.ArgumentParser(description="Convert IsolationForest to ONNX via to_onnx")
    parser.add_argument("pickle_path", nargs="?", default="scalers.pkl")
    parser.add_argument("-o", "--output", default="isolation.onnx")
    args = parser.parse_args()

    pickle_path = Path(args.pickle_path).resolve()
    if not pickle_path.exists():
        print(f"ERROR: файл не найден: {pickle_path}", file=sys.stderr)
        sys.exit(1)

    print(f"Loading {pickle_path} ...")
    with open(pickle_path, "rb") as f:
        scalers = pickle.load(f)

    if "isolation" not in scalers:
        print(f"ERROR: нет ключа 'isolation'. Есть: {list(scalers.keys())}", file=sys.stderr)
        sys.exit(1)

    iso = scalers["isolation"]
    n_features = iso.n_features_in_
    print(f"IsolationForest: n_features_in_={n_features}")

    X_sample = np.zeros((1, n_features), dtype=np.float32)
    target_opset = {"": 15, "ai.onnx.ml": 2}

    print(f"Converting via to_onnx (target_opset={target_opset}) ...")
    onx = to_onnx(
        iso,
        X_sample,
        target_opset=target_opset,
        options={id(iso): {"score_samples": True}},
    )
    print("Converted")

    out_path = Path(args.output).resolve()
    with open(out_path, "wb") as f:
        f.write(onx.SerializeToString())
    print(f"Saved: {out_path}")

    print("\nVerifying outputs ...")
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    print("Inputs :", [(i.name, i.shape, i.type) for i in sess.get_inputs()])
    print("Outputs:", [(o.name, o.shape, o.type) for o in sess.get_outputs()])

    rng = np.random.default_rng(42)
    X = rng.random((5, n_features)).astype(np.float32)

    sk_scores = iso.score_samples(X)
    sk_dec = iso.decision_function(X)

    onnx_out = sess.run(None, {sess.get_inputs()[0].name: X})

    print("\nsklearn score_samples   :", sk_scores)
    print("sklearn decision_function:", sk_dec)
    for i, out in enumerate(onnx_out):
        arr = np.asarray(out).ravel()
        print(f"ONNX output[{i}] ({sess.get_outputs()[i].name}):", arr[:5])
        if arr.shape == sk_scores.shape:
            print(f"  max|onnx - score_samples|    = {np.max(np.abs(arr - sk_scores)):.6g}")
        if arr.shape == sk_dec.shape:
            print(f"  max|onnx - decision_function| = {np.max(np.abs(arr - sk_dec)):.6g}")

    print("\nDone.")


if __name__ == "__main__":
    main()