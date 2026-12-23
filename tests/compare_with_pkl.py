#!/usr/bin/env python3
"""Сверка rf_model.onnx с rf_model.pkl из fraud_models_bundle.zip."""

import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.model import FraudModel, _extract_probs


def main():
    pkl_path = Path("rf_model.pkl")
    if not pkl_path.exists():
        print("rf_model.pkl not found — skipping comparison")
        sys.exit(0)

    m = FraudModel("models")
    rng = np.random.default_rng(0)
    X21 = rng.random((5, 21)).astype(np.float32)
    X29_scaled = m.preprocess(X21)

    with open(pkl_path, "rb") as f:
        rf = pickle.load(f)

    p_sklearn = rf.predict_proba(X29_scaled)[:, 1]

    for fname, sess, inp in m.model_sessions:
        if fname == "rf_model.onnx":
            outs = sess.run(None, {inp: X29_scaled})
            p_onnx = _extract_probs(outs)[:, 1]
            diff = np.max(np.abs(p_sklearn - p_onnx))
            print("sklearn rf:", p_sklearn)
            print("onnx    rf:", p_onnx)
            print("max|diff| :", diff)
            if diff >= 1e-4:
                print("FAIL: onnx diverges from sklearn")
                sys.exit(1)
            print("OK: onnx matches sklearn")


if __name__ == "__main__":
    main()