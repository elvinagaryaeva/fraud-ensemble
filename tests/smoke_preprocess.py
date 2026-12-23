"""Smoke-тест: numpy-предобработка FraudModel должна совпадать с sklearn-эталоном,
а предсказание ансамбля — с ручным прогоном всех 4 моделей."""

import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.model import FraudModel, _extract_probs


def main():
    with open("scalers.pkl", "rb") as f:
        scalers = pickle.load(f)

    rng = np.random.default_rng(0)
    X21 = rng.random((3, 21)).astype(np.float32)
    X21_ref = X21.astype(np.float64)

    pca = scalers["pca"]
    km = scalers["kmeans"]
    iso = scalers["isolation"]
    sc = scalers["standard"]

    pca_0 = pca.transform(X21_ref)
    cluster_dist = km.transform(X21_ref)
    cluster = km.predict(X21_ref).astype(np.float32).reshape(-1, 1)
    iso_scores = iso.decision_function(X21_ref).astype(np.float32).reshape(-1, 1)

    X29_ref = np.concatenate([X21_ref, pca_0, cluster, cluster_dist, iso_scores], axis=1)
    X29_scaled_ref = sc.transform(X29_ref).astype(np.float32)

    m = FraudModel("models")
    X29_scaled_ours = m.preprocess(X21)

    # 1. проверка предобработки
    diff = np.max(np.abs(X29_scaled_ref - X29_scaled_ours))
    print("max|ref - ours| =", diff)
    if diff >= 1e-3:
        print("FAIL: preprocessing diverges")
        sys.exit(1)
    print("OK: preprocessing matches sklearn")

    # 2. проверка ансамбля: ручной прогон 4 моделей на X29_scaled_ref
    probs_ref_list = []
    for fname, sess, inp in m.model_sessions:
        outs = sess.run(None, {inp: X29_scaled_ref})
        probs_ref_list.append(_extract_probs(outs, n_classes=2))
    probs_ref = np.mean(probs_ref_list, axis=0)
    label_ref = np.argmax(probs_ref, axis=1).astype(np.int64)

    # 3. предсказание через FraudModel.predict (тот же путь, что в сервисе)
    res = m.predict(X21)
    probs_ours = res["probabilities"]
    label_ours = res["label"]

    print("probs_ref :", probs_ref)
    print("probs_ours:", probs_ours)
    print("label_ref :", label_ref)
    print("label_ours:", label_ours)

    p_diff = np.max(np.abs(probs_ref - probs_ours))
    l_diff = np.max(np.abs(label_ref - label_ours))
    print("max|probs diff| =", p_diff)
    print("max|label diff| =", l_diff)

    if p_diff >= 1e-4 or l_diff != 0:
        print("FAIL: ensemble prediction diverges")
        sys.exit(1)
    print("OK: ensemble matches")


if __name__ == "__main__":
    main()