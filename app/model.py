"""Загрузка ONNX-моделей и полная предобработка: 21 сырой → 29 → scaler → ансамбль."""

from pathlib import Path
import json

import numpy as np
import onnxruntime as ort


def _extract_probs(outs, n_classes: int = 2) -> np.ndarray:
    """Извлекает вероятности из outputs onnxruntime: ndarray [N,2] или ZIP map list[dict]."""
    for o in outs:
        if isinstance(o, np.ndarray) and o.ndim == 2 and o.shape[1] == n_classes:
            return o.astype(np.float32)

        if isinstance(o, list) and o and isinstance(o[0], dict):
            probs = np.zeros((len(o), n_classes), dtype=np.float32)
            for i, d in enumerate(o):
                for cls, p in d.items():
                    probs[i, int(cls)] = float(p)
            return probs

        if isinstance(o, dict):
            try:
                cols = [np.asarray(o[k], dtype=np.float32).ravel()
                        for k in sorted(o.keys(), key=lambda x: int(x))]
                return np.stack(cols, axis=1)
            except Exception:
                pass

    raise ValueError(
        f"не удалось извлечь вероятности из outputs: {[type(o).__name__ for o in outs]}"
    )


class FraudModel:
    def __init__(self, models_dir, model_files=None):
        models_dir = Path(models_dir)

        with open(models_dir / "feature_names.json") as f:
            self.feature_names = json.load(f)
        self.n_raw = len(self.feature_names)

        with open(models_dir / "scalers_dump.json") as f:
            scalers = json.load(f)

        self.scaler_mean = np.asarray(scalers["standard"]["standard.mean_"], dtype=np.float32)
        self.scaler_scale = np.asarray(scalers["standard"]["standard.scale_"], dtype=np.float32)
        self.scaler_names = scalers["standard"]["standard.feature_names_in_"]

        self.pca_mean = np.asarray(scalers["pca"]["pca.mean_"], dtype=np.float32)
        self.pca_components = np.asarray(scalers["pca"]["pca.components_"], dtype=np.float32)
        self.km_centers = np.asarray(scalers["kmeans"]["kmeans.cluster_centers_"], dtype=np.float32)

        sess_opts = ort.SessionOptions()
        sess_opts.log_severity_level = 3

        self.iso_session = ort.InferenceSession(
            str(models_dir / "isolation.onnx"),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.iso_input = self.iso_session.get_inputs()[0].name

        if model_files is None:
            model_files = [
                "xgb_model.onnx",
                "lgb_model.onnx",
                "cat_model.onnx",
                "rf_model.onnx",
            ]

        self.model_sessions = []
        for f in model_files:
            s = ort.InferenceSession(
                str(models_dir / f),
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )
            self.model_sessions.append((f, s, s.get_inputs()[0].name))

        # для метаданных outputs берём первую модель
        self.model_session = self.model_sessions[0][1]
        self.model_input = self.model_sessions[0][2]

    def _build_29(self, X21: np.ndarray) -> np.ndarray:
        n = X21.shape[0]

        pca_0 = (X21 - self.pca_mean) @ self.pca_components.T

        diff = X21[:, None, :] - self.km_centers[None, :, :]
        cluster_dist = np.linalg.norm(diff, axis=2)
        cluster = np.argmin(cluster_dist, axis=1).astype(np.float32).reshape(n, 1)

        iso_out = self.iso_session.run(None, {self.iso_input: X21.astype(np.float32)})
        iso_scores = np.asarray(iso_out[1], dtype=np.float32).reshape(n, 1)

        return np.concatenate([X21, pca_0, cluster, cluster_dist, iso_scores], axis=1)

    def preprocess(self, X21) -> np.ndarray:
        X21 = np.asarray(X21, dtype=np.float32)
        if X21.ndim == 1:
            X21 = X21.reshape(1, -1)
        if X21.shape[1] != self.n_raw:
            raise ValueError(f"expected {self.n_raw} features, got {X21.shape[1]}")
        if not np.all(np.isfinite(X21)):
            raise ValueError("input contains non-finite values")
        X29 = self._build_29(X21)
        return ((X29 - self.scaler_mean) / self.scaler_scale).astype(np.float32)

    def predict(self, X21) -> dict:
        X = self.preprocess(X21)

        probs_list = []
        for _, sess, inp in self.model_sessions:
            outs = sess.run(None, {inp: X})
            probs_list.append(_extract_probs(outs, n_classes=2))

        probs = np.mean(probs_list, axis=0)
        if not np.all(np.isfinite(probs)):
            raise ValueError("non-finite probabilities from ensemble")

        label = np.argmax(probs, axis=1).astype(np.int64)
        return {"label": label, "probabilities": probs}