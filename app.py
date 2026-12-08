"""
CICIDS2017 Network Intrusion Detection System
Machine Learning, Deep Learning and Multi-Score Latent Fusion (MSLF)

Run with:  streamlit run app.py

All inference uses the trained artifacts supplied with the project. Nothing is
retrained and no prediction is simulated.
"""
from __future__ import annotations

import io
import json
import os
import re
import sys
import warnings
from datetime import datetime
from importlib import metadata as importlib_metadata
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

APP_VERSION = "1.0.0"
BASE_DIR = Path(__file__).resolve().parent

# --------------------------------------------------------------------------- #
# Constants: files, features, models
# --------------------------------------------------------------------------- #
RF_CANDIDATES = ["random_forest (1).joblib", "random_forest__1_.joblib", "random_forest.joblib"]
FILES = {
    "XGBoost classifier": ["xgboost.joblib"],
    "Random Forest classifier": RF_CANDIDATES,
    "Encoder (Keras)": ["encoder.keras"],
    "Autoencoder (Keras)": ["autoencoder.keras"],
    "Anomaly models": ["anomaly_models.joblib"],
    "Anomaly config": ["anomaly_config.joblib"],
    "Preprocessing config": ["preprocessing.json"],
    "MSLF config": ["mslf_config.json"],
    "Project metadata": ["metadata.json"],
}

FEATURES = [
    "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
    "Total Length of Fwd Packets", "Total Length of Bwd Packets",
    "Fwd Packet Length Min", "Fwd Packet Length Mean", "Fwd Packet Length Std",
    "Flow Bytes/s", "Flow IAT Std", "Flow IAT Min", "Fwd IAT Total", "Fwd IAT Std",
    "Fwd IAT Min", "Bwd IAT Total", "Bwd IAT Std", "Bwd IAT Min", "Fwd PSH Flags",
    "Bwd Packets/s", "Packet Length Std", "FIN Flag Count", "RST Flag Count",
    "PSH Flag Count", "ACK Flag Count", "URG Flag Count", "Down/Up Ratio",
    "Init_Win_bytes_backward", "min_seg_size_forward", "Active Mean", "Active Std",
]

SECTIONS = [
    ("A. Flow information", ["Flow Duration"]),
    ("B. Packet information", ["Total Fwd Packets", "Total Backward Packets",
                               "Total Length of Fwd Packets", "Total Length of Bwd Packets"]),
    ("C. Forward packet statistics", ["Fwd Packet Length Min", "Fwd Packet Length Mean",
                                      "Fwd Packet Length Std"]),
    ("D. Flow timing statistics", ["Flow Bytes/s", "Flow IAT Std", "Flow IAT Min"]),
    ("E. Forward and backward inter-arrival time", ["Fwd IAT Total", "Fwd IAT Std", "Fwd IAT Min",
                                                    "Bwd IAT Total", "Bwd IAT Std", "Bwd IAT Min"]),
    ("F. Packet flags and rates", ["Fwd PSH Flags", "Bwd Packets/s", "Packet Length Std",
                                   "FIN Flag Count", "RST Flag Count", "PSH Flag Count",
                                   "ACK Flag Count", "URG Flag Count"]),
    ("G. TCP and active flow information", ["Down/Up Ratio", "Init_Win_bytes_backward",
                                            "min_seg_size_forward", "Active Mean", "Active Std"]),
]

FEATURE_HELP = {
    "Flow Duration": "Total duration of the flow in microseconds.",
    "Total Fwd Packets": "Number of packets sent from the source to the destination.",
    "Total Backward Packets": "Number of packets sent from the destination back to the source.",
    "Total Length of Fwd Packets": "Total payload size, in bytes, of all forward packets.",
    "Total Length of Bwd Packets": "Total payload size, in bytes, of all backward packets.",
    "Fwd Packet Length Min": "Smallest forward packet length in the flow (bytes).",
    "Fwd Packet Length Mean": "Mean forward packet length in the flow (bytes).",
    "Fwd Packet Length Std": "Standard deviation of forward packet lengths (bytes).",
    "Flow Bytes/s": "Flow throughput: bytes transferred per second.",
    "Flow IAT Std": "Standard deviation of the time between two packets in the flow (microseconds).",
    "Flow IAT Min": "Minimum time between two packets in the flow (microseconds).",
    "Fwd IAT Total": "Total time between consecutive forward packets (microseconds).",
    "Fwd IAT Std": "Standard deviation of the time between forward packets (microseconds).",
    "Fwd IAT Min": "Minimum time between two forward packets (microseconds).",
    "Bwd IAT Total": "Total time between consecutive backward packets (microseconds).",
    "Bwd IAT Std": "Standard deviation of the time between backward packets (microseconds).",
    "Bwd IAT Min": "Minimum time between two backward packets (microseconds).",
    "Fwd PSH Flags": "Number of times the PSH flag was set in forward packets (0 for UDP).",
    "Bwd Packets/s": "Backward packets per second.",
    "Packet Length Std": "Standard deviation of packet length across the whole flow (bytes).",
    "FIN Flag Count": "Number of packets with the FIN flag set.",
    "RST Flag Count": "Number of packets with the RST flag set.",
    "PSH Flag Count": "Number of packets with the PSH flag set.",
    "ACK Flag Count": "Number of packets with the ACK flag set.",
    "URG Flag Count": "Number of packets with the URG flag set.",
    "Down/Up Ratio": "Ratio of download (backward) to upload (forward) traffic.",
    "Init_Win_bytes_backward": "Initial TCP window size in bytes in the backward direction (-1 when absent).",
    "min_seg_size_forward": "Minimum TCP segment size observed in the forward direction (bytes).",
    "Active Mean": "Mean time the flow was active before becoming idle (microseconds).",
    "Active Std": "Standard deviation of the active time before becoming idle (microseconds).",
}

INTEGER_FEATURES = {
    "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
    "Total Length of Fwd Packets", "Total Length of Bwd Packets", "Fwd Packet Length Min",
    "Fwd PSH Flags", "FIN Flag Count", "RST Flag Count", "PSH Flag Count", "ACK Flag Count",
    "URG Flag Count", "Init_Win_bytes_backward", "min_seg_size_forward",
}

OP_POINTS = {
    "FPR1": "FPR1 - 1% false-positive point (project target)",
    "FPR5": "FPR5 - 5% false-positive point",
    "F1opt": "F1opt - F1-optimal point",
}

# kind: classifier -> confirmed malicious class, anomaly/fusion -> anomalous (not confirmed attack)
MODEL_SPECS = {
    "Random Forest": dict(type="Supervised classifier (scikit-learn)", kind="classifier",
                          needs=["rf"]),
    "XGBoost": dict(type="Supervised classifier (gradient boosting)", kind="classifier",
                    needs=["xgb"]),
    "Denoising Autoencoder": dict(type="Deep learning, reconstruction error", kind="anomaly",
                                  needs=["ae"], thr="AE (recon.)", cal="AE_Recon"),
    "Isolation Forest": dict(type="Unsupervised anomaly detector (input space)", kind="anomaly",
                             needs=["if_in"], thr="IF (input space)", cal="IF (input space)"),
    "Latent Isolation Forest": dict(type="Unsupervised anomaly detector (latent space)",
                                    kind="anomaly", needs=["enc", "if_lat"], thr="Latent IF",
                                    cal="Latent_IF"),
    "Latent Residual Isolation Forest": dict(type="Unsupervised anomaly detector (latent + residual)",
                                             kind="anomaly", needs=["ae", "enc", "if_res"],
                                             thr="LatentRes IF", cal="LatentRes_IF"),
    "Mahalanobis Distance": dict(type="Statistical distance (Ledoit-Wolf, input space)",
                                 kind="anomaly", needs=["maha_in"],
                                 thr="Input Mahalanobis (no AE)", cal="Input_Maha"),
    "KNN": dict(type="Nearest-neighbour distance (input space)", kind="anomaly",
                needs=["knn_in"], thr="Input kNN (no AE)", cal="Input_kNN"),
    "MSLF": dict(type="Multi-Score Latent Fusion", kind="fusion", needs=[],
                 thr="Fusion-Opt (MSLF)"),
    "Hybrid": dict(type="Hybrid: XGBoost OR MSLF", kind="fusion", needs=["xgb"],
                   thr="Hybrid (XGB OR MSLF)"),
}

# MSLF fusion component -> (artifact key(s) required, human label)
MSLF_COMPONENT_NEEDS = {
    "AE_Recon": ["ae"],
    "Latent_IF": ["enc", "if_lat"],
    "LatentRes_IF": ["ae", "enc", "if_res"],
    "Latent_Maha": ["enc", "maha_lat"],
    "Latent_kNN": ["enc", "knn_lat"],
}

INFERRED_CONVENTION = {"Mahalanobis Distance", "KNN", "Latent Residual Isolation Forest", "Hybrid"}

VERDICT_NORMAL = "Normal Traffic"
VERDICT_ANOMALY = "Anomalous Traffic"
VERDICT_MALICIOUS = "Potentially Malicious Traffic"
VERDICT_INVALID = "Invalid input"

C_BG = "#070B1A"
C_CYAN = "#22D3EE"
C_BLUE = "#3B82F6"
C_PURPLE = "#8B5CF6"
C_OK = "#22C55E"
C_WARN = "#F59E0B"
C_BAD = "#EF4444"
C_MUTED = "#8FA3C7"

PAGES = ["Dashboard", "Manual Detection", "Batch CSV Detection", "Model Comparison",
         "MSLF Analysis", "Detection History", "About Project"]


# --------------------------------------------------------------------------- #
# Preprocessing
# --------------------------------------------------------------------------- #
class Preprocessor:
    """Reproduces the training-time transform described by preprocessing.json.

    Order: (optional) median imputation of non-finite values -> signed log1p ->
    standardisation (x - mean) / scale -> clipping to +/- clip.

    The signed log1p step is not named in preprocessing.json. It is established
    from the stored statistics: the stored means/scales of the binary flag columns
    equal 0.693*p and 0.693*sqrt(p(1-p)), i.e. they are statistics of log1p(x),
    and Flow Duration's stored median (49107.5) maps to the stored mean (10.7).
    A sign-preserving log1p is used so that the legitimate value -1 of
    Init_Win_bytes_backward does not produce -inf.
    """

    def __init__(self, cfg: dict):
        self.median = np.asarray(cfg["median"], dtype=np.float64)
        self.mean = np.asarray(cfg["mean"], dtype=np.float64)
        self.scale = np.asarray(cfg["scale"], dtype=np.float64)
        self.clip = float(cfg["clip"])
        self.features = list(cfg["features"])

    def transform(self, X: np.ndarray, impute: bool = False) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.shape[1] != len(self.features):
            raise ValueError(f"Expected {len(self.features)} features, received {X.shape[1]}.")
        bad = ~np.isfinite(X)
        if bad.any():
            if not impute:
                raise ValueError("Input contains NaN or infinite values.")
            X = np.where(bad, self.median, X)
        X = np.sign(X) * np.log1p(np.abs(X))
        Z = (X - self.mean) / self.scale
        return np.clip(Z, -self.clip, self.clip).astype(np.float32)


# --------------------------------------------------------------------------- #
# Artifact loading
# --------------------------------------------------------------------------- #
def _find_file(candidates: list[str]) -> Path | None:
    for name in candidates:
        p = BASE_DIR / name
        if p.exists():
            return p
    return None


def _load_json(candidates: list[str]) -> dict:
    p = _find_file(candidates)
    if p is None:
        raise FileNotFoundError(f"{candidates[0]} not found next to app.py")
    with open(p, "r", encoding="utf-8") as fh:
        return json.load(fh)


@st.cache_resource(show_spinner="Loading trained models...")
def load_artifacts() -> dict:
    art: dict = {"log": [], "ok": set(), "obj": {}, "warnings": [], "exec": {}, "available": {},
                 "latent_dim": 4, "knn_k": 5, "versions": {}}

    def log(component: str, status: str, detail: str):
        art["log"].append({"Component": component, "Status": status, "Detail": detail})

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        # ---- JSON configs ----
        try:
            cfg = _load_json(FILES["Preprocessing config"])
            if list(cfg["features"]) != FEATURES:
                raise ValueError("Feature names/order in preprocessing.json differ from the required 30 features.")
            for k in ("median", "mean", "scale", "feature_indices"):
                if len(cfg[k]) != 30:
                    raise ValueError(f"'{k}' does not contain 30 values.")
            art["obj"]["prep"] = Preprocessor(cfg)
            art["obj"]["prep_cfg"] = cfg
            art["ok"].add("prep")
            log("Preprocessing config", "Loaded", "30 features, clip = %.1f" % cfg["clip"])
        except Exception as exc:
            log("Preprocessing config", "Error", str(exc))

        try:
            m = _load_json(FILES["MSLF config"])
            comps, w = m["fusion_components"], m["fusion_weights"]
            if len(comps) != len(w):
                raise ValueError("fusion_components and fusion_weights differ in length.")
            unknown = [c for c in comps if c not in MSLF_COMPONENT_NEEDS]
            if unknown:
                raise ValueError(f"Unknown fusion components: {unknown}")
            art["obj"]["mslf"] = m
            art["ok"].add("mslf")
            log("MSLF config", "Loaded", f"{len(comps)} components, weights = {w}")
        except Exception as exc:
            log("MSLF config", "Error", str(exc))

        try:
            art["obj"]["meta"] = _load_json(FILES["Project metadata"])
            art["latent_dim"] = int(art["obj"]["meta"].get("latent_dimension", 4))
            log("Project metadata", "Loaded", art["obj"]["meta"].get("method", ""))
        except Exception as exc:
            log("Project metadata", "Error", str(exc))

        # ---- anomaly config ----
        try:
            p = _find_file(FILES["Anomaly config"])
            if p is None:
                raise FileNotFoundError("anomaly_config.joblib not found next to app.py")
            ac = joblib.load(p)
            art["obj"]["anomaly_config"] = ac
            art["latent_dim"] = int(ac.get("latent_dimension", art["latent_dim"]))
            art["knn_k"] = int(ac.get("knn_k", 5))
            log("Anomaly config", "Loaded", f"latent_dimension = {art['latent_dim']}, knn_k = {art['knn_k']}")
        except Exception as exc:
            log("Anomaly config", "Error", str(exc))

        # ---- classifiers ----
        for key, label, names, nfeat_attr in (
            ("rf", "Random Forest classifier", RF_CANDIDATES, "n_features_in_"),
            ("xgb", "XGBoost classifier", ["xgboost.joblib"], "n_features_in_"),
        ):
            try:
                p = _find_file(names)
                if p is None:
                    raise FileNotFoundError(f"{names[0]} not found next to app.py")
                mdl = joblib.load(p)
                nf = int(getattr(mdl, nfeat_attr))
                if nf != 30:
                    raise ValueError(f"model expects {nf} features, not 30")
                if not hasattr(mdl, "predict_proba"):
                    raise ValueError("model has no predict_proba")
                art["obj"][key] = mdl
                art["ok"].add(key)
                log(label, "Loaded", f"{type(mdl).__name__}, classes = {list(mdl.classes_)}, input = {nf}")
            except Exception as exc:
                log(label, "Error", str(exc))

        # ---- anomaly models ----
        try:
            p = _find_file(FILES["Anomaly models"])
            if p is None:
                raise FileNotFoundError("anomaly_models.joblib not found next to app.py")
            am = joblib.load(p)
            if not isinstance(am, dict):
                raise ValueError("anomaly_models.joblib is not a dictionary")
            ld = art["latent_dim"]
            expected = {
                "input_isolation_forest": ("if_in", 30),
                "latent_isolation_forest": ("if_lat", ld),
                "latent_residual_isolation_forest": ("if_res", ld + 1),
                "input_mahalanobis": ("maha_in", 30),
                "latent_mahalanobis": ("maha_lat", ld),
                "input_knn": ("knn_in", 30),
                "latent_knn": ("knn_lat", ld),
            }
            art["obj"]["am"] = am
            for name, (key, dim) in expected.items():
                try:
                    if name not in am:
                        raise KeyError("missing from dictionary")
                    nf = int(am[name].n_features_in_)
                    if nf != dim:
                        raise ValueError(f"expects {nf} inputs, project requires {dim}")
                    art["ok"].add(key)
                    log(f"anomaly_models['{name}']", "Loaded", f"{type(am[name]).__name__}, input = {nf}")
                except Exception as exc:
                    log(f"anomaly_models['{name}']", "Error", str(exc))
        except Exception as exc:
            log("Anomaly models", "Error", str(exc))

        # ---- Keras models ----
        keras = None
        try:
            import keras as keras  # type: ignore  # Keras 3
        except Exception:
            try:
                from tensorflow import keras  # type: ignore
            except Exception as exc:
                log("Keras / TensorFlow", "Error", f"Could not import Keras: {exc}")
        if keras is not None:
            art["versions"]["keras"] = getattr(keras, "__version__", "?")
            for key, label, fname, out_dim in (
                ("ae", "Autoencoder (Keras)", "autoencoder.keras", 30),
                ("enc", "Encoder (Keras)", "encoder.keras", art["latent_dim"]),
            ):
                try:
                    p = _find_file([fname])
                    if p is None:
                        raise FileNotFoundError(f"{fname} not found next to app.py")
                    mdl = keras.models.load_model(p, compile=False)
                    in_dim, o_dim = int(mdl.input_shape[-1]), int(mdl.output_shape[-1])
                    if in_dim != 30 or o_dim != out_dim:
                        raise ValueError(f"input/output = {in_dim}/{o_dim}, expected 30/{out_dim}")
                    art["obj"][key] = mdl
                    art["ok"].add(key)
                    log(label, "Loaded", f"input = {in_dim}, output = {o_dim}")
                except Exception as exc:
                    log(label, "Error", str(exc))

    art["warnings"] = sorted({str(w.message)[:260] for w in caught
                              if "version" in str(w.message).lower()})
    trained, current = set(), set()
    for text in art["warnings"]:
        found = re.search(r"from version ([\d.]+) when using version ([\d.]+)", text)
        if found:
            trained.add(found.group(1))
            current.add(found.group(2))
    art["sk_mismatch"] = (sorted(trained), sorted(current)) if trained else None

    # ---- availability + execution self-test (zero vector in model space) ----
    for name in MODEL_SPECS:
        ok, reason = model_requirements(art, name)
        art["available"][name] = (ok, reason)
    probe = np.zeros((1, 30), dtype=np.float32)
    for name, (ok, reason) in art["available"].items():
        if not ok:
            art["exec"][name] = "Not executed: " + reason
            continue
        try:
            run_models(art, probe, [name], "FPR1")
            art["exec"][name] = "Verified"
        except Exception as exc:
            art["exec"][name] = f"Failed: {exc}"
            art["available"][name] = (False, f"execution failed: {exc}")
    return art


def model_requirements(art: dict, name: str) -> tuple[bool, str]:
    spec = MODEL_SPECS[name]
    needs = list(spec["needs"])
    if spec["kind"] == "fusion":
        needs += ["mslf", "prep"]
        if "mslf" in art["ok"]:
            m = art["obj"]["mslf"]
            for comp, w in zip(m["fusion_components"], m["fusion_weights"]):
                if float(w) != 0.0:
                    needs += MSLF_COMPONENT_NEEDS[comp]
    elif spec["kind"] == "anomaly":
        needs += ["prep"]
        if "thr" in spec:
            needs += ["mslf"]
    else:
        needs += ["prep"]
    missing = sorted({n for n in needs if n not in art["ok"]})
    if missing:
        return False, "missing component(s): " + ", ".join(missing)
    return True, ""


def usable_models(art: dict) -> list[str]:
    return [n for n in MODEL_SPECS if art["available"].get(n, (False, ""))[0]
            and art["exec"].get(n) == "Verified"]


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
class ScoreSession:
    """Computes raw model outputs for a preprocessed matrix Z, each at most once."""

    def __init__(self, art: dict, Z: np.ndarray):
        self.art, self.Z, self._c = art, Z, {}
        self.o = art["obj"]

    def get(self, key: str) -> np.ndarray:
        if key not in self._c:
            self._c[key] = getattr(self, "_" + key)()
        return self._c[key]

    # deep-learning pieces
    def _recon(self):
        return np.asarray(self.o["ae"].predict(self.Z, batch_size=4096, verbose=0), dtype=np.float64)

    def _latent(self):
        return np.asarray(self.o["enc"].predict(self.Z, batch_size=4096, verbose=0), dtype=np.float64)

    def _sqerr(self):
        return (self.Z.astype(np.float64) - self.get("recon")) ** 2

    def _ae(self):  # log of per-sample mean squared reconstruction error
        return np.log(np.maximum(self._sqerr().mean(axis=1), 1e-12))

    # anomaly scores (higher = more anomalous)
    def _if_in(self):
        return -self.o["am"]["input_isolation_forest"].decision_function(self.Z)

    def _if_lat(self):
        return -self.o["am"]["latent_isolation_forest"].decision_function(self.get("latent"))

    def _if_res(self):
        feats = np.column_stack([self.get("latent"), self.get("ae")])
        return -self.o["am"]["latent_residual_isolation_forest"].decision_function(feats)

    def _maha_in(self):
        d2 = self.o["am"]["input_mahalanobis"].mahalanobis(self.Z.astype(np.float64))
        return np.log(np.maximum(d2, 1e-12))

    def _maha_lat(self):
        d2 = self.o["am"]["latent_mahalanobis"].mahalanobis(self.get("latent"))
        return np.log(np.maximum(d2, 1e-12))

    def _knn_in(self):
        d, _ = self.o["am"]["input_knn"].kneighbors(self.Z.astype(np.float64), n_neighbors=self.art["knn_k"])
        return np.log(np.maximum(d.mean(axis=1), 1e-12))

    def _knn_lat(self):
        d, _ = self.o["am"]["latent_knn"].kneighbors(self.get("latent"), n_neighbors=self.art["knn_k"])
        return np.log(np.maximum(d.mean(axis=1), 1e-12))

    # supervised
    def _rf_p(self):
        return self.o["rf"].predict_proba(self.Z)[:, 1]

    def _rf_pred(self):
        return np.asarray(self.o["rf"].predict(self.Z))

    def _xgb_p(self):
        return self.o["xgb"].predict_proba(self.Z)[:, 1]

    def _xgb_margin(self):
        return np.asarray(self.o["xgb"].predict(self.Z, output_margin=True), dtype=np.float64)

    def _xgb_pred(self):
        return np.asarray(self.o["xgb"].predict(self.Z))

    def _if_native(self):
        return self.o["am"]["input_isolation_forest"].predict(self.Z)


COMPONENT_SOURCE = {"AE_Recon": "ae", "Latent_IF": "if_lat", "LatentRes_IF": "if_res",
                    "Latent_Maha": "maha_lat", "Latent_kNN": "knn_lat"}


def calibrate(art: dict, key: str, raw: np.ndarray) -> np.ndarray:
    c = art["obj"]["mslf"]["calibration"][key]
    return (np.asarray(raw, dtype=np.float64) - c["median"]) / c["scale"]


def mslf_components(art: dict, sess: ScoreSession, include_inactive: bool = False) -> dict:
    """Weighted calibrated component scores exactly as configured in mslf_config.json."""
    m = art["obj"]["mslf"]
    out = {}
    for comp, w in zip(m["fusion_components"], m["fusion_weights"]):
        w = float(w)
        needs_ok = all(n in art["ok"] for n in MSLF_COMPONENT_NEEDS[comp])
        entry = {"weight": w, "raw": None, "calibrated": None, "contribution": None,
                 "status": "Unavailable"}
        if needs_ok and (w != 0.0 or include_inactive):
            raw = sess.get(COMPONENT_SOURCE[comp])
            cal = calibrate(art, comp, raw)
            entry.update(raw=raw, calibrated=cal, contribution=w * cal,
                         status="Active" if w != 0.0 else "Computed (weight = 0)")
        elif needs_ok:
            entry["status"] = "Not computed (weight = 0)"
        out[comp] = entry
    return out


def mslf_fusion(art: dict, sess: ScoreSession) -> np.ndarray:
    comps = mslf_components(art, sess)
    total = np.zeros(len(sess.Z), dtype=np.float64)
    for entry in comps.values():
        if entry["contribution"] is not None:
            total = total + entry["contribution"]
    fc = art["obj"]["mslf"]["fusion_calibration"]
    return (total - fc["median"]) / fc["scale"]


def run_models(art: dict, Z: np.ndarray, names: list[str], op: str) -> dict:
    """Run the requested models on a preprocessed matrix. Returns per-model arrays."""
    sess = ScoreSession(art, Z)
    thr_cfg = art["obj"].get("mslf", {}).get("thresholds", {})
    results: dict = {}
    for name in names:
        spec = MODEL_SPECS[name]
        r: dict = {"kind": spec["kind"], "type": spec["type"], "thr": None, "thr_cal": None,
                   "cal": None, "extra": {}}
        if name == "Random Forest":
            p = sess.get("rf_p")
            r.update(flag=sess.get("rf_pred") == 1, score=p, proba=p,
                     cal=calibrate(art, "Random Forest", p) if "mslf" in art["ok"] else None,
                     basis="native predict() on the trained forest")
        elif name == "XGBoost":
            p = sess.get("xgb_p")
            mg = sess.get("xgb_margin")
            r.update(flag=sess.get("xgb_pred") == 1, score=p, proba=p,
                     cal=calibrate(art, "XGBoost", mg) if "mslf" in art["ok"] else None,
                     basis="native predict() on the trained booster")
            r["extra"]["margin"] = mg
        elif spec["kind"] == "anomaly":
            raw = sess.get({"Denoising Autoencoder": "ae", "Isolation Forest": "if_in",
                            "Latent Isolation Forest": "if_lat",
                            "Latent Residual Isolation Forest": "if_res",
                            "Mahalanobis Distance": "maha_in", "KNN": "knn_in"}[name])
            thr = float(thr_cfg[spec["thr"]][op])
            cal = calibrate(art, spec["cal"], raw)
            c = art["obj"]["mslf"]["calibration"][spec["cal"]]
            r.update(flag=raw >= thr, score=raw, cal=cal, thr=thr,
                     thr_cal=(thr - c["median"]) / c["scale"],
                     basis=f"configured threshold '{spec['thr']}' at {op}")
            if name == "Isolation Forest":
                r["extra"]["sklearn_native_label"] = sess.get("if_native")
        elif name == "MSLF":
            f = mslf_fusion(art, sess)
            thr = float(thr_cfg[spec["thr"]][op])
            r.update(flag=f >= thr, score=f, cal=f, thr=thr, thr_cal=thr,
                     basis=f"configured threshold '{spec['thr']}' at {op}")
        elif name == "Hybrid":
            f = mslf_fusion(art, sess)
            xc = calibrate(art, "XGBoost", sess.get("xgb_margin"))
            h = np.maximum(f, xc)
            thr = float(thr_cfg[spec["thr"]][op])
            r.update(flag=h >= thr, score=h, cal=h, thr=thr, thr_cal=thr,
                     basis=f"configured threshold '{spec['thr']}' at {op}")
            r["extra"].update(mslf_score=f, xgb_calibrated=xc)
        r["flag"] = np.asarray(r["flag"], dtype=bool)
        results[name] = r
    return results


def label_for(kind: str, flagged: bool) -> str:
    if not flagged:
        return VERDICT_NORMAL
    return VERDICT_MALICIOUS if kind == "classifier" else VERDICT_ANOMALY


def overall_verdicts(results: dict, n: int) -> np.ndarray:
    """Per-record summary: malicious if any classifier flags, anomalous if any other model flags."""
    mal = np.zeros(n, dtype=bool)
    anom = np.zeros(n, dtype=bool)
    for r in results.values():
        if r["kind"] == "classifier":
            mal |= r["flag"]
        else:
            anom |= r["flag"]
    return np.where(mal, VERDICT_MALICIOUS, np.where(anom, VERDICT_ANOMALY, VERDICT_NORMAL))


def explain(name: str, r: dict, i: int = 0) -> str:
    flag = bool(r["flag"][i])
    if name in ("Random Forest", "XGBoost"):
        p = float(r["proba"][i])
        out = (f"The trained classifier predicted class {'1' if flag else '0'} "
               f"(model probability of class 1 = {p:.4f}). Class 1 is treated as the attack class "
               f"because the project's calibration treats higher scores as more attack-like; "
               f"the metadata does not store class names.")
        return out
    s = float(r["score"][i])
    thr = r["thr"]
    base = f"Score {s:.4f} versus {r['basis']} ({thr:.4f}): "
    base += "at or above the threshold, so the record is flagged as anomalous." if flag \
        else "below the threshold, so the record is consistent with the learned normal behaviour."
    if name in ("MSLF", "Hybrid"):
        base += " Scores are in robust-scaled units, not probabilities."
    return base + " An anomaly is a deviation from normal, not a confirmed attack."


# --------------------------------------------------------------------------- #
# Session state helpers
# --------------------------------------------------------------------------- #
def init_state():
    ss = st.session_state
    ss.setdefault("history", [])
    ss.setdefault("det_counter", 0)
    ss.setdefault("stats", {"total": 0, "normal": 0, "anomalous": 0, "malicious": 0})
    ss.setdefault("verdict_log", {VERDICT_NORMAL: 0, VERDICT_ANOMALY: 0, VERDICT_MALICIOUS: 0})
    ss.setdefault("last_manual", None)
    ss.setdefault("last_batch", None)
    ss.setdefault("detection_rate", None)
    ss.setdefault("nav", PAGES[0])
    ss.setdefault("op_point", "FPR1")
    ss.setdefault("confirm_clear", False)


def next_id() -> str:
    st.session_state.det_counter += 1
    return f"DET-{st.session_state.det_counter:06d}"


def record_run(source: str, results: dict, verdicts: np.ndarray, valid_mask_n: int, op: str):
    """Update session counters and history. No raw traffic values are stored here."""
    ss = st.session_state
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ss.stats["total"] += int(len(verdicts))
    ss.stats["normal"] += int((verdicts == VERDICT_NORMAL).sum())
    ss.stats["anomalous"] += int((verdicts == VERDICT_ANOMALY).sum())
    ss.stats["malicious"] += int((verdicts == VERDICT_MALICIOUS).sum())
    for v in (VERDICT_NORMAL, VERDICT_ANOMALY, VERDICT_MALICIOUS):
        ss.verdict_log[v] += int((verdicts == v).sum())
    for name, r in results.items():
        flags = r["flag"]
        score = r["cal"] if r["cal"] is not None else r["score"]
        if len(flags) == 1:
            pred = label_for(r["kind"], bool(flags[0]))
            sc = float(score[0])
            status = "Flagged" if flags[0] else "Clear"
            recs = 1
        else:
            pred = f"Batch: {int(flags.sum())} of {len(flags)} flagged"
            sc = float(np.median(score))
            status = "Flagged" if flags.any() else "Clear"
            recs = len(flags)
        ss.history.append({
            "Detection ID": next_id(), "Date and time": stamp, "Source": source, "Model": name,
            "Prediction": pred, "Score": round(sc, 5), "Operating point": op if r["kind"] != "classifier" else "native",
            "Status": status, "Records": recs,
        })



# --------------------------------------------------------------------------- #
# Simple, presentation-free interface (engine above is unchanged)
# --------------------------------------------------------------------------- #
C_CYAN = "#34D399"      # accent (emerald) - overrides the old blue/cyan constants
C_BLUE = "#A3E635"
C_MUTED = "#A1A1AA"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');
html, body, [class*="css"], .stApp { font-family:'Inter','Segoe UI',system-ui,sans-serif; }
.stApp { color:#F4F4F5;
  background: radial-gradient(900px 520px at 8% -8%, rgba(16,185,129,.22), transparent 60%),
              radial-gradient(800px 480px at 100% 0%, rgba(163,230,53,.10), transparent 55%),
              radial-gradient(700px 500px at 50% 110%, rgba(245,158,11,.08), transparent 60%), #09090B; }
header[data-testid="stHeader"] { background:transparent; }
#MainMenu, footer { visibility:hidden; }
section[data-testid="stSidebar"] { background:#0D0D10; border-right:1px solid rgba(255,255,255,.08); }
section[data-testid="stSidebar"] > div { padding-top:.5rem; }
.side-brand { display:flex; align-items:center; gap:.7rem; padding:.4rem 0 .2rem 0; }
.side-brand svg { width:42px; height:42px; }
.side-brand .sb-t { font-weight:800; font-size:1rem; line-height:1.15; } .side-brand .sb-s { font-size:.72rem; color:#71717A; }
.side-h { font-size:.7rem; letter-spacing:.14em; text-transform:uppercase; color:#71717A; font-weight:800; margin:1.5rem 0 .6rem 0;
  padding-bottom:.4rem; border-bottom:1px solid rgba(255,255,255,.08); }
.side-row { display:flex; justify-content:space-between; align-items:center; font-size:.84rem; padding:.28rem 0; color:#D4D4D8; }
.side-row b { color:#F4F4F5; } .dot { display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:.5rem; }
.prog { height:8px; border-radius:99px; background:rgba(255,255,255,.08); overflow:hidden; margin:.35rem 0 1rem 0; }
.prog > div { height:100%; border-radius:99px; background:linear-gradient(90deg,#10B981,#BEF264); transition:width .3s ease; }
.prog-t { display:flex; justify-content:space-between; font-size:.85rem; color:#A1A1AA; }
.grp { font-size:.78rem; font-weight:700; letter-spacing:.08em; text-transform:uppercase; color:#6EE7B7; margin:1.1rem 0 .3rem 0; }
.block-container { max-width:1180px; padding-top:1.4rem; padding-bottom:4rem; }

.hero { position:relative; overflow:hidden; display:flex; align-items:center; gap:1.6rem; padding:2rem 2.2rem; border-radius:28px; margin-bottom:1.1rem;
  background:linear-gradient(125deg, rgba(16,185,129,.20), rgba(24,24,27,.85) 55%, rgba(163,230,53,.10));
  border:1px solid rgba(52,211,153,.35); box-shadow:0 30px 80px rgba(16,185,129,.14), inset 0 1px 0 rgba(255,255,255,.08); }
.hero::before { content:""; position:absolute; inset:0; opacity:.5; pointer-events:none;
  background-image:linear-gradient(rgba(255,255,255,.035) 1px, transparent 1px), linear-gradient(90deg, rgba(255,255,255,.035) 1px, transparent 1px);
  background-size:34px 34px; mask-image:radial-gradient(circle at 80% 50%, #000, transparent 70%); }
.hero-main { position:relative; z-index:1; flex:1; }
.brand { display:flex; align-items:center; gap:.9rem; }
.hero-title { font-size:2.35rem; font-weight:900; letter-spacing:-.03em; line-height:1.05;
  background:linear-gradient(90deg,#FFFFFF,#A7F3D0 50%,#D9F99D); -webkit-background-clip:text; background-clip:text; color:transparent; }
.hero-sub { color:#A1A1AA; margin-top:.9rem; font-size:1.02rem; max-width:560px; line-height:1.55; }
.chips { margin-top:1.1rem; display:flex; flex-wrap:wrap; gap:.5rem; }
.chip { padding:.38rem .85rem; border-radius:999px; font-size:.8rem; font-weight:600; color:#D1FAE5;
  background:rgba(16,185,129,.12); border:1px solid rgba(52,211,153,.4); }
.chip.warn { color:#FDE68A; background:rgba(245,158,11,.12); border-color:rgba(245,158,11,.5); }
.hero-art { position:relative; z-index:1; width:250px; flex:none; }
.sweep { transform-origin:120px 120px; animation:spin 5s linear infinite; }
@keyframes spin { to { transform:rotate(360deg); } }
.blink { animation:blink 2.4s ease-in-out infinite; } .blink.d2 { animation-delay:.8s; } .blink.d3 { animation-delay:1.6s; }
@keyframes blink { 0%,100% { opacity:.35; } 50% { opacity:1; } }

.steps { display:grid; grid-template-columns:repeat(3,1fr); gap:.8rem; margin:.2rem 0 1.2rem 0; }
.step { display:flex; align-items:center; gap:.8rem; padding:.85rem 1rem; border-radius:16px; background:rgba(255,255,255,.04);
  border:1px solid rgba(255,255,255,.08); backdrop-filter:blur(6px); }
.step .n { flex:none; width:34px; height:34px; border-radius:11px; display:grid; place-items:center; font-weight:800; color:#052E1B;
  background:linear-gradient(135deg,#34D399,#A3E635); }
.step .t { font-weight:700; font-size:.92rem; } .step .d { color:#A1A1AA; font-size:.78rem; margin-top:.05rem; }

button[data-baseweb="tab"] { font-weight:700; font-size:1rem; padding:.75rem 1.1rem; }
div[data-baseweb="tab-highlight"] { background:linear-gradient(90deg,#34D399,#A3E635); height:3px; }
div[data-testid="stExpander"] { border:1px solid rgba(255,255,255,.09); border-radius:16px; background:rgba(255,255,255,.035); }
div[data-testid="stForm"] { border:none; padding:0; background:transparent; }
div[data-testid="stNumberInput"] input { background:#111113; color:#F4F4F5; }
div[data-testid="stNumberInput"] input::placeholder,
div[data-testid="stNumberInput"] input::-webkit-input-placeholder,
div[data-testid="stNumberInput"] input::-moz-placeholder,
div[data-testid="stNumberInput"] input:-ms-input-placeholder {
  color:#FFFFFF;
  opacity:1;
}
div[data-testid="stFileUploader"] section { border:2px dashed rgba(52,211,153,.5); border-radius:20px; background:rgba(16,185,129,.05); padding:2rem; }
.stButton > button, .stDownloadButton > button, div[data-testid="stFormSubmitButton"] button { border-radius:14px; font-weight:700; }
.stButton > button[kind="primary"], div[data-testid="stFormSubmitButton"] button[kind="primary"] {
  background:linear-gradient(90deg,#10B981,#84CC16); border:none; color:#052E1B; font-weight:800; letter-spacing:.04em;
  padding:.85rem 1rem; box-shadow:0 12px 32px rgba(16,185,129,.35); transition:transform .15s ease, box-shadow .15s ease; }
.stButton > button[kind="primary"]:hover, div[data-testid="stFormSubmitButton"] button[kind="primary"]:hover {
  transform:translateY(-2px); box-shadow:0 16px 40px rgba(132,204,22,.45); color:#052E1B; }

.banner { display:flex; align-items:center; gap:1.2rem; border-radius:24px; padding:1.7rem 1.8rem; border:1px solid; height:100%; }
.banner .b-icon { font-size:3.2rem; line-height:1; }
.banner .b-title { font-size:1.9rem; font-weight:900; letter-spacing:-.02em; }
.banner .b-sub { color:#D4D4D8; margin-top:.3rem; font-size:.96rem; }
.banner.ok   { background:linear-gradient(120deg,rgba(16,185,129,.26),rgba(24,24,27,.9));  border-color:rgba(52,211,153,.6); }
.banner.warn { background:linear-gradient(120deg,rgba(245,158,11,.26),rgba(24,24,27,.9)); border-color:rgba(245,158,11,.65); }
.banner.bad  { background:linear-gradient(120deg,rgba(239,68,68,.30),rgba(24,24,27,.9)); border-color:rgba(239,68,68,.7);
               animation:pulse 2.2s ease-in-out infinite; }
@keyframes pulse { 0%,100% { box-shadow:0 0 0 0 rgba(239,68,68,0);} 50% { box-shadow:0 0 40px 0 rgba(239,68,68,.4);} }

.mgrid { display:grid; grid-template-columns:repeat(auto-fill,minmax(205px,1fr)); gap:.75rem; margin:1.1rem 0 .7rem 0; }
.mchip { border-radius:16px; padding:.9rem 1.05rem; background:rgba(255,255,255,.04); border:1px solid rgba(255,255,255,.09); border-left-width:4px; }
.mchip .m-name { font-size:.8rem; color:#A1A1AA; } .mchip .m-res { font-weight:800; font-size:1rem; margin-top:.15rem; }
.mchip.ok { border-left-color:#34D399; } .mchip.ok .m-res { color:#6EE7B7; }
.mchip.warn { border-left-color:#F59E0B; } .mchip.warn .m-res { color:#FCD34D; }
.mchip.bad { border-left-color:#EF4444; } .mchip.bad .m-res { color:#FCA5A5; }

.kpi { border-radius:20px; padding:1.2rem 1.3rem; background:linear-gradient(160deg,rgba(255,255,255,.07),rgba(255,255,255,.02));
  border:1px solid rgba(255,255,255,.09); border-top-width:3px; box-shadow:0 10px 30px rgba(0,0,0,.4); }
.kpi .k-label { font-size:.8rem; color:#A1A1AA; font-weight:600; text-transform:uppercase; letter-spacing:.06em; }
.kpi .k-value { font-size:2.2rem; font-weight:900; margin-top:.15rem; }
.kpi.cyan { border-top-color:#A3E635; } .kpi.ok { border-top-color:#34D399; } .kpi.warn { border-top-color:#F59E0B; } .kpi.bad { border-top-color:#EF4444; }
.hint { background:rgba(255,255,255,.04); border:1px solid rgba(255,255,255,.09); border-radius:16px; padding:1.1rem 1.3rem; color:#D4D4D8; }
.sec { font-size:1.2rem; font-weight:800; margin:1.6rem 0 .6rem 0; display:flex; align-items:center; gap:.6rem; }
.sec::before { content:""; width:5px; height:1.2em; border-radius:3px; background:linear-gradient(#34D399,#A3E635); }
.foot { text-align:center; color:#71717A; font-size:.8rem; margin-top:3rem; }
@media (max-width: 800px) { .hero-art { display:none; } .steps { grid-template-columns:1fr; } .hero-title { font-size:1.7rem; } }
</style>
"""

LOGO_SVG = (
    "<svg width='62' height='62' viewBox='0 0 64 64' xmlns='http://www.w3.org/2000/svg'>"
    "<defs><linearGradient id='lg' x1='0' y1='0' x2='1' y2='1'><stop offset='0' stop-color='#34D399'/>"
    "<stop offset='1' stop-color='#BEF264'/></linearGradient></defs>"
    "<path d='M32 5 54 13v16c0 15-9.5 25.500-22 30C19.500 54.500 10 44 10 29V13z' fill='rgba(16,185,129,.14)' "
    "stroke='url(#lg)' stroke-width='3' stroke-linejoin='round'/>"
    "<g stroke='url(#lg)' stroke-width='2' stroke-linecap='round'>"
    "<line x1='32' y1='30' x2='21' y2='21'/><line x1='32' y1='30' x2='43' y2='21'/><line x1='32' y1='30' x2='32' y2='45'/>"
    "<line x1='32' y1='30' x2='20' y2='36'/><line x1='32' y1='30' x2='44' y2='36'/></g>"
    "<g fill='url(#lg)'><circle cx='21' cy='21' r='3'/><circle cx='43' cy='21' r='3'/><circle cx='32' cy='45' r='3'/>"
    "<circle cx='20' cy='36' r='2.500'/><circle cx='44' cy='36' r='2.500'/></g>"
    "<circle cx='32' cy='30' r='6' fill='#09090B' stroke='url(#lg)' stroke-width='2.500'/>"
    "<circle cx='32' cy='30' r='2.400' fill='#BEF264'/></svg>"
)

HERO_ART = (
    "<svg class='hero-art' viewBox='0 0 240 240' xmlns='http://www.w3.org/2000/svg'>"
    "<defs><radialGradient id='rg' cx='.5' cy='.5' r='.5'><stop offset='0' stop-color='#34D399' stop-opacity='.35'/>"
    "<stop offset='1' stop-color='#34D399' stop-opacity='0'/></radialGradient>"
    "<linearGradient id='sw' x1='0' y1='0' x2='1' y2='0'><stop offset='0' stop-color='#A3E635' stop-opacity='0'/>"
    "<stop offset='1' stop-color='#A3E635' stop-opacity='.55'/></linearGradient></defs>"
    "<circle cx='120' cy='120' r='112' fill='url(#rg)'/>"
    "<g fill='none' stroke='#34D399' stroke-opacity='.35'><circle cx='120' cy='120' r='108'/><circle cx='120' cy='120' r='80'/>"
    "<circle cx='120' cy='120' r='52'/><line x1='12' y1='120' x2='228' y2='120'/><line x1='120' y1='12' x2='120' y2='228'/></g>"
    "<path class='sweep' d='M120 120 L228 120 A108 108 0 0 0 196 44 Z' fill='url(#sw)'/>"
    "<g stroke='#34D399' stroke-opacity='.5' stroke-width='1.200'><line x1='120' y1='120' x2='62' y2='64'/>"
    "<line x1='120' y1='120' x2='182' y2='76'/><line x1='120' y1='120' x2='170' y2='178'/><line x1='120' y1='120' x2='70' y2='170'/></g>"
    "<circle class='blink' cx='62' cy='64' r='5' fill='#A3E635'/><circle class='blink d2' cx='182' cy='76' r='5' fill='#F59E0B'/>"
    "<circle class='blink d3' cx='170' cy='178' r='5' fill='#A3E635'/><circle class='blink d2' cx='70' cy='170' r='5' fill='#EF4444'/>"
    "<path d='M120 92 144 101v15c0 14-10 24-24 29-14-5-24-15-24-29v-15z' fill='#09090B' stroke='#BEF264' stroke-width='2.500'/>"
    "<path d='M108 121l9 9 16-18' fill='none' stroke='#34D399' stroke-width='4' stroke-linecap='round' stroke-linejoin='round'/></svg>"
)

STEPS = [("1", "Enter or upload", "One flow, or a whole CSV file"),
         ("2", "Models analyze", "Classifiers and anomaly detectors"),
         ("3", "Get the verdict", "Normal, anomalous or malicious")]


def hero(n_ready: int):
    ok = n_ready == len(MODEL_SPECS)
    html(f"<div class='hero'><div class='hero-main'><div class='brand'>{LOGO_SVG}"
         f"<div class='hero-title'>Network Intrusion<br>Detection System</div></div>"
         f"<div class='hero-sub'>AI that watches your network traffic and tells you in seconds "
         f"whether a connection is safe, suspicious or an attack.</div>"
         f"<div class='chips'><span class='chip {'' if ok else 'warn'}'>● {n_ready}/{len(MODEL_SPECS)} models ready</span>"
         f"<span class='chip'>CICIDS2017</span><span class='chip'>Deep learning + ML</span></div></div>{HERO_ART}</div>")
    html("<div class='steps'>" + "".join(
        f"<div class='step'><div class='n'>{n}</div><div><div class='t'>{t}</div><div class='d'>{d}</div></div></div>"
        for n, t, d in STEPS) + "</div>")

VERDICT_UI = {
    VERDICT_NORMAL: ("ok", "✅", "No selected model flagged this flow."),
    VERDICT_ANOMALY: ("warn", "⚠️", "Behaviour differs from normal traffic. This is a warning, not a confirmed attack."),
    VERDICT_MALICIOUS: ("bad", "🚨", "A trained classifier recognised this flow as an attack."),
}


def html(s: str):
    st.markdown("".join(line.strip() for line in s.splitlines()), unsafe_allow_html=True)


_STRETCH = tuple(int(p) for p in st.__version__.split(".")[:2]) >= (1, 50)


def show_plot(fig: go.Figure, key: str):
    st.plotly_chart(fig, key=key, **({"width": "stretch"} if _STRETCH else {"use_container_width": True}))


def show_df(df: pd.DataFrame):
    st.dataframe(df, hide_index=True, **({"width": "stretch"} if _STRETCH else {"use_container_width": True}))


def style_fig(fig: go.Figure, height: int = 340) -> go.Figure:
    fig.update_layout(template="plotly_dark", height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Inter, Segoe UI, sans-serif", color="#C9D6F2"), margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(bgcolor="rgba(0,0,0,0)"))
    fig.update_xaxes(gridcolor="rgba(120,150,255,.10)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(120,150,255,.10)", zeroline=False)
    return fig


def kpi(label: str, value: str, accent: str) -> str:
    return f"<div class='kpi {accent}'><div class='k-label'>{label}</div><div class='k-value'>{value}</div></div>"


# --------------------------------------------------------------------------- #
# Tab 1: one flow
# --------------------------------------------------------------------------- #
TAB_LABELS = ["Flow", "Packets", "Fwd packets", "Timing", "Inter-arrival", "Flags", "TCP"]


_STRETCH_KW = {"width": "stretch"} if _STRETCH else {"use_container_width": True}


def reset_inputs():
    for i in range(len(FEATURES)):
        st.session_state[f"feat_{i}"] = None
    st.session_state.last_manual = None


def feature_input(i: int, name: str):
    if name in INTEGER_FEATURES:
        return st.number_input(name, value=None, step=1, key=f"feat_{i}", placeholder="Enter value",
                               help=FEATURE_HELP[name])
    return st.number_input(name, value=None, step=0.1, format="%.6f", key=f"feat_{i}", placeholder="Enter value",
                           help=FEATURE_HELP[name])


def render_result(payload: dict):
    results = payload["results"]
    verdict = overall_verdicts(results, 1)[0]
    cls, icon, msg = VERDICT_UI[verdict]
    n_flag = sum(bool(r["flag"][0]) for r in results.values())
    left, right = st.columns([3, 2])
    with left:
        html(f"<div class='banner {cls}'><div class='b-icon'>{icon}</div><div><div class='b-title'>{verdict}</div>"
             f"<div class='b-sub'>{msg}</div></div></div>")
    with right:
        color = {"ok": C_OK, "warn": C_WARN, "bad": C_BAD}[cls]
        g = go.Figure(go.Indicator(
            mode="gauge+number", value=n_flag, number=dict(suffix=f" / {len(results)}", font=dict(size=34)),
            title=dict(text="models raising an alert", font=dict(size=13, color=C_MUTED)),
            gauge=dict(axis=dict(range=[0, len(results)], tickwidth=0), bar=dict(color=color, thickness=.55),
                       bgcolor="rgba(255,255,255,.06)", borderwidth=0)))
        show_plot(style_fig(g, 190).update_layout(margin=dict(l=20, r=20, t=40, b=0)), key=f"gauge_{payload['stamp']}")
    chips = ""
    for n, r in results.items():
        flagged = bool(r["flag"][0])
        c = "ok" if not flagged else ("bad" if r["kind"] == "classifier" else "warn")
        chips += (f"<div class='mchip {c}'><div class='m-name'>{n}</div>"
                  f"<div class='m-res'>{'Alert' if flagged else 'Normal'}</div></div>")
    html(f"<div class='mgrid'>{chips}</div>")
    with st.expander("Model details"):
        show_df(pd.DataFrame([{"Model": n, "Decision": label_for(r["kind"], bool(r["flag"][0])),
                               "Score": round(float(r["score"][0]), 4)} for n, r in results.items()]))


def tab_single(art: dict, selected: list, op: str):
    filled = sum(st.session_state.get(f"feat_{i}") is not None for i in range(len(FEATURES)))
    total = len(FEATURES)
    html(f"<div class='prog-t'><span>Fill in the flow values</span><b>{filled} / {total}</b></div>"
         f"<div class='prog'><div style='width:{filled / total * 100:.0f}%'></div></div>")
    for title, names in SECTIONS:
        html(f"<div class='grp'>{title}</div>")
        cols = st.columns(3)
        for j, nm in enumerate(names):
            with cols[j % 3]:
                feature_input(FEATURES.index(nm), nm)
    ready = filled == total
    b1, b2 = st.columns([4, 1])
    go_btn = b1.button("🔍  ANALYZE TRAFFIC", type="primary", disabled=not ready, **_STRETCH_KW)
    b2.button("Clear all", on_click=reset_inputs, **_STRETCH_KW)
    if not ready:
        st.caption(f"The analyzer turns on when all {total} fields are filled ({total - filled} left).")
    if go_btn and ready:
        try:
            x = np.array([float(st.session_state[f"feat_{i}"]) for i in range(total)], dtype=np.float64).reshape(1, -1)
            Z = art["obj"]["prep"].transform(x)
            with st.spinner("Analyzing..."):
                results = run_models(art, Z, selected, op)
            st.session_state.last_manual = {"results": results, "stamp": datetime.now().strftime("%H:%M:%S.%f")}
        except Exception as exc:
            st.error(f"Analysis error: {exc}")
    if st.session_state.last_manual is not None:
        html("<div class='sec'>Result</div>")
        render_result(st.session_state.last_manual)


# --------------------------------------------------------------------------- #
# Tab 2: CSV file
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def read_csv_bytes(data: bytes) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(data), low_memory=False)
    df.columns = [c.strip() if isinstance(c, str) else c for c in df.columns]
    return df


def tab_batch(art: dict, selected: list, op: str):
    up = st.file_uploader("CSV file", type=["csv"], label_visibility="collapsed")
    if up is None:
        html("<div class='hint'>📂 Drop a CSV of network flows here. It needs the 30 feature columns below. "
             "An optional <b>Label</b> column (BENIGN or attack name) also shows the detection rate.</div>")
        with st.expander("Required columns"):
            st.code(", ".join(FEATURES))
        return
    try:
        df = read_csv_bytes(up.getvalue())
    except Exception as exc:
        st.error(f"Could not read this file as CSV: {exc}")
        return
    missing = [f for f in FEATURES if f not in df.columns]
    if missing:
        st.error(f"Missing {len(missing)} required column(s): " + ", ".join(missing))
        return
    X = df[FEATURES].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    invalid = (~np.isfinite(X)).any(axis=1)
    st.caption(f"{len(df):,} rows loaded · {int((~invalid).sum()):,} valid")
    impute = False
    if invalid.any():
        impute = st.checkbox(f"{int(invalid.sum()):,} rows have empty or infinite values. Fill them with the training medians "
                             "(otherwise they are skipped).", value=False)
    if st.button("🚀  RUN ANALYSIS", type="primary", **_STRETCH_KW):
        valid = np.ones(len(df), dtype=bool) if impute else ~invalid
        if not valid.any():
            st.error("No valid rows to analyze.")
            return
        try:
            Z = art["obj"]["prep"].transform(X[valid], impute=impute)
            with st.spinner(f"Analyzing {int(valid.sum()):,} flows..."):
                results = run_models(art, Z, selected, op)
        except Exception as exc:
            st.error(f"Analysis error: {exc}")
            return
        verdict = np.full(len(df), VERDICT_INVALID, dtype=object)
        verdict[valid] = overall_verdicts(results, int(valid.sum()))
        out = df.copy()
        out.insert(0, "Overall verdict", verdict)
        for n, r in results.items():
            col = np.full(len(df), VERDICT_INVALID, dtype=object)
            col[valid] = [label_for(r["kind"], bool(f)) for f in r["flag"]]
            out[f"{n} | decision"] = col
        st.session_state.last_batch = {"name": up.name, "out": out, "results": results, "valid": valid}
    lb = st.session_state.last_batch
    if lb is None or lb["name"] != up.name:
        return
    out, results, valid = lb["out"], lb["results"], lb["valid"]
    vc = out["Overall verdict"].value_counts()
    cards = [("Flows analyzed", f"{int(valid.sum()):,}", "cyan"), ("Normal", f"{int(vc.get(VERDICT_NORMAL, 0)):,}", "ok"),
             ("Anomalous", f"{int(vc.get(VERDICT_ANOMALY, 0)):,}", "warn"),
             ("Malicious", f"{int(vc.get(VERDICT_MALICIOUS, 0)):,}", "bad")]
    html("<div class='sec'>Results</div>")
    for col, c in zip(st.columns(4), cards):
        with col:
            html(kpi(*c))
    left, right = st.columns(2)
    with left:
        labels = [VERDICT_NORMAL, VERDICT_ANOMALY, VERDICT_MALICIOUS]
        fig = go.Figure(go.Pie(labels=labels, values=[int(vc.get(v, 0)) for v in labels], hole=.62, sort=False,
                               marker=dict(colors=[C_OK, C_WARN, C_BAD], line=dict(color="#09090B", width=3)),
                               textinfo="percent"))
        fig.update_layout(title="Traffic mix")
        show_plot(style_fig(fig, 340), key="batch_pie")
    with right:
        names = list(results)
        fig = go.Figure(go.Bar(x=[int(results[n]["flag"].sum()) for n in names], y=names, orientation="h",
                               marker=dict(color=C_CYAN)))
        fig.update_layout(title="Alerts per model")
        show_plot(style_fig(fig, 340), key="batch_models")
    if "Label" in out.columns:
        y = (out.loc[valid, "Label"].astype(str).str.strip().str.upper() != "BENIGN").to_numpy()
        rows = []
        for n, r in results.items():
            p = r["flag"]
            tp, fn, fp, tn = (y & p).sum(), (y & ~p).sum(), (~y & p).sum(), (~y & ~p).sum()
            rows.append({"Model": n, "Attacks caught": f"{tp / (tp + fn) * 100:.1f}%" if tp + fn else "n/a",
                         "False alarms": f"{fp / (fp + tn) * 100:.1f}%" if fp + tn else "n/a"})
        html("<div class='sec'>Accuracy on your labels</div>")
        show_df(pd.DataFrame(rows))
    html("<div class='sec'>Predictions</div>")
    show_df(out[["Overall verdict"] + [c for c in out.columns if c.endswith("| decision")]].head(500))
    st.download_button("⬇️  Download full results (CSV)", out.to_csv(index=False).encode("utf-8"),
                       file_name=f"nids_results_{datetime.now():%Y%m%d_%H%M%S}.csv", mime="text/csv")


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #
def render_sidebar(models: list):
    with st.sidebar:
        html(f"<div class='side-brand'>{LOGO_SVG}<div><div class='sb-t'>NIDS</div>"
             f"<div class='sb-s'>Intrusion Detection</div></div></div>")
        html("<div class='side-h'>Settings</div>")
        st.selectbox("Detection sensitivity", list(OP_POINTS), key="op_point", format_func=lambda k: OP_POINTS[k],
                     help="How strict the anomaly models are. FPR1 allows about 1 false alarm per 100 normal flows.")
        selected = st.multiselect("Models to use", models, default=models)
        ok = len(models) == len(MODEL_SPECS)
        html("<div class='side-h'>Status</div>")
        html(f"<div class='side-row'><span><span class='dot' style='background:{C_OK if ok else C_WARN}'></span>Models ready</span>"
             f"<b>{len(models)} / {len(MODEL_SPECS)}</b></div>"
             f"<div class='side-row'><span>Models selected</span><b>{len(selected)}</b></div>"
             f"<div class='side-row'><span>Sensitivity</span><b>{st.session_state.op_point}</b></div>"
             f"<div class='side-row'><span>Version</span><b>v{APP_VERSION}</b></div>")
    return selected


def main():
    st.set_page_config(page_title="Network Intrusion Detection", page_icon="🛡️", layout="wide",
                       initial_sidebar_state="expanded")
    st.markdown(CSS, unsafe_allow_html=True)
    init_state()
    art = load_artifacts()
    models = usable_models(art)
    hero(len(models))
    if not models or "prep" not in art["ok"]:
        st.error("The trained models could not be loaded. Make sure all model files sit next to app.py.")
        with st.expander("Loading log"):
            show_df(pd.DataFrame(art["log"]))
        return
    selected = render_sidebar(models)
    if not selected:
        st.warning("Select at least one model in the sidebar.")
        return
    op = st.session_state.op_point
    t1, t2 = st.tabs(["🔍  Analyze one flow", "📂  Analyze a CSV file"])
    with t1:
        tab_single(art, selected, op)
    with t2:
        tab_batch(art, selected, op)
    html("<div class='foot'>Runs locally on your computer. Nothing you enter is stored or sent anywhere.</div>")


if __name__ == "__main__":
    main()