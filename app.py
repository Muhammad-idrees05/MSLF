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
    ("A. Basic Flow Information", "Core duration and throughput characteristics.", ["Flow Duration"]),
    ("B. Packet Information", "Forward and backward packet counts and transferred bytes.", [
        "Total Fwd Packets", "Total Backward Packets",
        "Total Length of Fwd Packets", "Total Length of Bwd Packets"]),
    ("C. Forward Packet Statistics", "Distribution of packet sizes in the forward direction.", [
        "Fwd Packet Length Min", "Fwd Packet Length Mean", "Fwd Packet Length Std"]),
    ("D. Backward Packet Statistics", "Backward traffic rate and packet-length variability.", [
        "Bwd Packets/s", "Packet Length Std"]),
    ("E. Flow Timing Statistics", "Flow throughput and packet inter-arrival timing.", [
        "Flow Bytes/s", "Flow IAT Std", "Flow IAT Min",
        "Fwd IAT Total", "Fwd IAT Std", "Fwd IAT Min",
        "Bwd IAT Total", "Bwd IAT Std", "Bwd IAT Min"]),
    ("F. TCP and Protocol Information", "Protocol flags and TCP window characteristics.", [
        "Fwd PSH Flags", "FIN Flag Count", "RST Flag Count", "PSH Flag Count",
        "ACK Flag Count", "URG Flag Count", "Down/Up Ratio",
        "Init_Win_bytes_backward", "min_seg_size_forward"]),
    ("G. Additional Network Features", "Activity and idle-state behavior observed in the flow.", [
        "Active Mean", "Active Std"]),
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

PAGES = ["Dashboard", "Single Flow Detection", "Batch Detection", "Model Performance",
         "Detection History", "Settings"]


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
# Enterprise interface (ML engine and state model remain unchanged)
# --------------------------------------------------------------------------- #
C_CYAN = "#22D3A6"
C_BLUE = "#38BDF8"
C_MUTED = "#94A3B8"
C_BG = "#080D18"
C_SIDEBAR = "#0D1422"
C_CARD = "#111C2D"
C_SURFACE = "#172438"
C_BORDER = "#263449"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root {
  --bg-primary:#080D18;
  --bg-sidebar:#0D1422;
  --bg-card:#111C2D;
  --bg-secondary:#172438;
  --accent-primary:#22D3A6;
  --accent-secondary:#38BDF8;
  --text-primary:#F1F5F9;
  --text-secondary:#94A3B8;
  --success:#22C55E;
  --warning:#F59E0B;
  --danger:#EF4444;
  --border-color:#263449;
  --radius-control:8px;
  --radius-card:12px;
  --space-control:.65rem;
  --control-height:42px;
}
html, body, [class*="css"], .stApp { font-family:'Inter','Segoe UI',system-ui,sans-serif; color:var(--text-primary); }
.stApp { background:var(--bg-primary); }
header[data-testid="stHeader"] { background:transparent; }
#MainMenu, footer, [data-testid="stStatusWidget"] { display:none !important; }
button[data-testid="stSidebarCollapseButton"],
button[data-testid="stSidebarCollapsedControl"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"],
[data-testid="collapsedControl"] button {
  display:flex !important;
  align-items:center;
  justify-content:center;
  width:2.4rem;
  height:2.4rem;
  border:1px solid var(--border-color) !important;
  border-radius:var(--radius-control);
  background:var(--bg-secondary) !important;
  color:var(--text-primary) !important;
  opacity:1 !important;
  z-index:1001;
  cursor:pointer;
  transition:background-color .15s ease,border-color .15s ease,color .15s ease;
}
button[data-testid="stSidebarCollapseButton"] svg,
button[data-testid="stSidebarCollapsedControl"] svg,
[data-testid="stSidebarCollapsedControl"] svg,
[data-testid="collapsedControl"] svg,
[data-testid="collapsedControl"] button svg { color:inherit !important; fill:currentColor; }
button[data-testid="stSidebarCollapseButton"]:hover,
button[data-testid="stSidebarCollapsedControl"]:hover,
[data-testid="stSidebarCollapsedControl"]:hover,
[data-testid="collapsedControl"]:hover,
[data-testid="collapsedControl"] button:hover {
  border-color:var(--accent-primary) !important;
  color:var(--accent-primary) !important;
}
button[data-testid="stSidebarCollapseButton"]:focus-visible,
button[data-testid="stSidebarCollapsedControl"]:focus-visible,
[data-testid="collapsedControl"]:focus-visible {
  outline:2px solid var(--accent-primary) !important;
  outline-offset:2px;
}
.block-container { max-width:1320px; padding:1.15rem 2rem 4rem 2rem; }
section[data-testid="stSidebar"] { background:var(--bg-sidebar); border-right:1px solid var(--border-color); }
section[data-testid="stSidebar"] > div { padding-top:.65rem; }

.side-brand { display:flex; align-items:center; gap:.8rem; padding:.25rem .25rem 1.15rem; border-bottom:1px solid #263449; }
.side-brand svg { width:44px; height:44px; flex:none; }
.side-brand .sb-t { color:var(--text-primary) !important; font-weight:800; font-size:1.05rem; line-height:1.1; letter-spacing:.01em; }
.side-brand .sb-s { margin-top:.25rem; font-size:.72rem; color:#94A3B8; }
.side-label { margin:1.1rem .25rem .45rem; font-size:.66rem; font-weight:800; letter-spacing:.12em; text-transform:uppercase; color:#64748B; }
.side-status { margin:.8rem .25rem 0; padding:.85rem; border:1px solid #263449; border-radius:12px; background:#111C2D; }
.side-row { display:flex; justify-content:space-between; align-items:center; padding:.25rem 0; color:#94A3B8; font-size:.78rem; }
.side-row b { color:#F1F5F9; font-weight:700; } .dot { display:inline-block; width:7px; height:7px; border-radius:50%; margin-right:.45rem; }

[data-testid="stSidebar"] [role="radiogroup"] { gap:.22rem; }
[data-testid="stSidebar"] [role="radio"] { width:100%; min-height:42px; border-radius:9px; padding:.65rem .72rem; color:var(--text-secondary) !important; border:1px solid transparent; }
[data-testid="stSidebar"] [role="radio"] * { color:inherit !important; }
[data-testid="stSidebar"] [role="radio"]:hover { background:var(--bg-secondary) !important; color:var(--text-primary) !important; }
[data-testid="stSidebar"] [role="radio"][aria-checked="true"] { background:rgba(34,211,166,.12) !important; color:var(--text-primary) !important; border-color:rgba(34,211,166,.28); box-shadow:inset 3px 0 var(--accent-primary); }

/* Streamlit widget labels inherit theme colors instead of browser defaults. */
.stApp label, .stApp [data-testid="stWidgetLabel"], .stApp [data-testid="stWidgetLabel"] p,
.stApp [data-testid="stMarkdownContainer"] p { color:var(--text-primary); }
.stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] * { color:var(--text-secondary) !important; }
.stApp [data-testid="stHelp"], .stApp [data-testid="stTooltipIcon"] { color:var(--text-secondary); }

.page-header { display:flex; justify-content:space-between; align-items:flex-start; gap:1rem; margin:.15rem 0 1.25rem; }
.page-kicker { color:#22D3A6; font-size:.72rem; font-weight:800; letter-spacing:.12em; text-transform:uppercase; }
.page-title { margin:.18rem 0 .28rem; font-size:1.75rem; line-height:1.15; font-weight:800; letter-spacing:-.025em; }
.page-subtitle { color:#94A3B8; font-size:.92rem; }
.header-meta { min-width:210px; text-align:right; color:#94A3B8; font-size:.78rem; }
.status-live { display:inline-flex; align-items:center; gap:.45rem; margin-bottom:.35rem; color:#22C55E; font-weight:700; }
.status-live:before { content:""; width:8px; height:8px; border-radius:50%; background:#22C55E; box-shadow:0 0 0 4px rgba(34,197,94,.10); }

.metric-card, .content-card, .section-card, .result-card, .model-card {
  border:1px solid #263449; background:#111C2D; border-radius:14px; box-shadow:0 8px 24px rgba(0,0,0,.14);
}
.metric-card { min-height:132px; padding:1.05rem 1.1rem; }
.metric-top { display:flex; justify-content:space-between; align-items:center; }
.metric-label { color:#94A3B8; font-size:.78rem; font-weight:700; }
.metric-icon { width:34px; height:34px; display:grid; place-items:center; border-radius:9px; background:#172438; color:#22D3A6; }
.metric-value { margin:.55rem 0 .2rem; font-size:2rem; line-height:1; font-weight:800; letter-spacing:-.03em; }
.metric-note { color:#64748B; font-size:.72rem; }
.content-card { padding:1.1rem; }
.section-card { margin:.72rem 0; overflow:hidden; }
.model-card { padding:.9rem; height:100%; }
.model-card .m-type { color:#94A3B8; font-size:.72rem; margin-top:.35rem; }

.progress { height:7px; border-radius:99px; background:#172438; overflow:hidden; margin:.72rem 0 .35rem; }
.progress > div { height:100%; border-radius:99px; background:linear-gradient(90deg,#22D3A6,#38BDF8); }
.progress-label { display:flex; justify-content:space-between; color:#94A3B8; font-size:.72rem; }

/* Expander styles target details, summary and the content panel independently. */
div[data-testid="stExpander"] {
  border:1px solid var(--border-color) !important;
  border-radius:var(--radius-card) !important;
  background:var(--bg-card) !important;
  overflow:hidden;
  margin:.5rem 0;
}
div[data-testid="stExpander"] details,
div[data-testid="stExpander"] details[open] {
  border:0 !important;
  border-radius:inherit !important;
  background:var(--bg-card) !important;
  color:var(--text-primary) !important;
}
div[data-testid="stExpander"] summary {
  min-height:46px;
  padding:.65rem .9rem !important;
  background:var(--bg-card) !important;
  color:var(--text-primary) !important;
  font-weight:700;
  transition:background-color .15s ease,color .15s ease;
}
div[data-testid="stExpander"] summary *,
div[data-testid="stExpander"] summary p,
div[data-testid="stExpander"] summary span,
div[data-testid="stExpander"] summary svg {
  background:transparent !important;
  color:inherit !important;
  fill:currentColor;
}
div[data-testid="stExpander"] summary:hover { background:var(--bg-secondary) !important; color:var(--accent-primary) !important; }
div[data-testid="stExpander"] details[open] > summary { border-bottom:1px solid var(--border-color); }
div[data-testid="stExpander"] [data-testid="stExpanderDetails"],
div[data-testid="stExpander"] details > div {
  background:var(--bg-card) !important;
  color:var(--text-primary) !important;
  padding:.7rem .9rem .9rem;
}
div[data-testid="stExpander"] [data-testid="stExpanderDetails"] p { color:var(--text-secondary); }

/* Shared native input surfaces: text, numeric, date/time and select widgets. */
.stApp input, .stApp textarea,
.stApp [data-baseweb="input"] > div,
.stApp [data-baseweb="select"] > div {
  background:var(--bg-secondary) !important;
  color:var(--text-primary) !important;
  border-color:var(--border-color) !important;
  border-radius:var(--radius-control) !important;
}
.stApp [data-baseweb="input"] > div,
.stApp [data-baseweb="select"] > div { min-height:var(--control-height); }
.stApp input::placeholder, .stApp textarea::placeholder { color:var(--text-secondary) !important; opacity:1; }
.stApp input:focus, .stApp textarea:focus,
.stApp [data-baseweb="input"]:focus-within,
.stApp [data-baseweb="select"]:focus-within > div {
  border-color:var(--accent-primary) !important;
  box-shadow:0 0 0 1px var(--accent-primary) !important;
}
div[data-testid="stNumberInput"] button {
  background:var(--bg-secondary) !important;
  color:var(--text-secondary) !important;
  border:0 !important;
  box-shadow:none !important;
}
div[data-testid="stNumberInput"] button:hover { color:var(--accent-primary) !important; background:#20334B !important; }
.stApp [data-baseweb="select"] * { color:var(--text-primary); }
.stApp [data-baseweb="tag"] { background:#20334B !important; border:1px solid var(--border-color) !important; }
.stApp [data-baseweb="tag"] *, .stApp [data-baseweb="tag"] svg { color:var(--text-primary) !important; fill:currentColor; }
[data-baseweb="popover"], [data-baseweb="menu"], [role="listbox"],
[data-testid="stVirtualDropdown"], [role="option"] {
  background:var(--bg-card) !important;
  color:var(--text-primary) !important;
}
[role="option"]:hover, [role="option"][aria-selected="true"] { background:var(--bg-secondary) !important; }

/* Navigation, checkbox, radio, tab and form surfaces. */
.stApp [data-testid="stCheckbox"] label,
.stApp [data-testid="stRadio"] label { color:var(--text-primary) !important; }
.stApp [data-testid="stCheckbox"] input,
.stApp [data-testid="stRadio"] input { accent-color:var(--accent-primary); }
[data-baseweb="tab-list"] { border-bottom:1px solid var(--border-color) !important; gap:.3rem; }
[data-baseweb="tab"] { background:transparent !important; color:var(--text-secondary) !important; }
[data-baseweb="tab"][aria-selected="true"] { color:var(--accent-primary) !important; border-bottom-color:var(--accent-primary) !important; }
[data-baseweb="tab"]:hover { color:var(--text-primary) !important; }
div[data-testid="stForm"] { background:var(--bg-card); border:1px solid var(--border-color); border-radius:var(--radius-card); padding:1rem; }

/* Buttons and file upload controls. */
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] button {
  border-radius:var(--radius-control);
  min-height:42px;
  border:1px solid var(--border-color);
  background:var(--bg-secondary);
  color:var(--text-primary);
  font-weight:700;
  transition:background-color .15s ease,border-color .15s ease,color .15s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover { border-color:var(--accent-secondary); color:var(--accent-secondary); }
.stButton > button:focus-visible, .stDownloadButton > button:focus-visible { outline:2px solid var(--accent-primary); outline-offset:2px; }
.stButton > button[kind="primary"], [data-testid="stFormSubmitButton"] button[kind="primary"] {
  background:var(--accent-primary); border-color:var(--accent-primary); color:#06130F; box-shadow:0 8px 22px rgba(34,211,166,.12);
}
.stButton > button[kind="primary"]:hover, [data-testid="stFormSubmitButton"] button[kind="primary"]:hover { background:#2EE5B7; border-color:#2EE5B7; color:#06130F; }
.stButton > button:disabled, .stDownloadButton > button:disabled { opacity:.45; cursor:not-allowed; }
div[data-testid="stFileUploader"] section { border:1.5px dashed var(--accent-secondary); border-radius:var(--radius-card); background:var(--bg-card); }
div[data-testid="stFileUploader"] section * { color:var(--text-primary); }

/* Native output components use theme tokens; dataframe canvases honor Streamlit theme config. */
div[data-testid="stMetric"] { background:var(--bg-card); border:1px solid var(--border-color); border-radius:var(--radius-card); padding:.8rem; }
div[data-testid="stMetric"] label, div[data-testid="stMetric"] [data-testid="stMetricLabel"] { color:var(--text-secondary) !important; }
div[data-testid="stMetric"] [data-testid="stMetricValue"] { color:var(--text-primary) !important; }
div[data-testid="stDataFrame"], div[data-testid="stTable"] { border:1px solid var(--border-color); border-radius:var(--radius-control); overflow:hidden; }
div[data-testid="stProgress"] > div { background:var(--bg-secondary); }
div[data-testid="stProgress"] [role="progressbar"] > div { background:var(--accent-primary); }
div[data-testid="stAlert"] {
  border:1px solid var(--border-color);
  border-radius:var(--radius-control);
  background:var(--bg-card) !important;
  color:var(--text-primary) !important;
}
[data-testid="stNotification"] { background:var(--bg-card); color:var(--text-primary); border:1px solid var(--border-color); }
code, pre { background:var(--bg-secondary) !important; color:var(--text-primary) !important; border-color:var(--border-color) !important; }

.result-card { padding:1.25rem; display:flex; align-items:center; gap:1.1rem; border-left-width:4px; }
.result-card.normal { border-left-color:#22C55E; background:linear-gradient(90deg,rgba(34,197,94,.10),#111C2D 55%); }
.result-card.suspicious { border-left-color:#F59E0B; background:linear-gradient(90deg,rgba(245,158,11,.10),#111C2D 55%); }
.result-card.malicious { border-left-color:#EF4444; background:linear-gradient(90deg,rgba(239,68,68,.12),#111C2D 55%); }
.result-icon { width:54px; height:54px; border-radius:12px; display:grid; place-items:center; font-size:1.45rem; background:#172438; }
.result-card.normal .result-icon { color:#22C55E; } .result-card.suspicious .result-icon { color:#F59E0B; } .result-card.malicious .result-icon { color:#EF4444; }
.result-label { color:#94A3B8; font-size:.72rem; text-transform:uppercase; letter-spacing:.10em; font-weight:800; }
.result-title { font-size:1.55rem; font-weight:800; margin:.12rem 0; }
.result-sub { color:#94A3B8; font-size:.82rem; }

.empty-state { min-height:220px; display:grid; place-items:center; text-align:center; border:1px dashed #263449; border-radius:14px; background:#111C2D; color:#94A3B8; }
.empty-state strong { display:block; color:#F1F5F9; margin-bottom:.35rem; }
.sec { margin:1.25rem 0 .65rem; font-size:.98rem; font-weight:800; }
.hint { background:#111C2D; border:1px solid #263449; border-radius:12px; padding:.9rem 1rem; color:#94A3B8; }
.foot { text-align:center; color:#64748B; font-size:.72rem; margin-top:2.5rem; }
.kpi .k-label { color:#94A3B8; } .kpi.cyan { border-top-color:#38BDF8; } .kpi.ok { border-top-color:#22C55E; } .kpi.warn { border-top-color:#F59E0B; } .kpi.bad { border-top-color:#EF4444; }

@media (max-width: 800px) {
  .block-container { padding:1rem .75rem 3rem; }
  .page-header { flex-direction:column; }
  .header-meta { text-align:left; min-width:0; }
  .page-title { font-size:1.45rem; }
  .metric-card { min-height:118px; }
}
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
    page_header("Network Intrusion Detection System",
                "AI-powered network threat monitoring and detection",
                f"{n_ready}/{len(MODEL_SPECS)} models operational")


def page_header(title: str, subtitle: str, badge: str):
    now = datetime.now()
    html(f"<div class='page-header'><div><div class='page-kicker'>Security Operations</div>"
         f"<div class='page-title'>{title}</div><div class='page-subtitle'>{subtitle}</div></div>"
         f"<div class='header-meta'><div class='status-live'>System operational</div>"
         f"{now:%A, %d %B %Y}<br>{now:%H:%M:%S}</div></div>")


def metric_card(label: str, value: str, note: str, icon: str):
    html(f"<div class='metric-card'><div class='metric-top'><div class='metric-label'>{label}</div>"
         f"<div class='metric-icon'>{icon}</div></div><div class='metric-value'>{value}</div>"
         f"<div class='metric-note'>{note}</div></div>")


def tab_dashboard(models: list):
    ss = st.session_state
    stats = ss.stats
    accuracy = ss.detection_rate
    accuracy_text = f"{accuracy:.1%}" if accuracy is not None else "N/A"
    cols = st.columns(4)
    cards = [
        ("Total Network Flows", f"{stats['total']:,}", "Session detections", "◎"),
        ("Malicious Traffic", f"{stats['malicious']:,}", "Confirmed classifier alerts", "▲"),
        ("Benign Traffic", f"{stats['normal']:,}", "Flows with no selected-model alert", "✓"),
        ("Detection Accuracy", accuracy_text, "Available with labeled CSV data", "%"),
    ]
    for col, card in zip(cols, cards):
        with col:
            metric_card(*card)

    left, right = st.columns([1.35, 1])
    with left:
        html("<div class='sec'>Traffic Distribution</div>")
        if stats["total"]:
            fig = go.Figure(go.Pie(
                labels=["Benign", "Anomalous", "Malicious"],
                values=[stats["normal"], stats["anomalous"], stats["malicious"]],
                hole=.68, sort=False,
                marker=dict(colors=[C_OK, C_WARN, C_BAD], line=dict(color=C_BG, width=3)),
                textinfo="percent", textfont=dict(color="#F1F5F9")))
            fig.update_layout(title="", showlegend=True)
            show_plot(style_fig(fig, 300), key="dashboard_distribution")
        else:
            html("<div class='empty-state'><div><strong>No detections yet</strong>"
                 "Run a single-flow or batch analysis to build the session view.</div></div>")
    with right:
        html("<div class='sec'>System Readiness</div>")
        html(f"<div class='content-card'><div class='progress-label'><b>Model availability</b>"
             f"<span>{len(models)} / {len(MODEL_SPECS)}</span></div>"
             f"<div class='progress'><div style='width:{len(models)/len(MODEL_SPECS)*100:.0f}%'></div></div>"
             f"<div class='progress-label'><b>Detection sensitivity</b><span>{ss.op_point}</span></div>"
             f"<div class='progress-label' style='margin-top:.8rem'><b>Active models</b><span>{len(models)}</span></div>"
             f"<div class='progress-label' style='margin-top:.55rem'><b>Application</b><span>v{APP_VERSION}</span></div></div>")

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
    agreement = n_flag / len(results) * 100 if results else 0
    result_cls = "normal" if cls == "ok" else ("suspicious" if cls == "warn" else "malicious")
    display_verdict = "BENIGN" if verdict == VERDICT_NORMAL else ("MALICIOUS" if verdict == VERDICT_MALICIOUS else "SUSPICIOUS")
    html(f"<div class='result-card {result_cls}'><div class='result-icon'>{icon}</div>"
         f"<div><div class='result-label'>Prediction</div><div class='result-title'>{display_verdict}</div>"
         f"<div class='result-sub'>{msg}</div></div></div>")
    left, right = st.columns([1, 2])
    with left:
        html(f"<div class='content-card'><div class='metric-label'>Model agreement</div>"
             f"<div class='metric-value'>{agreement:.0f}%</div>"
             f"<div class='progress'><div style='width:{agreement:.0f}%'></div></div>"
             f"<div class='metric-note'>{n_flag} of {len(results)} selected models raised an alert</div></div>")
    with right:
        html(f"<div class='content-card'><div class='metric-label'>Detection summary</div>"
             f"<div style='margin-top:.55rem;font-weight:800'>{len(results)} models evaluated</div>"
             f"<div class='metric-note' style='margin-top:.35rem'>Sensitivity: {st.session_state.op_point}</div>"
             f"<div class='metric-note' style='margin-top:.35rem'>Time: {payload['stamp']}</div></div>")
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
    html(f"<div class='progress-label'><b>Flow completion</b><b>{filled} / {total}</b></div>"
         f"<div class='progress'><div style='width:{filled / total * 100:.0f}%'></div></div>")
    for index, (title, description, names) in enumerate(SECTIONS):
        with st.expander(f"{title}", expanded=index < 2):
            st.caption(description)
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
            verdicts = overall_verdicts(results, 1)
            record_run("Single flow", results, verdicts, 1, op)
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
        record_run(up.name, results, verdict[valid], int(valid.sum()), op)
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
        predicted = (out.loc[valid, "Overall verdict"].values != VERDICT_NORMAL)
        st.session_state.detection_rate = float(np.mean(predicted == y))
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
def tab_model_performance(models: list):
    page_header("Model Performance", "Availability and execution status for the configured detection models", "Model registry")
    lb = st.session_state.last_batch
    if lb is not None:
        results = lb["results"]
        names = list(results)
        fig = go.Figure(go.Bar(
            x=[int(results[n]["flag"].sum()) for n in names],
            y=names, orientation="h",
            marker=dict(color=C_CYAN, line=dict(width=0))))
        fig.update_layout(title="Alerts raised in the latest batch", barmode="group")
        show_plot(style_fig(fig, 360), key="model_performance_latest")
    else:
        html("<div class='hint'>Run a batch analysis to populate model alert results. "
             "No simulated or external performance metrics are displayed.</div>")

    cols = st.columns(2)
    for i, name in enumerate(MODEL_SPECS):
        with cols[i % 2]:
            available = name in models
            html(f"<div class='model-card'><div style='display:flex;justify-content:space-between;gap:.6rem'>"
                 f"<div><b>{name}</b><div class='m-type'>{MODEL_SPECS[name]['type']}</div></div>"
                 f"<span style='color:{C_OK if available else C_WARN};font-size:.72rem;font-weight:800'>"
                 f"{'OPERATIONAL' if available else 'UNAVAILABLE'}</span></div></div>")


def tab_history():
    page_header("Detection History", "Session-level activity recorded from completed analyses", "This browser session")
    history = st.session_state.history
    if not history:
        html("<div class='empty-state'><div><strong>No detection history</strong>"
             "Completed single-flow and batch analyses appear here.</div></div>")
        return
    df = pd.DataFrame(history)
    show_df(df)
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button("Download history (CSV)", csv,
                       file_name=f"nids_history_{datetime.now():%Y%m%d_%H%M%S}.csv",
                       mime="text/csv")


def tab_settings(models: list):
    page_header("Settings", "Configure detection sensitivity and active models", "Session configuration")
    html("<div class='sec'>System Status</div>")
    ok = len(models) == len(MODEL_SPECS)
    cols = st.columns(3)
    for col, (label, value) in zip(cols, [
        ("Model availability", f"{len(models)} / {len(MODEL_SPECS)}"),
        ("Detection sensitivity", st.session_state.op_point),
        ("Application version", f"v{APP_VERSION}")]):
        with col:
            metric_card(label, value, "Current session", "●")


def render_sidebar(models: list):
    with st.sidebar:
        html(f"<div class='side-brand'>{LOGO_SVG}<div><div class='sb-t'>Network NIDS</div>"
             f"<div class='sb-s'>Intrusion Detection</div></div></div>")
        html("<div class='side-label'>Workspace</div>")
        page = st.radio("Navigation", PAGES, key="nav", label_visibility="collapsed")
        html("<div class='side-label'>Detection settings</div>")
        st.selectbox("Sensitivity", list(OP_POINTS), key="op_point",
                     format_func=lambda k: OP_POINTS[k])
        selected = st.multiselect("Active models", models, default=models)
        ok = len(models) == len(MODEL_SPECS)
        html("<div class='side-status'><div class='side-row'><span>"
             f"<span class='dot' style='background:{C_OK if ok else C_WARN}'></span>System status</span>"
             f"<b>{'Operational' if ok else 'Partial'}</b></div>"
             f"<div class='side-row'><span>Models ready</span><b>{len(models)} / {len(MODEL_SPECS)}</b></div>"
             f"<div class='side-row'><span>Selected</span><b>{len(selected)}</b></div>"
             f"<div class='side-row'><span>Version</span><b>v{APP_VERSION}</b></div></div>")
    return page, selected


def main():
    st.set_page_config(page_title="Network Intrusion Detection", page_icon="🛡️", layout="wide",
                       initial_sidebar_state="expanded")
    st.markdown(CSS, unsafe_allow_html=True)
    init_state()
    art = load_artifacts()
    models = usable_models(art)
    if not models or "prep" not in art["ok"]:
        hero(len(models))
        st.error("The trained models could not be loaded. Make sure all model files sit next to app.py.")
        with st.expander("Loading log"):
            show_df(pd.DataFrame(art["log"]))
        return
    page, selected = render_sidebar(models)
    if not selected:
        st.warning("Select at least one model in the sidebar.")
        return
    op = st.session_state.op_point
    if page == "Dashboard":
        hero(len(models))
        tab_dashboard(models)
    elif page == "Single Flow Detection":
        page_header("Single Flow Detection", "Enter a complete network flow for model analysis", f"{len(selected)} models selected")
        tab_single(art, selected, op)
    elif page == "Batch Detection":
        page_header("Batch Detection", "Upload and analyze multiple network flows from a CSV file", f"{len(selected)} models selected")
        tab_batch(art, selected, op)
    elif page == "Model Performance":
        tab_model_performance(models)
    elif page == "Detection History":
        tab_history()
    elif page == "Settings":
        tab_settings(models)
    html("<div class='foot'>Runs locally on your computer. Nothing you enter is stored or sent anywhere.</div>")


if __name__ == "__main__":
    main()