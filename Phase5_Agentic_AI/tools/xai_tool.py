"""Explainability and temporal diagnostic tools for the bearing Machine Learning (ML).

All reference/background data is built exclusively from ROOT/train_data.  The
external test_data directory is never searched, opened, or used here.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .raw_feature_pipeline import (
    FEATURES, extract_case_features, extract_selected_features,
    get_window, load_frozen_artifacts,
)
from .raw_mat_loader import load_bearing_mat

ROOT = Path(__file__).resolve().parents[2]
TRAIN_DIR = ROOT / "train_data"
ARTIFACT_DIR = ROOT / "artifacts" / "train_only"
FEATURE_CACHE = ARTIFACT_DIR / "train_only_features.csv"
METRICS_PATH = ARTIFACT_DIR / "grouped_cv_metrics.json"
CLASS_TO_ID = {"Healthy": "F0", "InnerRaceFault": "F1", "OuterRaceFault": "F2"}
ID_TO_CLASS = {v: k for k, v in CLASS_TO_ID.items()}


def _label_from_training_filename(path: Path) -> str:
    """Derive labels only for known training recordings, never inference files."""
    name = path.name.lower()
    if name.startswith("baseline_"):
        return "Healthy"
    if name.startswith("innerracefault"):
        return "InnerRaceFault"
    if name.startswith("outerracefault"):
        return "OuterRaceFault"
    raise ValueError(f"Unrecognized training filename: {path.name}")


def build_train_only_feature_reference(force: bool = False) -> pd.DataFrame:
    """Extract a reusable feature reference from train_data/*.mat only."""
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    if FEATURE_CACHE.exists() and not force:
        return pd.read_csv(FEATURE_CACHE)
    if not TRAIN_DIR.is_dir():
        raise FileNotFoundError(f"Training directory not found: {TRAIN_DIR}")
    files = sorted(TRAIN_DIR.glob("*.mat"))
    if not files:
        raise FileNotFoundError("No .mat recordings found in train_data.")
    rows: list[pd.DataFrame] = []
    for path in files:
        label = _label_from_training_filename(path)
        frame = extract_case_features(path)
        raw_case = load_bearing_mat(path, validate=True)
        frame["Label"] = label
        frame["Fault_ID"] = CLASS_TO_ID[label]
        frame["Operating_Load"] = raw_case.get("load")
        frame["Rotational_Speed_RPM"] = raw_case.get("rate")
        rows.append(frame)
    result = pd.concat(rows, ignore_index=True)
    result.to_csv(FEATURE_CACHE, index=False)
    return result


def _predict_feature_frame(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
    model, scaler = load_frozen_artifacts()
    X = frame[FEATURES].astype(float)
    X_scaled = pd.DataFrame(scaler.transform(X), columns=FEATURES, index=X.index)
    probs = model.predict_proba(X_scaled)
    pred = np.asarray(model.classes_)[np.argmax(probs, axis=1)]
    return pred, np.asarray(probs, dtype=float), [str(x) for x in model.classes_]


def predict_recording_tool(mat_file: str | Path) -> dict[str, Any]:
    """Predict all windows of one uploaded recording; no label is inferred from its filename."""
    try:
        frame = extract_case_features(mat_file)
        raw_case = load_bearing_mat(mat_file, validate=True)
        pred, probs, classes = _predict_feature_frame(frame)
        mean_probs = probs.mean(axis=0)
        predicted = classes[int(np.argmax(mean_probs))]
        frame = frame.copy()
        frame["Predicted_Class"] = pred
        for idx, class_name in enumerate(classes):
            frame[f"P_{class_name}"] = probs[:, idx]
        frame["Fault_ID"] = frame["Predicted_Class"].map(CLASS_TO_ID)
        return {
            "status": "success",
            "file": Path(mat_file).name,
            "predicted_fault": predicted,
            "fault_id": CLASS_TO_ID.get(predicted, "UNKNOWN"),
            "mean_window_probabilities": {c: float(mean_probs[i]) for i, c in enumerate(classes)},
            "window_count": int(len(frame)),
            "operating_conditions": {
                "load": raw_case.get("load"),
                "rotational_speed_rpm": raw_case.get("rate"),
                "sampling_rate_hz": raw_case.get("sampling_rate"),
                "duration_sec": raw_case.get("duration_sec"),
            },
            "features": frame,
            "probability_semantics": "Mean of per-window model probabilities; not a calibrated recording-level probability, not a mixture proportion, and not evidence of a confirmed secondary fault.",
        }
    except Exception as exc:
        return {"status": "failed", "message": f"{type(exc).__name__}: {exc}"}


def _scaled_training_reference(max_rows: int = 1200) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    reference = build_train_only_feature_reference()
    if len(reference) > max_rows:
        # Deterministic, stratified-ish sampling: take evenly spaced rows per class.
        parts = []
        for _, group in reference.groupby("Label", sort=True):
            count = max(1, int(max_rows * len(group) / len(reference)))
            parts.append(group.iloc[np.linspace(0, len(group) - 1, min(count, len(group)), dtype=int)])
        reference = pd.concat(parts, ignore_index=True)
    model, scaler = load_frozen_artifacts()
    X_scaled = scaler.transform(reference[FEATURES].astype(float))
    return reference, np.asarray(X_scaled, dtype=float), [str(x) for x in model.classes_]


def _class_vector(values: Any, class_index: int, n_features: int) -> np.ndarray:
    """Normalize SHAP output formats across SHAP versions."""
    if isinstance(values, list):
        return np.asarray(values[class_index][0], dtype=float).reshape(-1)
    arr = np.asarray(values, dtype=float)
    if arr.ndim == 3:
        # New SHAP: (samples, features, classes); older variants may differ.
        if arr.shape[1] == n_features:
            return arr[0, :, class_index].reshape(-1)
        if arr.shape[2] == n_features:
            return arr[0, class_index, :].reshape(-1)
    if arr.ndim == 2:
        return arr[0].reshape(-1)
    return arr.reshape(-1)[:n_features]


def shap_explanation_tool(mat_file: str | Path, window_index: int = 0) -> dict[str, Any]:
    """Return local SHAP and train-reference global importance for one window."""
    try:
        import shap
        case = load_bearing_mat(mat_file, validate=True)
        window = get_window(case["signal"], case["sampling_rate"], int(window_index))
        features = extract_selected_features(window, case["sampling_rate"])
        model, scaler = load_frozen_artifacts()
        row = pd.DataFrame([[features[f] for f in FEATURES]], columns=FEATURES)
        x = pd.DataFrame(scaler.transform(row), columns=FEATURES)
        probabilities = model.predict_proba(x)[0]
        class_names = [str(c) for c in model.classes_]
        class_idx = int(np.argmax(probabilities))
        predicted_class = class_names[class_idx]
        explainer = shap.TreeExplainer(model)
        local_values = explainer.shap_values(x)
        local = _class_vector(local_values, class_idx, len(FEATURES))

        reference, X_ref, _ = _scaled_training_reference(max_rows=500)
        # Use only train_data-derived rows for global SHAP reference.
        global_values = explainer.shap_values(X_ref)
        if isinstance(global_values, list):
            global_matrix = np.asarray(global_values[class_idx], dtype=float)
        else:
            gv = np.asarray(global_values, dtype=float)
            if gv.ndim == 3 and gv.shape[1] == len(FEATURES):
                global_matrix = gv[:, :, class_idx]
            elif gv.ndim == 3 and gv.shape[2] == len(FEATURES):
                global_matrix = gv[:, class_idx, :]
            else:
                global_matrix = gv.reshape(-1, len(FEATURES))
        global_abs = np.mean(np.abs(global_matrix), axis=0)
        local_rows = [
            {"parameter": f, "shap_value": float(local[i]), "abs_shap": float(abs(local[i]))}
            for i, f in enumerate(FEATURES)
        ]
        local_rows.sort(key=lambda item: item["abs_shap"], reverse=True)
        global_rows = [
            {"parameter": f, "mean_abs_shap": float(global_abs[i])}
            for i, f in enumerate(FEATURES)
        ]
        global_rows.sort(key=lambda item: item["mean_abs_shap"], reverse=True)
        return {
            "status": "success", "method": "SHAP TreeExplainer",
            "scope": "local explanation for this window; predicted-class global importance estimated from train_data only",
            "predicted_class": predicted_class, "fault_id": CLASS_TO_ID.get(predicted_class),
            "probability": float(probabilities[class_idx]), "window": int(window_index) + 1,
            "features": features, "local_importance": local_rows,
            "global_importance": global_rows,
            "background_source": "train_data only",
            "package_fallback_reason": locals().get("lime_package_error"),
        }
    except ImportError:
        return {"status": "unavailable", "message": "SHAP is not installed. Install dependencies from requirements.txt."}
    except Exception as exc:
        return {"status": "failed", "message": f"{type(exc).__name__}: {exc}"}


def _lime_local_surrogate(model, X_train: np.ndarray, x: np.ndarray, n_samples: int = 1200, seed: int = 42):
    """Small LIME tabular fallback: perturb, kernel-weight, fit local Ridge surrogate."""
    from sklearn.linear_model import Ridge
    rng = np.random.default_rng(seed)
    X_train = np.asarray(X_train, dtype=float)
    x = np.asarray(x, dtype=float).reshape(-1)
    scale = np.std(X_train, axis=0)
    scale = np.where(scale > 1e-8, scale, 1.0)
    perturbations = x + rng.normal(0.0, scale, size=(int(n_samples), x.size))
    perturbations[0] = x
    probabilities = model.predict_proba(pd.DataFrame(perturbations, columns=FEATURES))
    predicted_class_idx = int(np.argmax(model.predict_proba(pd.DataFrame([x], columns=FEATURES))[0]))
    distances = np.sqrt(np.sum(((perturbations - x) / scale) ** 2, axis=1))
    kernel_width = max(np.sqrt(x.size) * 0.75, 1e-6)
    weights = np.exp(-((distances / kernel_width) ** 2))
    surrogate = Ridge(alpha=1.0)
    target = probabilities[:, predicted_class_idx]
    surrogate.fit(perturbations, target, sample_weight=weights)
    fidelity = float(surrogate.score(perturbations, target, sample_weight=weights))
    local = [
        {"parameter_rule": feature, "weight": float(surrogate.coef_[i]), "abs_weight": float(abs(surrogate.coef_[i]))}
        for i, feature in enumerate(FEATURES)
    ]
    local.sort(key=lambda item: item["abs_weight"], reverse=True)
    return local, fidelity, predicted_class_idx


def lime_explanation_tool(mat_file: str | Path, window_index: int = 0) -> dict[str, Any]:
    """Return a LIME local explanation using train_data-only reference windows.

    Uses the upstream lime package when installed. A transparent local Ridge
    surrogate fallback implements the same perturbation/kernel/local-fit idea
    when package installation is unavailable.
    """
    try:
        case = load_bearing_mat(mat_file, validate=True)
        window = get_window(case["signal"], case["sampling_rate"], int(window_index))
        features = extract_selected_features(window, case["sampling_rate"])
        model, scaler = load_frozen_artifacts()
        reference, X_train, class_names = _scaled_training_reference(max_rows=1500)
        row = pd.DataFrame([[features[f] for f in FEATURES]], columns=FEATURES)
        x = scaler.transform(row)[0]
        try:
            from lime.lime_tabular import LimeTabularExplainer
            # Keep LIME labels aligned with the model's actual class order; package
            # versions can return sparse/changed label indexes (the former KeyError:2).
            model_classes = [str(c) for c in model.classes_]
            class_names = model_classes
            predict_fn = lambda values: model.predict_proba(pd.DataFrame(values, columns=FEATURES))
            explainer = LimeTabularExplainer(
                training_data=X_train,
                feature_names=FEATURES,
                class_names=class_names,
                mode="classification",
                discretize_continuous=True,
                random_state=42,
            )
            probs = predict_fn(x.reshape(1, -1))[0]
            class_idx = int(np.argmax(probs))
            explanation = explainer.explain_instance(
                x, predict_fn, labels=tuple(range(len(model_classes))),
                num_features=len(FEATURES), num_samples=1200
            )
            available = set(getattr(explanation, "available_labels", tuple(range(len(model_classes)))))
            label_idx = class_idx if class_idx in available else min(available) if available else class_idx
            local = [
                {"parameter_rule": str(rule), "weight": float(weight), "abs_weight": float(abs(weight))}
                for rule, weight in explanation.as_list(label=label_idx)
            ]
            method = "LIME TabularExplainer"
            fidelity = float(getattr(explanation, "score", np.nan))
        except Exception as lime_exc:
            # Robust fallback for package/class-index/API failures as well as absence.
            local, fidelity, class_idx = _lime_local_surrogate(model, X_train, x, n_samples=1200)
            probs = model.predict_proba(pd.DataFrame([x], columns=FEATURES))[0]
            method = "LIME local surrogate fallback (perturbation + kernel-weighted Ridge)"
            lime_package_error = f"{type(lime_exc).__name__}: {lime_exc}"
        local.sort(key=lambda item: item["abs_weight"], reverse=True)
        return {
            "status": "success", "method": method,
            "scope": "local explanation for this window only",
            "predicted_class": class_names[class_idx],
            "fault_id": CLASS_TO_ID.get(class_names[class_idx]),
            "probability": float(probs[class_idx]), "window": int(window_index) + 1,
            "features": features, "local_rules": local,
            "local_fidelity": fidelity,
            "background_source": "train_data only",
        }
    except Exception as exc:
        return {"status": "failed", "message": f"{type(exc).__name__}: {exc}"}


def parameter_trend_tool(mat_file: str | Path, parameter: str) -> dict[str, Any]:
    """Compare a feature trajectory against the healthy train_data reference."""
    try:
        if parameter not in FEATURES:
            raise ValueError(f"Unknown parameter {parameter!r}; choose from {FEATURES}.")
        current = extract_case_features(mat_file)
        reference = build_train_only_feature_reference()
        normal_rows = reference.loc[reference["Label"] == "Healthy"].copy()
        if normal_rows.empty:
            raise ValueError("No Healthy reference recordings exist in train_data.")
        current_meta = load_bearing_mat(mat_file, validate=True)
        current_load = current_meta.get("load")
        current_rate = current_meta.get("rate")
        matched = normal_rows
        if current_load is not None and "Operating_Load" in normal_rows.columns:
            matched = matched.loc[np.isclose(matched["Operating_Load"].astype(float), float(current_load))]
        if current_rate is not None and "Rotational_Speed_RPM" in matched.columns:
            matched = matched.loc[np.isclose(matched["Rotational_Speed_RPM"].astype(float), float(current_rate))]
        condition_match = not matched.empty
        if condition_match:
            normal = matched[parameter].astype(float)
            reference_note = "Healthy train recordings matched by available load and rotational speed."
        else:
            normal = normal_rows[parameter].astype(float)
            reference_note = "No healthy training recording matched the uploaded load/speed; all healthy train recordings were used, so operating-condition effects may contribute to the deviation."
        median = float(normal.median())
        q1, q3 = [float(x) for x in normal.quantile([0.25, 0.75])]
        mad = float(np.median(np.abs(normal.to_numpy() - median)))
        robust_scale = 1.4826 * mad
        if robust_scale <= 1e-12:
            robust_scale = float(normal.std(ddof=1))
        if robust_scale <= 1e-12 or not np.isfinite(robust_scale):
            robust_scale = max(abs(median) * 1e-6, 1e-9)
        values = current[parameter].astype(float).to_numpy()
        scores = (values - median) / robust_scale
        current["normal_reference_median"] = median
        current["deviation_score"] = scores
        current["deviation_status"] = np.where(np.abs(scores) >= 3.0, "HIGH_DEVIATION", "WITHIN_REFERENCE_BAND")
        return {
            "status": "success", "parameter": parameter,
            "normal_reference": {"median": median, "q1": q1, "q3": q3, "mad_based_scale": robust_scale},
            "max_abs_deviation_score": float(np.max(np.abs(scores))),
            "high_deviation_windows": int(np.sum(np.abs(scores) >= 3.0)),
            "window_count": int(len(current)), "trend": current,
            "reference_source": "Healthy recordings in train_data only",
            "operating_conditions": {"uploaded_load": current_load, "uploaded_speed_rpm": current_rate,
                                     "matched_reference_conditions": condition_match, "reference_note": reference_note},
            "limitation": "Deviation is relative to the available healthy training recordings; it is not a verified physical alarm threshold. A load/speed mismatch can confound the comparison.",
        }
    except Exception as exc:
        return {"status": "failed", "message": f"{type(exc).__name__}: {exc}"}


def build_lime_fault_reference(max_examples_per_class: int = 4) -> dict[str, Any]:
    """Aggregate local LIME explanations into empirical class reference patterns.

    This table is explicitly an aggregate of local explanations, not a global
    LIME explainer and not a causal root-cause rule base.
    """
    try:
        reference, X_train, class_names = _scaled_training_reference(max_rows=1500)
        model, _ = load_frozen_artifacts()
        try:
            from lime.lime_tabular import LimeTabularExplainer
            predict_fn = lambda values: model.predict_proba(pd.DataFrame(values, columns=FEATURES))
            explainer = LimeTabularExplainer(
                training_data=X_train, feature_names=FEATURES, class_names=class_names,
                mode="classification", discretize_continuous=True, random_state=42,
            )
            use_package = True
        except ImportError:
            use_package = False
        rows = []
        for class_name in class_names:
            class_idx = class_names.index(class_name)
            idxs = np.flatnonzero(reference["Label"].to_numpy() == class_name)
            if len(idxs) == 0:
                continue
            chosen = idxs[np.linspace(0, len(idxs)-1, min(max_examples_per_class, len(idxs)), dtype=int)]
            weights: dict[str, list[float]] = {f: [] for f in FEATURES}
            for idx in chosen:
                if use_package:
                    exp = explainer.explain_instance(
                        X_train[idx], predict_fn, num_features=len(FEATURES), num_samples=1000,
                        labels=(class_idx,),
                    )
                    for rule, weight in exp.as_list(label=class_idx):
                        feature = next((f for f in FEATURES if rule.startswith(f)), None)
                        if feature:
                            weights[feature].append(abs(float(weight)))
                else:
                    local, _, _ = _lime_local_surrogate(model, X_train, X_train[idx], n_samples=900, seed=42 + int(idx))
                    for item in local:
                        weights[item["parameter_rule"]].append(float(item["abs_weight"]))
            ranked = sorted(
                ((f, float(np.mean(v))) for f, v in weights.items() if v),
                key=lambda item: item[1], reverse=True,
            )
            params = [x[0] for x in ranked[:3]]
            rows.append({
                "fault_id": CLASS_TO_ID.get(class_name, "UNKNOWN"),
                "fault": class_name,
                "responsible_parameters": params,
                "reasoning": (
                    "These features most consistently influenced local LIME explanations "
                    "for sampled training windows of this class. This is a model-pattern "
                    "reference, not proof of physical causation."
                ),
                "mean_absolute_local_weights": {f: v for f, v in ranked},
                "sampled_training_windows": int(len(chosen)),
            })
        return {"status": "success", "method": "Aggregated local LIME reference patterns", "rows": rows,
                "source": "train_data only", "causal_claim": False,
                "implementation": "lime package" if use_package else "built-in perturbation/kernel-weighted Ridge fallback"}
    except Exception as exc:
        return {"status": "failed", "message": f"{type(exc).__name__}: {exc}"}

