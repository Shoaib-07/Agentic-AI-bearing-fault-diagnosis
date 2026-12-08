import json
from pathlib import Path
import joblib

ROOT=Path(__file__).resolve().parents[1]
TOOLS=ROOT/"Phase5_Agentic_AI"/"tools"

def test_production_model_is_lightgbm():
    manifest=json.loads((TOOLS/"MODEL_MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["model"] == "LightGBMClassifier"
    assert manifest["model_artifact"].endswith("lightgbm_frozen.joblib")
    model=joblib.load(TOOLS/"lightgbm_frozen.joblib")
    assert model.__class__.__name__ == "LGBMClassifier"
    assert list(model.classes_) == ["Healthy","InnerRaceFault","OuterRaceFault"]

def test_official_validation_report_selects_lightgbm():
    import pandas as pd
    report=pd.read_csv(ROOT/"train_data"/"phase4_8_5_final_model_selection_report.csv")
    assert report.iloc[0]["Model"] == "LightGBM"
    assert float(report.iloc[0]["Accuracy"]) > float(report.iloc[1]["Accuracy"])
