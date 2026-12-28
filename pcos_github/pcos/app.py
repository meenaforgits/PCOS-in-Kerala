"""Prediction API.  Run: uvicorn app:app --port 8000   then open /docs"""
import joblib, pandas as pd
from fastapi import FastAPI
from pydantic import ConfigDict, Field, create_model
from features import SETS

app = FastAPI(title="PCOS risk estimate (research prototype)")


@app.get("/health")
def health():
    return {"status": "ok"}


def register(name, feats):
    bundle = joblib.load(f"model_{name}.joblib")  # only load files you trained
    Inputs = create_model(
        f"{name.title()}Inputs", __config__=ConfigDict(extra="forbid"),
        **{f: (int if (lo, hi) == (0, 1) else float, Field(..., ge=lo, le=hi, description=d))
           for f, (lo, hi, d) in feats.items()})

    def predict(x: Inputs):
        row = pd.DataFrame([x.model_dump()])[bundle["features"]]
        p = float(bundle["model"].predict_proba(row)[0, 1])
        return {"model": name, "score": round(p, 3), "threshold": round(bundle["threshold"], 3),
                "flagged": p >= bundle["threshold"],
                "note": "Screening aid only, not a diagnosis. A doctor must confirm."}

    app.post(f"/predict/{name}")(predict)


for _name, _feats in SETS.items():
    register(_name, _feats)
