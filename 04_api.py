import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="miRNA Classifier API")

artifact = joblib.load("final_model/rf_model.joblib")
pipeline = artifact["pipeline"]
FEATURE_NAMES = artifact["feature_names"]
EXPECTED_FEATURES = len(FEATURE_NAMES)

# Verify 0 vs 1 mapping against your dataset encoding
LABEL_MAP = {"0": "Cancer", "1": "Healthy"}


class BatchSampleInput(BaseModel):
    samples: list[list[float]] = Field(..., min_length=1)


@app.get("/health")
def health_check():
    return {"status": "ok", "expected_features": EXPECTED_FEATURES}


@app.get("/headers")
def get_headers():
    return {"feature_names": FEATURE_NAMES}


@app.post("/predict-batch")
def predict_batch(payload: BatchSampleInput):
    for i, row in enumerate(payload.samples):
        if len(row) != EXPECTED_FEATURES:
            raise HTTPException(
                status_code=422,
                detail=f"Row {i} has {len(row)} features; expected {EXPECTED_FEATURES}.",
            )

    X = np.array(payload.samples, dtype=np.float64)
    if np.isinf(X).any():
        raise HTTPException(status_code=422, detail="Input contains infinite values.")

    preds = [LABEL_MAP.get(str(p), str(p)) for p in pipeline.predict(X)]
    probs = pipeline.predict_proba(X).tolist()
    classes = [LABEL_MAP.get(str(c), str(c)) for c in pipeline.classes_]

    return {
        "predictions": preds,
        "probabilities": [dict(zip(classes, p)) for p in probs],
    }