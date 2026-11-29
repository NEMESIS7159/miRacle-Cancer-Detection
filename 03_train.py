import os
import joblib
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# 1. Load and prepare dataset
data = pd.read_csv("cleaned_data/processed_data_v1.csv", low_memory=False)
data_modeling = (
    data.rename(columns={"Healthy": "Disease_State"})
    .sort_values(by=["Disease_State"])
    .reset_index(drop=True)
)

# Drop target columns (and any sample ID column if present)
drop_targets = [c for c in ["Cancer", "Disease_State", "Sample_ID"] if c in data_modeling.columns]
feature_df = data_modeling.drop(columns=drop_targets).apply(pd.to_numeric, errors="coerce")

ind_vars = feature_df.to_numpy()
dep_vars = data_modeling["Disease_State"].to_numpy()

# 2. Define and fit pipeline
pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("pca", PCA(n_components=0.95)),
    ("clf", RandomForestClassifier(n_estimators=150, max_depth=12, criterion="entropy", random_state=42)),
])
pipeline.fit(ind_vars, dep_vars)

# 3. Save pipeline + exact feature names
os.makedirs("final_model", exist_ok=True)
joblib.dump(
    {
        "pipeline": pipeline,
        "feature_names": list(feature_df.columns),
    },
    "final_model/rf_model.joblib",
)
print("Trained Random Forest model saved successfully.")