# 🧬 miRacle Cancer Detection

**miRacle** is an end-to-end machine learning and bioinformatics web application designed to classify **Healthy** vs. **Cancer** states from high-dimensional **2,422-feature miRNA expression profiles**.

The system decouples model inference from the user interface using a production-ready three-tier architecture: a serialized `scikit-learn` preprocessing and classification pipeline, a **FastAPI** REST backend for schema validation and batch inference, and an interactive **Streamlit** diagnostic dashboard.

---

## 🏗️ System Architecture & Pipeline

```text
Raw miRNA Data (2,422 features)
       │
       ▼
[01_Data_Cleaning.ipynb] ──► Cleaned Dataset (cleaned_data/processed_data_v1.csv)
       │
       ▼
[02_Modelling.ipynb]     ──► Stratified CV Benchmarking (Logistic Regression, SVC, Random Forest, etc.)
       │
       ▼
[03_train.py]            ──► Pipeline: SimpleImputer → StandardScaler → PCA (95% var) → RandomForest
       │                     Serialized Artifact: final_model/rf_model.joblib
       ▼
[04_api.py]              ──► FastAPI Inference Server (http://127.0.0.1:8000)
       │                     Endpoints: /health, /headers, /predict-batch
       ▼
[05_app.py]              ──► Streamlit Web Dashboard (http://localhost:8501)
                             Template CSV Download, Batch Classification & Probability Visuals
```

---

## 📁 Project Structure

```text
miRacle-Cancer-Detection/
├── cleaned_data/
│   └── processed_data_v1.csv       # Output from 01_Data_Cleaning.ipynb
├── final_model/
│   └── rf_model.joblib             # Serialized pipeline & feature names from 03_train.py
├── 01_Data_Cleaning.ipynb          # Raw data preprocessing, formatting, and target encoding
├── 02_Modelling.ipynb              # Model selection, dimensionality reduction, and CV evaluation
├── 03_train.py                     # Trains final pipeline and exports rf_model.joblib
├── 04_api.py                       # FastAPI REST service for batch inference
├── 05_app.py                       # Streamlit frontend UI
├── requirements.txt                # Project Python dependencies
└── README.md                       # Project documentation
```

---

## 🚀 Step-by-Step Setup & Execution Guide

### Step 1: Create and Activate a New Virtual Environment
Isolate the project dependencies in a dedicated virtual environment to prevent package conflicts (such as NumPy 1.x vs. 2.x binary incompatibilities).

* **Windows (Command Prompt):**
  ```cmd
  python -m venv venv
  venv\Scripts\activate
  ```
* **Windows (PowerShell):**
  ```powershell
  python -m venv venv
  .\venv\Scripts\Activate.ps1
  ```
* **macOS / Linux:**
  ```bash
  python3 -m venv venv
  source venv/bin/activate
  ```

---

### Step 2: Install Dependencies from `requirements.txt`
With the virtual environment activated, upgrade `pip` and install all required libraries (`scikit-learn`, `pandas`, `numpy`, `joblib`, `fastapi`, `uvicorn`, `streamlit`, `plotly`, `requests`, `jupyter`):

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

### Step 3: Clean and Prepare the Raw Data (`01_Data_Cleaning.ipynb`)
Launch Jupyter Notebook and run all cells in **`01_Data_Cleaning.ipynb`**:

```bash
jupyter notebook 01_Data_Cleaning.ipynb
```
* **Purpose:** Handles missing values, aligns the **2,422** miRNA expression columns, encodes target labels (`Healthy` vs. `Cancer`), and exports the cleaned dataset to `cleaned_data/processed_data_v1.csv`.

---

### Step 4: Benchmark and Select the Best Model (`02_Modelling.ipynb`)
Open and run **`02_Modelling.ipynb`**:

```bash
jupyter notebook 02_Modelling.ipynb
```
* **Purpose:** Evaluates scaling (`StandardScaler`), dimensionality reduction (`PCA`), and multiple classifier families using stratified cross-validation across Accuracy, Precision, Recall, and F1-Score to identify the optimal model configuration (`RandomForestClassifier` with `n_estimators=150`, `max_depth=12`, `criterion='entropy'` after `PCA(n_components=0.95)`).

---

### Step 5: Train and Serialize the Production Pipeline (`03_train.py`)
Run the standalone training script to fit the end-to-end pipeline on the cleaned dataset and save the artifact:

```bash
python 03_train.py
```
* **Purpose:** Fits `SimpleImputer(strategy="median")` $\rightarrow$ `StandardScaler()` $\rightarrow$ `PCA(n_components=0.95)` $\rightarrow$ `RandomForestClassifier` and saves both the trained pipeline and the exact ordered list of 2,422 miRNA feature names to `final_model/rf_model.joblib`.
* **Expected Output:**
  ```text
  Model saved successfully with 2422 features.
  ```

---

### Step 6: Start the FastAPI Inference Backend (`04_api.py`)
Open **Terminal 1** (with your virtual environment activated) and start the Uvicorn ASGI server:

```bash
uvicorn 04_api:app --host 127.0.0.1 --port 8000 --reload
```
* **Purpose:** Loads `final_model/rf_model.joblib` at startup and exposes validated REST endpoints:
  * `GET /health` — Verifies API readiness and expected feature count (`2422`).
  * `GET /headers` — Returns the exact ordered list of miRNA feature names.
  * `POST /predict-batch` — Accepts a batch of miRNA expression vectors and returns predicted classes (`Cancer` / `Healthy`) and class probabilities.
* **Interactive API Docs:** Visit `http://127.0.0.1:8000/docs` in your browser to inspect the OpenAPI schema or test requests directly.

---

### Step 7: Launch the Streamlit Web Dashboard (`05_app.py`)
Keep Terminal 1 running, open **Terminal 2** (with the same virtual environment activated), and start the Streamlit UI:

```bash
streamlit run 05_app.py
```
* **Purpose:** Launches the interactive web application at `http://localhost:8501`.
* **How to Use the App:**
  1. **Download Input Template:** Click **Download Empty CSV Template with miRNA headers** in the left sidebar to get a blank `.csv` containing all 2,422 miRNA headers in the exact training order.
  2. **Populate & Upload:** Paste one or more patient miRNA expression rows into the template (or upload a raw headerless 2,422-column `.csv`) via the file uploader.
  3. **Run Classification:** Click **Run Classification** to send the data to the FastAPI backend, inspect per-sample confidence scores and probability charts, and export the final predictions as a `.csv` file.
