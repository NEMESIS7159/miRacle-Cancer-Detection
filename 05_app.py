import joblib
import pandas as pd
import plotly.express as px
import requests
import streamlit as st
import streamlit.components.v1 as components

API_BASE_URL = "http://127.0.0.1:8000"
API_BATCH_URL = f"{API_BASE_URL}/predict-batch"
MODEL_PATH = "final_model/rf_model.joblib"

st.set_page_config(page_title="miRNA Classifier", page_icon="🧬", layout="wide")


@st.cache_data
def get_template_csv(model_path: str) -> tuple[bytes, list[str]]:
    artifact = joblib.load(model_path)
    feature_names = artifact["feature_names"]
    # Template contains only the 2,422 miRNA feature headers
    template_df = pd.DataFrame(columns=feature_names)
    return template_df.to_csv(index=False).encode("utf-8"), feature_names


template_bytes, EXPECTED_COLS = get_template_csv(MODEL_PATH)
EXPECTED_FEATURES = len(EXPECTED_COLS)

# Sidebar: Configuration & Template Download
with st.sidebar:
    st.header("Configuration")
    confidence_threshold = st.slider("Confidence Threshold", 0.50, 0.99, 0.80, 0.01)

    st.divider()
    st.subheader("1. Download Input Template")
    st.caption(
        f"Download an empty CSV containing all **{EXPECTED_FEATURES}** "
        "miRNA headers in exact training order."
    )
    st.download_button(
        label="⬇️ Download Empty CSV Template with miRNA headers",
        data=template_bytes,
        file_name="mirna_input_template.csv",
        mime="text/csv",
    )
    
def render_biology_hero():
    """Animated SVG showing DNA transcription branching into mRNA, tRNA, and miRNA."""
    svg_html = """
    <div style="background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
                border: 1px solid #334155; border-radius: 14px; padding: 18px 24px;
                margin-bottom: 16px; font-family: sans-serif; color: #f8fafc;">
      <div style="display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 16px;">
        <div style="flex: 1; min-width: 260px;">
          <div style="font-size: 12px; letter-spacing: 1.5px; color: #38bdf8; font-weight: 700; text-transform: uppercase;">
            Transcriptomic Biomarker Intelligence
          </div>
          <h2 style="margin: 6px 0 8px 0; font-size: 22px; color: #ffffff;">
            DNA → RNA Regulatory Axis & miRNA Detection
          </h2>
          <p style="margin: 0; font-size: 13.5px; color: #cbd5e1; line-height: 1.5;">
            While <b>mRNA</b> carries coding templates and <b>tRNA</b> delivers amino acids,
            non-coding <b>miRNAs</b> regulate gene expression, serving as high-sensitivity transcriptomic signatures for cancer classification.
          </p>
        </div>

        <!-- Animated SVG Diagram -->
        <svg width="460" height="145" viewBox="0 0 460 145" style="max-width: 100%;">
          <style>
            .pulse-line { stroke-dasharray: 6 6; animation: dash 1.8s linear infinite; }
            .node-glow { animation: pulse 2.5s ease-in-out infinite; }
            .helix-wave { animation: shift 3s ease-in-out infinite alternate; }
            @keyframes dash { to { stroke-dashoffset: -24; } }
            @keyframes pulse { 0%, 100% { opacity: 0.85; } 50% { opacity: 1; filter: drop-shadow(0 0 6px #00cc96); } }
            @keyframes shift { from { transform: translateY(-2px); } to { transform: translateY(2px); } }
          </style>

          <!-- DNA Double Helix Representation -->
          <g class="helix-wave">
            <path d="M 20 45 Q 45 15, 70 45 T 120 45" fill="none" stroke="#38bdf8" stroke-width="3"/>
            <path d="M 20 75 Q 45 105, 70 75 T 120 75" fill="none" stroke="#818cf8" stroke-width="3"/>
            <line x1="35" y1="35" x2="35" y2="85" stroke="#475569" stroke-width="2"/>
            <line x1="55" y1="35" x2="55" y2="85" stroke="#475569" stroke-width="2"/>
            <line x1="85" y1="35" x2="85" y2="85" stroke="#475569" stroke-width="2"/>
            <line x1="105" y1="35" x2="105" y2="85" stroke="#475569" stroke-width="2"/>
            <text x="70" y="118" fill="#94a3b8" font-size="11" font-weight="bold" text-anchor="middle">GENOMIC DNA</text>
          </g>

          <!-- Transcription Arrow -->
          <line x1="132" y1="60" x2="188" y2="60" stroke="#38bdf8" stroke-width="2.5" class="pulse-line"/>
          <polygon points="188,55 198,60 188,65" fill="#38bdf8"/>
          <text x="163" y="48" fill="#7dd3fc" font-size="10" text-anchor="middle">Transcription</text>

          <!-- Central RNA Hub -->
          <rect x="202" y="40" width="76" height="40" rx="8" fill="#1e3a8a" stroke="#60a5fa" stroke-width="2"/>
          <text x="240" y="64" fill="#ffffff" font-size="12" font-weight="bold" text-anchor="middle">RNA Pool</text>

          <!-- Branching Paths to mRNA, tRNA, miRNA -->
          <path d="M 278 50 C 305 50, 310 24, 338 24" fill="none" stroke="#94a3b8" stroke-width="2" class="pulse-line"/>
          <path d="M 278 60 L 338 68" fill="none" stroke="#94a3b8" stroke-width="2" class="pulse-line"/>
          <path d="M 278 70 C 305 70, 310 114, 338 114" fill="none" stroke="#00cc96" stroke-width="2.5" class="pulse-line"/>

          <!-- mRNA Node -->
          <rect x="342" y="10" width="105" height="28" rx="6" fill="#1e293b" stroke="#64748b" stroke-width="1.5"/>
          <text x="394" y="28" fill="#cbd5e1" font-size="11" font-weight="bold" text-anchor="middle">mRNA (Coding)</text>

          <!-- tRNA Node -->
          <rect x="342" y="54" width="105" height="28" rx="6" fill="#1e293b" stroke="#64748b" stroke-width="1.5"/>
          <text x="394" y="72" fill="#cbd5e1" font-size="11" font-weight="bold" text-anchor="middle">tRNA (Adapter)</text>

          <!-- Highlighted miRNA Node -->
          <rect x="342" y="98" width="105" height="32" rx="7" fill="#064e3b" stroke="#00cc96" stroke-width="2.2" class="node-glow"/>
          <text x="394" y="118" fill="#34d399" font-size="12" font-weight="bold" text-anchor="middle">miRNA (Target)</text>
        </svg>
      </div>
    </div>
    """
    components.html(svg_html, height=230)
    
def render_pipeline_workflow():
    """Interactive visual pipeline showing Raw Data -> Processing -> PCA/RF -> FastAPI -> Streamlit."""
    workflow_html = """
    <div style="font-family: sans-serif; padding: 10px 4px; color: #f8fafc;">
      <div style="display: flex; align-items: stretch; justify-content: space-between; gap: 8px; flex-wrap: wrap;">

        <div style="flex: 1; min-width: 140px; background: #1e293b; border-top: 3px solid #38bdf8; border-radius: 8px; padding: 12px;">
          <div style="font-size: 11px; color: #38bdf8; font-weight: 700;">STAGE 1</div>
          <div style="font-size: 14px; font-weight: 700; margin: 4px 0;">Raw miRNA CSV</div>
          <div style="font-size: 12px; color: #94a3b8;">2,422 miRNA features per patient sample</div>
        </div>

        <div style="display: flex; align-items: center; color: #38bdf8; font-size: 20px; font-weight: bold;">→</div>

        <div style="flex: 1; min-width: 140px; background: #1e293b; border-top: 3px solid #818cf8; border-radius: 8px; padding: 12px;">
          <div style="font-size: 11px; color: #818cf8; font-weight: 700;">STAGE 2</div>
          <div style="font-size: 14px; font-weight: 700; margin: 4px 0;">Preprocessing</div>
          <div style="font-size: 12px; color: #94a3b8;">Scaling performed using Z-scores + dimensionality reduction via PCA (95%)</div>
        </div>

        <div style="display: flex; align-items: center; color: #818cf8; font-size: 20px; font-weight: bold;">→</div>

        <div style="flex: 1; min-width: 140px; background: #1e293b; border-top: 3px solid #f59e0b; border-radius: 8px; padding: 12px;">
          <div style="font-size: 11px; color: #f59e0b; font-weight: 700;">STAGE 3</div>
          <div style="font-size: 14px; font-weight: 700; margin: 4px 0;">Random Forest</div>
          <div style="font-size: 12px; color: #94a3b8;">150 trees (Entropy, depth 12) serialized via Joblib</div>
        </div>

        <div style="display: flex; align-items: center; color: #f59e0b; font-size: 20px; font-weight: bold;">→</div>

        <div style="flex: 1; min-width: 140px; background: #1e293b; border-top: 3px solid #ec4899; border-radius: 8px; padding: 12px;">
          <div style="font-size: 11px; color: #ec4899; font-weight: 700;">STAGE 4</div>
          <div style="font-size: 14px; font-weight: 700; margin: 4px 0;">FastAPI Engine</div>
          <div style="font-size: 12px; color: #94a3b8;">Pydantic schema validation & API based batch inference</div>
        </div>

        <div style="display: flex; align-items: center; color: #00cc96; font-size: 20px; font-weight: bold;">→</div>

        <div style="flex: 1; min-width: 140px; background: #1e293b; border-top: 3px solid #00cc96; border-radius: 8px; padding: 12px;">
          <div style="font-size: 11px; color: #00cc96; font-weight: 700;">STAGE 5</div>
          <div style="font-size: 14px; font-weight: 700; margin: 4px 0;">Streamlit UI</div>
          <div style="font-size: 12px; color: #94a3b8;">User uploads their miRNA profile and receive a prediction based on probabilities</div>
        </div>

      </div>
    </div>
    """
    components.html(workflow_html, height=230)

# Main Dashboard
st.title("🧬 miRacle Cancer Detector")
render_biology_hero()
st.markdown("Upload patient miRNA expression profiles (`.csv`) to classify **Healthy** vs. **Cancer** states.")

uploaded_file = st.file_uploader("Upload populated miRNA CSV", type=["csv"])

with st.expander("System Architecture & Inference Workflow", expanded=True):
    render_pipeline_workflow()

if uploaded_file is not None:
    raw_df = pd.read_csv(uploaded_file)

    # Check if file is a headerless numeric CSV
    is_headerless = False
    try:
        [float(c) for c in raw_df.columns]
        uploaded_file.seek(0)
        raw_df = pd.read_csv(uploaded_file, header=None)
        is_headerless = True
    except ValueError:
        pass

    if len(raw_df) == 0:
        st.warning("The uploaded CSV contains headers only and no data rows. Add at least one sample row and re-upload.")
        st.stop()

    if is_headerless:
        # Expect exact 2,422 numeric feature columns
        if raw_df.shape[1] == EXPECTED_FEATURES:
            feature_df = raw_df.copy()
            feature_df.columns = EXPECTED_COLS
        else:
            st.error(f"Headerless CSV has {raw_df.shape[1]} columns; expected exactly {EXPECTED_FEATURES}.")
            st.stop()
    else:
        # Validate against the 2,422 expected miRNA feature headers
        missing_cols = set(EXPECTED_COLS) - set(raw_df.columns)
        if missing_cols:
            st.error(
                f"Missing {len(missing_cols)} required miRNA columns (e.g., `{list(missing_cols)[:5]}`). "
                "Please use the downloadable template from the sidebar."
            )
            st.stop()

        # Reindex guarantees exact training column order and drops any extraneous columns
        feature_df = raw_df.reindex(columns=EXPECTED_COLS)

    # Auto-generate row identifiers purely for UI table & chart tracking
    row_labels = [f"Sample_{i+1}" for i in range(len(feature_df))]

    # Coerce to numeric and inspect missing values
    feature_df = feature_df.apply(pd.to_numeric, errors="coerce")
    nan_count = int(feature_df.isna().sum().sum())
    if nan_count > 0:
        st.warning(f"Detected {nan_count} missing/non-numeric expression values; they will be median-imputed by the model pipeline.")

    with st.expander("Preview Uploaded Data (first 5 rows, first 10 miRNAs)"):
        st.dataframe(feature_df.iloc[:5, :10], width='stretch')

    if st.button("Run Classification", type="primary"):
        with st.spinner("Running PCA projection and Random Forest inference..."):
            try:
                # Replace NaN with None so JSON serialization succeeds; SimpleImputer handles imputation
                clean_records = feature_df.where(pd.notnull(feature_df), None).values.tolist()
                res = requests.post(API_BATCH_URL, json={"samples": clean_records}, timeout=30)
                res.raise_for_status()
                data = res.json()
            except requests.exceptions.RequestException as e:
                st.error(f"API request failed: {e}")
                st.stop()

        results_df = pd.DataFrame(data["probabilities"])
        results_df.insert(0, "Sample_Number", row_labels)
        results_df.insert(1, "Prediction", data["predictions"])

        prob_cols = list(data["probabilities"][0].keys())
        results_df["Max_Confidence"] = results_df[prob_cols].max(axis=1)
        results_df["Flag"] = results_df["Max_Confidence"].apply(
            lambda x: "High Confidence" if x >= confidence_threshold else "Review Needed"
        )

        # Summary KPIs
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Samples", len(results_df))
        col2.metric("Predicted Cancer", int((results_df["Prediction"] == "Cancer").sum()))
        col3.metric("Low-Confidence Flags", int((results_df["Flag"] == "Review Needed").sum()))

        tab1, tab2 = st.tabs(["📊 Predictions Table", "📈 Confidence Distribution"])

        with tab1:
            col_config = {
                c: st.column_config.NumberColumn(c, format="%.2f")
                for c in prob_cols + ["Max_Confidence"]
            }
            st.dataframe(results_df, column_config=col_config, width='stretch')
            st.download_button(
                "⬇️ Download Predictions CSV",
                results_df.to_csv(index=False).encode("utf-8"),
                file_name="mirna_predictions.csv",
                mime="text/csv",
            )

        with tab2:
            fig = px.bar(
                results_df,
                x="Sample_Number",
                y=prob_cols,
                title="Predicted Class Probabilities per Sample",
                barmode="stack",
                color_discrete_map={"Cancer": "#EF553B", "Healthy": "#00CC96"},
            )
            st.plotly_chart(fig, width='stretch')