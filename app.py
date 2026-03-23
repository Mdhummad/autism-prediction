"""
=======================================================
  FILE: app.py
  PURPOSE: Streamlit web app for autism prediction
=======================================================

📚 BEGINNER LESSON — What is Streamlit?
-----------------------------------------
Streamlit is a Python library that turns a Python script
into a web app automatically. No HTML, no CSS, no JavaScript needed.

You just write Python and Streamlit creates the UI.

Key Streamlit commands:
  st.title()       → big heading
  st.write()       → write text or data
  st.slider()      → slider input
  st.selectbox()   → dropdown
  st.button()      → clickable button
  st.metric()      → big number display card
  st.image()       → show an image

HOW TO RUN THIS APP:
  streamlit run app.py
  → Opens in your browser at http://localhost:8501
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import matplotlib.pyplot as plt

# ────────────────────────────────────────────────────────────────────────────
# Page configuration — must be the FIRST Streamlit command
# ────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Autism Prediction App",
    page_icon="🧩",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ────────────────────────────────────────────────────────────────────────────
# Load model and feature names
# 📚 LESSON: @st.cache_resource tells Streamlit to load the model ONCE
# and keep it in memory. Without this, it reloads every time the user
# clicks anything — very slow!
#
# ☁️ CLOUD-COMPATIBILITY:
# On Streamlit Cloud there is no pre-saved .pkl file.
# So we check: if the file exists → load it.
#              if not → train the model right here and save it.
# This makes the app work BOTH locally and on the cloud with zero changes!
# ────────────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    base_dir     = os.path.dirname(os.path.abspath(__file__))
    output_dir   = os.path.join(base_dir, 'outputs')
    model_path   = os.path.join(output_dir, 'best_model.pkl')
    feature_path = os.path.join(output_dir, 'feature_names.pkl')
    data_path    = os.path.join(base_dir, 'train.csv')

    # If model already exists, just load it
    if os.path.exists(model_path) and os.path.exists(feature_path):
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        with open(feature_path, 'rb') as f:
            feature_names = pickle.load(f)
        return model, feature_names

    # ── Model not found → train it now ────────────────────────────────────
    # This runs automatically on Streamlit Cloud on first launch
    if not os.path.exists(data_path):
        return None, None

    import sys
    sys.path.insert(0, base_dir)
    from data_preprocessing import load_and_clean
    from train_model        import train_all_models

    with st.spinner("⏳ First launch: training model... (~10 seconds)"):
        X, y = load_and_clean(data_path)
        _, best = train_all_models(X, y, output_dir=output_dir)

    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    with open(feature_path, 'rb') as f:
        feature_names = pickle.load(f)
    return model, feature_names


@st.cache_data
def load_data():
    data_path = os.path.join(os.path.dirname(__file__), 'train.csv')
    return pd.read_csv(data_path) if os.path.exists(data_path) else None


# ────────────────────────────────────────────────────────────────────────────
# Custom CSS for a polished look
# ────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .result-box-positive, .result-box-positive * {
        color: #7b1010 !important;
    }
    .result-box-positive {
        background: #ffe0e0; color: #7b1010 !important;
        border-left: 5px solid #e74c3c;
        padding: 1rem 1.5rem;
        border-radius: 8px;
        font-size: 1.3rem;
        font-weight: bold;
    }
    .result-box-negative, .result-box-negative * {
        color: #145a32 !important;
    }
    .result-box-negative {
        background: #e0f5e9; color: #145a32 !important;
        border-left: 5px solid #27ae60;
        padding: 1rem 1.5rem;
        border-radius: 8px;
        font-size: 1.3rem;
        font-weight: bold;
    }
    .metric-card {
        background: #f0f4ff;
        border-radius: 10px;
        padding: 0.8rem;
        text-align: center;
    }
    .disclaimer {
        background: #fff8e1; color: #7d5a00 !important;
        border-left: 4px solid #f39c12;
        padding: 0.8rem 1rem;
        border-radius: 6px;
        font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)


# ────────────────────────────────────────────────────────────────────────────
# SIDEBAR — Navigation
# ────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/color/96/autism.png", width=80)
    st.markdown("## 🧩 ASD Predictor")
    st.markdown("---")
    page = st.radio(
        "Navigate",
        ["🔍 Make Prediction", "📊 Model Performance", "📈 Data Explorer", "ℹ️ About"],
        label_visibility="collapsed"
    )
    st.markdown("---")
    st.markdown("**Stack used:**")
    st.markdown("- Python 3\n- Scikit-learn\n- Random Forest\n- Streamlit\n- Pandas / NumPy")


# ────────────────────────────────────────────────────────────────────────────
# Load assets
# ────────────────────────────────────────────────────────────────────────────
model, feature_names = load_model()
df_raw = load_data()


# ============================================================================
#  PAGE 1: MAKE PREDICTION
# ============================================================================
if page == "🔍 Make Prediction":

    st.markdown('<p class="main-header">🧩 Autism Spectrum Disorder Predictor</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Fill in the questionnaire below to get a prediction</p>', unsafe_allow_html=True)

    # Disclaimer
    st.markdown("""
    <div class="disclaimer">
    ⚠️ <strong>Disclaimer:</strong> This tool is for educational purposes only.
    It is NOT a medical diagnosis. Always consult a qualified healthcare professional.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    if model is None:
        st.error("❌ Model not found. Please run `python run_training.py` first.")
    else:
        # ── Section 1: AQ-10 Behavioral Questions ─────────────────────────
        st.subheader("📋 Section 1: Behavioral Assessment (AQ-10 Questions)")
        st.info("These 10 questions come from the Autism Spectrum Quotient screening tool. Answer 1 (Yes/Agree) or 0 (No/Disagree).")

        col1, col2 = st.columns(2)
        questions = {
            'A1_Score': 'I often notice small sounds when others do not',
            'A2_Score': 'I usually concentrate more on the whole picture than small details',
            'A3_Score': 'I find it easy to do more than one thing at once',
            'A4_Score': 'If there is an interruption, I can switch back easily',
            'A5_Score': 'I find it easy to read between the lines when someone talks',
            'A6_Score': 'I know how to tell if someone is bored listening to me',
            'A7_Score': 'When reading a story, I find it hard to work out character intentions',
            'A8_Score': 'I like to collect information about categories of things',
            'A9_Score': 'I find it easy to work out what someone is thinking from their face',
            'A10_Score': "I find it hard to work out people's intentions",
        }

        scores = {}
        q_items = list(questions.items())
        for i, (key, question) in enumerate(q_items):
            c = col1 if i < 5 else col2
            with c:
                scores[key] = st.radio(
                    f"**Q{i+1}.** {question}",
                    options=[0, 1],
                    format_func=lambda x: "1 — Yes / Agree" if x else "0 — No / Disagree",
                    key=key,
                    horizontal=True
                )

        # ── Section 2: Demographics ───────────────────────────────────────
        st.markdown("---")
        st.subheader("👤 Section 2: Personal Information")

        d_col1, d_col2, d_col3 = st.columns(3)
        with d_col1:
            age    = st.number_input("Age (years)", min_value=1.0, max_value=100.0, value=25.0, step=0.5)
            gender = st.selectbox("Gender", ["Female", "Male"])

        with d_col2:
            jaundice = st.selectbox("Born with jaundice?", ["No", "Yes"])
            austim   = st.selectbox("Family member with ASD?", ["No", "Yes"])

        with d_col3:
            ethnicity      = st.selectbox("Ethnicity", [
                "White-European", "Asian", "Black",
                "Middle Eastern", "Hispanic", "Pasifika", "Others"
            ])
            used_app_before = st.selectbox("Used ASD screening app before?", ["No", "Yes"])
            relation        = st.selectbox("Who is filling this form?", [
                "Self", "Parent", "Relative", "Health care professional", "Others"
            ])

        # ── Predict Button ────────────────────────────────────────────────
        st.markdown("---")
        predict_btn = st.button("🔍 Get Prediction", type="primary", use_container_width=True)

        if predict_btn:
            # Build input dict matching training feature names
            # This is the same preprocessing as data_preprocessing.py
            input_data = {}

            # A1–A10 scores
            for key, val in scores.items():
                input_data[key] = val

            # Numeric
            input_data['age'] = age

            # Binary encoded (same as training)
            input_data['gender']          = 1 if gender == "Male" else 0
            input_data['jaundice']        = 1 if jaundice == "Yes" else 0
            input_data['austim']          = 1 if austim == "Yes" else 0
            input_data['used_app_before'] = 1 if used_app_before == "Yes" else 0

            # One-hot encode ethnicity (matching columns from training)
            eth_cols = [c for c in feature_names if c.startswith('ethnicity_')]
            for col in eth_cols:
                eth_val = col.replace('ethnicity_', '').strip()
                input_data[col] = 1 if ethnicity.strip() == eth_val else 0

            # One-hot encode relation
            rel_cols = [c for c in feature_names if c.startswith('relation_')]
            for col in rel_cols:
                rel_val = col.replace('relation_', '').strip()
                input_data[col] = 1 if relation.strip() == rel_val else 0

            # Build DataFrame with same column order as training
            input_df = pd.DataFrame([input_data])
            for col in feature_names:
                if col not in input_df.columns:
                    input_df[col] = 0
            input_df = input_df[feature_names]

            # Make prediction
            prediction = model.predict(input_df)[0]
            probability = model.predict_proba(input_df)[0]
            asd_prob = probability[1] * 100

            # Show result
            st.markdown("### 📊 Prediction Result")
            r1, r2, r3 = st.columns(3)

            with r1:
                st.metric("ASD Probability", f"{asd_prob:.1f}%")
            with r2:
                st.metric("No ASD Probability", f"{100 - asd_prob:.1f}%")
            with r3:
                st.metric("Total AQ Score", f"{sum(scores.values())}/10")

            if prediction == 1:
                st.markdown(f"""
                <div class="result-box-positive">
                🔴 Result: <strong>ASD Traits Detected</strong><br>
                The model found patterns consistent with ASD with {asd_prob:.1f}% confidence.<br>
                <small>Please consult a healthcare professional for proper evaluation.</small>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-box-negative">
                🟢 Result: <strong>No ASD Traits Detected</strong><br>
                The model did not find strong ASD patterns ({asd_prob:.1f}% ASD probability).<br>
                <small>This is a screening tool only — not a clinical diagnosis.</small>
                </div>
                """, unsafe_allow_html=True)

            # Confidence gauge
            st.markdown("#### Confidence Gauge")
            st.progress(int(asd_prob))


# ============================================================================
#  PAGE 2: MODEL PERFORMANCE
# ============================================================================
elif page == "📊 Model Performance":

    st.markdown('<p class="main-header">📊 Model Performance</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">How well does our model actually work?</p>', unsafe_allow_html=True)

    # Key metrics
    st.subheader("🏆 Random Forest — Key Metrics")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy",  "83.75%", help="Overall correct predictions")
    m2.metric("ROC-AUC",   "0.8906", help="Ability to distinguish ASD vs No-ASD")
    m3.metric("CV AUC",    "0.899 ± 0.023", help="5-fold cross validation score")
    m4.metric("Recall",    "59.38%", help="% of actual ASD cases correctly identified")

    st.markdown("---")

    # Show saved charts
    output_dir = os.path.join(os.path.dirname(__file__), 'outputs')
    chart_files = {
        'model_comparison.png':   '📊 Model Comparison',
        'roc_curves.png':         '📈 ROC Curves',
        'confusion_matrices.png': '🔲 Confusion Matrices',
        'feature_importance.png': '⭐ Feature Importance',
    }

    for fname, title in chart_files.items():
        path = os.path.join(output_dir, fname)
        if os.path.exists(path):
            st.subheader(title)
            st.image(path, use_column_width=True)

            # Educational explainer for each chart
            if 'roc' in fname:
                st.info("📚 **ROC Curve:** The curve shows the trade-off between catching real ASD cases "
                        "vs raising false alarms. AUC=0.89 means our model is much better than random guessing (0.5).")
            elif 'confusion' in fname:
                st.info("📚 **Confusion Matrix:** Each cell shows prediction counts. "
                        "Bottom-left = missed ASD cases (false negatives) — we want this as LOW as possible in medical screening.")
            elif 'importance' in fname:
                st.info("📚 **Feature Importance:** Shows which inputs the Random Forest relies on most. "
                        "Higher bar = that feature has more influence on the prediction.")
            st.markdown("---")


# ============================================================================
#  PAGE 3: DATA EXPLORER
# ============================================================================
elif page == "📈 Data Explorer":

    st.markdown('<p class="main-header">📈 Data Explorer</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Understand the dataset behind the model</p>', unsafe_allow_html=True)

    if df_raw is None:
        st.error("Dataset not found.")
    else:
        # Basic stats
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Total Records", len(df_raw))
        s2.metric("Features",      df_raw.shape[1] - 1)
        s3.metric("ASD Cases",     int(df_raw['Class/ASD'].sum()))
        s4.metric("Non-ASD Cases", int((df_raw['Class/ASD'] == 0).sum()))

        st.markdown("---")

        # Raw data preview
        st.subheader("📋 Raw Data Preview")
        st.dataframe(df_raw.head(10), use_container_width=True)

        st.markdown("---")
        st.subheader("📊 Quick Stats")

        col1, col2 = st.columns(2)

        with col1:
            # ASD distribution
            fig, ax = plt.subplots(figsize=(5, 4))
            counts = df_raw['Class/ASD'].value_counts()
            ax.pie(counts, labels=['No ASD', 'ASD'], autopct='%1.1f%%',
                   colors=['#3498db', '#e74c3c'], startangle=90)
            ax.set_title('Class Distribution')
            st.pyplot(fig)
            plt.close()
            st.info("📚 **Class Imbalance:** Only ~20% of records have ASD. "
                    "This is why we used oversampling during training — so the model doesn't just predict 'No ASD' all the time.")

        with col2:
            # Score distribution by class
            score_cols = [f'A{i}_Score' for i in range(1, 11)]
            asd_means  = df_raw[df_raw['Class/ASD'] == 1][score_cols].mean()
            no_asd_means = df_raw[df_raw['Class/ASD'] == 0][score_cols].mean()

            fig, ax = plt.subplots(figsize=(5, 4))
            x = range(10)
            ax.bar([i - 0.2 for i in x], asd_means,     0.4, label='ASD',    color='#e74c3c', alpha=0.8)
            ax.bar([i + 0.2 for i in x], no_asd_means,  0.4, label='No ASD', color='#3498db', alpha=0.8)
            ax.set_xticks(list(x))
            ax.set_xticklabels([f'A{i+1}' for i in x])
            ax.set_title('Average Score per Question (ASD vs No-ASD)')
            ax.set_ylabel('Average Score')
            ax.legend()
            st.pyplot(fig)
            plt.close()
            st.info("📚 Higher scores on these behavioral questions correlate strongly with ASD. "
                    "This is what the model learns from!")


# ============================================================================
#  PAGE 4: ABOUT
# ============================================================================
elif page == "ℹ️ About":

    st.markdown('<p class="main-header">ℹ️ About This Project</p>', unsafe_allow_html=True)

    st.markdown("""
    ## 🧩 Autism Spectrum Disorder Prediction

    This project demonstrates an end-to-end Machine Learning pipeline for
    early ASD screening based on behavioral and demographic data.

    ---

    ### 📁 Project Structure

    ```
    autism_project/
    ├── train.csv                 ← Raw dataset (800 records, 22 features)
    ├── data_preprocessing.py    ← Data cleaning & encoding
    ├── train_model.py           ← Model training, evaluation & charts
    ├── run_training.py          ← Main script (run this first!)
    ├── app.py                   ← This Streamlit app
    ├── requirements.txt         ← Python dependencies
    └── outputs/
        ├── best_model.pkl       ← Saved Random Forest model
        ├── feature_names.pkl    ← Feature column names
        ├── model_comparison.png
        ├── confusion_matrices.png
        ├── roc_curves.png
        └── feature_importance.png
    ```

    ---

    ### 🤖 ML Pipeline

    | Step | What happens |
    |------|-------------|
    | 1. Preprocessing | Drop irrelevant columns, encode categoricals, handle `?` |
    | 2. Balancing | Oversample minority class (ASD) to fix imbalance |
    | 3. Train/Test Split | 80% train, 20% test (stratified) |
    | 4. Model Training | Decision Tree + Random Forest |
    | 5. Evaluation | Accuracy, ROC-AUC, Precision, Recall, F1, Cross-Val |
    | 6. Best Model Saved | Random Forest (AUC = 0.89) saved as .pkl |

    ---

    ### 🛠 Tech Stack
    - **Python 3** — core language
    - **Pandas & NumPy** — data handling
    - **Scikit-learn** — ML models + evaluation
    - **Matplotlib & Seaborn** — charts
    - **Streamlit** — web app

    ---

    ### ⚠️ Disclaimer
    This app is for **educational purposes only**.
    It does NOT provide clinical diagnosis.
    ASD diagnosis requires comprehensive evaluation by qualified professionals.
    """)
