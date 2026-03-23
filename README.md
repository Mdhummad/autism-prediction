# 🧩 Autism Spectrum Disorder Prediction

An end-to-end Machine Learning project that predicts Autism Spectrum Disorder (ASD)
using behavioral screening data and demographic information.

**Live Demo:** [your-app.streamlit.app](#) ← replace after deploying

---

## 📌 Project Highlights

- ✅ End-to-end ML pipeline (preprocessing → training → evaluation → deployment)
- ✅ Handles class imbalance with oversampling
- ✅ Compares multiple models: Decision Tree, Random Forest, XGBoost
- ✅ Evaluates with Accuracy, ROC-AUC, Precision, Recall, F1
- ✅ Interactive Streamlit web app with 4 pages
- ✅ Modular, production-style code structure

---

## 📁 Project Structure

```
autism_project/
├── train.csv                  ← Dataset (800 records, 22 features)
├── data_preprocessing.py     ← Data cleaning & feature engineering
├── train_model.py            ← Model training, evaluation & visualization
├── run_training.py           ← Main pipeline entry point
├── app.py                    ← Streamlit web application
├── requirements.txt          ← Python dependencies
└── outputs/                  ← Generated after running training
    ├── best_model.pkl
    ├── feature_names.pkl
    └── *.png (charts)
```

---

## 🚀 How to Run

### 1. Clone and install dependencies
```bash
git clone https://github.com/your-username/autism-prediction
cd autism-prediction
pip install -r requirements.txt
```

### 2. Train the model
```bash
python run_training.py
```
This will:
- Clean and preprocess the data
- Train Decision Tree + Random Forest (+ XGBoost if installed)
- Generate evaluation charts
- Save the best model to `outputs/best_model.pkl`

### 3. Launch the web app
```bash
streamlit run app.py
```
Opens at `http://localhost:8501`

---

## 📊 Model Results

| Model | Accuracy | ROC-AUC | F1 |
|-------|----------|---------|-----|
| Decision Tree | 82.5% | 0.828 | 0.659 |
| **Random Forest** ⭐ | **83.75%** | **0.891** | 0.594 |

5-Fold CV ROC-AUC: **0.899 ± 0.023**

---

## 🗃 Dataset

- **Source:** ASD Screening Data (Kaggle)
- **Size:** 800 records, 21 features
- **Target:** `Class/ASD` (binary: 0 = No ASD, 1 = ASD)
- **Features:** 10 behavioral AQ questions + age, gender, ethnicity, medical history

---

## 🛠 Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3 | Core language |
| Pandas & NumPy | Data manipulation |
| Scikit-learn | ML models & evaluation |
| XGBoost | Gradient boosting model |
| Matplotlib & Seaborn | Data visualization |
| Streamlit | Web application |

---

## ⚠️ Disclaimer

This project is for **educational purposes only**.
It does **not** provide clinical diagnosis.
ASD diagnosis requires evaluation by qualified healthcare professionals.

---

## 👤 Author

Your Name — [LinkedIn](#) | [GitHub](#)
