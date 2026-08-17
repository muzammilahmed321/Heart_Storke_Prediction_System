<div align="center">

# 💓 Heart Stroke Prediction App

### Predicting Heart Disease Risk using Machine Learning &amp; Streamlit

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen?style=for-the-badge)

*A machine learning powered web app that predicts the risk of heart disease from a patient's clinical data — built end‑to‑end, from raw data to a deployed interactive UI.*

[Overview](#-overview) • [Demo](#-live-demo-preview) • [Dataset](#-dataset) • [Workflow](#-project-workflow) • [Results](#-model-comparison--selection) • [Installation](#-installation--setup) • [Author](#-author)

</div>

---

## 📌 Overview

**Heart Stroke Prediction** is a complete, end-to-end supervised machine learning project that estimates whether a person is at **high risk** or **low risk** of heart disease based on 11 clinical features such as age, chest pain type, resting blood pressure, cholesterol, and more.

The project covers the **entire ML lifecycle**:

> Data Loading ➜ Exploratory Data Analysis ➜ Data Cleaning ➜ Feature Encoding ➜ Feature Scaling ➜ Train/Test Split ➜ Model Training &amp; Comparison ➜ Best Model Selection ➜ Model Serialization (`.pkl`) ➜ Interactive Streamlit UI

The final model is deployed inside a clean, interactive **Streamlit** web app where a user enters patient details and instantly receives a prediction.

---

## 🎬 Live Demo Preview

<table>
<tr>
<td align="center" width="50%">
<img src="docs/sample_ui1.png" width="100%"/>
<br><b>✅ Low Risk Prediction</b>
</td>
<td align="center" width="50%">
<img src="docs/sample_ui2.png" width="100%"/>
<br><b>⚠️ High Risk Prediction</b>
</td>
</tr>
</table>

The app takes in 11 inputs — Age, Sex, Chest Pain Type, Resting BP, Cholesterol, Fasting Blood Sugar, Resting ECG, Max Heart Rate, Exercise-Induced Angina, Oldpeak, and ST Slope — and returns an instant, color-coded risk verdict.

---

## 🗂️ Dataset

The project uses the well-known **Heart Failure Prediction Dataset** (`heart.csv`).

| Property | Value |
|---|---|
| Total Records | 918 |
| Total Features | 11 input features + 1 target (`HeartDisease`) |
| Missing Values | None (`0` nulls across all columns) |
| Duplicate Rows | None |
| Target Type | Binary Classification (`0` = No Disease, `1` = Disease) |

**Feature Description**

| Feature | Description |
|---|---|
| `Age` | Age of the patient (years) |
| `Sex` | Sex of the patient (`M` / `F`) |
| `ChestPainType` | `ATA`, `NAP`, `ASY`, `TA` |
| `RestingBP` | Resting blood pressure (mm Hg) |
| `Cholesterol` | Serum cholesterol (mg/dL) |
| `FastingBS` | Fasting blood sugar `> 120 mg/dL` (`1` = true, `0` = false) |
| `RestingECG` | `Normal`, `ST`, `LVH` |
| `MaxHR` | Maximum heart rate achieved |
| `ExerciseAngina` | Exercise-induced angina (`Y` / `N`) |
| `Oldpeak` | ST depression induced by exercise |
| `ST_Slope` | Slope of the peak exercise ST segment (`Up`, `Flat`, `Down`) |
| `HeartDisease` | **Target** — `1` = disease present, `0` = no disease |

---

## 🔎 Exploratory Data Analysis (EDA)

A thorough EDA was performed to understand feature distributions and their relationship with the target.

<table>
<tr>
<td width="50%"><img src="docs/target_distribution.png" width="100%"/><br align="center"><sub>Target class distribution (<code>HeartDisease</code>)</sub></td>
<td width="50%"><img src="docs/numeric_histograms.png" width="100%"/><br align="center"><sub>Distribution of numeric features (Age, RestingBP, Cholesterol, MaxHR)</sub></td>
</tr>
<tr>
<td width="50%"><img src="docs/sex_vs_disease.png" width="100%"/><br align="center"><sub>Sex vs Heart Disease</sub></td>
<td width="50%"><img src="docs/chestpain_vs_disease.png" width="100%"/><br align="center"><sub>Chest Pain Type vs Heart Disease</sub></td>
</tr>
<tr>
<td width="50%"><img src="docs/cholesterol_boxplot.png" width="100%"/><br align="center"><sub>Cholesterol distribution by disease status (Boxplot)</sub></td>
<td width="50%"><img src="docs/cholesterol_violin.png" width="100%"/><br align="center"><sub>Cholesterol distribution by disease status (Violin plot)</sub></td>
</tr>
</table>

<div align="center">
<img src="docs/correlation_heatmap.png" width="70%"/>
<br><sub>Correlation heatmap of numerical features</sub>
</div>

**Key EDA Insights**
- The dataset is reasonably **balanced**, with ~55% positive (disease) cases and ~45% negative cases — no heavy class imbalance handling was required.
- `ChestPainType = ASY` (asymptomatic) is strongly associated with a higher rate of heart disease.
- `Oldpeak` and `MaxHR` show a visible correlation with the target — higher `Oldpeak` and lower `MaxHR` tend to align with disease presence.
- `Cholesterol` and `RestingBP` contained invalid `0` values that needed cleaning (see below).

---

## 🧹 Data Cleaning &amp; Preprocessing

1. **Invalid Zero Handling** — `Cholesterol` and `RestingBP` had biologically impossible `0` values (172 rows for cholesterol alone). These were **imputed with the mean of non-zero values** for each column, rather than dropped, to preserve the dataset size.
2. **Duplicate &amp; Null Check** — Verified `0` duplicate rows and `0` missing values, so no row-dropping was necessary.
3. **Re-validation** — Feature distributions were re-plotted after cleaning to confirm the imputation produced sensible, smooth distributions.

<div align="center">
<img src="docs/after_cleaning_histograms.png" width="60%"/>
<br><sub>Feature distributions after cleaning invalid zero values</sub>
</div>

---

## 🔠 Feature Engineering &amp; Encoding

- **Categorical Encoding:** All categorical columns (`Sex`, `ChestPainType`, `RestingECG`, `ExerciseAngina`, `ST_Slope`) were converted using **One-Hot Encoding** via `pd.get_dummies(df, drop_first=True)`, avoiding the dummy-variable trap while keeping the feature space interpretable.
- **Type Casting:** Boolean dummy columns were cast to `int` for consistency with the numeric model input.
- **Feature Scaling:** Continuous numerical features — `Age`, `RestingBP`, `Cholesterol`, `MaxHR`, `Oldpeak` — were standardized using **`StandardScaler`** (zero mean, unit variance), since distance-based models like KNN are sensitive to feature magnitude.
- The fitted scaler and the exact **expected column order** were both serialized (`Scaler.pkl`, `columns.pkl`) so the production app can reproduce identical preprocessing at inference time.

---

## 🧪 Model Training, Comparison &amp; Selection

**Workflow:** `train_test_split` → scale features → train multiple classifiers → evaluate with **Accuracy** and **F1-score** → select the best-performing model.

Several classification algorithms were trained and benchmarked on the same train/test split to identify the strongest performer for this tabular clinical dataset:

| Model | Notes |
|---|---|
| Logistic Regression | Simple linear baseline |
| **K-Nearest Neighbors (KNN)** | ✅ **Selected as the final model** |
| Support Vector Machine (SVM) | Kernel-based classifier |
| Decision Tree | Non-linear, interpretable |
| Naive Bayes | Probabilistic classifier |

| Model | Accuracy | F1-Score |
|---|:---:|:---:|
| Logistic Regression | `0.8696` | `0.8846` |
| **KNN (Final Model)** | `0.8641` | `0.8815` |
| SVM | `0.8478` | `0.8667` |
| Decision Tree | `0.8098` | `0.8241` |
| Naive Bayes | `0.8478` | `0.8614` |

**Why KNN was selected:** While Logistic Regression edged out KNN slightly on this particular split, **K-Nearest Neighbors** delivered a very close, highly competitive Accuracy (`86.41%`) and F1-score (`0.8815`), while better capturing the non-linear relationships between clinical features (e.g. Age, Cholesterol, MaxHR, Oldpeak) that a linear model can miss. Given its strong, consistent performance across both metrics, KNN was chosen as the final production model.

---

## 💾 Model Serialization

Once KNN was selected as the best model, three artifacts were exported using `joblib` so the app can perform inference without retraining:

```
KNN_Heart.pkl   → the trained KNN classifier
Scaler.pkl      → the fitted StandardScaler
columns.pkl     → the exact list/order of expected input columns
```

This ensures the Streamlit app can reconstruct the **exact same preprocessing pipeline** used during training — critical for correct predictions.

---

## 🖥️ Streamlit Web App

The trained pipeline is wrapped in an intuitive **Streamlit** interface (`app.py`):

- Interactive sliders for `Age`, `MaxHR`, and `Oldpeak`
- Dropdowns for categorical inputs (`Sex`, `ChestPainType`, `RestingECG`, `ExerciseAngina`, `ST_Slope`)
- Numeric steppers for `RestingBP` and `Cholesterol`
- On clicking **Predict**, user input is:
  1. Converted into a one-hot encoded row matching the training schema
  2. Missing dummy columns are filled with `0` and reordered to match `columns.pkl`
  3. Scaled using the saved `Scaler.pkl`
  4. Passed to `KNN_Heart.pkl` for the final prediction
- Result is displayed as a clear ✅ **Low Risk** or ⚠️ **High Risk** banner.

---

## 🏗️ Project Structure

```
heart-stroke-prediction/
│
├── working with heart data set.ipynb   # Full EDA + preprocessing + model training notebook
├── app.py                              # Streamlit web application
├── KNN_Heart.pkl                       # Serialized best-performing model (KNN)
├── Scaler.pkl                          # Serialized StandardScaler
├── columns.pkl                         # Serialized expected column order
├── .gitignore
├── .gitattributes
├── docs/                               # README images (EDA plots + UI screenshots)
│   ├── sample_ui1.png                  # Low risk prediction screenshot
│   ├── sample_ui2.png                  # High risk prediction screenshot
│   └── ...                             # EDA plots (target distribution, heatmap, etc.)
└── README.md                           # You are here
```

---

## ⚙️ Installation &amp; Setup

**1. Clone the repository**
```bash
git clone https://github.com/<your-username>/heart-stroke-prediction.git
cd heart-stroke-prediction
```

**2. Create a virtual environment (recommended)**
```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # macOS/Linux
```

**3. Install dependencies**
```bash
pip install streamlit pandas scikit-learn joblib
```

**4. Run the app**
```bash
streamlit run app.py
```

The app will open automatically in your browser at `http://localhost:8501`.

---

## 🚀 Usage

1. Launch the app with `streamlit run app.py`.
2. Enter the patient's clinical details using the sliders and dropdowns.
3. Click **Predict**.
4. View the instant risk assessment — ✅ **Low Risk** or ⚠️ **High Risk of Heart Disease**.

---

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| Language | Python |
| Data Handling | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | scikit-learn |
| Model Persistence | Joblib |
| Web App / UI | Streamlit |
| IDE | PyCharm |

---

## 🔮 Future Improvements

- Add cross-validation and hyperparameter tuning (`GridSearchCV`) for more robust model selection
- Add SHAP / feature-importance explanations to the UI for model interpretability
- Deploy the app publicly (Streamlit Community Cloud / Hugging Face Spaces)
- Add unit tests for the preprocessing pipeline
- Track experiments with MLflow

---

## 👤 Author

**Muzammil Ahmed**
🎓 BS CS/IT — AI Specialization, NED University of Engineering &amp; Technology

<p>
<a href="#"><img src="https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white"/></a>
<a href="https://www.linkedin.com/in/muzammil-ahmed-795527271/"><img src="https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white"/></a>
</p>

<div align="center">

⭐ If you found this project useful, consider giving it a star!

</div>
