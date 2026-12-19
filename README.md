# City Hotel (H2) Booking Demand — End-to-End Machine Learning System

**Course:** CSE382 — Introduction to Machine Learning  
**Dataset:** Hotel Booking Demand — City Hotel (`H2.csv`, 79,330 bookings, 31 source variables; Resort Hotel `H1.csv` is excluded)  
**GitHub Repository:** `<your-github-repo-url>`  
**Submitted Commit SHA:** `<paste-final-commit-sha>`


---

## 1. Project Overview & Selected Models

| Task | Target / Objective | Selected Model | Held-Out / Final Performance |
|---|---|---|---|
| **Regression** | Predict `ADR` (€) at booking time | Weighted Ensemble (`0.30 XGB + 0.50 LGBM + 0.20 CatBoost`) | Test **R² = 0.8873**, MAE = €7.55, RMSE = €13.16 |
| **Classification** | Predict `IsCanceled` at booking creation | Tuned `XGBoost` (tied with `LightGBM`) | Test **F1 = 0.6673**, ROC-AUC = 0.8555 (LGBM: 0.8566) |
| **Clustering** | Unsupervised customer segmentation | Tuned `K-Means (k=4)`, `GMM (k=4, 5)`, `Agglomerative (k=4, 5)`, `DBSCAN (eps=0.15, ms=38)` | Silhouette **0.4380–0.4385**, DB **0.76–0.86** (4 clean segments) |

---

## 2. Repository Structure

```text
ML-Hotel-Reservation/
├── app.py                              # End-to-end Streamlit Web Application (GUI)
├── README.md                           # Setup, run commands, and sample inputs
├── requirements.txt                    # Python dependencies
├── data/                               # H2.csv and cleaned datasets
├── notebooks/                          # Exploratory & modeling notebooks
├── src/
│   ├── data/                           # regression_data.py
│   ├── features/                       # classification_features.py, clustering_features.py, regression_features.py
│   ├── preprocessing/                  # classification_preprocessing.py, clustering_preprocess.py, regression_preprocessing.py
│   ├── regression/                     # models.py, ensemble.py, train.py
│   ├── clustering/                     # train.py (K-Means, GMM, Agglomerative + 10-NN, DBSCAN + 10-NN)
│   ├── tuning/                         # classification_tuning.py, clustering_tuning.py, regression_tuning.py
│   ├── evaluation/                     # classification_evaluation.py, clustering_eval.py, regression_evaluation.py
│   └── inference/                      # classification_inference.py, clustering_inference.py, regression_inference.py
├── artifacts/                          # Local trained .joblib pipelines (excluded from Git/ZIP per course rules)
└── outputs/                            # Evaluation CSVs, tuning JSONs, and confusion matrices
```

---

## 3. Environment Setup

```powershell
# 1. Create and activate the virtual environment (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install all dependencies
pip install -r requirements.txt
pip install streamlit
```

---

## 4. Regenerating Trained Artifacts & Evaluation Outputs Locally

> **Note:** Per project submission rules, trained `.joblib` artifacts in `artifacts/` are excluded from Git and the submission ZIP. Run the commands below once to generate all required local artifacts before launching the GUI:

```powershell
# --- Task A: ADR Regression ---
python -m src.regression.train --artifacts-dir artifacts/regression

# --- Task B: Cancellation Classification ---
python -m src.tuning.classification_tuning
python -m src.evaluation.classification_evaluation

# --- Task C: Unsupervised Clustering (K-Means, GMM, Agglomerative, DBSCAN) ---
python -m src.clustering.train
python -m src.tuning.clustering_tuning
python -m src.evaluation.clustering_eval
```

---

## 5. How to Run the Web Application (GUI)

The Streamlit GUI loads the saved `.joblib` pipelines directly from `artifacts/` (it **never retrains** on startup):

```powershell
streamlit run app.py
```

1. If prompted for an email on first launch, press **`Enter`** to skip.
2. Open your browser at **`http://localhost:8501`**.
3. Use the left sidebar to switch between:
   - **📊 Dataset, EDA & Gaussian** (dataset stats, ADR/cancellation plots, Yeo-Johnson Gaussian before/after)
   - **💰 ADR Prediction (Regression)** (live prediction + scatter/residual plots + model comparisons + tuning JSON)
   - **❌ Cancellation (Classification)** (live prediction + probability scatter + confusion matrices + tuning JSON)
   - **🧩 Customer Segments (Clustering)** (live segment prediction + cluster meanings + 2D PCA scatter plots + comparisons)
   - **🏆 Models, How They Work & Artifacts** (model explanations + local artifact verification)

---

## 6. Sample Inputs (Original `H2.csv` Format) for Each Task

Every form in the GUI accepts **original `H2.csv` booking fields**; each task's saved pipeline automatically removes leakage columns and performs all feature engineering and preprocessing.

### Sample 1 — Regression (`ADR` Prediction)
*Use these values in **💰 ADR Prediction (Regression)** (all original H2 fields except target `ADR`):*

| Field | Sample Value | Field | Sample Value | Field | Sample Value |
|---|---|---|---|---|---|
| `LeadTime` | `60` | `Country` | `FRA` | `Agent` | `9` |
| `ArrivalDateYear` | `2017` | `MarketSegment` | `Online TA` | `Company` | *(blank)* |
| `ArrivalDateMonth` | `July` | `DistributionChannel` | `TA/TO` | `DaysInWaitingList` | `0` |
| `ArrivalDateWeekNumber` | `28` | `IsRepeatedGuest` | `0` | `CustomerType` | `Transient` |
| `ArrivalDateDayOfMonth` | `15` | `PreviousCancellations` | `0` | `RequiredCarParkingSpaces` | `0` |
| `StaysInWeekendNights` | `1` | `PreviousBookingsNotCanceled` | `0` | `TotalOfSpecialRequests` | `1` |
| `StaysInWeekNights` | `2` | `ReservedRoomType` | `D` | `ReservationStatus` | `Check-Out` |
| `Adults` | `2` | `AssignedRoomType` | `D` | `ReservationStatusDate` | `2017-07-18` |
| `Children` | `1` | `BookingChanges` | `0` | `IsCanceled` | `0` |
| `Babies` | `0` | `DepositType` | `No Deposit` | | |
| `Meal` | `BB` | | | | |

**CLI test:**
```powershell
python -c "import pandas as pd; from src.inference.regression_inference import load_adr_model, predict_adr; m = load_adr_model('artifacts/regression/all_adr_models.joblib', 'weighted_blend'); df = pd.read_csv('data/H2_cleaned_no_duplicates.csv').head(3); print(predict_adr(df, m)[['ADR', 'PredictedADR']])"
```

---

### Sample 2 — Classification (`IsCanceled` Prediction)
*Use these values in **❌ Cancellation (Classification)** (all original H2 fields except target `IsCanceled`):*

| Field | Sample Value (High Cancel Risk) | Sample Value (Low Cancel Risk) |
|---|---|---|
| `LeadTime` | `180` | `10` |
| `ArrivalDateYear` | `2017` | `2017` |
| `ArrivalDateMonth` | `August` | `February` |
| `ArrivalDateWeekNumber` | `32` | `7` |
| `ArrivalDateDayOfMonth` | `12` | `14` |
| `StaysInWeekendNights` | `2` | `0` |
| `StaysInWeekNights` | `3` | `2` |
| `Adults` / `Children` / `Babies` | `2` / `0` / `0` | `1` / `0` / `0` |
| `Meal` | `BB` | `BB` |
| `Country` | `PRT` | `DEU` |
| `MarketSegment` | `Online TA` | `Direct` |
| `DistributionChannel` | `TA/TO` | `Direct` |
| `IsRepeatedGuest` | `0` | `1` |
| `PreviousCancellations` | `1` | `0` |
| `PreviousBookingsNotCanceled` | `0` | `3` |
| `ReservedRoomType` | `A` | `A` |
| `DepositType` | `Non Refund` | `No Deposit` |
| `Agent` / `Company` | `9` / *(blank)* | *(blank)* / *(blank)* |
| `DaysInWaitingList` | `0` | `0` |
| `CustomerType` | `Transient` | `Transient` |
| `ADR` | `140.0` | `85.0` |

**CLI test:**
```powershell
python -m src.inference.classification_inference
```

---

### Sample 3 — Clustering (Customer Segment Prediction)
*Use these values in **🧩 Customer Segments (Clustering)** (original H2 fields; pipeline computes `TotalNights`, `TotalGuests`, `Season`, `HasCompany`, and maps rare countries to `Other` automatically):*

| Field | Solo / Business Traveler | Early-Bird Leisure Couple | High-Spend Family (3–4 Guests) |
|---|---|---|---|
| `LeadTime` | `15` | `120` | `95` |
| `ArrivalDateMonth` | `November` | `July` | `August` |
| `StaysInWeekendNights` | `0` | `2` | `1` |
| `StaysInWeekNights` | `2` | `3` | `3` |
| `Adults` / `Children` / `Babies` | `1` / `0` / `0` | `2` / `0` / `0` | `2` / `2` / `0` |
| `Meal` | `BB` | `BB` | `HB` |
| `Country` | `PRT` | `FRA` | `GBR` |
| `DistributionChannel` | `Corporate` | `TA/TO` | `TA/TO` |
| `ReservedRoomType` | `A` | `A` | `F` |
| `IsRepeatedGuest` | `1` | `0` | `0` |
| `Company` | `40` | *(blank)* | *(blank)* |
| `TotalOfSpecialRequests` | `0` | `1` | `2` |
| `ADR` | `90.0` | `105.0` | `185.0` |

**CLI test:**
```powershell
python -m src.inference.clustering_inference
```