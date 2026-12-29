# lithium-battery-remaining-usable-life-prediction-and-error-analysis
Predicting Lithium-Ion Battery Remaining Useful Life (RUL) using a hyperparameter-tuned Random Forest Regressor, with IQR residual outlier analysis and battery-cycle switchover diagnostics
# Lithium-Ion Battery RUL Prediction

Predicting the **Remaining Useful Life (RUL)** of Lithium-Ion batteries from operational sensor data using a hyperparameter-tuned **Random Forest Regressor**, with residual diagnostics, feature importance ranking, and IQR-based outlier analysis.

## Overview
- **Model:** `RandomForestRegressor` with 5-fold cross-validation (`GridSearchCV`, 324 parameter combinations)
- **Features:** `cycle`, `voltage`, `temperature`, `capacity`, `soh` (State of Health)
- **Target:** `rul` (Remaining Useful Life, in cycles)
- **Train/Test Split:** 80% / 20% (`random_state=42`)

## Results
| Metric | Score |
| :--- | :--- |
| **Best CV R²** | **0.9761** |
| **Test R²** | **0.9857** |
| **MAE** | **2.88** cycles |
| **MSE** | **25.50** |
| **RMSE** | **5.05** cycles |

*(Full precision: CV R² = `0.97609`, Test R² = `0.98573`, MAE = `2.8765`, MSE = `25.5014`, RMSE = `5.0499`)*

> The model explains **98.57%** of the variance in battery RUL on unseen test data with an average error of under **3 cycles**.

## Feature Importances
| Feature | Importance | Share |
| :--- | :--- | :--- |
| **`voltage`** | `0.412370` | **41.2%** |
| **`capacity`** | `0.229969` | **23.0%** |
| **`temperature`** | `0.154884` | **15.5%** |
| **`soh`** | `0.114493` | **11.4%** |
| **`cycle`** | `0.088284` | **8.8%** |

- **`voltage`** is the dominant predictor at **41.2%** importance.
- **`capacity`** and **`soh`** are physically correlated and together account for **34.4%** of the model's predictive power.

## Error Analysis & Outlier Diagnostics (1.5×IQR)
- **Residual Distribution:** Tightly centered around **0**, with the vast majority of predictions falling within **−5 to +5 cycles** (showing an unbiased overall fit).
- **Extreme Outliers Identified:** Using the 1.5×IQR rule flagged **19 outlier rows**, including two extreme residuals near **+40 cycles**:
  - **Row `820`:** Actual RUL `46`, Predicted `4.12`, Residual **`+41.88`** — sits directly next to **Row `819`** (Actual RUL `0`, Predicted `10.62`, Residual `-10.62`), pointing to a **battery-cycle switchover boundary** where one battery reaches end-of-life and the next begins without a `battery_id` feature.
  - **Row `168`:** Actual RUL `154`, Predicted `113.71`, Residual **`+40.29`** — a similar boundary or edge-case reading.
- **Other notable IQR outliers:** Row `988` (Actual `23`, Predicted `37.62`, Residual `-14.62`), Row `542` (Actual `80`, Predicted `93.35`, Residual `-13.35`), and Row `538` (Actual `84`, Predicted `97.07`, Residual `-13.07`).

## Visualizations
- **Predicted RUL vs. Residual** — confirms residuals stay tightly clustered around zero except for the two +40 cycle boundary outliers.
- **Actual vs. Predicted RUL** — points hug the ideal `y = x` reference line from 0 to 160 cycles.
- **Residual Distribution** — sharp, zero-centered histogram highlighting the isolated +40 cycle tail.
- **Feature Importances** — horizontal bar chart ranking the 5 battery parameters.

*(Tip: Save your plots into an `images/` folder and embed them here with `![Feature Importances](images/feature_importance.png)`.)*

## How to Run
```bash
pip install pandas scikit-learn matplotlib
python battery_rul_rf.py
