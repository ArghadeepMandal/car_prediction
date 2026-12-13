# Car Rental Hourly Demand Forecasting

Forecast the hourly demand for rental cars (ABC car rental, Bangalore) using calendar information only: hour of day, weekday, month, day of year and so on. Models compared: Linear Regression, Decision Tree, Random Forest and XGBoost. The final model is XGBoost.

## 1. Problem statement

## A car rental company wants to know how many cars will be rented in each hour of each day, so it can plan its fleet and avoid running out of cars at busy times or leaving cars idle at quiet times.

### Task: regression, predicting a number (demand) for every date + hour in the test set.
### Metric: RMSE (root mean squared error). Lower is better.
## 2. Dataset
### File	Description
train_E1GspfA.csv	Historical data with date, hour, demand (2018-08-18 to 2021-02-28)
test_6QvDdzb.csv	date, hour to predict (2021-03-01 to 2022-03-28, 7,650 rows)
sample_4E0BhPN.csv	Format of the submission file

### Things worth knowing about the data:

Demand is noisy, so even a good model improves only modestly on a simple "average by hour" baseline.
Demand has a clear daily pattern (hour), a weekly pattern (weekday), and a strong peak every early-to-mid November.
Hours with zero demand are not listed in the training file.
The test period is entirely after the training period.
## 3. Approach
Feature engineering from the real date: hour, dow (weekday), weekend, month, day, doy (day of year), woy (week of year). year is intentionally excluded because tree models cannot extrapolate to a year they have not seen.
Time-based validation (TimeSeriesSplit): always train on the past and validate on the next block, which matches how the test set is built.
Model comparison with RMSE: baseline (mean by hour), Linear Regression, Decision Tree, Random Forest, XGBoost.
Hyperparameter tuning with GridSearchCV using time-ordered folds.
Final model refit on all training data. Predictions are clipped at 0 because demand cannot be negative.
## 4. Results

### Mean validation RMSE using 5 time-ordered folds (lower is better):

Model	Mean RMSE
XGBoost	36.4
Random Forest (tuned with GridSearchCV)	36.95
Random Forest	37.4
Decision Tree (depth 8, min leaf 20)	38.8
Decision Tree (no limits)	49.0

In an earlier 3-fold check, a "mean demand by hour" baseline scored about 40.2 and Linear Regression about 38.9. The gain from machine learning is real but modest because hourly demand is inherently noisy.

## 5. Important fixes: what was wrong in version 1

The first version of this project had bugs that made its scores look reasonable while the model was not learning properly. They are documented here as lessons learned.

### Problem in version 1	Why it was wrong	Fix
1	LabelEncoder applied to the target demand	The model learned rank numbers instead of real demand, so predictions were on the wrong scale	Use the real demand values
2	date was label-encoded and then passed to pd.to_datetime	The integers were read as nanoseconds, so every row became 1970-01-01. year, month and day were constant and only hour was used	Build features from the actual date
3	Classification models (Logistic Regression, Decision Tree, Random Forest classifiers) with accuracy	demand has about 296 distinct values, so "classes" gave about 1% accuracy. This is a regression problem	Use regressors and RMSE
4	StratifiedKFold and random train_test_split	Shuffling puts future days into training and leaks information. Stratification also fails with rare classes	Use TimeSeriesSplit
5	predict_proba(...)[:,1]	Meaningless with hundreds of classes	Removed
6	np.object, LinearRegression(normalize=True)	Removed in current NumPy / scikit-learn	Removed
7	Grid search over a classifier with n_estimators=1, no min_samples_leaf	Tuned for the wrong metric on a poor grid	Tune a regressor on RMSE with a sensible grid

The scores in version 1 (RMSE about 36 for XGBoost and 41 for Linear Regression) were measured on an encoded target with a random split, so they are not comparable with the results above.

## 6. How to run
bash
git clone <your-repo-url>
cd <repo-name>
pip install pandas numpy scikit-learn xgboost matplotlib jupyter
jupyter notebook Car_prediction_corrected.ipynb

Keep the three CSV files in the same folder as the notebook. Running all cells prints the validation scores and writes my_submission_xgb.csv.

## 7. Repository structure
├── Car_prediction_corrected.ipynb   # final, corrected notebook
├── train_E1GspfA.csv
├── test_6QvDdzb.csv
├── sample_4E0BhPN.csv
├── my_submission_xgb.csv            # predictions for the test set
└── README.md

If you keep the original notebooks (Car_prediction_LR.ipynb, Car_prediction_xgbm.ipynb), move them to an old_version/ folder and mention that they contain the bugs listed in section 5.

## 8. Future improvements
Add a holiday / festival calendar. The November demand peak suggests events matter.
Try LightGBM (it scored slightly better than XGBoost in early tests) and ensembling.
Tune XGBoost with GridSearchCV or Optuna using time-ordered folds.
Add lag features such as demand at the same hour last week, if they can be used in the forecasting setting.
## 9. Tech stack

Python, pandas, NumPy, scikit-learn, XGBoost, Matplotlib, Jupyter Notebook.
