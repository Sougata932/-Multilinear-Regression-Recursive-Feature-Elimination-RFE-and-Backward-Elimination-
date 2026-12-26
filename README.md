# House Price Prediction using Multiple Linear Regression

## 1. Problem statement

The aim of this project is to predict the price of a house from its features, such as area, bathrooms, stories, parking and amenities. Price is a continuous value, so this is a regression problem.

## 2. Dataset

`Housing.csv` has 545 rows and 13 columns, with no missing values or duplicate rows.

| Type | Columns |
|---|---|
| Target | `price` |
| Numeric | `area`, `bedrooms`, `bathrooms`, `stories`, `parking` |
| Yes/No | `mainroad`, `guestroom`, `basement`, `hotwaterheating`, `airconditioning`, `prefarea` |
| Three categories | `furnishingstatus` (furnished, semi-furnished, unfurnished) |

The saved outputs were produced with a public copy of the dataset from [this GitHub repository](https://github.com/AsangCode/HousingPricePredictionMLOps), after removing its `id` column and repeated rows.

## 3. What I have done

1. **Imported the libraries:** pandas, NumPy, Matplotlib, Seaborn, scikit-learn and statsmodels.
2. **Loaded and inspected the data:** checked its shape, data types, summary statistics, missing values and duplicates.
3. **Explored the data:** plotted the price distribution, numeric features against price, categorical features against price and a correlation heatmap.
4. **Prepared the data:** split it into 436 training rows and 109 test rows (80/20). Numeric columns were standardized and categorical columns were one-hot encoded, giving 13 input features.
5. **Selected features:**
   - Recursive Feature Elimination (RFE) kept 10 features.
   - Backward Elimination removed `bedrooms`, semi-furnished status and `guestroom`, one at a time, because their p-values were above 0.05.
   - Variance Inflation Factor (VIF) analysis found no multicollinearity problem. The highest VIF was about 1.33, so nothing more was removed.
6. **Built the final model:** an Ordinary Least Squares (OLS) model with the remaining 10 features.
7. **Analysed the residuals** on the training data.
8. **Predicted and evaluated** prices on the test data.
9. **Wrote the model as an equation** and examined its coefficients.
10. **Created a price calculator** that accepts house details in plain form and returns an estimated price.

## 4. What I have added extra

These are additions beyond the original lesson workflow.

| Addition | Why it helps |
|---|---|
| Preprocessing fitted only on training data, using one reusable transformer | Prevents test data leaking into training, and treats new inputs the same way |
| `StandardScaler` instead of Min-Max scaling | Numeric coefficients show the price change for a one standard deviation increase |
| Backward Elimination written as code | The lesson describes it, and here each removal and its p-value are recorded |
| Automated VIF check and pruning (threshold 10) | Checks for multicollinearity in a repeatable way |
| Outlier scan using the IQR rule | Flags unusual values without deleting them |
| Log-price model comparison | Tests whether transforming the skewed price improves predictions |
| Cook's distance | Finds rows with a strong influence on the model (36 rows were above the 4/n threshold) |
| 95% prediction intervals | Shows the uncertainty around each estimate |
| MAE and RMSE in addition to R² | Shows the size of the error in price units |
| Google Colab upload step | Lets `Housing.csv` be uploaded when the notebook is run in Colab |

## 5. Results

### Model performance

| Measure | Value |
|---|---|
| Training R² | 0.682 |
| Training adjusted R² | 0.675 |
| Test R² | 0.648 |
| Test MAE | 981,869 |
| Test RMSE | 1,333,823 |

The log-price model gave a test R² of 0.646, MAE of 995,063 and RMSE of 1,338,047. It was slightly worse, so the raw-price model was kept.

### Final model coefficients

| Term | Coefficient |
|---|---|
| Intercept | 3,889,532 |
| Air conditioning | +813,999 |
| Hot water heating | +681,067 |
| Preferred area | +649,647 |
| Area (per standard deviation) | +537,339 |
| Bathrooms (per standard deviation) | +534,911 |
| Basement | +481,924 |
| Stories (per standard deviation) | +381,461 |
| Main road | +365,447 |
| Unfurnished (compared with furnished) | −335,555 |
| Parking (per standard deviation) | +192,335 |

Yes/No features and numeric features are on different scales, so their coefficients should not be ranked directly against each other.

### Sample predictions

| Profile | Description | Estimated price |
|---|---|---|
| A | 4,000 area, 1 bathroom, 1 story, unfurnished, main road only | 3,061,994 |
| B | 4,000 area, 2 bathrooms, 2 stories, furnished, with air conditioning, basement, preferred area and main road | 6,909,949 |

## 6. Conclusion

The final model explains about **65% of the variation in house prices on unseen data**. The training score (0.682) and test score (0.648) are close, which suggests there is no serious overfitting, although this comes from a single train-test split.

Area, bathrooms, air conditioning, preferred location and the other selected features are all associated with price. All except unfurnished status are associated with a higher price. These are associations, and they do not prove that adding a feature will raise a house's value by that amount.

The average test error is about 980,000, roughly 21% of the average house price. The model is therefore suitable for learning and rough estimates, but not for exact valuation.

## 7. Limitations and future scope

- Exact location, property age, condition and market timing are not in the dataset.
- Cross-validation would give a more reliable performance estimate.
- Regularized models (Ridge, Lasso) and tree-based models (Random Forest, Gradient Boosting) could be compared.
- Influential rows should be investigated.

## 8. How to run

1. Open [Google Colab](https://colab.research.google.com) and choose **File → Upload notebook**.
2. Upload `Housing_Price_Prediction_RFE_Backward_Elimination.ipynb`.
3. Choose **Runtime → Run all**.
4. Upload `Housing.csv` when asked.
