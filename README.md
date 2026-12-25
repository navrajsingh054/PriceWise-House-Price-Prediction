# PriceWise – House Price Prediction

## Week 1 – Machine Learning Internship

### Project Overview

This project explores the California Housing dataset and uses Linear Regression to predict median house values.

### Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Google Colab

### Dataset

The California Housing dataset contains 20,640 records and eight input features, including median income, house age, average rooms, population and geographical location.

### Methodology

- Explored the dataset using descriptive statistics.
- Visualized house price distribution and feature relationships.
- Split the dataset into 80% training and 20% testing data.
- Created an average-price baseline model.
- Trained and evaluated a Linear Regression model.
- Visualized actual versus predicted house prices.

### Model Performance

| Metric | Result (approximate) |
|---|---|
| Baseline MAE | $91,000 |
| Linear Regression MAE | $53,000 |
| Error reduction | 41.15% |
| RMSE | $74,600 |
| R² | 0.576 |

MAE represents the average absolute difference between actual and predicted house prices. An MAE of approximately $53,000 means that the model's predictions are off by about $53,000 on average.

### Dataset Limitations

House values are capped at approximately $500,000. The dataset also represents historical, aggregated housing information rather than current individual property listings.

### Conclusion

Linear Regression provides a useful first approach to house price prediction and improves upon the simple average-price baseline.

### Future Improvements

Explore more advanced regression models, improve feature selection and investigate methods to reduce prediction errors.



## Week 2 – Better Models and Avoiding Overfitting

### Objective

The objective of Week 2 was to improve the house price prediction model developed in Week 1 by exploring tree-based models, cross-validation and feature engineering.

### Models Explored

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- Histogram Gradient Boosting Regressor

### Understanding Overfitting

Overfitting occurs when a model learns the training data too closely but fails to generalize effectively to unseen data.

I experimented with Decision Tree depths of 3, 5, 10 and 20. The training and validation MAE plot helped me identify how increasing model complexity can create a larger gap between training and validation errors.

### Cross-Validation

I used 5-fold cross-validation on the training dataset to compare model performance. The model with the lowest average validation MAE was preferred.

### Feature Engineering

A new feature called BedroomRatio was created by dividing average bedrooms by average rooms. Its effectiveness was evaluated using cross-validation.

### Results

| Metric | Result |
|---|---|
| Best Decision Tree depth | 10 |
| Linear Regression CV MAE | 0.5291 |
| Decision Tree CV MAE | 0.4336 |
| Random Forest CV MAE | 0.3486 |
| Gradient Boosting CV MAE | 0.3167 |
| Final selected model | Gradient Boosting |
| Week 1 Test MAE | 0.5332 |
| Week 2 Test MAE | 0.3096 |
| Percentage error reduction | 41.94% |
| Most important feature | MedInc |

### Feature Importance

Random Forest feature importance was visualized using a horizontal bar chart to understand which housing characteristics contributed most to the predictions.

### Model Deployment Preparation

The final trained model was saved as `price_model.joblib` and tested in a fresh notebook to verify that it could make predictions without retraining.

### Conclusion

Week 2 helped me understand model complexity, overfitting, cross-validation, feature engineering and model persistence. The selected model will be used to develop the house price prediction web application in Week 3.

## Week 3 – House Price Prediction Web App

### Objective

The objective of Week 3 was to convert the trained
machine learning model into an interactive web
application using Streamlit.

### Features

- Interactive housing input fields
- Real-time house price estimation
- Input ranges based on training data
- Automatic feature engineering
- House price distribution visualization
- Input validation and error handling
- Compare Two Houses mode

### Technologies Used

- Python
- Streamlit
- Pandas
- Matplotlib
- Scikit-learn
- Joblib

### How to Run

pip install -r requirements.txt

streamlit run app.py

### Testing Results

| Test Case | Predicted Price | Status |
|---|---|---|
| Notebook test row | $58,812.23 | Passed |
| Low income | $117,153.71 | Passed |
| High income | $516,371.17 | Passed |
| Old housing | $258,227.02 | Passed |
| Extreme occupancy | $387,266.88 | Passed |
| Invalid bedrooms | No prediction | Passed |
| Missing model file | Error message displayed | Passed |

### Limitations

The model uses historical California housing data.
Extreme feature values may produce less reliable
estimates. The dataset also contains house values
capped at approximately $500,000.

### Conclusion

Week 3 demonstrates how a trained machine learning
model can be integrated into a user-friendly web
application for interactive predictions.

## Week 4 – Capstone: What-If Explorer and Final Polish

### Project Overview

PriceWise is an end-to-end machine learning project that predicts historical median house values using the California Housing dataset. The project combines data exploration, model training, evaluation, feature engineering and interactive prediction through a Streamlit application.

### Model Development

| Model | 5-Fold CV MAE |
|---|---:|
| Linear Regression | 0.5291 |
| Decision Tree | 0.4336 |
| Random Forest | 0.3486 |

The final model was selected based on cross-validation performance, with its predictive accuracy evaluated using the held-out test dataset.

### Final Application Features

- Interactive housing price prediction
- Input validation and missing-file handling
- Automatic feature engineering
- House price distribution visualization
- Side-by-side housing comparison
- What-If Explorer with 30 feature values
- California housing location map with 2,000 records
- Feature importance and model interpretation
- Sidebar-based input controls

### What-If Analysis

The What-If Explorer examines how the trained model responds when one feature changes while the other input features remain constant.

All valid combinations are predicted in a single batch for efficiency. The current feature value is marked on the chart for comparison.

### Geographic Visualization

An interactive map displays 2,000 randomly sampled census block groups from the California Housing dataset using latitude and longitude coordinates.

### Installation and Usage

1. Download or clone the project repository.
2. Create a Python virtual environment.
3. Install dependencies using `pip install -r requirements.txt`.
4. Run `streamlit run app.py`.
5. Open the application in your browser.

### Limitations

- The dataset contains historical information from the 1990 California census.
- Predictions represent neighborhood median house values rather than individual properties.
- House values in the source dataset are capped at approximately $500,000.
- Extreme input combinations may produce unreliable estimates.
- Feature importance and What-If analysis do not establish causal relationships.

### Conclusion

This four-week capstone project helped me understand the complete machine learning workflow, from exploring raw data and training regression models to evaluating performance, developing an interactive application and explaining model behavior.
