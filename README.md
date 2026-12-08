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
