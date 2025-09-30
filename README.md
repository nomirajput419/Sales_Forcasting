Sales Forecasting Project

This project demonstrates Sales Forecasting using Machine Learning. It preprocesses sales data, performs feature engineering, and trains a Random Forest Regressor to predict future sales trends.

Features

Data Preprocessing & Cleaning

Feature Engineering (Year, Month, Day, Weekend, Sales per Temperature, Promotion-Holiday, etc.)

Exploratory Data Analysis (Outlier detection for Sales & Temperature)

Data Scaling using MinMaxScaler

Model Training with Random Forest Regressor

Model Evaluation using MAE, MSE, and R² Score

Dataset

The dataset is synthetically generated with features like:

Date

Sales

Holiday

Temperature

Promotion

Installation

Clone this repository:

git clone https://github.com/nomirajput419/sales-forecasting.git

Usage

Run the script:

python sales_forecasting.py


This will:

Generate & preprocess sales data

Train the Random Forest model

Output evaluation results (MAE, MSE, R² score)

📈 Example Output
Model average kitna galat predict kar raha hai:  0.0321
Agar model mein zaida error howe to yeh hame bata de ga:  0.0019
Overall accuracy batata ha:  0.94

Tech Stack

Python

Pandas, NumPy

Matplotlib

Scikit-learn
