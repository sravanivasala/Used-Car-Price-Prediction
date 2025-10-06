from flask import Flask, request, render_template
from xgboost import XGBRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

app = Flask(__name__)

# -----------------------------
# Data Preprocessing
# -----------------------------
data = pd.read_csv("USA_cars_datasets.csv")
df = pd.DataFrame(data)
df.drop(['Unnamed: 0'], axis=1, inplace=True)

# Replace unwanted text
df.replace({'condition': r' left$'}, {'condition': ''}, regex=True, inplace=True)

# Handle missing & zero prices
median_price = df['price'].median()
df['price'] = df['price'].astype(int)
df['price'].replace(0, median_price, inplace=True)

# Convert year to datetime for analysis
df['modified_year'] = pd.to_datetime(df['year'], format='%Y', errors='coerce')

# Standardization and normalization
df['kilometer'] = 1.609 * df['mileage']
df['mileage'] = df['mileage'] / df['mileage'].max()
df['kilometer'] = df['kilometer'] / df['kilometer'].max()
df['price_mod'] = df['price'] / df['price'].max()

# Encoding categorical data
lb = LabelEncoder()
df["brand_num"] = lb.fit_transform(df["brand"])
df["model_num"] = lb.fit_transform(df["model"])
df["title_num"] = lb.fit_transform(df["title_status"])
df["color_num"] = lb.fit_transform(df["color"])
df["state_num"] = lb.fit_transform(df["state"])
df["country_num"] = lb.fit_transform(df["country"])

# Prepare final dataset
df_final = df[['price', 'brand_num', 'model_num', 'year', 'title_num', 'mileage', 'color_num', 'state_num', 'country_num']]

X = df_final.drop('price', axis=1)
y = df_final['price']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train model
model = KNeighborsRegressor(n_neighbors=6)
model.fit(X_train, y_train)

# Evaluate model (optional)
y_pred = model.predict(X_test)
print(f"Model R²: {r2_score(y_test, y_pred):.4f}")
print(f"MSE: {mean_squared_error(y_test, y_pred):.2f}")
print(f"MAE: {mean_absolute_error(y_test, y_pred):.2f}")

# -----------------------------
# Flask Routes
# -----------------------------
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get user inputs
        year = int(request.form['year'])
        showroom_price = float(request.form['showroom_price'])
        kms_driven = float(request.form['kms_driven'])
        owners = int(request.form['owners'])
        fuel = request.form['fuel']
        owner_type = request.form['owner_type']
        transmission = request.form['transmission']

        # Simple demo calculation (replace with your model input if needed)
        age = 2025 - year
        predicted_price = (showroom_price * 0.6) - (age * 0.05) - (owners * 0.02) - (kms_driven / 1000000)

        if predicted_price < 0:
            predicted_price = 0.1

        return render_template('index.html', predicted_cost=round(predicted_price, 2))

    except Exception as e:
        return render_template('index.html', predicted_cost="Error in input! Check values.")

if __name__ == "__main__":
    app.run(debug=True)
