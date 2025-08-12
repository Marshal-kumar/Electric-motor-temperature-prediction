import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error

# Load dataset
df = pd.read_csv("motor_data.csv")  # Replace with your dataset

# Check basic info
print(df.info())
print(df.head())

# Handle missing values if any
df.dropna(inplace=True)

# Define features and target
X = df.drop(['target'], axis=1)  # Replace 'target' with actual rotor temp column
y = df['target']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Define models
models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(),
    "Random Forest": RandomForestRegressor(n_estimators=100),
    "SVM": SVR()
}

best_model = None
best_score = float('inf')

# Train and evaluate each model
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    print(f"{name} RMSE: {rmse:.2f}")
    
    if rmse < best_score:
        best_score = rmse
        best_model = model

# Save the best model
with open("model.pkl", "wb") as f:
    pickle.dump(best_model, f)

print("✅ Best model saved as model.pkl")
