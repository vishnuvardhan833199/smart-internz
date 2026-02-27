import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load Dataset
data = pd.read_csv("../dataset/flood_dataset.csv")

print("Dataset Shape:", data.shape)
print(data.info())
print(data.describe())

# Handle Missing Values
data.fillna(data.mean(), inplace=True)

# Drop unnecessary column
if "sub" in data.columns:
    data.drop("sub", axis=1, inplace=True)

# Define Features and Target
X = data.drop("flood", axis=1)
y = data["flood"]

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create Pipeline
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('model', RandomForestClassifier())
])

# Hyperparameter tuning
param_grid = {
    'model__n_estimators': [100, 200],
    'model__max_depth': [None, 10, 20]
}

grid = GridSearchCV(pipeline, param_grid, cv=5)
grid.fit(X_train, y_train)

best_model = grid.best_estimator_

# Evaluate
y_pred = best_model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Save Model
os.makedirs("../models", exist_ok=True)
joblib.dump(best_model, "../models/flood_pipeline.pkl")

print("\nModel Saved Successfully!")