
import pandas as pd
import pymysql
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

# Connect to MySQL
password = input("Enter your MySQL password: ")

connection = pymysql.connect(
    host="localhost",
    user="root",
    password=password,
    database="industrial_pm",
    port=3306
)

# Read training data from MySQL
df = pd.read_sql(
    "SELECT product_type_id, humidity, temperature, age, quantity, mttf "
    "FROM Training_Data",
    connection
)
connection.close()

print("Training records loaded:", len(df))

# Prepare input features and target
X = df[["product_type_id", "humidity", "temperature", "age", "quantity"]]
y = df["mttf"]

# Convert product type into a categorical feature
X = X.copy()
X["product_type_id"] = X["product_type_id"].astype(str)

preprocessor = ColumnTransformer(
    transformers=[
        ("product_type", OneHotEncoder(handle_unknown="ignore"),
         ["product_type_id"])
    ],
    remainder="passthrough"
)

model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ))
])

# Evaluate on a held-out portion of the training data
X_train, X_valid, y_train, y_valid = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model.fit(X_train, y_train)
predictions = model.predict(X_valid)

print("\nModel evaluation")
print("Mean Absolute Error:", round(mean_absolute_error(y_valid, predictions), 2))
print("R² score:", round(r2_score(y_valid, predictions), 4))

# Retrain on all available training records
model.fit(X, y)

# Save the trained model in the project folder
project_root = Path(__file__).resolve().parent.parent
model_path = project_root / "mttf_model.joblib"
joblib.dump(model, model_path)

print("\nModel saved to:", model_path)
print("MTTF model training completed!")
