
import pymysql
import pandas as pd
import joblib
from pathlib import Path
from datetime import datetime

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "mttf_model.joblib"

# Check that the trained model exists
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}\n"
        "Run python\\train_predict.py first."
    )

# Load the saved model
model = joblib.load(MODEL_PATH)
print("Trained MTTF model loaded.")

# Connect to MySQL
password = input("Enter your MySQL password: ")

connection = pymysql.connect(
    host="localhost",
    user="root",
    password=password,
    database="industrial_pm",
    port=3306,
    cursorclass=pymysql.cursors.DictCursor,
    autocommit=False
)

try:
    with connection.cursor() as cursor:

        # Get the testing records
        cursor.execute("""
            SELECT testing_id, product_type_id,
                   humidity, temperature, age, quantity
            FROM Testing_Data
            ORDER BY testing_id
        """)
        records = cursor.fetchall()

        if not records:
            raise ValueError("Testing_Data contains no records.")

        test_df = pd.DataFrame(records)

        # Prepare features in the same format as training
        X_test = test_df[
            ["product_type_id", "humidity", "temperature",
             "age", "quantity"]
        ].copy()

        X_test["product_type_id"] = (
            X_test["product_type_id"].astype(str)
        )

        # Generate predictions
        predictions = model.predict(X_test)

        # Save the model metadata
        model_name = "MTTF Random Forest"
        algorithm = "RandomForestRegressor"

        # Use the metrics printed by train_predict.py
        # Replace these with your actual training evaluation values.
        mae = float(input("Enter the MAE from training: "))
        r2 = float(input("Enter the R2 score from training: "))

        cursor.execute("""
            INSERT INTO ml_models
                (model_name, algorithm, mae, r2_score)
            VALUES (%s, %s, %s, %s)
        """, (model_name, algorithm, mae, r2))

        model_id = cursor.lastrowid

        # Insert all predictions in one transaction
        insert_sql = """
            INSERT INTO prediction_results
                (testing_id, model_id, predicted_mttf)
            VALUES (%s, %s, %s)
        """

        prediction_rows = [
            (int(testing_id), model_id, float(prediction))
            for testing_id, prediction in zip(
                test_df["testing_id"], predictions
            )
        ]

        cursor.executemany(insert_sql, prediction_rows)

    connection.commit()

    print("\nPrediction completed successfully!")
    print("Testing records processed:", len(test_df))
    print("Model ID:", model_id)
    print("Predictions saved:", len(prediction_rows))

    print("\nFirst 10 predictions:")
    print(pd.DataFrame({
        "testing_id": test_df["testing_id"].head(10),
        "predicted_mttf": predictions[:10]
    }).round(2).to_string(index=False))

except Exception:
    connection.rollback()
    raise

finally:
    connection.close()
