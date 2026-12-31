
from pathlib import Path
import os
import getpass
import pandas as pd
import pymysql

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "datasets"

TRAIN_FILE = DATA_DIR / "PM DATA Training.xlsx"
TEST_FILE = DATA_DIR / "PM Data Testing.xlsx"

# Database connection
password = os.getenv("MYSQL_PASSWORD")
if password is None:
    password = getpass.getpass("Enter MySQL password: ")

connection = pymysql.connect(
    host="localhost",
    user="root",
    password=password,
    database="industrial_pm",
    port=3306,
    autocommit=False
)


def load_excel(path):
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    df = pd.read_excel(path)

    # Remove leading/trailing spaces from column names
    df.columns = df.columns.astype(str).str.strip()

    # Make column names consistent
    df.columns = [col.lower() for col in df.columns]

    required = {
        "uid", "producttype", "humidity",
        "temperature", "age", "quantity"
    }

    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"{path.name} is missing columns: {sorted(missing)}"
        )

    return df


try:
    training = load_excel(TRAIN_FILE)
    testing = load_excel(TEST_FILE)

    if "mttf" not in training.columns:
        raise ValueError("Training file must contain the MTTF column.")

    if "mttf" in testing.columns:
        print("Note: Testing file contains MTTF; verify its meaning.")

    with connection.cursor() as cursor:
        # Check the existing tables before inserting anything
        cursor.execute("SELECT COUNT(*) FROM Training_Data")
        train_count = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM Testing_Data")
        test_count = cursor.fetchone()[0]

        if train_count > 0 or test_count > 0:
            raise RuntimeError(
                "Training_Data or Testing_Data already contains rows. "
                "No data was imported. Check the table counts first."
            )

        # Verify expected columns exist in the current schema
        for table, required_columns in {
            "Product_Types": ["product_type_id", "product_type_name"],
            "Training_Data": [
                "training_id", "uid", "product_type_id",
                "humidity", "temperature", "age", "quantity", "mttf"
            ],
            "Testing_Data": [
                "testing_id", "uid", "product_type_id",
                "humidity", "temperature", "age", "quantity"
            ],
        }.items():
            cursor.execute(f"DESCRIBE `{table}`")
            actual = {row[0].lower() for row in cursor.fetchall()}
            missing = set(required_columns) - actual

            if missing:
                raise RuntimeError(
                    f"{table} is missing columns: {sorted(missing)}"
                )

        # Combine categories from both files
        categories = sorted(
            set(training["producttype"].dropna().astype(str))
            | set(testing["producttype"].dropna().astype(str))
        )

        # Add product types only if they don't already exist
        for category in categories:
            cursor.execute(
                """
                INSERT INTO Product_Types (product_type_name)
                VALUES (%s)
                ON DUPLICATE KEY UPDATE
                    product_type_name = VALUES(product_type_name)
                """,
                (category,)
            )

        cursor.execute(
            "SELECT product_type_id, product_type_name FROM Product_Types"
        )
        product_type_map = {
            name: type_id for type_id, name in cursor.fetchall()
        }

        # Convert a dataframe row to a database record
        def make_record(row, include_mttf):
            category = str(row["producttype"])

            if category not in product_type_map:
                raise ValueError(f"Unknown product type: {category}")

            values = (
                int(row["uid"]),
                product_type_map[category],
                float(row["humidity"]),
                float(row["temperature"]),
                float(row["age"]),
                float(row["quantity"]),
            )

            if include_mttf:
                return values + (float(row["mttf"]),)

            return values

        training_records = [
            make_record(row, True)
            for _, row in training.iterrows()
        ]

        testing_records = [
            make_record(row, False)
            for _, row in testing.iterrows()
        ]

        cursor.executemany(
            """
            INSERT INTO Training_Data
            (uid, product_type_id, humidity, temperature, age, quantity, mttf)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            """,
            training_records
        )

        cursor.executemany(
            """
            INSERT INTO Testing_Data
            (uid, product_type_id, humidity, temperature, age, quantity)
            VALUES (%s, %s, %s, %s, %s, %s)
            """,
            testing_records
        )

    connection.commit()

    print("\nIMPORT SUCCESSFUL")
    print("Training rows imported:", len(training_records))
    print("Testing rows imported:", len(testing_records))
    print("Product types:", categories)

except Exception as error:
    connection.rollback()
    print("\nIMPORT FAILED:", error)
    print("The transaction was rolled back.")

finally:
    connection.close()
