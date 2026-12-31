
import pandas as pd
from sqlalchemy import create_engine, text
from urllib.parse import quote_plus
from pathlib import Path
import getpass

# --------------------------------------------------
# 1. DATABASE SETTINGS
# --------------------------------------------------

DB_USER = "root"
DB_HOST = "localhost"
DB_PORT = 3306
DB_NAME = "industrial_pm"

# Enter your MySQL password privately in the terminal
DB_PASSWORD = getpass.getpass("Enter your MySQL password: ")

# Encode special characters such as @ in the password
encoded_password = quote_plus(DB_PASSWORD)

DATABASE_URL = (
    f"mysql+pymysql://{DB_USER}:{encoded_password}"
    f"@{DB_HOST}:{DB_PORT}/{DB_NAME}"
)

# --------------------------------------------------
# 2. CSV FILE PATH
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

CSV_PATH = (
    PROJECT_DIR
    / "datasets"
    / "factory_sensors_extracted"
    / "sensor_readings.csv"
)

# --------------------------------------------------
# 3. CHECK THE FILE
# --------------------------------------------------

if not CSV_PATH.exists():
    raise FileNotFoundError(
        f"Sensor CSV file not found:\n{CSV_PATH}"
    )

print("Sensor dataset:", CSV_PATH)

# --------------------------------------------------
# 4. READ AND VALIDATE THE DATA
# --------------------------------------------------

df = pd.read_csv(CSV_PATH)

required_columns = [
    "reading_id",
    "asset_id",
    "recorded_at",
    "operating_mode",
    "vibration_mm_s",
    "bearing_temp_c",
    "motor_current_a",
    "discharge_pressure_bar",
    "rotor_speed_rpm",
    "degradation_stage",
    "rul_hours",
    "failure_next_24h",
    "next_failure_mode",
]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing CSV columns: {missing_columns}"
    )

if df["reading_id"].isna().any():
    raise ValueError("Some reading_id values are missing.")

if df["reading_id"].duplicated().any():
    raise ValueError("Duplicate reading_id values found.")

df["recorded_at"] = pd.to_datetime(
    df["recorded_at"], errors="raise"
)

df["failure_next_24h"] = (
    df["failure_next_24h"]
    .astype(str)
    .str.strip()
    .str.lower()
    .map({"true": 1, "false": 0})
)

if df["failure_next_24h"].isna().any():
    raise ValueError(
        "Unexpected values in failure_next_24h."
    )

print("CSV records:", len(df))

# --------------------------------------------------
# 5. CONNECT TO MYSQL
# --------------------------------------------------

engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True
)

# --------------------------------------------------
# 6. IMPORT IN BATCHES
# --------------------------------------------------

insert_sql = text("""
    INSERT IGNORE INTO sensor_readings (
        reading_id,
        asset_id,
        recorded_at,
        operating_mode,
        vibration_mm_s,
        bearing_temp_c,
        motor_current_a,
        discharge_pressure_bar,
        rotor_speed_rpm,
        degradation_stage,
        rul_hours,
        failure_next_24h,
        next_failure_mode
    )
    VALUES (
        :reading_id,
        :asset_id,
        :recorded_at,
        :operating_mode,
        :vibration_mm_s,
        :bearing_temp_c,
        :motor_current_a,
        :discharge_pressure_bar,
        :rotor_speed_rpm,
        :degradation_stage,
        :rul_hours,
        :failure_next_24h,
        :next_failure_mode
    )
""")

try:
    print("Connecting to MySQL and importing...")

    with engine.begin() as connection:
        df = df.astype(object).where(pd.notna(df), None)

        records = df.to_dict(orient="records")

        for start in range(0, len(records), 1000):
            batch = records[start:start + 1000]
            connection.execute(insert_sql, batch)

            print(
                f"Processed {min(start + 1000, len(records))}"
                f" / {len(records)} records"
            )

        total = connection.execute(
            text("SELECT COUNT(*) FROM sensor_readings")
        ).scalar_one()

        imported_ids = connection.execute(
            text("""
                SELECT COUNT(*)
                FROM sensor_readings
                WHERE reading_id BETWEEN :first_id AND :last_id
            """),
            {
                "first_id": int(df["reading_id"].min()),
                "last_id": int(df["reading_id"].max()),
            }
        ).scalar_one()

    print("\nImport process completed.")
    print("Total rows in sensor_readings:", total)
    print("Rows found in the imported ID range:", imported_ids)

    if imported_ids == len(df):
        print("SUCCESS: All CSV reading IDs are present.")
    else:
        print(
            "WARNING: The number of matching IDs differs "
            "from the CSV row count. Check for existing records."
        )

except Exception as error:
    print("\nIMPORT FAILED.")
    print("Error:", error)
    raise

finally:
    engine.dispose()

