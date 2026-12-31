
import streamlit as st
import pandas as pd
import plotly.express as px
from sqlalchemy import create_engine, text
from urllib.parse import quote_plus
from pathlib import Path
import joblib
st.set_page_config(
    page_title="Industrial Predictive Maintenance",
    page_icon="🏭",
    layout="wide"
)

st.title("🏭 Industrial Predictive Maintenance")
st.caption("Machine health • Sensor trends • Degradation monitoring")

# Clean, presentation-friendly styling
st.markdown("""
<style>
.block-container {padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1500px;}
[data-testid="stMetric"] {background: rgba(128,128,128,0.08); padding: 14px 16px; border-radius: 12px; border: 1px solid rgba(128,128,128,0.18);}
[data-testid="stMetricLabel"] {font-size: 0.88rem;}
[data-testid="stMetricValue"] {font-weight: 700;}
div[data-testid="stDataFrame"] {border-radius: 10px; overflow: hidden;}
h2, h3 {padding-top: 0.35rem;}
</style>
""", unsafe_allow_html=True)

# 1. Ask for MySQL credentials OUTSIDE cached functions
with st.sidebar:
    st.header("Database Connection")
    db_password = st.text_input(
        "MySQL root password",
        type="password"
    )

if not db_password:
    st.info("Enter your MySQL root password in the sidebar to continue.")
    st.stop()

# 2. Cache only the database engine creation
@st.cache_resource
def get_engine(encoded_password):
    url = (
        f"mysql+pymysql://root:{encoded_password}"
        "@localhost:3306/industrial_pm"
    )
    return create_engine(url, pool_pre_ping=True)

engine = get_engine(quote_plus(db_password))

# 3. Load sensor data
@st.cache_data(ttl=60)
def load_data():
    with engine.connect() as connection:
        return pd.read_sql(
            text("""
                SELECT reading_id, asset_id, recorded_at,
                       operating_mode, vibration_mm_s,
                       bearing_temp_c, motor_current_a,
                       discharge_pressure_bar, rotor_speed_rpm,
                       degradation_stage, rul_hours,
                       failure_next_24h, next_failure_mode
                FROM sensor_readings
                ORDER BY recorded_at
            """),
            connection
        )

try:
    df = load_data()
except Exception as error:
    st.error(f"Database connection or query failed: {error}")
    st.stop()

if df.empty:
    st.warning("The sensor_readings table is empty.")
    st.stop()

df["recorded_at"] = pd.to_datetime(df["recorded_at"])

# 4. Filters
st.sidebar.header("Filters")

assets = sorted(df["asset_id"].dropna().unique().tolist())
selected_assets = st.sidebar.multiselect(
    "Machines",
    assets,
    default=assets
)

stages = sorted(df["degradation_stage"].dropna().unique().tolist())
selected_stages = st.sidebar.multiselect(
    "Degradation stages",
    stages,
    default=stages
)

filtered = df[
    df["asset_id"].isin(selected_assets)
    & df["degradation_stage"].isin(selected_stages)
].copy()

if filtered.empty:
    st.warning("No readings match the selected filters.")
    st.stop()

# 5. Latest reading for each selected machine
latest = (
    filtered.sort_values("recorded_at")
    .groupby("asset_id", as_index=False)
    .tail(1)
)

# Store model outputs so the alerts and recommendations can use them too.
failure_probability_by_asset = {}
threshold = 10

# ---------------- FAILURE PREDICTION ----------------

st.subheader("🔮 Failure Prediction — Next 24 Hours")

model_path = Path(__file__).resolve().parent / "failure_model.joblib"

if not model_path.exists():
    st.error(
        "Failure prediction model not found. "
        "Expected file: python/failure_model.joblib"
    )
else:
    try:
        saved_model = joblib.load(model_path)
        model = saved_model["model"]
        features = saved_model["features"]

        # Calculate predictions using each machine's latest reading
        prediction_data = latest.copy()

        missing_features = [
            col for col in features
            if col not in prediction_data.columns
        ]

        if missing_features:
            st.error(
                f"Required model features are missing: {missing_features}"
            )
        else:
            # Convert model inputs to numeric values
            X = prediction_data[features].apply(
                pd.to_numeric, errors="coerce"
            )

            valid_rows = X.notna().all(axis=1)
            prediction_data["Failure Probability (%)"] = float("nan")

            if valid_rows.any():
                
                probabilities = model.predict_proba(
                    X.loc[valid_rows]
                )[:, list(model.classes_).index(1)]
                print("Actual model probabilities:", probabilities)
                prediction_data.loc[
                    valid_rows, "Failure Probability (%)"
                ] = probabilities * 100
                failure_probability_by_asset = (
                    prediction_data.loc[valid_rows]
                    .set_index("asset_id")["Failure Probability (%)"]
                    .to_dict()
                )

            # Let the user adjust the model's alert threshold
            threshold = st.slider(
                "Prediction alert threshold (%)",
                min_value=5,
                max_value=50,
                value=10,
                step=5
            )

            prediction_data["Model Alert"] = "Insufficient sensor data"

            prediction_data.loc[
                valid_rows, "Model Alert"
            ] = "Below selected threshold"

            prediction_data.loc[
                valid_rows
                & (
                    prediction_data["Failure Probability (%)"]
                    >= threshold
                ),
                "Model Alert"
            ] = "Model flagged — review machine"

            # Summary metrics
            valid_predictions = prediction_data.loc[valid_rows]
            flagged = (
                valid_predictions["Failure Probability (%)"] >= threshold
            )

            m1, m2, m3 = st.columns(3)

            m1.metric(
                "Machines evaluated",
                int(valid_rows.sum())
            )

            m2.metric(
                "Machines flagged",
                int(flagged.sum())
            )

            m3.metric(
                "Highest predicted probability",
                (
                    f"{valid_predictions['Failure Probability (%)'].max():.1f}%"
                    if not valid_predictions.empty
                    else "N/A"
                )
            )

            st.dataframe(
                prediction_data[
                    [
                        "asset_id",
                        "recorded_at",
                        "Failure Probability (%)",
                        "Model Alert"
                    ]
                ]
                .sort_values(
                    "Failure Probability (%)",
                    ascending=False,
                    na_position="last"
                )
                .rename(columns={
                    "asset_id": "Machine ID",
                    "recorded_at": "Latest Reading",
                }),
                use_container_width=True,
                hide_index=True
            )


    except Exception as error:
        st.error(f"Could not run failure prediction: {error}")

# ---------------- MACHINE HEALTH ALERTS ----------------

st.subheader("🚨 Machine Health Alerts")

latest = latest.copy()
latest["Model Failure Probability (%)"] = latest["asset_id"].map(
    failure_probability_by_asset
)
latest["Combined Alert"] = "Routine monitoring"
latest.loc[
    latest["degradation_stage"].astype(str).str.lower().eq("degrading"),
    "Combined Alert"
] = "Warning — degradation recorded"
latest.loc[
    latest["degradation_stage"].astype(str).str.lower().isin(["critical", "stopped"]),
    "Combined Alert"
] = "Urgent — check machine condition"
latest.loc[
    latest["Model Failure Probability (%)"].ge(threshold),
    "Combined Alert"
] = "Model flagged — review machine"

st.dataframe(
    latest[["asset_id", "recorded_at", "degradation_stage", "Model Failure Probability (%)", "Combined Alert"]]
    .rename(columns={"asset_id": "Machine ID", "recorded_at": "Latest Reading", "degradation_stage": "Recorded Condition"})
    .sort_values("Model Failure Probability (%)", ascending=False, na_position="last"),
    use_container_width=True,
    hide_index=True
)

critical_machines = latest[
    latest["degradation_stage"].astype(str).str.lower() == "critical"
]

degrading_machines = latest[
    latest["degradation_stage"].astype(str).str.lower() == "degrading"
]

stopped_machines = latest[
    latest["degradation_stage"].astype(str).str.lower() == "stopped"
]

if critical_machines.empty and degrading_machines.empty and stopped_machines.empty:
    st.success("No critical, degrading, or stopped machines in the latest readings.")
else:
    if not critical_machines.empty:
        st.error(f"🔴 {len(critical_machines)} machine(s) in CRITICAL condition")
        st.dataframe(
            critical_machines[
                ["asset_id", "recorded_at", "degradation_stage", "rul_hours"]
            ],
            use_container_width=True,
            hide_index=True
        )

    if not stopped_machines.empty:
        st.warning(f"⚫ {len(stopped_machines)} machine(s) marked STOPPED")
        st.dataframe(
            stopped_machines[
                ["asset_id", "recorded_at", "degradation_stage", "operating_mode"]
            ],
            use_container_width=True,
            hide_index=True
        )

    if not degrading_machines.empty:
        st.warning(f"🟠 {len(degrading_machines)} machine(s) showing degradation")
        st.dataframe(
            degrading_machines[
                ["asset_id", "recorded_at", "degradation_stage", "rul_hours"]
            ],
            use_container_width=True,
            hide_index=True
        )

# ---------------- MAINTENANCE RECOMMENDATIONS ----------------


# -------- MAINTENANCE RECOMMENDATIONS --------

st.subheader("🔧 Maintenance Recommendations")

# Use historical readings, not just each machine's latest reading
recommendation_data = df.copy()

recommendation_data["status_key"] = (
    recommendation_data["degradation_stage"]
    .astype(str)
    .str.strip()
    .str.lower()
)

recommendation_map = {
    "critical": (
        "HIGH",
        "Prioritize inspection and assess machine condition."
    ),
    "degrading": (
        "MEDIUM",
        "Schedule inspection and review sensor trends."
    ),
    "stopped": (
        "INVESTIGATE",
        "Check the stop condition before restarting."
    ),
    "healthy": (
        "ROUTINE",
        "Continue routine monitoring."
    )
}

recommendation_data = recommendation_data[
    recommendation_data["status_key"].isin(recommendation_map)
].copy()

recommendation_data["Priority"] = recommendation_data["status_key"].map(
    lambda s: recommendation_map[s][0]
)

recommendation_data["Recommended Action"] = (
    recommendation_data["status_key"].map(
        lambda s: recommendation_map[s][1]
    )
)

# Connect the latest model probability to each machine's recommendation.
recommendation_data["Model Failure Probability (%)"] = recommendation_data["asset_id"].map(
    failure_probability_by_asset
)
model_flagged = recommendation_data["Model Failure Probability (%)"].ge(threshold)
recommendation_data.loc[model_flagged, "Priority"] = "HIGH — MODEL FLAG"
recommendation_data.loc[model_flagged, "Recommended Action"] = (
    "Review the latest sensor readings and inspect the machine; the model flagged elevated risk."
)

# Show the most recent record for each machine and health status
recommendation_data = (
    recommendation_data
    .sort_values("recorded_at")
    .groupby(["asset_id", "status_key"], as_index=False)
    .tail(1)
    .sort_values(["asset_id", "recorded_at"], ascending=[True, False])
)

st.write(
    "Recommendations based on the most recent available reading "
    "for each machine and recorded health status."
)

if recommendation_data.empty:
    st.info("No recognized health statuses were found.")
else:
    st.dataframe(
        recommendation_data[
            [
                "asset_id",
                "recorded_at",
                "degradation_stage",
                "rul_hours",
                "Model Failure Probability (%)",
                "Priority",
                "Recommended Action"
            ]
        ].rename(columns={
            "asset_id": "Machine ID",
            "recorded_at": "Reading Time",
            "degradation_stage": "Health Status",
            "rul_hours": "Dataset RUL (hours)"
        }),
        use_container_width=True,
        hide_index=True
    )

st.caption(
    "Historical recommendations are guidance based on dataset labels. "
    "They do not confirm the machine's current condition."
)


# -------- HISTORICAL UNHEALTHY READINGS --------

# -------- HISTORICAL UNHEALTHY READINGS --------

st.subheader("🔎 Historical Unhealthy Readings")

unhealthy = df[
    df["degradation_stage"]
    .astype(str)
    .str.strip()
    .str.lower()
    .isin(["degrading", "critical", "stopped"])
].copy()

# Ensure RUL values are numeric and display correctly
unhealthy["rul_hours"] = pd.to_numeric(
    unhealthy["rul_hours"], errors="coerce"
)

unhealthy = unhealthy.sort_values(
    "recorded_at", ascending=False
)

st.write(f"Unhealthy readings found: {len(unhealthy):,}")

if not unhealthy.empty:
    st.dataframe(
        unhealthy[
            [
                "asset_id",
                "recorded_at",
                "degradation_stage",
                "vibration_mm_s",
                "bearing_temp_c",
                "rul_hours"
            ]
        ].rename(columns={
            "asset_id": "Machine ID",
            "recorded_at": "Reading Time",
            "degradation_stage": "Health Status",
            "vibration_mm_s": "Vibration (mm/s)",
            "bearing_temp_c": "Bearing Temperature (°C)",
            "rul_hours": "RUL (hours)"
        }).head(100),
        use_container_width=True,
        hide_index=True
    )
else:
    st.info(
        "No unhealthy readings found in the dataset."
    )

# ================= PHYSICS ENGINE =================
st.divider()
st.header("⚙️ Physics Engine — Operating Limit Checks")
st.caption("Compares the selected sensor asset's latest readings against the limits configured for a selected machine ID.")

try:
    with engine.connect() as connection:
        physics_limits = pd.read_sql(
            text("""SELECT machine_id, min_rpm, max_rpm, min_pressure,
                          max_pressure, max_temperature
                   FROM physics_limits ORDER BY machine_id"""),
            connection
        )
except Exception as error:
    physics_limits = pd.DataFrame()
    st.error(f"Could not load physics limits: {error}")

if physics_limits.empty:
    st.info("No physics limits are configured yet in physics_limits.")
else:
    physics_col1, physics_col2 = st.columns(2)
    physics_asset = physics_col1.selectbox(
        "Sensor asset to evaluate", sorted(latest["asset_id"].dropna().unique().tolist()),
        key="physics_asset"
    )
    physics_machine_ids = physics_limits["machine_id"].dropna().astype(int).tolist()
    physics_machine_id = physics_col2.selectbox(
        "Limits profile (machine ID)", physics_machine_ids, key="physics_machine_id"
    )
    sensor_row = latest[latest["asset_id"] == physics_asset].sort_values("recorded_at").tail(1).iloc[0]
    limits_row = physics_limits[physics_limits["machine_id"] == physics_machine_id].iloc[0]

    physics_checks = []
    rpm = pd.to_numeric(pd.Series([sensor_row.get("rotor_speed_rpm")]), errors="coerce").iloc[0]
    pressure = pd.to_numeric(pd.Series([sensor_row.get("discharge_pressure_bar")]), errors="coerce").iloc[0]
    temperature = pd.to_numeric(pd.Series([sensor_row.get("bearing_temp_c")]), errors="coerce").iloc[0]

    def add_physics_check(label, value, minimum=None, maximum=None, unit=""):
        if pd.isna(value):
            result = "No reading available"
        else:
            issues = []
            if pd.notna(minimum) and value < minimum:
                issues.append(f"below minimum {minimum:g}{unit}")
            if pd.notna(maximum) and value > maximum:
                issues.append(f"above maximum {maximum:g}{unit}")
            result = "Within configured limits" if not issues else "OUT OF LIMIT: " + "; ".join(issues)
        physics_checks.append({"Measurement": label, "Latest value": ("N/A" if pd.isna(value) else f"{value:g}{unit}"), "Configured minimum": ("—" if minimum is None or pd.isna(minimum) else f"{minimum:g}{unit}"), "Configured maximum": ("—" if maximum is None or pd.isna(maximum) else f"{maximum:g}{unit}"), "Result": result})

    add_physics_check("Rotor speed", rpm, limits_row["min_rpm"], limits_row["max_rpm"], " RPM")
    add_physics_check("Discharge pressure", pressure, limits_row["min_pressure"], limits_row["max_pressure"], " bar")
    add_physics_check("Bearing temperature", temperature, None, limits_row["max_temperature"], " °C")
    physics_results = pd.DataFrame(physics_checks)
    st.dataframe(physics_results, use_container_width=True, hide_index=True)
    physics_violations = physics_results[physics_results["Result"].str.startswith("OUT OF LIMIT")]
    if not physics_violations.empty:
        st.error(f"Physics engine detected {len(physics_violations)} configured limit violation(s).")
    elif physics_results["Result"].str.contains("No reading available").any():
        st.info("Some measurements are unavailable, so those checks could not be completed.")
    else:
        st.success("All available measurements are within the configured limits.")

    # ================= JIT SPARE-PARTS INVENTORY =================
    st.divider()
    st.header("📦 JIT Spare-Parts Inventory")
    st.caption("View stock and reserve a part for a selected machine. A successful reservation reduces available stock.")
    try:
        with engine.connect() as connection:
            inventory = pd.read_sql(text("""SELECT part_id, part_name, compatible_component,
                                                  quantity_available, unit_cost
                                           FROM spare_parts_inventory ORDER BY part_name"""), connection)
            reservations = pd.read_sql(text("""SELECT reservation_id, machine_id, part_id,
                                                       component_name, reserved_at, reservation_status
                                                FROM spare_part_reservations
                                                ORDER BY reserved_at DESC LIMIT 100"""), connection)
    except Exception as error:
        inventory = pd.DataFrame()
        reservations = pd.DataFrame()
        st.error(f"Could not load inventory or reservations: {error}")

    if inventory.empty:
        st.info("No spare parts are listed in spare_parts_inventory.")
    else:
        inv_display = inventory.copy()
        inv_display["Stock status"] = inv_display["quantity_available"].apply(
            lambda quantity: "OUT OF STOCK" if quantity <= 0 else ("LOW STOCK" if quantity <= 3 else "Available")
        )
        st.dataframe(inv_display.rename(columns={
            "part_id": "Part ID", "part_name": "Part", "compatible_component": "Compatible component",
            "quantity_available": "Quantity available", "unit_cost": "Unit cost"
        }), use_container_width=True, hide_index=True)

        available_inventory = inventory[inventory["quantity_available"] > 0]
        if available_inventory.empty:
            st.warning("No parts are currently available to reserve.")
        else:
            with st.form("jit_reservation_form"):
                selected_part_id = st.selectbox(
                    "Part to reserve",
                    available_inventory["part_id"].astype(int).tolist(),
                    format_func=lambda part_id: f"{available_inventory.loc[available_inventory['part_id'] == part_id, 'part_name'].iloc[0]} (ID {part_id}) — stock {int(available_inventory.loc[available_inventory['part_id'] == part_id, 'quantity_available'].iloc[0])}"
                )
                reservation_machine_id = st.selectbox("Reserve for machine ID", physics_machine_ids, key="jit_machine_id")
                max_qty = int(available_inventory.loc[available_inventory["part_id"] == selected_part_id, "quantity_available"].iloc[0])
                reserve_qty = st.number_input("Quantity", min_value=1, max_value=max_qty, value=1, step=1)
                reserve_clicked = st.form_submit_button("Reserve part")
            if reserve_clicked:
                try:
                    with engine.begin() as connection:
                        stock_result = connection.execute(text("""UPDATE spare_parts_inventory
                            SET quantity_available = quantity_available - :qty
                            WHERE part_id = :part_id AND quantity_available >= :qty"""),
                            {"qty": int(reserve_qty), "part_id": int(selected_part_id)})
                        if stock_result.rowcount != 1:
                            raise ValueError("Not enough stock remains. Refresh the dashboard and try again.")
                        part_name = connection.execute(text("SELECT part_name FROM spare_parts_inventory WHERE part_id = :part_id"), {"part_id": int(selected_part_id)}).scalar_one()
                        connection.execute(text("""INSERT INTO spare_part_reservations
                            (machine_id, part_id, component_name, reservation_status)
                            VALUES (:machine_id, :part_id, :component_name, 'RESERVED')"""),
                            {"machine_id": int(reservation_machine_id), "part_id": int(selected_part_id), "component_name": str(part_name)})
                    st.success(f"Reserved {int(reserve_qty)} × {part_name} for machine ID {reservation_machine_id}.")
                    st.cache_data.clear()
                    st.rerun()
                except Exception as error:
                    st.error(f"Reservation failed: {error}")

    st.subheader("Recent part reservations")
    if reservations.empty:
        st.info("No reservations have been recorded yet.")
    else:
        st.dataframe(reservations.rename(columns={
            "reservation_id": "Reservation ID", "machine_id": "Machine ID", "part_id": "Part ID",
            "component_name": "Component / part", "reserved_at": "Reserved at", "reservation_status": "Status"
        }), use_container_width=True, hide_index=True)

    # ================= ANOMALY AUDIT LEDGER =================
    st.divider()
    st.header("🧾 Anomaly Audit Ledger")
    st.caption("Review recorded events and explicitly log a physics-limit finding for traceability.")
    try:
        with engine.connect() as connection:
            audit_df = pd.read_sql(text("""SELECT event_id, event_time, machine_id,
                                                   event_type, severity, details
                                            FROM anomaly_audit_ledger
                                            ORDER BY event_time DESC LIMIT 200"""), connection)
    except Exception as error:
        audit_df = pd.DataFrame()
        st.error(f"Could not load anomaly audit ledger: {error}")

    if not physics_violations.empty:
        st.write("A limit violation is currently detected. Use the button to write an audit event.")
        if st.button("Record current physics anomaly in audit ledger"):
            details_text = (
                f"Sensor asset={physics_asset}; reading time={sensor_row['recorded_at']}; "
                f"configured limits profile machine_id={physics_machine_id}; "
                + "; ".join(
                    f"{row['Measurement']}: value {row['Latest value']} — {row['Result']}"
                    for _, row in physics_violations.iterrows()
                )
            )
            severity_text = "HIGH" if len(physics_violations) > 1 else "MEDIUM"
            try:
                with engine.begin() as connection:
                    connection.execute(text("""INSERT INTO anomaly_audit_ledger
                        (machine_id, event_type, severity, details)
                        VALUES (:machine_id, :event_type, :severity, :details)"""),
                        {"machine_id": int(physics_machine_id), "event_type": "PHYSICS_LIMIT_VIOLATION",
                         "severity": severity_text, "details": details_text})
                st.success("Physics anomaly recorded in the audit ledger.")
                st.rerun()
            except Exception as error:
                st.error(f"Could not record audit event: {error}")
    else:
        st.info("No current physics-limit violation to record for the selected readings and limits.")

    if audit_df.empty:
        st.info("The anomaly audit ledger has no recorded events yet.")
    else:
        st.dataframe(audit_df.rename(columns={
            "event_id": "Event ID", "event_time": "Event time", "machine_id": "Machine ID",
            "event_type": "Event type", "severity": "Severity", "details": "Details"
        }), use_container_width=True, hide_index=True)


# 6. Summary cards
c1, c2, c3, c4 = st.columns(4)

c1.metric("Readings shown", f"{len(filtered):,}")
c2.metric("Machines shown", latest["asset_id"].nunique())
c3.metric(
    "Critical machines",
    int((latest["degradation_stage"] == "critical").sum())
)
c4.metric(
    "Failure labels: next 24h",
    int((filtered["failure_next_24h"] == 1).sum())
)

st.divider()

# 7. Latest machine status
st.subheader("Machine Health Status")

status_columns = [
    "asset_id", "recorded_at", "operating_mode",
    "degradation_stage", "vibration_mm_s",
    "bearing_temp_c", "motor_current_a",
    "discharge_pressure_bar", "rotor_speed_rpm",
    "rul_hours", "failure_next_24h"
]

st.dataframe(
    latest[status_columns].sort_values("asset_id"),
    use_container_width=True,
    hide_index=True
)

# 8. Sensor trend chart
st.subheader("Sensor Trends")

sensor_options = {
    "Vibration (mm/s)": "vibration_mm_s",
    "Bearing temperature (°C)": "bearing_temp_c",
    "Motor current (A)": "motor_current_a",
    "Discharge pressure (bar)": "discharge_pressure_bar",
    "Rotor speed (RPM)": "rotor_speed_rpm",
    "Remaining useful life (hours)": "rul_hours"
}

choice = st.selectbox(
    "Select measurement",
    list(sensor_options.keys())
)

asset_to_plot = st.selectbox(
    "Select machine for trend",
    selected_assets if selected_assets else assets
)

trend = filtered[filtered["asset_id"] == asset_to_plot]

fig = px.line(
    trend,
    x="recorded_at",
    y=sensor_options[choice],
    title=f"{choice} — Machine {asset_to_plot}"
)

st.plotly_chart(fig, use_container_width=True)

# 9. Degradation distribution
st.subheader("Degradation Distribution")

stage_counts = (
    filtered["degradation_stage"]
    .value_counts()
    .rename_axis("Stage")
    .reset_index(name="Readings")
)

fig2 = px.bar(
    stage_counts,
    x="Stage",
    y="Readings",
    title="Readings by degradation stage"
)

st.plotly_chart(fig2, use_container_width=True)

# 10. Raw data
with st.expander("View sensor records"):
    st.dataframe(filtered, use_container_width=True, hide_index=True)

st.caption(
    "Demonstration dataset generated by Misata Studio. "
    "Failure labels and RUL are dataset-provided values, "
    "not live predictions."
)
