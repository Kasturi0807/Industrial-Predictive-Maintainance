USE industrial_pm;

SELECT COUNT(*) AS total_sensor_readings
FROM sensor_readings;

SELECT *
FROM sensor_readings
ORDER BY reading_id
LIMIT 5;