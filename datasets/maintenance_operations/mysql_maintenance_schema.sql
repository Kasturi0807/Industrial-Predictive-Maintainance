
CREATE DATABASE IF NOT EXISTS maintenance_operations;
USE maintenance_operations;

CREATE TABLE IF NOT EXISTS equipment (
    equipment_id VARCHAR(20) PRIMARY KEY,
    equipment_name VARCHAR(100) NOT NULL,
    equipment_type VARCHAR(50) NOT NULL,
    manufacturer VARCHAR(50),
    model VARCHAR(50),
    serial_number VARCHAR(50),
    installation_date DATE,
    location VARCHAR(100),
    facility VARCHAR(50),
    criticality_level VARCHAR(20),
    status VARCHAR(20),
    replacement_cost DECIMAL(12,2),
    created_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        ON UPDATE CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS technicians (
    technician_id VARCHAR(10) PRIMARY KEY,
    first_name VARCHAR(50) NOT NULL,
    last_name VARCHAR(50) NOT NULL,
    email VARCHAR(100),
    phone VARCHAR(20),
    hire_date DATE,
    specialization VARCHAR(100),
    certification_level VARCHAR(20),
    hourly_rate DECIMAL(8,2),
    status VARCHAR(20),
    created_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS maintenance_types (
    maintenance_type_id VARCHAR(10) PRIMARY KEY,
    type_name VARCHAR(50) NOT NULL,
    description VARCHAR(200),
    category VARCHAR(30),
    typical_duration_hours DECIMAL(6,2),
    created_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS work_orders (
    work_order_id VARCHAR(15) PRIMARY KEY,
    equipment_id VARCHAR(20) NOT NULL,
    maintenance_type_id VARCHAR(10) NOT NULL,
    priority VARCHAR(20),
    status VARCHAR(20),
    description TEXT,
    requested_by VARCHAR(100),
    requested_date DATETIME,
    scheduled_start_date DATETIME,
    scheduled_end_date DATETIME,
    actual_start_date DATETIME,
    actual_end_date DATETIME,
    estimated_hours DECIMAL(6,2),
    actual_hours DECIMAL(6,2),
    estimated_cost DECIMAL(10,2),
    actual_cost DECIMAL(10,2),
    downtime_hours DECIMAL(6,2),
    created_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        ON UPDATE CURRENT_TIMESTAMP,
    FOREIGN KEY (equipment_id) REFERENCES equipment(equipment_id),
    FOREIGN KEY (maintenance_type_id)
        REFERENCES maintenance_types(maintenance_type_id)
);

CREATE TABLE IF NOT EXISTS work_order_assignments (
    assignment_id VARCHAR(15) PRIMARY KEY,
    work_order_id VARCHAR(15) NOT NULL,
    technician_id VARCHAR(10) NOT NULL,
    role VARCHAR(30),
    hours_worked DECIMAL(6,2),
    assignment_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (work_order_id) REFERENCES work_orders(work_order_id),
    FOREIGN KEY (technician_id) REFERENCES technicians(technician_id)
);

CREATE TABLE IF NOT EXISTS parts_inventory (
    part_id VARCHAR(15) PRIMARY KEY,
    part_name VARCHAR(100) NOT NULL,
    part_number VARCHAR(50),
    description VARCHAR(200),
    category VARCHAR(50),
    manufacturer VARCHAR(50),
    unit_cost DECIMAL(10,2),
    quantity_on_hand INT,
    reorder_point INT,
    location VARCHAR(50),
    created_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        ON UPDATE CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS work_order_parts (
    work_order_part_id VARCHAR(15) PRIMARY KEY,
    work_order_id VARCHAR(15) NOT NULL,
    part_id VARCHAR(15) NOT NULL,
    quantity_used INT,
    unit_cost DECIMAL(10,2),
    total_cost DECIMAL(10,2),
    FOREIGN KEY (work_order_id) REFERENCES work_orders(work_order_id),
    FOREIGN KEY (part_id) REFERENCES parts_inventory(part_id)
);


CREATE TABLE IF NOT EXISTS failure_codes (
    failure_code VARCHAR(15) PRIMARY KEY,
    failure_description VARCHAR(200),
    failure_category VARCHAR(30),
    root_cause TEXT,
    recommended_action TEXT
);

CREATE TABLE IF NOT EXISTS maintenance_procedures (
    procedure_id VARCHAR(15) PRIMARY KEY,
    procedure_name VARCHAR(100) NOT NULL,
    equipment_type VARCHAR(50),
    maintenance_type_id VARCHAR(10),
    description TEXT,
    step_by_step_instructions TEXT,
    safety_requirements TEXT,
    tools_required TEXT,
    estimated_duration_hours DECIMAL(6,2),
    skill_level_required VARCHAR(20),
    FOREIGN KEY (maintenance_type_id)
        REFERENCES maintenance_types(maintenance_type_id)
);

CREATE TABLE IF NOT EXISTS work_order_failures (
    work_order_failure_id VARCHAR(15) PRIMARY KEY,
    work_order_id VARCHAR(15) NOT NULL,
    failure_code VARCHAR(15) NOT NULL,
    failure_notes TEXT,
    FOREIGN KEY (work_order_id) REFERENCES work_orders(work_order_id),
    FOREIGN KEY (failure_code) REFERENCES failure_codes(failure_code)
);
