import pandas as pd
import numpy as np
import os

def generate_synthetic_ai4i(num_samples=10000, output_path="dataset/predictive_maintenance.csv"):
    """
    Generates a synthetic dataset mimicking the AI4I 2020 Predictive Maintenance Dataset.
    Features:
    - UDI: Unique identifier
    - Product ID: L/M/H + number
    - Type: L (50%), M (30%), H (20%)
    - Air temperature [K]: random normal around 300
    - Process temperature [K]: Air temp + random normal ~ 10 degrees
    - Rotational speed [rpm]: random normal ~ 1500, failures have lower/higher
    - Torque [Nm]: random normal ~ 40, failures have higher
    - Tool wear [min]: random uniform 0 to 250, failures have higher
    - Machine failure: Target label (0 or 1)
    """
    np.random.seed(42)
    
    udi = np.arange(1, num_samples + 1)
    types = np.random.choice(['L', 'M', 'H'], size=num_samples, p=[0.5, 0.3, 0.2])
    product_id = [f"{t}{np.random.randint(10000, 99999)}" for t in types]
    
    air_temp = np.random.normal(300, 2, num_samples)
    process_temp = air_temp + np.random.normal(10, 1, num_samples)
    
    rot_speed = np.random.normal(1500, 50, num_samples)
    torque = np.random.normal(40, 5, num_samples)
    tool_wear = np.random.uniform(0, 200, num_samples)
    
    # Introduce failure logic
    # Failure is more likely if tool wear > 180, torque > 55, or rot speed < 1350
    failure_prob = np.zeros(num_samples)
    
    failure_prob += np.where(tool_wear > 180, 0.3, 0)
    failure_prob += np.where(torque > 50, 0.3, 0)
    failure_prob += np.where(rot_speed < 1380, 0.2, 0)
    failure_prob += np.where(air_temp > 304, 0.1, 0)
    
    failure_prob = np.clip(failure_prob, 0, 0.9)
    
    # Introduce random noise failures
    failure_prob += np.random.uniform(0, 0.05, num_samples)
    
    machine_failure = (np.random.rand(num_samples) < failure_prob).astype(int)
    
    df = pd.DataFrame({
        'UDI': udi,
        'Product ID': product_id,
        'Type': types,
        'Air temperature [K]': np.round(air_temp, 1),
        'Process temperature [K]': np.round(process_temp, 1),
        'Rotational speed [rpm]': np.round(rot_speed, 0).astype(int),
        'Torque [Nm]': np.round(torque, 1),
        'Tool wear [min]': np.round(tool_wear, 0).astype(int),
        'Machine failure': machine_failure
    })
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Synthetic dataset saved to {output_path} with {num_samples} records.")
    
if __name__ == "__main__":
    generate_synthetic_ai4i()
