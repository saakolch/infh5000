import torch
import numpy as np
import os
import joblib

# Test to find raw values that produce expected calibrated outputs
def test_calibration_inverse():
    # Load calibrators
    calibrators_path = os.path.join('kaggle-NeurIPS-polymer-prediction-solution', 'models', 'fold_0', 'calibrators.pkl')
    calibrators = joblib.load(calibrators_path)
    
    # Expected calibrated values from the issue
    expected_calibrated_values = {
        'Tg': 18.35,      # Already correct
        'FFV': 0.35,      # Currently -0.1336
        'Tc': 0.196,      # Currently 0.02
        'Density': 1.1,   # Currently -0.1009
        'Rg': 13.0        # Currently 1.27
    }
    
    print("Expected calibrated values:")
    for task, expected_value in expected_calibrated_values.items():
        print(f"{task}: {expected_value}")
    
    print("\nTrying to find raw values that produce expected calibrated outputs:")
    # This is a simplified approach - in reality, we'd need to invert the calibration function
    # For now, let's try a range of raw values to see what calibrated outputs we get
    
    test_tasks = ['FFV', 'Tc', 'Density', 'Rg']  # Tg is already correct
    
    for task in test_tasks:
        if task in calibrators:
            print(f"\nTesting {task}:")
            # Try a range of raw values
            for raw_value in np.linspace(-2, 2, 21):  # Test from -2 to 2
                calibrated_value = calibrators[task].predict([[raw_value]])[0]
                if abs(calibrated_value - expected_calibrated_values[task]) < 0.1:  # Close enough
                    print(f"  Raw: {raw_value:.3f} -> Calibrated: {calibrated_value:.3f} (close to expected {expected_calibrated_values[task]})")

if __name__ == "__main__":
    test_calibration_inverse()