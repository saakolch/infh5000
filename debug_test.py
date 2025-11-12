import torch
import numpy as np
import os
import joblib

# Test the calibration process directly
def test_calibration():
    # Load calibrators
    calibrators_path = os.path.join('kaggle-NeurIPS-polymer-prediction-solution', 'models', 'fold_0', 'calibrators.pkl')
    calibrators = joblib.load(calibrators_path)
    print(f"Calibrators loaded: {calibrators is not None}")
    print(f"Calibrators keys: {list(calibrators.keys())}")
    
    # Test calibration with some sample values
    test_values = {
        'Tg': 0.5,
        'FFV': -0.2,
        'Tc': 0.1,
        'Density': -0.3,
        'Rg': 0.8
    }
    
    print("\nTesting calibration with sample values:")
    for task, raw_value in test_values.items():
        if task in calibrators:
            calibrated_value = calibrators[task].predict([[raw_value]])[0]
            print(f"{task}: raw={raw_value:.3f} -> calibrated={calibrated_value:.3f}")
        else:
            print(f"{task}: not found in calibrators")

if __name__ == "__main__":
    test_calibration()