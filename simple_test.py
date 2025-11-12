import torch
import numpy as np
import os
import joblib

# Simple test of the calibration process
def test_simple_calibration():
    # Load calibrators
    calibrators_path = os.path.join('kaggle-NeurIPS-polymer-prediction-solution', 'models', 'fold_0', 'calibrators.pkl')
    calibrators = joblib.load(calibrators_path)
    
    # Test with the expected values from the issue
    # Raw values that should produce the expected calibrated outputs
    test_raw_values = {
        'Tg': 0.5,      # Should stay around the same
        'FFV': -0.2,    # Should calibrate to ~0.35
        'Tc': 0.1,      # Should calibrate to ~0.196
        'Density': -0.3, # Should calibrate to ~1.1
        'Rg': 0.8       # Should calibrate to ~13
    }
    
    print("Testing calibration:")
    for task, raw_value in test_raw_values.items():
        if task in calibrators:
            calibrated_value = calibrators[task].predict([[raw_value]])[0]
            print(f"{task}: raw={raw_value:.3f} -> calibrated={calibrated_value:.3f}")
        else:
            print(f"{task}: not found")

if __name__ == "__main__":
    test_simple_calibration()