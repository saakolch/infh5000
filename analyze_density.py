import joblib
import numpy as np

def analyze_density_calibration():
    # Load calibrators
    cal = joblib.load('kaggle-NeurIPS-polymer-prediction-solution/models/fold_0/calibrators.pkl')
    
    print("Density calibrator analysis:")
    print(f"  Type: {type(cal['Density'])}")
    print(f"  Coefficient: {cal['Density'].coef_[0]:.6f}")
    print(f"  Intercept: {cal['Density'].intercept_:.6f}")
    print(f"  Formula: calibrated = {cal['Density'].coef_[0]:.6f} * raw + {cal['Density'].intercept_:.6f}")
    
    # Find what raw values produce negative calibrated values
    # calibrated = coef * raw + intercept
    # For calibrated < 0: raw < -intercept/coef
    if cal['Density'].coef_[0] > 0:
        threshold = -cal['Density'].intercept_ / cal['Density'].coef_[0]
        print(f"  Raw values below {threshold:.6f} will produce negative calibrated density values")
    
    # Test some raw values
    print("\nTesting raw values:")
    test_values = [-1.0, -0.5, -0.1, 0.0, 0.1, 0.5, 1.0]
    for raw in test_values:
        calibrated = cal['Density'].predict([[raw]])[0]
        print(f"  Raw: {raw:6.2f} -> Calibrated: {calibrated:8.4f} ({'NEGATIVE' if calibrated < 0 else 'POSITIVE'})")

if __name__ == "__main__":
    analyze_density_calibration()