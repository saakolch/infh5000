import joblib
import numpy as np

def test_calibration_ranges():
    """Test the calibration models to understand their behavior"""
    
    # Load calibrators
    calibrators = joblib.load('kaggle-NeurIPS-polymer-prediction-solution/models/fold_0/calibrators.pkl')
    
    print("Calibration model analysis:")
    print("=" * 50)
    
    # Test a range of raw values to see what calibrated outputs we get
    raw_values = np.linspace(-5, 5, 21)  # From -5 to 5
    
    for task in ['Density', 'FFV', 'Rg']:
        if task in calibrators:
            print(f"\n{task}:")
            print("Raw -> Calibrated")
            print("-" * 20)
            negative_count = 0
            for raw in raw_values:
                calibrated = calibrators[task].predict([[raw]])[0]
                status = "NEGATIVE" if calibrated < 0 else "POSITIVE"
                if calibrated < 0:
                    negative_count += 1
                print(f"{raw:6.2f} -> {calibrated:8.4f} ({status})")
            
            print(f"Negative values: {negative_count}/{len(raw_values)} ({100*negative_count/len(raw_values):.1f}%)")

def test_physical_constraints():
    """Test what physical constraints should apply to each property"""
    
    constraints = {
        'Tg': {'description': 'Glass Transition Temperature', 'units': 'K', 'can_be_negative': True},
        'FFV': {'description': 'Free Fractional Volume', 'units': 'fraction', 'range': [0, 1]},
        'Tc': {'description': 'Crystallization Temperature', 'units': 'K', 'can_be_negative': True},
        'Density': {'description': 'Density', 'units': 'g/cm³', 'must_be_positive': True},
        'Rg': {'description': 'Radius of Gyration', 'units': 'Å', 'must_be_positive': True}
    }
    
    print("\nPhysical constraints for properties:")
    print("=" * 50)
    for task, info in constraints.items():
        print(f"{task}: {info['description']} ({info['units']})")
        if 'range' in info:
            print(f"  Valid range: {info['range']}")
        elif 'must_be_positive' in info and info['must_be_positive']:
            print(f"  Must be positive")
        elif 'can_be_negative' in info and info['can_be_negative']:
            print(f"  Can be negative")
        print()

if __name__ == "__main__":
    test_calibration_ranges()
    test_physical_constraints()