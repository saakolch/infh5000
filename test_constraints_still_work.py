import requests
import time

def test_constraints_still_work():
    """Test that our physical constraints are still working with real predictions"""
    
    # Test SMILES that might produce edge case values
    test_smiles = [
        "*C*",        # Very simple polymer
        "*[N+](=O)[O-]*",  # Nitro compound
    ]
    
    url = "http://127.0.0.1:8006/predict"
    
    print("Testing that physical constraints still work:")
    print("=" * 50)
    
    for smiles in test_smiles:
        try:
            response = requests.post(url, json={"smiles": smiles})
            if response.status_code == 200:
                result = response.json()
                predictions = result.get("predictions", {})
                
                print(f"SMILES: {smiles}")
                for prop, value in predictions.items():
                    status = "OK"
                    if prop == "Density" and value < 0:
                        status = "VIOLATION - NEGATIVE DENSITY"
                    elif prop == "FFV" and (value < 0 or value > 1):
                        status = "VIOLATION - FFV OUT OF RANGE"
                    elif prop == "Rg" and value < 0:
                        status = "VIOLATION - NEGATIVE Rg"
                    
                    print(f"  {prop}: {value:.4f} ({status})")
                print()
            else:
                print(f"Error for {smiles}: {response.status_code}")
        except Exception as e:
            print(f"Error testing {smiles}: {e}")

if __name__ == "__main__":
    test_constraints_still_work()