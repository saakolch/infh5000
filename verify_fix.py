import requests
import time

def test_negative_density_fix():
    """Test that negative density values are now fixed"""
    
    # Test SMILES that previously produced negative density
    test_smiles = [
        "*CC(*)C(=O)Oc1ccccc1",
        "*CC(*)c1ccc(C(=O)O)c(C(=O)O)c1", 
        "*C(=O)O*"
    ]
    
    url = "http://127.0.0.1:8005/predict"  # Updated port
    
    print("Testing negative density fix:")
    print("=" * 50)
    
    for smiles in test_smiles:
        try:
            response = requests.post(url, json={"smiles": smiles})
            if response.status_code == 200:
                result = response.json()
                predictions = result.get("predictions", {})
                density = predictions.get("Density", 0.0)
                print(f"SMILES: {smiles}")
                print(f"  Density: {density:.4f} g/cm³ ({'FIXED' if density > 0 else 'STILL NEGATIVE'})")
                if density <= 0:
                    print(f"  WARNING: Density is still not positive!")
                
                # Check other constrained properties
                ffv = predictions.get("FFV", 0.0)
                rg = predictions.get("Rg", 0.0)
                print(f"  FFV: {ffv:.4f} ({'OK' if 0 <= ffv <= 1 else 'OUT OF RANGE'})")
                print(f"  Rg: {rg:.4f} Å ({'FIXED' if rg > 0 else 'STILL NEGATIVE'})")
                if rg <= 0:
                    print(f"  WARNING: Rg is still not positive!")
                print()
            else:
                print(f"Error for {smiles}: {response.status_code}")
        except Exception as e:
            print(f"Error testing {smiles}: {e}")
        
        # Small delay to avoid overwhelming the server
        time.sleep(0.5)

if __name__ == "__main__":
    test_negative_density_fix()