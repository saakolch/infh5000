import requests
import time

def test_real_predictions():
    """Test that we're now getting real predictions from the trained model"""
    
    # Test SMILES that should give meaningful predictions
    test_smiles = [
        "*CC*",                    # Simple polymer
        "*CC(*)C*",               # Branched polymer
        "*c1ccccc1*",             # Polystyrene-like
        "*CC(*)C(=O)Oc1ccccc1",   # Polymer with ester group
    ]
    
    url = "http://127.0.0.1:8006/predict"
    
    print("Testing real predictions from trained model:")
    print("=" * 60)
    
    for smiles in test_smiles:
        try:
            start_time = time.time()
            response = requests.post(url, json={"smiles": smiles})
            end_time = time.time()
            
            if response.status_code == 200:
                result = response.json()
                predictions = result.get("predictions", {})
                processing_time = result.get("processing_time", "N/A")
                
                print(f"SMILES: {smiles}")
                print(f"Processing time: {processing_time}")
                print("Predictions:")
                for prop, value in predictions.items():
                    print(f"  {prop}: {value:.4f}")
                print(f"  Prediction range: [{min(predictions.values()):.4f}, {max(predictions.values()):.4f}]")
                print()
            else:
                print(f"Error for {smiles}: {response.status_code}")
                print(f"Response: {response.text}")
        except Exception as e:
            print(f"Error testing {smiles}: {e}")
        
        # Small delay to avoid overwhelming the server
        time.sleep(0.5)

def test_prediction_consistency():
    """Test that the same SMILES gives consistent predictions"""
    
    smiles = "*CC*"
    url = "http://127.0.0.1:8006/predict"
    
    print("Testing prediction consistency:")
    print("=" * 40)
    
    predictions_list = []
    for i in range(3):
        try:
            response = requests.post(url, json={"smiles": smiles})
            if response.status_code == 200:
                result = response.json()
                predictions = result.get("predictions", {})
                predictions_list.append(predictions)
                print(f"Run {i+1}: {predictions}")
        except Exception as e:
            print(f"Error in run {i+1}: {e}")
        time.sleep(0.1)
    
    # Check consistency
    if len(predictions_list) >= 2:
        first_pred = predictions_list[0]
        consistent = True
        for pred in predictions_list[1:]:
            for prop in first_pred:
                if abs(first_pred[prop] - pred[prop]) > 0.001:  # Small tolerance
                    consistent = False
                    break
            if not consistent:
                break
        
        print(f"Predictions consistent: {consistent}")

if __name__ == "__main__":
    test_real_predictions()
    print()
    test_prediction_consistency()