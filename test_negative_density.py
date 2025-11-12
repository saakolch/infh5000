import sys
sys.path.append('kaggle-NeurIPS-polymer-prediction-solution/src')

from model import process_smi_for_inference, load_model, load_calibrators, CFG
import torch
import joblib
import numpy as np

def test_negative_density_smiles():
    # Test some SMILES that might produce negative density values
    test_smiles = [
        "*CC(*)C(=O)Oc1ccccc1",  # From previous issue
        "*CC(*)c1ccc(C(=O)O)c(C(=O)O)c1",  # From previous issue
        "*CC(*)C",  # Simple polymer
        "*C(=O)O*",  # Simple polymer
        "*c1ccccc1*",  # Polystyrene-like
    ]
    
    # Load model and calibrators
    model = load_model()
    calibrators = load_calibrators()
    
    print("Testing SMILES for density predictions:")
    print("=" * 60)
    
    for smiles in test_smiles:
        print(f"\nSMILES: {smiles}")
        
        # Process the SMILES
        graph_data = process_smi_for_inference(smiles)
        if not graph_data:
            print("  Failed to process SMILES")
            continue
            
        # Prepare data for model
        if hasattr(graph_data, 'x') and graph_data.x is not None:
            graph_data.batch = torch.zeros(graph_data.x.shape[0], dtype=torch.long)
        else:
            graph_data.batch = torch.zeros(1, dtype=torch.long)
            
        # Ensure morgan_fp is properly shaped
        if not hasattr(graph_data, 'morgan_fp') or graph_data.morgan_fp is None:
            graph_data.morgan_fp = torch.zeros(1, 1024)
        
        # Get predictions from model
        with torch.no_grad():
            model.eval()
            pred_tensor = model(graph_data)
            
            # Convert to dictionary
            if pred_tensor.dim() == 1:
                pred_values = pred_tensor.cpu().numpy()
            elif pred_tensor.dim() == 2 and pred_tensor.shape[0] == 1:
                pred_values = pred_tensor.squeeze(0).cpu().numpy()
            else:
                pred_values = pred_tensor[0].cpu().numpy()
            
            raw_predictions = {}
            for i, task in enumerate(CFG.TARGETS):
                if i < len(pred_values):
                    raw_predictions[task] = float(pred_values[i])
                else:
                    raw_predictions[task] = 0.0
            
            print(f"  Raw predictions: {raw_predictions}")
            
            # Apply calibration
            calibrated_predictions = {}
            if calibrators is not None:
                for task in CFG.TARGETS:
                    if task in raw_predictions and task in calibrators:
                        raw_value = raw_predictions[task]
                        calibrated_value = calibrators[task].predict([[raw_value]])[0]
                        calibrated_predictions[task] = float(calibrated_value)
                        print(f"  {task}: raw={raw_value:8.4f} -> calibrated={calibrated_value:8.4f} ({'NEGATIVE' if calibrated_value < 0 else 'POSITIVE'})")
                    else:
                        calibrated_predictions[task] = raw_predictions.get(task, 0.0)
                        print(f"  {task}: {calibrated_predictions[task]:8.4f} (uncalibrated)")
            else:
                calibrated_predictions = raw_predictions
                for task in CFG.TARGETS:
                    value = calibrated_predictions.get(task, 0.0)
                    print(f"  {task}: {value:8.4f} (uncalibrated)")

if __name__ == "__main__":
    test_negative_density_smiles()