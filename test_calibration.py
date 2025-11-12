import sys
import os
sys.path.append('kaggle-NeurIPS-polymer-prediction-solution/src')

# Test the calibration process
from model import load_calibrators, process_smi_for_inference, load_model, CFG
import torch
import numpy as np

# Load calibrators
calibrators = load_calibrators()
print(f"Calibrators loaded: {calibrators is not None}")
if calibrators:
    print(f"Calibrators keys: {list(calibrators.keys())}")

# Load model
model = load_model()
print(f"Model loaded: {model is not None}")

# Process a test SMILES
smiles = "*CC(*)C(=O)Oc1ccccc1"
graph_data = process_smi_for_inference(smiles)
print(f"Graph data processed: {graph_data is not None}")

if graph_data:
    # Prepare data for model
    if hasattr(graph_data, 'x') and graph_data.x is not None:
        graph_data.batch = torch.zeros(graph_data.x.shape[0], dtype=torch.long)
    else:
        graph_data.batch = torch.zeros(1, dtype=torch.long)
        
    # Ensure morgan_fp is properly shaped
    if not hasattr(graph_data, 'morgan_fp') or graph_data.morgan_fp is None:
        # Create a dummy morgan fingerprint if not present
        graph_data.morgan_fp = torch.zeros(1, CFG.MORGAN_FP_DIM)
    
    # Get predictions from model
    with torch.no_grad():
        model.eval()
        pred_tensor = model(graph_data)
        print(f"Raw model output: {pred_tensor}")
        
        # Convert tensor output to dictionary format
        if isinstance(pred_tensor, torch.Tensor):
            # Model returns a tensor with predictions for all targets
            pred_values = pred_tensor.squeeze()
            if pred_values.dim() == 0:
                # Single value
                raw_predictions = {CFG.TARGETS[0]: float(pred_values.item())}
            elif pred_values.dim() == 1:
                # Multiple values
                raw_predictions = {}
                for i, task in enumerate(CFG.TARGETS):
                    if i < len(pred_values):
                        raw_predictions[task] = float(pred_values[i].item())
                    else:
                        raw_predictions[task] = 0.0
            else:
                # Unexpected shape
                raw_predictions = {task: 0.0 for task in CFG.TARGETS}
        else:
            # Model returns dictionary (fallback)
            raw_predictions = pred_tensor if isinstance(pred_tensor, dict) else {task: 0.0 for task in CFG.TARGETS}
        
        print(f"Raw predictions: {raw_predictions}")
        
        # Apply calibration if available
        if calibrators is not None:
            predictions = {}
            for task in CFG.TARGETS:
                if task in raw_predictions and task in calibrators:
                    # Apply calibration
                    raw_value = raw_predictions[task]
                    print(f"Calibrating {task}: {raw_value}")
                    calibrated_value = calibrators[task].predict([[raw_value]])[0]
                    predictions[task] = float(calibrated_value)
                    print(f"Calibrated {task}: {calibrated_value}")
                else:
                    # Use raw prediction if no calibration available
                    predictions[task] = raw_predictions.get(task, 0.0)
        else:
            # Use raw predictions if no calibrators available
            predictions = raw_predictions
            
        print(f"Final predictions: {predictions}")