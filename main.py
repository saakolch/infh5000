from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import torch
import numpy as np
from model import load_model, process_smi_for_inference, CFG, load_calibrators
import os
import time

app = FastAPI(title="Polymer Property Predictor", version="1.0.0")

# Global model cache
models = {}
cache = {}
calibrators = None

class SMILESRequest(BaseModel):
    smiles: str

def initialize_models():
    """Load all trained models and calibrators"""
    global models, calibrators
    model_dir = "trained_models"
    
    # For now, we'll create a single model with the competition winner's architecture
    # In practice, you would load actual trained models
    model_path = os.path.join(model_dir, "model_fold_1.pth")
    models["competition_model"] = load_model(model_path)
    
    # Load calibrators
    calibrators = load_calibrators()
    print(f"Calibrators loaded: {calibrators is not None}")
    if calibrators:
        print(f"Calibrators keys: {list(calibrators.keys())}")

@app.on_event("startup")
async def startup_event():
    """Initialize models on startup"""
    initialize_models()

@app.get("/", response_class=HTMLResponse)
async def read_root():
    """Serve the frontend interface"""
    with open("index.html", "r") as file:
        html_content = file.read()
    return HTMLResponse(content=html_content, status_code=200)

@app.post("/predict")
async def predict_properties(request: SMILESRequest):
    """Predict polymer properties from SMILES"""
    smiles = request.smiles.strip()
    
    # Check cache first
    cache_key = smiles
    if cache_key in cache:
        return cache[cache_key]
    
    # Validate SMILES
    if not smiles:
        raise HTTPException(status_code=400, detail="SMILES string is required")
    
    # Start timing
    start_time = time.time()
    
    # Process SMILES to graph representation
    graph_data = process_smi_for_inference(smiles)
    if graph_data is None:
        raise HTTPException(status_code=400, detail="Invalid SMILES string or processing failed")
    
    try:
        # Make predictions with the model
        predictions = {}
        
        # Use the competition winner's model
        model = list(models.values())[0]  # Get the first (and only) model
        
        with torch.no_grad():
            model.eval()
            # Prepare data for model (add batch information)
            if hasattr(graph_data, 'x') and graph_data.x is not None:
                graph_data.batch = torch.zeros(graph_data.x.shape[0], dtype=torch.long)
            else:
                graph_data.batch = torch.zeros(1, dtype=torch.long)
                
            # Ensure morgan_fp is properly shaped
            if not hasattr(graph_data, 'morgan_fp') or graph_data.morgan_fp is None:
                # Create a dummy morgan fingerprint if not present
                graph_data.morgan_fp = torch.zeros(1, CFG.MORGAN_FP_DIM)
            
            # Get predictions from model
            pred_tensor = model(graph_data)
            # print(f"Raw model output: {pred_tensor}")
            
            # Convert tensor output to dictionary format following kaggle solution approach
            if isinstance(pred_tensor, torch.Tensor):
                # Model returns a tensor with predictions for all targets
                # The tensor should have shape [batch_size, num_targets] or [num_targets] for single sample
                if pred_tensor.dim() == 1:
                    # Single sample, multiple targets
                    pred_values = pred_tensor.cpu().numpy()
                elif pred_tensor.dim() == 2:
                    # Could be batched or single sample
                    if pred_tensor.shape[0] == 1:
                        # Batch with single sample
                        pred_values = pred_tensor.squeeze(0).cpu().numpy()
                    else:
                        # Multiple samples, take the first one
                        pred_values = pred_tensor[0].cpu().numpy()
                else:
                    # Unexpected shape, try to handle gracefully
                    if hasattr(pred_tensor, 'cpu'):
                        pred_values = pred_tensor.cpu().numpy()
                        if pred_values.ndim > 1:
                            pred_values = pred_values[0]  # Take first sample
                    else:
                        pred_values = np.zeros(len(CFG.TARGETS))
                
                # Create raw predictions dictionary
                raw_predictions = {}
                for i, task in enumerate(CFG.TARGETS):
                    if i < len(pred_values):
                        raw_predictions[task] = float(pred_values[i])
                    else:
                        raw_predictions[task] = 0.0
            else:
                # Model returns dictionary (fallback)
                raw_predictions = pred_tensor if isinstance(pred_tensor, dict) else {task: 0.0 for task in CFG.TARGETS}
            
            # print(f"Raw predictions: {raw_predictions}")
            # print(f"Calibrators available: {calibrators is not None}")
            
            # Apply calibration if available, following kaggle solution approach
            if calibrators is not None:
                predictions = {}
                # Convert raw predictions to array format for calibration
                raw_values_array = np.array([raw_predictions[task] for task in CFG.TARGETS])
                
                # Apply calibration for each task
                calibrated_values = np.copy(raw_values_array)
                for i, task in enumerate(CFG.TARGETS):
                    if task in calibrators:
                        # Apply calibration following kaggle approach
                        raw_value = raw_values_array[i]
                        # print(f"Calibrating {task}: {raw_value}")
                        calibrated_value = calibrators[task].predict([[raw_value]])[0]
                        predictions[task] = float(calibrated_value)
                        # print(f"Calibrated {task}: {calibrated_value}")
                    else:
                        # Use raw prediction if no calibration available
                        predictions[task] = raw_predictions[task]
            else:
                # Use raw predictions if no calibrators available
                predictions = raw_predictions
            
            # Post-process to ensure physically meaningful values
            # Density must be positive - use a more realistic minimum value
            if 'Density' in predictions and predictions['Density'] < 0:
                predictions['Density'] = 0.8  # More realistic minimum density for polymers (g/cm³)
            
            # FFV should be between 0 and 1
            if 'FFV' in predictions:
                predictions['FFV'] = max(0.0, min(1.0, predictions['FFV']))
            
            # Rg must be positive - use a more realistic minimum value
            if 'Rg' in predictions and predictions['Rg'] < 0:
                predictions['Rg'] = 1.0  # More realistic minimum radius of gyration (Å)

        # Calculate processing time
        processing_time = time.time() - start_time
        
        # Cache the result
        result = {
            "predictions": predictions,
            "processing_time": f"{processing_time:.3f} seconds"
        }
        cache[cache_key] = result
        
        return result
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8006)