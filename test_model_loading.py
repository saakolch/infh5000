import sys
sys.path.append('kaggle-NeurIPS-polymer-prediction-solution/src')

from model import load_model, process_smi_for_inference
import torch

def test_model_loading():
    print("Testing model loading...")
    
    # Load the model
    model = load_model()
    print(f"Model loaded: {model is not None}")
    
    if model:
        # Test with a simple SMILES
        smiles = "*CC*"
        print(f"Testing with SMILES: {smiles}")
        
        # Process the SMILES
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
                from model import CFG
                graph_data.morgan_fp = torch.zeros(1, CFG.MORGAN_FP_DIM)
            
            # Test model prediction
            with torch.no_grad():
                model.eval()
                try:
                    pred_tensor = model(graph_data)
                    print(f"Model prediction successful!")
                    print(f"Prediction tensor shape: {pred_tensor.shape}")
                    print(f"Prediction tensor: {pred_tensor}")
                    
                    # Convert to actual values
                    if pred_tensor.dim() == 1:
                        pred_values = pred_tensor.cpu().numpy()
                    elif pred_tensor.dim() == 2 and pred_tensor.shape[0] == 1:
                        pred_values = pred_tensor.squeeze(0).cpu().numpy()
                    else:
                        pred_values = pred_tensor[0].cpu().numpy()
                    
                    print(f"Prediction values: {pred_values}")
                    
                except Exception as e:
                    print(f"Error during prediction: {e}")

if __name__ == "__main__":
    test_model_loading()