import sys
sys.path.append('kaggle-NeurIPS-polymer-prediction-solution/src')

from model import process_smi_for_inference, load_model, CFG
import torch

def test_preprocessing():
    # Test SMILES from the issue
    smiles = "*CC(*)C(=O)Oc1ccccc1"
    
    print(f"Testing SMILES: {smiles}")
    
    # Process the SMILES
    graph_data = process_smi_for_inference(smiles)
    print(f"Graph data processed: {graph_data is not None}")
    
    if graph_data:
        print(f"X shape: {graph_data.x.shape if hasattr(graph_data, 'x') and graph_data.x is not None else 'N/A'}")
        print(f"Edge index shape: {graph_data.edge_index.shape if hasattr(graph_data, 'edge_index') and graph_data.edge_index is not None else 'N/A'}")
        print(f"Morgan FP shape: {graph_data.morgan_fp.shape if hasattr(graph_data, 'morgan_fp') and graph_data.morgan_fp is not None else 'N/A'}")
        print(f"Morgan FP sample values: {graph_data.morgan_fp[0, :10] if hasattr(graph_data, 'morgan_fp') and graph_data.morgan_fp is not None else 'N/A'}")  # First 10 values
        
        # Prepare data for model
        if hasattr(graph_data, 'x') and graph_data.x is not None:
            graph_data.batch = torch.zeros(graph_data.x.shape[0], dtype=torch.long)
        else:
            graph_data.batch = torch.zeros(1, dtype=torch.long)
            
        print(f"Batch shape: {graph_data.batch.shape}")
        
        # Load model and test
        model = load_model()
        print(f"Model loaded: {model is not None}")
        
        if model:
            with torch.no_grad():
                model.eval()
                pred_tensor = model(graph_data)
                print(f"Raw model output shape: {pred_tensor.shape if hasattr(pred_tensor, 'shape') else 'N/A'}")
                print(f"Raw model output: {pred_tensor}")
                
                # Convert to dictionary
                if isinstance(pred_tensor, torch.Tensor):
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
                            
                    print(f"Raw predictions: {raw_predictions}")

if __name__ == "__main__":
    test_preprocessing()