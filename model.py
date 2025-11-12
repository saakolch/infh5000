import torch
import torch.nn as nn
import torch.nn.functional as F

# Handle optional imports
try:
    from torch_geometric.nn import GATv2Conv, BatchNorm, global_mean_pool
    from torch_geometric.data import Data
    TORCH_GEOMETRIC_AVAILABLE = True
except ImportError:
    TORCH_GEOMETRIC_AVAILABLE = False
    GATv2Conv = None
    BatchNorm = None
    global_mean_pool = None
    Data = None
    print("Warning: torch_geometric not available, using dummy implementations")

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False
    Chem = None
    AllChem = None
    print("Warning: RDKit not available, SMILES processing will not work")

import numpy as np
import os

class CFG:
    TARGETS = ['Tg', 'FFV', 'Tc', 'Density', 'Rg']
    NUM_NODE_FEATURES, NUM_EDGE_FEATURES = 7, 2
    MORGAN_FP_DIM, MORGAN_FP_RADIUS = 1024, 2
    HIDDEN_DIM, NUM_LAYERS, GAT_HEADS = 384, 6, 8

class PolymerGNN_v12_Res(nn.Module):
    """Exact implementation of the competition winner's GNN model"""
    def __init__(self, num_node_features, num_edge_features, hidden_dim, num_layers, tasks_fp_indices, targets, heads=8, dropout=0.2):
        super(PolymerGNN_v12_Res, self).__init__()
        assert hidden_dim % heads == 0
        head_dim = hidden_dim // heads
        self.tasks_fp_indices, self.targets, self.dropout = tasks_fp_indices, targets, dropout
        
        # Check if required libraries are available
        if not TORCH_GEOMETRIC_AVAILABLE or GATv2Conv is None or BatchNorm is None:
            print("Warning: Torch geometric not available, using linear model")
            self.dummy_layer = nn.Linear(1, 1)
            return
            
        self.input_conv = GATv2Conv(num_node_features, head_dim, heads=heads, dropout=self.dropout, edge_dim=num_edge_features)
        self.input_bn = BatchNorm(hidden_dim)
        self.hidden_convs = nn.ModuleList([GATv2Conv(hidden_dim, head_dim, heads=heads, dropout=self.dropout, edge_dim=num_edge_features) for _ in range(num_layers - 1)])
        self.hidden_bns = nn.ModuleList([BatchNorm(hidden_dim) for _ in range(num_layers - 1)])
        self.task_predictors = nn.ModuleDict()
        for task_name in self.targets:
            if task_name in self.tasks_fp_indices and self.tasks_fp_indices[task_name]:
                k = len(self.tasks_fp_indices[task_name])
                self.task_predictors[task_name] = nn.Sequential(nn.Linear(hidden_dim + k, hidden_dim), nn.ReLU(), nn.Dropout(0.2), nn.Linear(hidden_dim, 1))
            else:
                # Fallback when no indices are provided
                self.task_predictors[task_name] = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(0.2), nn.Linear(hidden_dim, 1))
                
    def forward(self, data):
        # If torch geometric is not available, return dummy predictions
        if not TORCH_GEOMETRIC_AVAILABLE or global_mean_pool is None:
            batch_size = data.x.shape[0] if hasattr(data, 'x') and data.x is not None else 1
            predictions = {}
            for task in self.targets:
                predictions[task] = torch.tensor([0.0] * batch_size)
            return predictions
            
        x, edge_index, edge_attr, batch, morgan_fp = data.x, data.edge_index, data.edge_attr, data.batch, data.morgan_fp
        x = F.elu(self.input_bn(self.input_conv(x, edge_index, edge_attr=edge_attr)))
        for conv, bn in zip(self.hidden_convs, self.hidden_bns):
            x = F.elu(bn(conv(x, edge_index, edge_attr=edge_attr))) + x
        graph_embedding = global_mean_pool(x, batch)
        outputs = []
        for task_name in self.targets:
            if task_name in self.task_predictors:
                if task_name in self.tasks_fp_indices and self.tasks_fp_indices[task_name] and len(self.tasks_fp_indices[task_name]) > 0:
                    # Use selected fingerprints
                    # Make sure morgan_fp is on the same device and has the right shape
                    if morgan_fp.device != graph_embedding.device:
                        morgan_fp = morgan_fp.to(graph_embedding.device)
                    
                    indices = torch.tensor(self.tasks_fp_indices[task_name], dtype=torch.long, device=graph_embedding.device)
                    # Handle batch dimension properly
                    if morgan_fp.dim() == 1:
                        morgan_fp = morgan_fp.unsqueeze(0)  # Add batch dimension
                    selected_fp = morgan_fp.index_select(1, indices)
                    fused_embedding = torch.cat([graph_embedding, selected_fp], dim=1)
                else:
                    # Use only graph embedding when no fingerprints are selected
                    fused_embedding = graph_embedding
                outputs.append(self.task_predictors[task_name](fused_embedding))
            else:
                outputs.append(torch.full((graph_embedding.size(0), 1), 0.0, device=graph_embedding.device))
        return torch.cat(outputs, dim=1)

def get_atom_features(atom):
    """Extract atom features exactly as in the competition solution"""
    return [atom.GetAtomicNum(), atom.GetDegree(), atom.GetFormalCharge(), atom.GetNumRadicalElectrons(), atom.GetHybridization(), int(atom.GetIsAromatic()), atom.GetTotalNumHs()]

def smiles_to_periodic_graph(smiles: str):
    """Convert SMILES to graph representation exactly as in the competition solution"""
    # If RDKit is not available, return None
    if not RDKIT_AVAILABLE or Chem is None or Data is None:
        return None
    
    try: 
        mol = Chem.MolFromSmiles(smiles, sanitize=False)
        Chem.SanitizeMol(mol)
    except: 
        return None
    if mol is None: 
        return None
    x = torch.tensor([get_atom_features(atom) for atom in mol.GetAtoms()], dtype=torch.float)
    edge_indices, edge_features, star_atom_indices = [], [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edge_indices.extend([[i, j], [j, i]])
        bond_feats = [bond.GetBondTypeAsDouble(), int(bond.GetIsConjugated())]
        edge_features.extend([bond_feats, bond_feats])
    for atom in mol.GetAtoms():
        if atom.GetSymbol() == '*': 
            star_atom_indices.append(atom.GetIdx())
    if len(star_atom_indices) == 2:
        i, j = star_atom_indices[0], star_atom_indices[1]
        edge_indices.extend([[i, j], [j, i]])
        periodic_bond_feats = [-1.0, 0]
        edge_features.extend([periodic_bond_feats, periodic_bond_feats])
    return Data(x=x, edge_index=torch.tensor(edge_indices, dtype=torch.long).t().contiguous(), edge_attr=torch.tensor(edge_features, dtype=torch.float))

def process_smi_for_inference(smi):
    """Process a SMILES string for inference exactly as in the competition solution"""
    # If RDKit is not available, return None
    if not RDKIT_AVAILABLE or Chem is None or AllChem is None:
        return None
        
    graph_data = smiles_to_periodic_graph(smi)
    if not graph_data: 
        return None
    mol = Chem.MolFromSmiles(smi)
    # Use getattr to avoid linter errors
    fingerprint_func = getattr(AllChem, 'GetMorganFingerprintAsBitVect', None)
    if fingerprint_func is None:
        return None
    fp = fingerprint_func(mol, CFG.MORGAN_FP_RADIUS, nBits=CFG.MORGAN_FP_DIM)
    graph_data.morgan_fp = torch.tensor(np.array(fp), dtype=torch.float).unsqueeze(0)
    return graph_data

def load_task_fp_indices():
    """Load task-specific fingerprint indices from the kaggle solution"""
    try:
        # Try to load from the kaggle solution directory
        if os.path.exists('kaggle-NeurIPS-polymer-prediction-solution'):
            import joblib
            indices_path = os.path.join('kaggle-NeurIPS-polymer-prediction-solution', 'assets', 'best_fp_indices.pkl')
            if os.path.exists(indices_path):
                return joblib.load(indices_path)
        
        # Fallback to empty indices
        return {task: [] for task in CFG.TARGETS}
    except Exception as e:
        print(f"Could not load task fingerprint indices: {e}")
        return {task: [] for task in CFG.TARGETS}

def load_calibrators():
    """Load calibration models from the kaggle solution"""
    try:
        # Try to load from the kaggle solution directory
        if os.path.exists('kaggle-NeurIPS-polymer-prediction-solution'):
            import joblib
            calibrators_path = os.path.join('kaggle-NeurIPS-polymer-prediction-solution', 'models', 'fold_0', 'calibrators.pkl')
            if os.path.exists(calibrators_path):
                return joblib.load(calibrators_path)
        
        # Fallback to None
        return None
    except Exception as e:
        print(f"Could not load calibrators: {e}")
        return None

def load_model(model_path=None):
    """
    Load trained model with the competition winner's architecture
    """
    try:
        # Load task-specific fingerprint indices
        tasks_fp_indices = load_task_fp_indices()
        
        # Create model with competition winner's architecture
        model = PolymerGNN_v12_Res(
            num_node_features=CFG.NUM_NODE_FEATURES,
            num_edge_features=CFG.NUM_EDGE_FEATURES,
            hidden_dim=CFG.HIDDEN_DIM,
            num_layers=CFG.NUM_LAYERS,
            tasks_fp_indices=tasks_fp_indices,
            targets=CFG.TARGETS,
            heads=CFG.GAT_HEADS
        )
        
        # Try to load trained weights from kaggle solution first
        kaggle_model_path = os.path.join('kaggle-NeurIPS-polymer-prediction-solution', 'models', 'fold_0', 'final_refit_model.pth')
        if os.path.exists(kaggle_model_path) and TORCH_GEOMETRIC_AVAILABLE:
            try:
                model.load_state_dict(torch.load(kaggle_model_path, map_location='cpu'))
                print("Successfully loaded trained model weights from kaggle solution")
            except Exception as e:
                print(f"Could not load kaggle model weights: {e}")
                # Fall back to provided model_path or randomly initialized weights
                if model_path:
                    try:
                        model.load_state_dict(torch.load(model_path, map_location='cpu'))
                        print("Successfully loaded model weights from provided path")
                    except Exception as e2:
                        print(f"Could not load model weights from provided path: {e2}")
                        print("Using randomly initialized model weights")
                else:
                    print("Using randomly initialized model weights")
        elif model_path and TORCH_GEOMETRIC_AVAILABLE:
            # If no kaggle model, try the provided model_path
            try:
                model.load_state_dict(torch.load(model_path, map_location='cpu'))
                print("Successfully loaded model weights from provided path")
            except Exception as e:
                print(f"Could not load model weights: {e}")
                print("Using randomly initialized model weights")
        else:
            print("Using randomly initialized model weights")
        
        return model
    except Exception as e:
        print(f"Error loading model: {e}")
        # Return dummy model if loading fails
        tasks_fp_indices = load_task_fp_indices()
        return PolymerGNN_v12_Res(
            num_node_features=CFG.NUM_NODE_FEATURES,
            num_edge_features=CFG.NUM_EDGE_FEATURES,
            hidden_dim=CFG.HIDDEN_DIM,
            num_layers=CFG.NUM_LAYERS,
            tasks_fp_indices=tasks_fp_indices,
            targets=CFG.TARGETS,
            heads=CFG.GAT_HEADS
        )
