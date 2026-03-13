import torch
import torch.nn as nn
from typing import Tuple, List, Dict

class SafetyNet(nn.Module):
    """
    A simple MLP that predicts a value based on inputs.
    Designed to simulate safety-critical sensor data processing.
    """
    def __init__(self, input_dim: int = 2, hidden_dim: int = 10, output_dim: int = 1):
        """
        Initialize the network.
        
        Args:
            input_dim (int): Input feature dimension.
            hidden_dim (int): Hidden layer dimension.
            output_dim (int): Output dimension (default 1 for scalar safety score).
        """
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.layer2 = nn.Linear(hidden_dim, output_dim)
        
        # Initialize with deterministic weights for reproducibility in demo
        torch.manual_seed(42)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x (torch.Tensor): Input tensor.
            
        Returns:
            torch.Tensor: Prediction.
        """
        x = self.layer1(x)
        x = self.relu(x)
        x = self.layer2(x)
        return x

    def export_weights(self) -> Dict[str, torch.Tensor]:
        """
        Export weights for symbolic reasoning.
        
        Returns:
            Dict[str, torch.Tensor]: Dictionary of weights and biases.
        """
        return {
            'W1': self.layer1.weight.detach(),
            'b1': self.layer1.bias.detach(),
            'W2': self.layer2.weight.detach(),
            'b2': self.layer2.bias.detach()
        }
