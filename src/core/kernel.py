import torch
import numpy as np
from src.models.core_net import SafetyNet
from src.evaluator.proof_generator import ProofGenerator

class FormalVerificationError(Exception):
    """Raised when the kernel rejects an output."""
    pass

class VerifiedKernel:
    """
    Minimalist kernel that intercepts operations and verifies proofs.
    """
    def __init__(self, model_path: str = None, max_threshold: float = 10.0, min_threshold: float = -10.0):
        """
        Initialize with a model.
        
        Args:
            model_path (str, optional): Path to load model weights.
            max_threshold (float): Max safety value.
            min_threshold (float): Min safety value.
        """
        self.model = SafetyNet()
        if model_path:
            self.model.load_state_dict(torch.load(model_path))
        self.model.eval()
        
        # Initialize the Proof Generator with current weights
        # In a real dynamic system, this would update if weights change.
        self.proofer = ProofGenerator(self.model.export_weights(), max_threshold=max_threshold, min_threshold=min_threshold)

    def predict_and_verify(self, input_tensor: torch.Tensor) -> dict:
        """
        Run inference, generate proof, and verify.
        
        Args:
            input_tensor (torch.Tensor): Input data.
            
        Returns:
            dict: Result containing output and status.
            
        Raises:
            FormalVerificationError: If verification fails.
        """
        # 1. Neural Inference
        with torch.no_grad():
            output_tensor = self.model(input_tensor)
            output_val = output_tensor.item()
            
        # 2. Convert input to numpy for prover
        input_np = input_tensor.numpy()
        if input_np.ndim > 1:
            input_np = input_np.flatten()
            
        # 3. Intercept & Verify
        # The Kernel "asks" the reasoner to prove this specific operation is safe
        is_safe, proof_msg = self.proofer.verify_inference(input_np, output_val)
        
        if not is_safe:
            raise FormalVerificationError(f"KERNEL REJECTION: {proof_msg}\nUnsafe Output Detected: {output_val}")
            
        # 4. Sign and Return
        return {
            "status": "SAFE",
            "proof": proof_msg,
            "prediction": output_val,
            "verification_backend": "Z3-Solver"
        }
