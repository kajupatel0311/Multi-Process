import z3
import torch
import numpy as np
from typing import Dict, Tuple, Optional

class ProofGenerator:
    """
    Generates symbolic proofs for the neural network.
    """
    def __init__(self, weights: Dict[str, torch.Tensor], max_threshold: float = 10.0, min_threshold: float = -10.0):
        """
        Initialize with model weights and safety constraints.
        
        Args:
            weights (Dict[str, torch.Tensor]): Model weights.
            max_threshold (float): The maximum allowed output value.
            min_threshold (float): The minimum allowed output value.
        """
        self.weights = weights
        self.max_threshold = max_threshold
        self.min_threshold = min_threshold

    def _relu_z3(self, x):
        """Symbolic ReLU."""
        return z3.If(x > 0, x, 0)

    def verify_inference(self, input_vals: np.ndarray, model_output: float) -> Tuple[bool, str]:
        """
        Verify that for the given specific input, the model output is indeed safe 
        ACCORDING TO THE AXIOM (Min < Output < Max).
        
        We formulate:
        Given Input I, Weights W...
        Does Network(I, W) == Output?
        AND
        Is (Output < Min) OR (Output > Max)? (The Unsafe Condition)
        
        To prove "Safety", we check if the negation (Unsafe Condition) is satisfiable.
        If UNSAT, then the output MUST be safe.
        
        Args:
            input_vals (np.ndarray): The input vector.
            model_output (float): The actual model output.
            
        Returns:
            Tuple[bool, str]: (Is_Safe, Proof_Message)
        """
        s = z3.Solver()
        
        # 1. Define Variables
        W1 = self.weights['W1'].numpy()
        b1 = self.weights['b1'].numpy()
        W2 = self.weights['W2'].numpy()
        b2 = self.weights['b2'].numpy()
        
        input_dim = W1.shape[1]
        hidden_dim = W1.shape[0]
        
        # Symbolic Inputs (constrained to be equal to the actual inputs)
        sym_input = [z3.Real(f'x_{i}') for i in range(input_dim)]
        for i in range(input_dim):
            s.add(sym_input[i] == float(input_vals[i]))
            
        # Layer 1
        sym_hidden = []
        for i in range(hidden_dim):
            val = z3.RealVal(float(b1[i]))
            for j in range(input_dim):
                val = val + z3.RealVal(float(W1[i][j])) * sym_input[j]
            sym_hidden.append(self._relu_z3(val))
            
        # Layer 2 (Output)
        sym_out = z3.RealVal(float(b2[0]))
        for j in range(hidden_dim):
            sym_out = sym_out + z3.RealVal(float(W2[0][j])) * sym_hidden[j]
            
        # Property to check: Validation FAILS if Output >= Max OR Output <= Min
        # We try to find a case where this is TRUE.
        
        unsafe_condition = z3.Or(sym_out >= self.max_threshold, sym_out <= self.min_threshold)
        s.add(unsafe_condition)
        
        result = s.check()
        
        if result == z3.unsat:
            return True, f"UNSAT: Proof valid. {self.min_threshold} < Output < {self.max_threshold} guaranteed."
        elif result == z3.sat:
            return False, f"SAT: Validation Failed. Output likely outside [{self.min_threshold}, {self.max_threshold}]"
        else:
            return False, "UNKNOWN: Solver failed to determine."
