import unittest
import torch
from src.core.kernel import VerifiedKernel, FormalVerificationError

class TestVerifier(unittest.TestCase):
    def setUp(self):
        self.kernel = VerifiedKernel()
        
    def test_safe_inference(self):
        """Test a case that should be safe."""
        # Use small inputs
        inputs = torch.tensor([0.1, 0.1])
        try:
            result = self.kernel.predict_and_verify(inputs)
            self.assertEqual(result['status'], "SAFE")
        except FormalVerificationError:
            self.fail("Kernel rejected a safe input!")

    def test_unsafe_inference_max(self):
        """Test a case that breaks max threshold."""
        # Set a ridiculously low MAX threshold to force failure (Output must be < -100)
        # If output is -0.5, it fails check (-0.5 >= -100 is True... wait. Unsafe if Output >= Max)
        # If Max = -100. Output = -0.5. -0.5 >= -100 is TRUE. So Unsafe.
        self.kernel.proofer.max_threshold = -100.0 
        
        inputs = torch.tensor([1.0, 1.0])
        
        with self.assertRaises(FormalVerificationError):
            self.kernel.predict_and_verify(inputs)

    def test_unsafe_inference_min(self):
        """Test a case that breaks min threshold."""
        # Set a ridiculously high MIN threshold to force failure.
        # Safe if: Min < Output < Max
        # Unsafe if: Output <= Min
        # If Min = 100. Output = -0.5. -0.5 <= 100 is TRUE. So Unsafe.
        self.kernel.proofer.min_threshold = 100.0
        
        inputs = torch.tensor([1.0, 1.0])
        
        with self.assertRaises(FormalVerificationError):
            self.kernel.predict_and_verify(inputs)
            
    def test_boundary_condition(self):
        """Test near the boundary."""
        # This depends on the random weights, let's just check it runs
        inputs = torch.tensor([10.0, 10.0])
        try:
            # We don't know if it's safe or not without running, but
            # we want to ensure it either returns or raises, not crashes.
            self.kernel.predict_and_verify(inputs)
        except FormalVerificationError:
            pass # Acceptable response

if __name__ == '__main__':
    unittest.main()
