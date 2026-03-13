import argparse
import torch
import sys
from src.core.kernel import VerifiedKernel, FormalVerificationError

def main():
    parser = argparse.ArgumentParser(description="Neuro-symbolic PCC System")
    parser.add_argument("--inputs", type=float, nargs='+', default=[0.5, 0.5], help="Input features (list of floats)")
    parser.add_argument("--max-threshold", type=float, default=10.0, help="Max safety threshold")
    parser.add_argument("--min-threshold", type=float, default=-10.0, help="Min safety threshold")
    args = parser.parse_args()

    print("-" * 50)
    print("Neuro-symbolic PCC Inference System")
    print("-" * 50)
    print(f"Inputs: {args.inputs}")
    
    # Initialize Kernel with params
    kernel = VerifiedKernel(max_threshold=args.max_threshold, min_threshold=args.min_threshold)
    
    print(f"Safety Constraints: {args.min_threshold} < Output < {args.max_threshold}")
    
    input_tensor = torch.tensor(args.inputs, dtype=torch.float32)
    
    try:
        result = kernel.predict_and_verify(input_tensor)
        
        print("\n" + "="*20 + " RESULTS " + "="*20)
        print(f"Neural Output:     {result['prediction']:.6f}")
        print(f"Status:            \033[92m{result['status']}\033[0m") # Green
        print(f"Proof Witness:     {result['proof']}")
        print(f"Kernel Signature:  Verified by {result['verification_backend']}")
        print("="*49)
        
    except FormalVerificationError as e:
        print("\n" + "!"*20 + " ALERT " + "!"*20)
        print(f"\033[91m{str(e)}\033[0m") # Red
        print("Execution HALTED by Verified Kernel.")
        print("!"*47)
        sys.exit(1)

if __name__ == "__main__":
    main()
