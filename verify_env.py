import sys
import torch
print(f"Python Path: {sys.executable}")
print(f"CUDA Available: {torch.cuda.is_available()}")