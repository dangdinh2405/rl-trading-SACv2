"""
Check GPU availability and CUDA setup
"""
import torch
import sys

print("="*60)
print("GPU Availability Check")
print("="*60)

# Check CUDA availability
cuda_available = torch.cuda.is_available()
print(f"\nCUDA Available: {cuda_available}")

if cuda_available:
    # GPU details
    gpu_count = torch.cuda.device_count()
    print(f"Number of GPUs: {gpu_count}")
    
    for i in range(gpu_count):
        gpu_name = torch.cuda.get_device_name(i)
        gpu_memory = torch.cuda.get_device_properties(i).total_memory / 1e9
        print(f"\nGPU {i}:")
        print(f"  Name: {gpu_name}")
        print(f"  Total Memory: {gpu_memory:.2f} GB")
    
    # Current device
    current_device = torch.cuda.current_device()
    print(f"\nCurrent CUDA Device: {current_device}")
    print(f"Device Name: {torch.cuda.get_device_name(current_device)}")
    
    # Test tensor on GPU
    try:
        test_tensor = torch.randn(1000, 1000).cuda()
        result = test_tensor @ test_tensor.T
        print("\n✅ GPU Test: Successfully created and computed tensor on GPU")
        del test_tensor, result
        torch.cuda.empty_cache()
    except Exception as e:
        print(f"\n❌ GPU Test Failed: {e}")
    
    print("\n" + "="*60)
    print("✅ Your RTX 4070 will be used for training!")
    print("="*60)
else:
    print("\n" + "="*60)
    print("❌ CUDA not available - will use CPU")
    print("="*60)
    print("\nTroubleshooting:")
    print("1. Check PyTorch installation: pip install torch --index-url https://download.pytorch.org/whl/cu121")
    print("2. Verify CUDA drivers are installed")
    print("3. Check NVIDIA GPU is enabled in Device Manager")

print(f"\nPyTorch Version: {torch.__version__}")
print(f"CUDA Version (compiled): {torch.version.cuda if cuda_available else 'N/A'}")
