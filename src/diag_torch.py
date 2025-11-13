# diag_torch.py
import torch, sys, traceback

def safe_getattr(obj, name):
    try:
        return getattr(obj, name)
    except Exception:
        return None

print("Python executable:", sys.executable)
print("torch:", safe_getattr(torch, "__version__"))
print("torch.version.cuda:", safe_getattr(getattr(torch, "version", None), "cuda"))
print("cuda available:", torch.cuda.is_available())

if torch.cuda.is_available():
    try:
        print("device name:", torch.cuda.get_device_name(0))
    except Exception as e:
        print("device name error:", e)
    try:
        print("device compute capability:", torch.cuda.get_device_capability(0))
    except Exception as e:
        print("device capability error:", e)

# Try to print supported archs if available
try:
    archs = torch.cuda.get_arch_list()
    print("supported arch list:", archs)
except Exception:
    print("torch.cuda.get_arch_list() not available in this build")
