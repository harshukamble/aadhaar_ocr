
import importlib, sys
pkgs = ["transformers","datasets","accelerate","torch","tokenizers"]
for p in pkgs:
    try:
        m = importlib.import_module(p)
        print(p, m.__version__)
    except Exception as e:
        print(p, "NOT INSTALLED or import error:", e)

