"""
Bootstrap loader for compiled ZeroGPU Space.
Loads and executes `Backend/app.so` (or `Backend/app.cpython-*.so`) within this process.
"""
import os
import sys
import glob
import importlib.util

BACKEND_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Backend")

if not os.path.isdir(BACKEND_DIR):
    raise SystemExit(
        f"Error: '{BACKEND_DIR}' directory not found. "
        "Pastikan folder 'Backend' berisi file hasil kompilasi 'app.so' / 'app.cpython-310-x86_64-linux-gnu.so'."
    )

# 1. Insert Backend directory to the top of Python's search path & switch working directory
sys.path.insert(0, BACKEND_DIR)
os.chdir(BACKEND_DIR)

print(f"[bootstrap] python {sys.version.split()[0]} - searching for compiled app binary in Backend/ ...")

# 2. Look strictly inside Backend/ so we never accidentally load /app/app.py itself
candidates = sorted(
    glob.glob(os.path.join(BACKEND_DIR, "app.so"))
    + glob.glob(os.path.join(BACKEND_DIR, "app.cpython-*.so"))
)
if not candidates:
    raise ImportError(
        "Could not find the compiled 'app' binary module inside the Backend/ folder.\n"
        "Ensure the file is compiled for Linux x86_64 and matches the Space's Python version (3.10)."
    )

so_path = candidates[0]
spec = importlib.util.spec_from_file_location("app", so_path)
if spec is None or spec.loader is None:
    raise ImportError(f"Could not create module spec for: {so_path}")

print(f"[bootstrap] loading: {spec.origin}")

# 3. Load the binary module dynamically
compiled_app = importlib.util.module_from_spec(spec)

# 4. Simulate "__main__" (required for ZeroGPU decorators and launch block)
compiled_app.__name__ = "__main__"

print("[bootstrap] launching compiled app ...")

# 5. Execute the binary in the current process space
spec.loader.exec_module(compiled_app)
