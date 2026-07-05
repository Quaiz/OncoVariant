import sys
import os

print(" Python executable path:")
print(sys.executable)

print("\n Python version:")
print(sys.version)

print("\n Current working directory:")
print(os.getcwd())

print("\n Environment variables (conda related):")
for k, v in os.environ.items():
    if "CONDA" in k or "PATH" in k:
        print(f"{k} = {v}")
