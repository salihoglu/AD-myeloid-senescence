"""Non-mutating environment and dataset checks."""
import os
import shutil
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
print("Python", sys.version.split()[0])
print("CPUs", os.cpu_count())
free = shutil.disk_usage(root).free
print("Disk available GiB", round(free / (1024 ** 3), 2))
assert sys.version_info >= (3, 10)
assert free > 1024 ** 3
for module in ("numpy", "pandas", "scipy", "openpyxl", "xlrd", "matplotlib",
               "rdata", "xarray", "h5py"):
    __import__(module)
print("Required Python packages: importable")
