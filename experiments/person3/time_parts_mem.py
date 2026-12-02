"""
time_parts_mem.py - run time_parts.py unchanged, then record peak GPU memory for the run.

Same arguments as time_parts.py. Writes <output_base_path>/mem.json:
  {"peak_allocated_mb": ..., "peak_reserved_mb": ..., "device": ...}
Peak covers the whole run (model load + all frames), which is what the report needs.

Run from the implicit-depth repo root, next to time_parts.py:
  python time_parts_mem.py <time_parts args> --output_base_path out_p3_every5_r1 ...
"""
import json, os, runpy, sys
import torch

out = sys.argv[sys.argv.index("--output_base_path") + 1]
torch.cuda.reset_peak_memory_stats()
runpy.run_path(os.path.join(os.getcwd(), "time_parts.py"), run_name="__main__")
torch.cuda.synchronize()
rec = {"peak_allocated_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1),
       "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 2**20, 1),
       "device": torch.cuda.get_device_name(0)}
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "mem.json"), "w") as fh:
    json.dump(rec, fh)
print("[time_parts_mem]", rec)
