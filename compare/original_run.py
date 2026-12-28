"""Run the original AirLLM once and print what it did as JSON.
Usage: original_run.py MODEL SHARDS DEVICE DTYPE COMPRESSION IDS NEW [LOGITS_OUT]   (DTYPE may be auto, COMPRESSION none)
Set KEEP_MEMORY=1 to turn off the clean-up AirLLM does after every layer."""
import contextlib
import json
import os
import sys
import time

import torch
from airllm import AutoModel

model, shards, device, dtype, comp, ids, new = sys.argv[1:8]
ids, new = [int(i) for i in ids.split(",")], int(new)
with contextlib.redirect_stdout(sys.stderr):
    t0 = time.perf_counter()
    m = AutoModel.from_pretrained(model, device=device, dtype=None if dtype == "auto" else getattr(torch, dtype),
                                  compression=None if comp == "none" else comp, layer_shards_saving_path=shards,
                                  clean_memory_per_layer="KEEP_MEMORY" not in os.environ)
    t1 = time.perf_counter()
    x = torch.tensor([ids], device=device)
    stamps = []

    class Clock:
        """transformers hands a streamer the prompt first, then each token as it is made."""
        def put(self, _): stamps.append(time.perf_counter())
        def end(self): pass

    with torch.no_grad():
        start = time.perf_counter()
        out = m.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=new, min_new_tokens=new, do_sample=False,
                         use_cache=True, streamer=Clock())
        out = (out if torch.is_tensor(out) else out.sequences)[0].tolist()[len(ids):]
        if len(sys.argv) > 8:
            m(x, use_cache=False).logits[0].float().cpu().numpy().tofile(sys.argv[8])
made = stamps[1:]
hwm = next(int(l.split()[1]) for l in open("/proc/self/status") if l.startswith("VmHWM")) / 1e6
print(json.dumps({"load_s": round(t1 - t0, 2), "first_s": round(made[0] - start, 2), "per_token_s": round((made[-1] - made[0]) / (len(made) - 1), 3),
                  "peak_ram_gb": round(hwm, 2), "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device != "cpu" else 0, "ids": out}))
