#!/usr/bin/env python3
"""Drop non-PLE GPU weight shards (12..31) from OS page cache and pre-warm
ALL PLE shards (01..11, including shard_120..127 in model-00011!) into DDR4 RAM.
"""
import os
import time

model_dir = os.environ.get("MODEL_DIR", "/opt/models/Qwen4-35B-A3B-Heretic-FP8")

# Only evict shards 12..31 (pure GPU weights, zero PLE tensors!)
for i in range(12, 32):
    p = os.path.join(model_dir, f"model-{i:05d}-of-00033.safetensors")
    if os.path.exists(p):
        rp = os.path.realpath(p)
        try:
            fd = os.open(rp, os.O_RDONLY)
            sz = os.fstat(fd).st_size
            os.posix_fadvise(fd, 0, sz, os.POSIX_FADV_DONTNEED)
            os.close(fd)
        except Exception:
            pass

t0 = time.time()
total = 0
buf = bytearray(8 * 1024 * 1024)
# Read shard 11 first (contains shard_120..127 = 1.19 GiB PLE), then 01..10
for i in [11, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]:
    p = os.path.join(model_dir, f"model-{i:05d}-of-00033.safetensors")
    if not os.path.exists(p):
        continue
    with open(p, "rb") as f:
        while True:
            n = f.readinto(buf)
            if not n:
                break
            total += n
dt = time.time() - t0
print(
    f"Pre-warmed {total/1073741824:.2f} GiB PLE shards (01..11) into RAM page cache "
    f"in {dt:.1f}s ({total/1048576/dt:.0f} MB/s)"
)
