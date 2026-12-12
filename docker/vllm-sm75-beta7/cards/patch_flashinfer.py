"""Guarded fix for FlashInfer 0.7.6.post1 multi-token host metadata."""
from pathlib import Path
import hashlib
import importlib.metadata

EXPECTED = "965fbf3addd75e1adfc7fec72a42ee3d8c723c15354f64b962e3a9f13892e28a"
HELPER = '''
@functools.lru_cache(maxsize=64)
def _sm75_pinned_qo_indptr(batch_size: int, q_len_per_req: int) -> torch.Tensor:
    # Multiplying the cached CPU arange creates a new, pageable tensor. The
    # async plan copy requires pinned storage. Allocate once per shape, never
    # mutate a shared range or overwrite a previous copy still in flight.
    return torch.arange(
        batch_size + 1, dtype=torch.int32, device="cpu", pin_memory=True
    ).mul_(q_len_per_req)


'''


def apply(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != EXPECTED:
        raise ValueError("FlashInfer decode.py is not the tested 0.7.6.post1 source")
    src = raw.decode()
    anchor = "qo_indptr_host = qo_indptr_host * q_len_per_req"
    fast = "\ndef fast_decode_plan("
    if src.count(anchor) != 3 or src.count(fast) != 1:
        raise ValueError("Unknown FlashInfer multi-token plan")
    # The first occurrence is consumed only on the host. The other two are
    # the full and fast H2D planning paths. Preserve blocking copies unchanged.
    pre, ordinary, hot = src.rsplit(anchor, 2)
    fix = ("qo_indptr_host = (_sm75_pinned_qo_indptr(batch_size, q_len_per_req)"
           " if non_blocking else qo_indptr_host * q_len_per_req)")
    src = (pre + fix + ordinary + fix + hot).replace(fast, "\n" + HELPER + "def fast_decode_plan(")
    compile(src, str(path), "exec")
    path.write_bytes(src.encode())


if __name__ == "__main__":
    fi = importlib.metadata.distribution("flashinfer-python")
    if fi.version != "0.7.6.post1":
        raise ValueError("Unexpected FlashInfer version")
    apply(Path(fi.locate_file("flashinfer/decode.py")))
