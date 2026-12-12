# SPDX-License-Identifier: Apache-2.0
"""One tiny GPU fixture for QSA row bytes, DCP-local attention and block return."""
import torch
from vllm import _custom_ops as ops
from vllm.models.qwen4_exp.nvidia.ops.qsa_nvfp4_sm75 import store, gather
from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention
from vllm.models.qwen4_exp.nvidia.ops.qsa_dcp import qsa_localize_packed_dcp_indices


def reference(src):
    # Independent eager implementation of Qwen4 _store_qat_row.
    x = src.cpu().float().view(-1, 16, 16)
    sf = (x.abs().amax(-1) * (1.0 / 6.0)).clamp(2**-9, 448).to(torch.float8_e4m3fn)
    table = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6])
    dist = (x[..., None].abs() - sf.float()[:, :, None, None] * table).abs()
    code = dist.argmin(-1)
    higher = (code + 1).clamp_max(7)
    tied = dist.gather(-1, higher[..., None]).squeeze(-1) == dist.amin(-1)
    code = torch.where(tied & (code % 2 == 1), higher, code)
    dequant = torch.copysign(table[code] * sf.float()[:, :, None], x)
    code = (code | (x.signbit().long() << 3)).reshape(-1, 256).byte()
    data = code[:, ::2] | (code[:, 1::2] << 4)
    return torch.cat((data, sf.view(torch.uint8)), 1), dequant.reshape(-1, 1, 256).half()


def swap(a, b):
    assert a.nbytes == b.nbytes
    ops.swap_blocks_batch(*[torch.tensor([i], dtype=torch.int64, device="cpu")
                            for i in (a.data_ptr(), b.data_ptr(), a.nbytes)])
    torch.cuda.synchronize()


def main():
    assert torch.cuda.get_device_capability() == (7, 5)
    torch.manual_seed(7)
    # Spare bytes after each page detect bad strides, bad slots and overrun.
    pages = torch.full((4, 16 * 288 + 128), 0xA5, dtype=torch.uint8, device='cuda')
    k, v = pages[:, :16 * 288].view(4, 16, 1, 288).split(144, -1)
    slots = torch.arange(100, dtype=torch.int64, device="cuda")[::2] // 2
    slots[-2:] = torch.tensor([-1, 64], device="cuda")
    expected = pages.cpu().clone()
    ref = []
    for j, cache in enumerate([k, v]):
        x = torch.randn((50, 1, 512), device='cuda', dtype=torch.float16)[:, :, ::2]
        x[0].zero_()
        x[1, 0, :16] = torch.tensor([0., -.0, .25, .75, 1.25, 1.75, 2.5, 3.5,
                                       5, 6, -.25, -.75, -1.25, -1.75, -2.5, -5])
        x[2, 0, 0] = 65504
        x[3] *= 2**-10
        store(cache, slots, x)
        packed, decoded = reference(x)
        expected[:3, :16 * 288].view(3, 16, 288)[:, :, 144*j:144*(j+1)] = packed[:48].view(3, 16, 144)
        ref.append(decoded[:48].cuda())
    actual = pages.cpu()
    if not torch.equal(expected, actual):
        ij = torch.nonzero(expected != actual)[0].tolist()
        raise ValueError((ij,expected[tuple(ij)],actual[tuple(ij)]))
    print("48 K/V rows, 13824 bytes and padding/invalid-slot sentinels match", flush=True)
    table = torch.arange(3, dtype=torch.int32, device="cuda")[None, :]
    for gpu, cpu in zip(gather(k, v, table, 0, 48), ref):
        torch.testing.assert_close(gpu, cpu, rtol=0, atol=0)
    packed = torch.full((8, 97), -1, device='cuda', dtype=torch.int32)
    packed[:, :96] = torch.arange(96, device='cuda')
    packed[:, -1] = torch.tensor([0, 1, 2, 33, 46, 65, 87, 96])
    q = torch.randn((8, 8, 256), device="cuda", dtype=torch.float16) * .15
    q[:, :, 0] = 0
    def run():
        output = []
        for rank in (0, 1):
            ids, count = qsa_localize_packed_dcp_indices(packed, 2, rank, 1)
            assert torch.equal(count, (packed[:, -1]+1-rank)//2)
            mask = torch.arange(48,device='cuda')[None,:] < count[:,None]
            assert torch.equal(ids[:, :48][mask],torch.arange(48,device='cuda').expand(8,48)[mask])
            actual, lse = qsa_sparse_paged_attention(
                q, k, v, ids, table, torch.zeros(8,device='cuda',dtype=torch.int32), False,
                output_gate=None, valid_counts=count, local_logical_indices=True, return_lse=True, nvfp4=True)
            scores = (q.float() @ ref[0][:,0,:].T.float() / 16).masked_fill(~mask[:,None,:], -torch.inf)
            target = scores.softmax(-1).nan_to_num().half().float() @ ref[1][:,0,:].float()
            torch.testing.assert_close(lse, scores.logsumexp(-1) / 0.69314718056, atol=0.002, rtol=0.001)
            torch.testing.assert_close(actual, target, atol=0.004, rtol=0.002)
            output.append((actual,lse))
        return output
    before = run()
    host = torch.empty(pages.shape[1], pin_memory=True, dtype=torch.uint8)
    swap(pages[1], host)
    pages[1].zero_()
    swap(host, pages[1])
    assert torch.equal(pages.cpu(), expected)
    for a, b in zip(before,run()):
        assert torch.equal(a[0],b[0]) and torch.equal(a[1],b[1])
    print("DCP2 local GQA/LSE, empty and tail tiles, native CPU block eviction/return passed")


if __name__ == "__main__":
    main()
