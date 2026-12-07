"""Opt-in real process-group regression; no model, vLLM engine, or weights.

Only the vLLM all-reduce entry point is bridged to torch.distributed. The
production adapter attachment and SlicedLoRALinear execute unchanged; the
small base module models RowParallelLinear's reduction ownership contract.
"""
import datetime
import json
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn


class ContractRowBase(nn.Module):
    def __init__(self, weight, *, reduce_results, tp_size):
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.input_size_per_partition = weight.shape[1]
        self.output_size = weight.shape[0]
        self.input_is_parallel = True
        self.reduce_results = reduce_results
        self.tp_size = tp_size
        self.collectives = 0

    def forward(self, x):
        out = x @ self.weight.T
        if self.reduce_results and self.tp_size > 1:
            dist.all_reduce(out)
            self.collectives += 1
        return out, None


def _forbid_cuda(*args, **kwargs):
    raise AssertionError("Gloo regression must not initialize CUDA")


def _distributed_worker(rank, rendezvous, output_dir, backend):
    if backend == "nccl":
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
    else:
        torch.cuda._lazy_init = _forbid_cuda
        device = torch.device("cpu")
    from vllm_looped_qwen4_exp.modeling_looped_qwen4_exp import attach_or_update_qwen4_layer_loras

    dist.init_process_group(backend, init_method="file://" + rendezvous,
                            rank=rank, world_size=2,
                            timeout=datetime.timedelta(seconds=30))
    records = []
    try:
        bridge = ModuleType("vllm.distributed")
        lora_collectives = []

        def all_reduce(mid):
            lora_collectives.append(1)
            dist.all_reduce(mid)
            return mid

        bridge.tensor_model_parallel_all_reduce = all_reduce
        sys.modules["vllm.distributed"] = bridge
        cfg = SimpleNamespace(shared_expert_intermediate_size=4,
            num_attention_heads=2, head_dim=1, num_key_value_heads=2, num_experts=2)
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            x_full = torch.tensor([[2, 3, 4, 5], [0, -1, 2, -3]], dtype=dtype, device=device)
            w_full = torch.tensor([[1, 0, -1, 2], [0, 1, 2, -1], [1, 1, 1, 1]], dtype=dtype, device=device)
            a = torch.tensor([[1, 2, 0, -1], [-1, 0, 1, 1]], dtype=dtype, device=device)
            b = torch.tensor([[1, 0], [0, 2], [1, 1]], dtype=dtype, device=device)
            reference = x_full @ w_full.T + (x_full @ a.T) @ b.T
            tensors = {"layers.0.mlp.shared_expert.down_proj.lora_a": a,
                       "layers.0.mlp.shared_expert.down_proj.lora_b": b}
            for fp32_eval in (False, True):
                rcfg = SimpleNamespace(lora_alpha=2, per_pass_conditioning=False,
                    max_trained_slot=None, fp32_lora_eval=fp32_eval, hidden_size=3)
                for tp_size, reduce_results in ((2, False), (2, True), (1, False)):
                    lora_collectives.clear()
                    layer = nn.Module()
                    layer.self_attn = nn.Module()
                    layer.mlp = nn.Module()
                    shared = layer.mlp.shared_expert = nn.Module()
                    shared.gate_up_proj = nn.Linear(3, 8 // tp_size, bias=False)
                    part = slice(None) if tp_size == 1 else slice(rank * 2, rank * 2 + 2)
                    base = shared.down_proj = ContractRowBase(w_full[:, part].clone(),
                        reduce_results=reduce_results, tp_size=tp_size)
                    attached = attach_or_update_qwen4_layer_loras(layer, tensors,
                        layer_idx=0, rcfg=rcfg, p_idx=0, rem_idx=0,
                        tp_rank=rank if tp_size == 2 else 0, tp_size=tp_size,
                        dtype=dtype, device=device, text_cfg=cfg)
                    actual = shared.down_proj(x_full[:, part])[0]
                    outer_collectives = 0
                    if tp_size == 2 and not reduce_results:
                        dist.all_reduce(actual)
                        outer_collectives = 1
                    expected_inner = int(tp_size == 2 and reduce_results)
                    records.append(dict(rank=rank, dtype=str(dtype), fp32_eval=fp32_eval,
                        tp_size=tp_size, reduce_results=reduce_results, attached=attached,
                        actual=actual.tolist(), reference=reference.tolist(),
                        lora_collectives=len(lora_collectives), base_collectives=base.collectives,
                        outer_collectives=outer_collectives,
                        passed=bool(attached == 1 and torch.equal(actual, reference)
                            and len(lora_collectives) == expected_inner
                            and base.collectives == expected_inner
                            and outer_collectives == int(tp_size == 2 and not reduce_results))))
        if backend == "nccl":
            torch.cuda.synchronize(rank)
        else:
            assert not torch.cuda.is_initialized()
    finally:
        dist.destroy_process_group()
    Path(output_dir, f"rank-{rank}.json").write_text(json.dumps(records, indent=2) + "\n")


@pytest.mark.skipif(os.environ.get("LOOPED_RUN_DISTRIBUTED_TESTS") != "1",
                    reason="opt in with LOOPED_RUN_DISTRIBUTED_TESTS=1")
def test_shared_expert_real_process_group(tmp_path):
    backend = os.environ.get("LOOPED_DISTRIBUTED_BACKEND", "gloo")
    if backend not in {"gloo", "nccl"}:
        pytest.fail("LOOPED_DISTRIBUTED_BACKEND must be gloo or nccl")
    if not dist.is_available():
        pytest.skip("torch.distributed is unavailable")
    if backend == "gloo" and not dist.is_gloo_available():
        pytest.skip("Gloo is unavailable")
    if backend == "nccl" and (not dist.is_nccl_available() or torch.cuda.device_count() < 2):
        pytest.skip("NCCL requires two visible CUDA devices")
    mp.spawn(_distributed_worker,
        args=(str(tmp_path / "rendezvous"), str(tmp_path), backend), nprocs=2, join=True)
    records = [row for rank in range(2)
        for row in json.loads((tmp_path / f"rank-{rank}.json").read_text())]
    print(json.dumps(dict(backend=backend, rank_observations=records)), flush=True)
    assert len(records) == 36
    assert all(row["passed"] for row in records), [row for row in records if not row["passed"]]
