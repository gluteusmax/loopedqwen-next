"""CPU regression for LoRA added before the MoE runner's final reduction."""
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch import nn

from vllm_looped_qwen4_exp.modeling_looped_qwen4_exp import attach_or_update_qwen4_layer_loras


class ZeroRowBase(nn.Module):
    def __init__(self, reduce_results, tp_size):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1, 2 // tp_size))
        self.input_size_per_partition = 2 // tp_size
        self.output_size = 1
        self.input_is_parallel = True
        self.reduce_results = reduce_results

    def forward(self, x):
        return x @ self.weight.T, None


@pytest.mark.parametrize('fp32_eval', [False, True])
@pytest.mark.parametrize('tp_size,reduce_results', [(2, False), (2, True), (1, False)])
def test_shared_expert_matches_full_lora_after_native_outer_reduction(monkeypatch, fp32_eval, tp_size, reduce_results):
    cfg = SimpleNamespace(num_attention_heads=2, head_dim=1, num_key_value_heads=2, shared_expert_intermediate_size=2, num_experts=2)
    rcfg = SimpleNamespace(lora_alpha=1, per_pass_conditioning=False, max_trained_slot=None, fp32_lora_eval=fp32_eval, hidden_size=1)
    tensors = {'layers.0.mlp.shared_expert.down_proj.lora_a': torch.tensor([[1., 1.]]), 'layers.0.mlp.shared_expert.down_proj.lora_b': torch.tensor([[1.]])}
    full_x = torch.tensor([[2., 3.]])
    calls = []
    distributed = ModuleType('vllm.distributed')
    def all_reduce(mid):
        calls.append(mid.clone())
        return torch.tensor([[5.]])  # Exact sum of both rank-local x @ A.
    distributed.tensor_model_parallel_all_reduce = all_reduce
    monkeypatch.setitem(sys.modules, 'vllm.distributed', distributed)
    outputs = []
    for rank in range(tp_size):
        layer = nn.Module()
        layer.self_attn = nn.Module()
        layer.mlp = nn.Module()
        layer.mlp.shared_expert = nn.Module()
        layer.mlp.shared_expert.gate_up_proj = nn.Linear(1, 4 // tp_size, bias=False)
        layer.mlp.shared_expert.down_proj = ZeroRowBase(reduce_results, tp_size)
        count = attach_or_update_qwen4_layer_loras(layer, tensors, layer_idx=0, rcfg=rcfg, p_idx=0, rem_idx=0, tp_rank=rank, tp_size=tp_size, dtype=torch.float32, device=torch.device('cpu'), text_cfg=cfg)
        assert count == 1
        x = full_x if tp_size == 1 else full_x[:, rank:rank + 1]
        outputs.append(layer.mlp.shared_expert.down_proj(x)[0])
    # Native MoE reduces partial shared outputs only when the base does not.
    actual = outputs[0] if reduce_results or tp_size == 1 else sum(outputs)
    torch.testing.assert_close(actual, torch.tensor([[5.]]))
    assert len(calls) == (tp_size if reduce_results and tp_size > 1 else 0)
