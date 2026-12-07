# Optional shared-expert process-group regression

The fast mocked-collective tests remain enabled by default. The separate
`tests/test_shared_expert_tp_distributed.py` test is skipped unless explicitly
enabled. It starts two local worker processes and needs no model or checkpoint.

Run the CPU Gloo version from the repository root:

```bash
LOOPED_RUN_DISTRIBUTED_TESTS=1 OMP_NUM_THREADS=1 \
  python -m pytest -s tests/test_shared_expert_tp_distributed.py
```

`LOOPED_DISTRIBUTED_BACKEND=nccl` selects the optional two-CUDA-device path.
Only enable it on devices released for this test and with the host's normal
ownership, power, thermal and timeout protections. The new test was qualified
with Gloo; the NCCL option has not been rerun as part of this follow-up.

The production attachment and `SlicedLoRALinear` run unchanged. A small nonzero
base projection models `RowParallelLinear`'s contract, and the vLLM all-reduce
entry point is bridged to a real `torch.distributed.all_reduce`. This is not a
vLLM-engine or native `RowParallelLinear`-kernel integration test.

Each rank checks 18 configurations: FP32/FP16/BF16, both LoRA evaluation modes,
and TP2 with deferred/already-completed base reduction plus a TP1 control.
Two input rows, a rank-2 LoRA and a nonzero base contribution are compared
exactly against the unsharded projection. Collective counts are checked too.
The process-group timeout is 30 seconds; an external job timeout should cover
Python imports, worker startup and cleanup as well.
