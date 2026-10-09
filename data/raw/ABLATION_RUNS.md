# Repack ablation runs (October 2026)

All runs use llama.cpp 63248fc3e with `scripts/patches/llama-bench-no-repack.patch`.
The patch only adds an environment switch: with `LLAMA_BENCH_NO_REPACK=1`,
llama-bench loads the model with `use_extra_bufts = false`, so no tensor is
placed in a CPU_REPACK buffer. Without the variable the binary behaves as upstream.
The result and meta files do not record the switch, so the mapping is listed here.

Model: Llama-3.2-1B-Instruct, Q4_K_M and Q8_0.

| Platform | Run tag | Repack | Measured | Notes |
|---|---|---|---|---|
| Xeon Gold 6326 | linux_bw_results_20261004-220457 | off | RAPL energy, IMC bandwidth | t=2,4,8,16; p=512,2048; 3 runs |
| Xeon Gold 6326 | linux_bw_results_20261004-203907 | off | RAPL energy, IMC bandwidth | same sweep, interrupted after 26 records |
| Xeon Gold 6326 | linux_bw_results_20260624-192900 | on | RAPL energy, IMC bandwidth | reference, unpatched binary |
| Apple M2 Pro | mac_results_20261005-154029 | off | powermetrics energy | t=2,4,6; p=512,2048; 3 runs |
| Apple M2 Pro | mac_results_20261005-162547 | on | powermetrics energy | same day, same patched binary |
| SpacemiT K1 | bpi_results_20261005-202809 | off | Shelly energy | t=8; p=512,2048; 3 runs |
| SpacemiT K1 | bpi_results_20261005-223712 | on | Shelly energy | same evening, same patched binary |
| SpacemiT K1 | k1_ablate_norepack_*.json | off | throughput only | earlier check without the power meter; t=8; 3 repetitions |
| SpacemiT K1 | k1_ablate_repack_*.json | on | throughput only | earlier check without the power meter |

Perplexity (WikiText-2 test, Xeon): `xeon_ppl_Q4_K_M.log`, `xeon_ppl_Q8_0.log`.
Build environments and kernel dispatch: `xeon_env_20261004.txt`, `k1_env_20261005.txt`, `mac_env_20261009.txt`.
