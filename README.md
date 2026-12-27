# llm-energy-icpads26

Measurement toolkit and dataset for the paper

> M. Gruzewski, "The Quantization Energy Paradox: A Cross-ISA Empirical Study of LLM Inference on x86, ARM, and RISC-V," 2026 IEEE 32nd International Conference on Parallel and Distributed Systems (ICPADS), Tokyo, Japan, 2026, pp. 1071-1078, doi: [10.1109/ICPADS70961.2026.00138](https://doi.org/10.1109/ICPADS70961.2026.00138).

The study measures the energy of CPU-only LLM inference with llama.cpp on three machines and compares the Q4_K_M and Q8_0 formats of Llama-3.2-1B on each of them.

## Main result

For Llama-3.2-1B under a prefill-heavy workload, Q4_K_M relative to Q8_0 changes inference energy by +21% on Apple M2 Pro (ARM NEON), -28% on Xeon Gold 6326 (x86 AVX-512-VNNI) and -41% on Banana Pi BPI-F3 K1 (RISC-V RVV). Lower precision is not a reliable proxy for lower energy.

![Q4_K_M vs Q8_0 energy across platforms](paper/figures/compare_P3_headline.png)

## Platforms

| Platform | ISA | Energy backend | Scope |
|---|---|---|---|
| Apple M2 Pro | ARM (NEON) | `powermetrics`, 500 ms | CPU power domain |
| Intel Xeon Gold 6326, socket 0 | x86 (AVX-512-VNNI) | `perf` RAPL per socket, uncore IMC counters | package and DRAM |
| Banana Pi BPI-F3, SpacemiT K1 | RISC-V (RVV, zvfh) | Shelly Plug S MTR Gen3, 1 Hz | whole board, AC side |

The scopes differ, so absolute energy is not comparable between platforms. The main result uses relative differences within one platform.

## Repository layout

- `configs/`: sweep definitions (JSON) for each platform, including the ablation runs
- `scripts/`: measurement drivers (`run_mac.py`, `run_linux.py`, `run_linux_v3.py`, `run_bpi.py`), the figure script and the llama-bench patch
- `data/raw/`: raw output of every run (JSONL results, meta files, logs)
- `data/processed/`: aggregated CSV files used in the paper
- `notebooks/`: analysis notebooks; `paper_numbers.ipynb` recomputes the numbers of the paper
- `paper/figures/`: exploratory figures produced by the notebooks
- `models/`: place GGUF files here (not distributed); `MD5SUMS` has their checksums

## Data

`data/processed/` holds the 262 measurements of the main sweep: `mac_v2_raw.csv` (72), `linux_raw.csv` (96) and `bpi_raw.csv` (94), with one aggregated file per platform. File names that contain `P3` refer to the Q4_K_M versus Q8_0 comparison and `P7` to energy per decoded token; these were working labels during the analysis.

The kernel ablation and the perplexity runs are described in `data/raw/ABLATION_RUNS.md`, which maps each run tag to its condition. Build environments and the kernel path of each tensor type are recorded in `data/raw/xeon_env_20261004.txt`, `data/raw/k1_env_20261005.txt` and `data/raw/mac_env_20261009.txt`. `models/MD5SUMS` lists the checksums of the GGUF files that were used.

Private IP addresses in the raw files were replaced with a placeholder. Three logs that list other users of the shared server were left out. Nothing else was changed.

## Reproducing the measurements

All runs use llama.cpp at commit `63248fc3e` (build b9305).

```bash
git clone https://github.com/lshadown/llm-energy-icpads26.git
cd llm-energy-icpads26
git clone https://github.com/ggml-org/llama.cpp.git
git -C llama.cpp checkout 63248fc3e
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_OPENMP=OFF
cmake --build llama.cpp/build -j --target llama-bench
```

On the M2 Pro add `-DGGML_METAL=OFF -DGGML_ACCELERATE=OFF`. The compiler versions and flags of each build are listed in the paper and in the environment files above.

Put the GGUF files named in the configs under `models/`, then run a sweep:

```bash
python scripts/run_mac.py --config configs/mac_sweep.json --runs 3 --final-idle
python scripts/run_linux.py --config configs/linux_sweep.json --runs 3 --final-idle
python scripts/run_bpi.py --config configs/bpi_sweep.json --shelly-ip <ip> --runs 3 --final-idle
```

`run_mac.py` asks for sudo because `powermetrics` needs root. `run_linux.py` needs access to the RAPL events of `perf`. `run_linux_v3.py` also reads the IMC counters and was used for the ablation on the Xeon.

### Kernel ablation

The ablation uses a one-line patch that lets llama-bench load a model without CPU_REPACK buffers:

```bash
git -C llama.cpp apply ../scripts/patches/llama-bench-no-repack.patch
cmake --build llama.cpp/build -j --target llama-bench
LLAMA_BENCH_NO_REPACK=1 python scripts/run_linux_v3.py --config configs/linux_ablate.json --runs 3
```

Without the variable the patched binary behaves like the original.

## Reproducing the numbers and figures

```bash
pip install pandas numpy scipy matplotlib seaborn jupyter
cd notebooks
jupyter nbconvert --to notebook --execute --inplace paper_numbers.ipynb
cd ..
python scripts/make_paper_figures.py --out-dir figures
```

`notebooks/paper_numbers.ipynb` recomputes the values reported in the paper from the files in this repository: the main sweep from `data/processed/`, the kernel ablation from the raw result files listed in `data/raw/ABLATION_RUNS.md`, and perplexity from the two `xeon_ppl_*.log` files. Each section of the notebook names the section or table of the paper it belongs to. The significance tests are Welch's t-test with Holm correction over the 20 comparisons, as in the paper.

Two values come from other sources. The `perf` profile shares on the Xeon are listed in `data/raw/xeon_env_20261004.txt`. The share of Q4_K and Q6_K bytes in the Q4_K_M file is read from the GGUF file, which is not distributed here; with the model in `models/` it can be recomputed by summing `n_bytes` per tensor type with `GGUFReader` from `llama.cpp/gguf-py`.

`make_paper_figures.py` rebuilds Fig. 1 to 3 from `data/processed/`.

The four `analyze_*` notebooks rebuild `data/processed/` from `data/raw/`, and `compare_3platforms.ipynb` combines the three platforms. Run them from the `notebooks/` directory, the `analyze_*` notebooks first.

## Citation

If you use the toolkit or the dataset, please cite the paper. GitHub also offers the citation under "Cite this repository", from `CITATION.cff`.

```bibtex
@inproceedings{gruzewski2026quantization,
  author    = {Gruzewski, Mateusz},
  title     = {The Quantization Energy Paradox: A Cross-{ISA} Empirical Study of {LLM} Inference on x86, {ARM}, and {RISC-V}},
  booktitle = {2026 IEEE 32nd International Conference on Parallel and Distributed Systems (ICPADS)},
  address   = {Tokyo, Japan},
  year      = {2026},
  pages     = {1071--1078},
  doi       = {10.1109/ICPADS70961.2026.00138}
}
```

## License

MIT, see `LICENSE`.

## Author

Mateusz Grużewski, West Pomeranian University of Technology in Szczecin

- ORCID: [0000-0002-9419-2749](https://orcid.org/0000-0002-9419-2749)
- More on the study: https://gruzewski.dev/research
