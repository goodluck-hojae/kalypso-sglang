<p align="left">
  <img src="icon.png" alt="Kalypso logo" width="150">
</p>
<h1>Kalypso: Relational LLM Serving (SGLang)</h1>

This repository is built on top of [SGLang](https://github.com/sgl-project/sglang) [`v0.5.23`](https://github.com/sgl-project/sglang/tree/v0.5.23) and holds Kalypso's
SGLang interface under [`python/sglang/kalypso`](./python/sglang/kalypso). The engine-independent Kalypso core
(the `kalypso` package) lives in the [root repository](https://github.com/goodluck-hojae/kalypso), which includes this repository as `engines/sglang`.

[Kalypso](https://en.wikipedia.org/wiki/Calypso_(mythology)) is a relational LLM serving system that executes semantic query plans
as memory-aware pipelines, reusing KV-cache state across operators to reduce
recomputation and improve query completion time.

## Installation

Kalypso changes only SGLang's Python code. The GPU kernels come prebuilt from pip; the only native
build is SGLang's Rust radix-tree extension (`mem_cache`, one small crate), which needs a Rust toolchain:

```bash
pip install -U pip
curl https://sh.rustup.rs -sSf | sh -s -- -y      # Rust toolchain, if cargo is not installed
SGLANG_BUILD_RUST_EXTS=mem_cache pip install -e "python"

# Kalypso core, from the root repository (this repo is its engines/sglang submodule)
pip install -e ../..
```

Code changes take effect on the next server start; no reinstall is needed.

## Run SGLang

Start the SGLang server with Llama 3.3 70B (Kalypso is enabled by default; `KALYPSO_ENABLE=0` turns it off).
`--enable-priority-scheduling` is required for Kalypso's operator priorities; `--enable-cache-report` and
`--enable-metrics` feed Kalypso's per-query stats.
```bash
python -m sglang.launch_server \
  --model-path meta-llama/Llama-3.3-70B-Instruct \
  --tp 4 \
  --mem-fraction-static 0.9 \
  --enable-priority-scheduling \
  --enable-cache-report --enable-metrics \
  --port 8003
```

## Kalypso settings

Paper configurations are selected with environment variables on the server (unset = default Kalypso);
the server log prints the active ones as `[QueryProcessor] config: ...`.

| Variable | Effect |
|---|---|
| `KALYPSO_VIRTUAL_PINNING=0` | explicit KV pinning (default: virtual pinning) |
| `KALYPSO_NOPRI=1` | no operator priority (every request gets priority -1) |
| `KALYPSO_NOADM=1` / `=blk` | no memory admission in the pipelined / blocking executor |
| `KALYPSO_BLOCKING=1` | operator-at-a-time execution by default (clients can also ask per query) |
| `KALYPSO_RETRY2X=1` | `sem_map` retries with 2x `max_tokens` instead of the 8192 limit (on in all paper runs) |
| `KALYPSO_TOKBUD=N` | fixed `sem_map` first-attempt `max_tokens` |
| `KALYPSO_STATIC=f1_f2[_f3]` | fixed per-stage KV memory split |
| `KALYPSO_CAP=N` | fixed limit on tasks in flight |
| `KALYPSO_REPPEN=x` | repetition penalty (default 1.3) |
| `KALYPSO_PRIORITY=off` / `=flat` | send no priority / a constant priority to SGLang |
| `KALYPSO_STATS_DIR=dir` | where per-query stats are written (default `kalypso_stats/`) |

## Deploy ICP and Cascade Service

Some benchmark pipelines use ICP/indexed retrieval. Start the ICP service before
running those clients.

#### ICP Service

Install the service's dependencies with `pip install -e "../..[icp]"`. For BioDEX, use the default FAISS backend:

```bash
python -m kalypso.icp.vector_service
```

For FEVER, use the ColBERT backend. First build the ColBERT index from
`wikipedia.tsv` as described in
[kalypso/icp/README.md](https://github.com/goodluck-hojae/kalypso/blob/modularize/kalypso/icp/README.md), then start the service:

```bash
python -m kalypso.icp.vector_service --port 8082 --backend colbert \
  --colbert-root            /path/to/ColBERT \
  --colbert-experiment-root /path/to/colbert_indexes \
  --colbert-collection      /path/to/colbert_indexes/collections/wikipedia.tsv
```

#### Cascade Model

Cascade/proxy filtering should use a separate proxy service.
For example, run a Llama 8B server and configure benchmark clients with a separate `cascade_api_base` and `cascade_model` explicitly if you use cascade operators.

```bash
python -m sglang.launch_server \
  --model-path meta-llama/Llama-3.1-8B-Instruct \
  --tp 1 \
  --mem-fraction-static 0.9 \
  --port 8004
```

## Benchmark

The example clients live in [`kalypso/benchmark`](https://github.com/goodluck-hojae/kalypso/tree/modularize/kalypso/benchmark) of the root repository.

For detailed information on the experiment setup, please refer to the paper.

Full benchmark datasets are available as zip files on
[Google Drive](https://drive.google.com/drive/u/0/folders/1N2UvdBGyHPgq5FjdA_FDtCegItCdC8pd).


## Citation

If you use Kalypso, please cite our [paper](https://arxiv.org/abs/2607.23815):

```bibtex
@misc{son2026kalypsorelationalllmserving,
      title={Kalypso: Relational LLM Serving}, 
      author={Hojae Son and Md Ashraful Islam and Huy Gia Cao and Hui Guan and Marco Serafini},
      year={2026},
      eprint={2607.23815},
      archivePrefix={arXiv},
      primaryClass={cs.DB},
      url={https://arxiv.org/abs/2607.23815}, 
}
```


## Contact Us

- Hojae Son <hojaeson@umass.edu>
- Md Ashraful Islam <mdashrafulis@umass.edu>
- Huy Gia Cao <hcao@umass.edu>
- Hui Guan <huiguan@cs.umass.edu>
- Marco Serafini <marco@cs.umass.edu>
