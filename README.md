# GPU-Accelerated Fuzzy Deduplication

Large-scale fuzzy deduplication pipeline built on [Ray Data](https://docs.ray.io/en/latest/data/data.html) and [RAPIDS cuDF](https://docs.rapids.ai/api/cudf/stable/), designed for datasets at 3TB+ scale.

Uses MinHash + Locality-Sensitive Hashing (LSH) to identify near-duplicate documents, then resolves duplicate clusters via a distributed connected-components algorithm.

## How It Works

The pipeline runs in several stages:

1. **MinHash Signature Generation** -- Compute MinHash signatures from character n-grams. Runs on GPU via cuDF's built-in `minhash`/`minhash64` kernels, or on CPU with a NumPy fallback.
2. **LSH Banding** -- Split each signature into bands and hash them. Documents sharing a band hash are candidate duplicates.
3. **Candidate Edge Generation** -- Group by (band_id, band_hash) to produce (src, dst) edge pairs. On GPU this uses `GPUHashAggregate` with `Min()`/`Count()` + join; on CPU it uses a custom `AggregateFnV2`.
4. **Edge Deduplication** -- Remove duplicate edges that appear across multiple bands.
5. **Connected Components** -- Iterative large-star / small-star algorithm to find connected components in the duplicate graph. On GPU, uses keyed GPU shuffle with block-local cuDF reductions.
6. **Duplicate Filtering** -- Remove documents whose component root differs from their own ID (i.e., they are duplicates of another document).

Based on the approach described in the [HuggingFace dedup blog post](https://huggingface.co/blog/dedup) and adapted from [NeMo Curator](https://github.com/NVIDIA-NeMo/Curator).

## Requirements

- Python 3.9+
- [Ray](https://www.ray.io/) (with Ray Data)
- [RAPIDS cuDF](https://rapids.ai/) and [RMM](https://github.com/rapidsai/rmm) (for GPU mode)
- NumPy, pandas, PyArrow, SciPy

## Usage

### Full Pipeline

```bash
python ray_data_dedup_agg_gpu.py \
    --input /path/to/parquet/data \
    --output /path/to/output \
    --threshold 0.7 \
    --num-perm 128 \
    --ngram-size 5 \
    --num-gpus 8
```

### Key Arguments

| Argument | Default | Description |
|---|---|---|
| `--input` | *(required)* | Input path to parquet files (local or S3) |
| `--output` | `$ANYSCALE_ARTIFACT_STORAGE/dedup-output` | Output path for deduplicated data |
| `--text-column` | `text` | Name of the text column |
| `--id-column` | `id` | Name of the unique document ID column |
| `--threshold` | `0.7` | Jaccard similarity threshold (0.0--1.0) |
| `--num-perm` | `128` | Number of MinHash permutations |
| `--ngram-size` | `5` | Character n-gram size |
| `--num-gpus` | `1` | Number of GPUs to use (0 for CPU-only) |
| `--gpu-batch-size` | `100000` | Batch size for GPU MinHash computation |
| `--num-gpus-per-task` | `1.0` | GPUs per task (set < 1 to pipeline GPU work) |
| `--parallelism` | `1000` | Number of partitions for shuffle/aggregate stages |
| `--limit` | `None` | Process only the first N documents (for testing) |

### Checkpointing

Intermediate results can be checkpointed and resumed:

```bash
python ray_data_dedup_agg_gpu.py \
    --input /path/to/data \
    --minhash-checkpoint-uri s3://bucket/checkpoints/minhash \
    --edges-checkpoint-uri s3://bucket/checkpoints/edges \
    --components-checkpoint-uri s3://bucket/checkpoints/components
```

If a checkpoint path already contains data, the pipeline will read from it instead of recomputing.

## Files

| File | Description |
|---|---|
| `ray_data_dedup_agg_gpu.py` | Main deduplication pipeline with CPU and GPU code paths |
| `minhash_gpu.py` | GPU MinHash implementation using cuDF (adapted from NeMo Curator) |
| `util.py` | Helpers for listing parquet files on local and S3 storage |

## CPU vs GPU Mode

Set `--num-gpus 0` to run entirely on CPU. With GPUs enabled, the pipeline uses:

- cuDF `minhash` kernels for signature generation
- `GPUHashAggregate` operators for groupby/aggregate stages
- Keyed GPU shuffle for connected-components iterations

GPU mode provides significant speedups on large datasets by keeping data on-device through the shuffle-heavy stages.
