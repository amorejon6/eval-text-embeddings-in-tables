# Experimental evaluation

[Repository overview](../README.md) · [Shared utilities](shared/README.md)

The framework contains two complementary evaluations. Experiment 1 evaluates the robustness of **table-level** representations. Both experiments encode individual serialized rows using the same model loader and aggregate embeddings by arithmetic mean. Row vectors are L2-normalized. Experiment 1 computes cosine similarity directly on mean vectors, while Experiment 2 additionally normalizes the aggregated vectors for dot-product ranking.

Run commands from the repository root. See the main README for installation and archive extraction. The context limit is 256 tokens per input, including header inputs; no explicit length-based row exclusion is implemented.

## Experiment 1 - Intrinsic evaluation

| Script | Responsibility |
|---|---|
| `exp1_row_tests/index.py` | CLI, dataset/model/test selection |
| `exp1_row_tests/extract_embeddings.py` | Generate original table vectors |
| `exp1_row_tests/test_embeddings.py` | Transform tables, encode and score variants |
| `exp1_row_tests/common.py` | Pooling, cosine, deterministic RNG and caches; imports the shared CSV reader |

For row vectors `e_i`, the table representation is their arithmetic mean `E = sum(e_i)/n`. A single cosine similarity is computed between the original and modified table vectors.

| Test | Transformation | Score |
|---|---|---|
| `test1` | Random permutation of columns, preserving rows | Cosine |
| `test2` | Remove floor(m/2) of m columns without replacement | Cosine |
| `test3` | Synthetic table of identical cleaned dimensions; sample from 1,000 abstract nouns uniformly with replacement | 1 − cosine |
| `test4` | Compare content vector with the embedding of the serialized header | Cosine |

```bash
python -m experiments.exp1_row_tests.index -i sensors -m all-mini -t all -e yes \
  --limit-files 10 --cache-dir cache_embeddings/pilot_exp1 --result results/pilot_exp1
```

| Argument | Meaning | Default |
|---|---|---|
| `-i`, `--input` | `wikitables`, `dublin`, `sensors` | `sensors` |
| `-m`, `--model` | Registry alias or `all` | `all-mini` |
| `-t`, `--test` | `test1`–`test4` or `all` | `test1` |
| `-e`, `--embeddings` | Generate original vectors (`yes`) or load existing ones (`no`) | `yes` |
| `-r`, `--result` | Output directory | `results/exp1` |
| `--datasets-dir` | Root of extracted datasets | `datasets_preprocessed` |
| `--cache-dir` | Cache root | `cache_embeddings/exp1` |
| `--limit-files` | First N sorted CSVs; 0 means all | 0 |
| `--seed` | Transformation seed | 42 |
| `--abstract-words` | Vocabulary CSV | `resources/abstract_words/abstract_words_1000.csv` |

Reuse original vectors with `-e no` only when the inputs, model and encoding configuration are unchanged. Cache paths follow `<cache-dir>/<model>/<dataset>/<variant>/<filename>.pkl`, where variant is `base` or a test identifier. Base caches record source hash, cleaned shape and context length, they do not capture every model revision or encoding setting. Modified vectors are recomputed. Pickles must be trusted local artifacts.

Results: `<result>/<test>/<dataset>/<model>_<dataset>.csv` contains `Average`, population `Standard deviation` and `n_tables`. The companion `_per_table.csv` contains the filename, original/modified shapes, cosine, score, seed and vocabulary SHA-256 (Test 3). The program stops on invalid or empty tables; it does not silently skip them. Reusing an output path overwrites results for that combination.

## Experiment 2 - Extrinsic evaluation

### Indexing and retrieval protocol

Each eligible table has at least two rows after cleaning. All tables are queried by default. For each query table, select `max(1, floor(0.1*n))` rows (at most n−1) without replacement, the rest are reserved for indexing. If only a subset of tables is queried, non-query tables retain all their rows as index content.

| CLI approach | Indexed representation | Query representation |
|---|---|---|
| `baseline` (Fulltables) | Mean of all reserved index rows | Mean of held-out query rows |
| `cluster10` (Cluster) | Unweighted mean of K-means centroids | Same held-out query |
| `random10` (Random) | Mean of randomly selected index rows | Same held-out query |
| `colnames_query` (Colnames) | Mean of all cleaned rows | Serialized header embedding |

For Cluster and Random, `k = max(1, floor(n_index/10))`. K-means uses 10 initializations, up to 300 iterations and the configured seed. For k=1, the index mean is used directly. Random sampling is independent of model. Colnames intentionally uses all content because its query contains no data rows. The benchmark defines the originating table as the single relevant result, not a complete set of semantically relevant tables.

### Step 1: generate embeddings

```bash
python -m experiments.exp2_retrieval_eval.index \
  --input-dir datasets_preprocessed/sensors \
  --out-pickle cache_embeddings/exp2/sensors/all-mini.pkl --model all-mini
```

| Argument | Meaning | Default |
|---|---|---|
| `--input-dir`, `--input_dir` | Extracted CSV directory | Required |
| `--out-pickle`, `--out_pickle` | Pickle manifest path | Required |
| `-m`, `--model` | One model alias | `all-mini` |
| `--limit-files`, `--limit_files` | First N sorted eligible filenames (before cleaning) | 0 (all) |
| `--exclude-file` | Text file, one excluded CSV filename per line | None |
| `--overwrite` | Rebuild manifest and current shards | False |

The manifest contains schema `exp2`, model metadata, source fingerprints, table/shard records, skipped tables and completion status. Each `<manifest>.rows/` directory contains `.npz` shards with `rows` (n × d) and `header` (d). Keep the manifest and shard directory together. Only read trusted pickles. Resume uses matching metadata and existing shards; checkpoints are periodic, so some work may be repeated after interruption. Empty or malformed CSVs raise errors; one-row tables are recorded as skipped. Use a consistent exclusion file for all models if necessary.

### Step 2: evaluate

```bash
python -m experiments.exp2_retrieval_eval.eval2 \
  --pickle cache_embeddings/exp2/sensors/all-mini.pkl \
  --out-dir results/exp2/sensors/all-mini --seed 42 --save_ranks
```

| Argument | Meaning | Default |
|---|---|---|
| `--pickle` | Complete manifest | Required |
| `--out-dir`, `--out_dir` | Output directory | Required |
| `--approaches` | One or more approach aliases | All four |
| `--seed` | Split, sampling and clustering seed | 42 |
| `--limit-tables`, `--limit_tables` | Limit candidate corpus | 0 (all) |
| `--q_tables_ratio` | Fraction of candidate tables queried | 1.0 |
| `--q_rows_ratio` | Fraction of rows held out per query table | 0.1 |
| `--block-size` | Queries per scoring block | 128 |
| `--save_ranks` | Save top ranked candidates | False |
| `--top_k` | Candidates saved per query; does not limit MRR | 50 |
| `--reference-split` | Check split against another model's JSON | None |

For subsequent models, pass `--reference-split results/exp2/sensors/all-mini/split.json` to verify identical source fingerprints, exclusions and row assignments. Use the same candidate set and ratios.

### Metrics and outputs

All candidates are scored by cosine similarity via normalized dot products. Exact ties are broken by sorted filename. With a single relevant target at rank r: Hit@k is 1 if r ≤ k and 0 otherwise; nDCG@10 is 1/log2(r+1) if r ≤ 10 and 0 otherwise; reciprocal rank is 1/r. MRR is the mean over queries and is not truncated. Hit@k is not Precision@k.

| File | Content |
|---|---|
| `summary.csv` | Mean Hit@1/5/10, nDCG@10, MRR, query and candidate counts |
| `perquery_<approach>.csv` | Per-query rank and metric values |
| `all_per_query.csv` | Combined per-query records |
| `split.json` | Seeds, source fingerprints, exclusions and zero-based cleaned row positions |
| `ranks_<approach>.jsonl` | Optional top candidates and scores |

### Inspecting embedding caches

Use `read_pickle.py` to inspect a manifest without loading the embedding arrays:

```bash
python -m experiments.exp2_retrieval_eval.read_pickle \
  --pickle cache_embeddings/exp2/sensors/all-mini.pkl --show-skipped
```

The JSON report includes model identity, embedding dimension, context length, completion status, cached table and row counts, exclusions, skipped tables and missing shard paths. `--show-skipped` includes the detailed skip reasons and explicitly excluded filenames. Missing shards produce a nonzero exit status. Only load trusted local pickle files. The inspector checks shard existence, not the contents of every array.

### Statistical comparisons

Store the results for each dataset in a directory with one subdirectory per model, for example:

```text
results/exp2/sensors/
├── all-mini/
│   ├── all_per_query.csv
│   └── split.json
└── bge-large/
    ├── all_per_query.csv
    └── split.json
```

Evaluate at least two models with matching partitions and approaches. Run:

```bash
python experiments/exp2_retrieval_eval/t-test.py \
  --results-dir results/exp2/sensors \
  --dataset sensors \
  --output results/statistics/sensors.csv \
  --alpha 0.05
```

| Argument | Meaning | Default |
|---|---|---|
| `--results-dir` | Dataset-level directory containing model results | Required |
| `--dataset` | Dataset label written to the output | Required |
| `--output` | Output CSV path | Required |
| `--alpha` | Significance threshold | 0.05 |

The script compares every unordered pair of models for each available approach and metric (Hit@1, Hit@5, Hit@10, nDCG@10 and MRR). It checks identical split manifests, unique query identifiers, matching approach sets, identical query sets with at least two queries, and finite metric values in [0,1].

Comparisons use a paired t-test and a two-sided Wilcoxon signed-rank test. Holm adjustment is applied separately to finite p-values from each test across all comparisons in the dataset-level execution. The paired effect size is Cohen's dz, computed as the mean paired difference divided by its sample standard deviation; it is undefined for zero variance. Identical paired scores receive p-values of 1.

The output includes dataset, approach, metric, model pair, query count, model means, signed mean difference (`delta_a_minus_b`), `cohen_dz`, raw and Holm-adjusted p-values, and significance flags for both tests. Positive differences favor `model_a`; negative differences favor `model_b`. With six models and all four approaches, the output contains 300 comparisons. Statistical interpretation should account for the assumptions of each test and the practical magnitude of differences.

### Performance considerations

Exact retrieval scales with the product of query and candidate counts; the block size limits only the temporary score matrix. Table and query matrices for all selected approaches are held in memory. K-means with 10% of rows as centroids may be expensive for large tables. Use `--limit-files` and separate cache/output paths for pilot runs before evaluating complete corpora. A corpus with at most ten candidates necessarily yields Hit@10 = 1 for every query.

## Future Improvements

Since the two experiments were independently developed by different authors, each currently implements its own embedding extraction and caching pipeline. A pending improvement is to unify these pipelines into a shared module, allowing both experiments to reuse precomputed row and header embeddings. This would avoid redundant computations, reduce computational costs, and improve code maintainability without modifying the experimental methodology.