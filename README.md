# Evaluating Text Embedding Models in Tabular Dataset Retrieval

Research code for evaluating general-purpose text embedding models on structured tabular data. The framework measures both the robustness of table representations under content transformations and their effectiveness in table-to-table retrieval.

**Status:** development version of the revised experimental protocol. The six text models are implemented; specialized table embedding baselines and the full context-length audit remain pending.

## Repository structure

```text
.
├── datasets/                     # Original compressed CSV corpora
├── datasets_preprocessed/        # Preprocessed archives and statistics
├── experiments/
│   ├── exp1_row_tests/            # Intrinsic evaluation at table level
│   ├── exp2_retrieval_eval/       # Extrinsic retrieval evaluation
│   └── shared/                   # Model loading, serialization and resources
├── resources/abstract_words/     # Fixed synthetic-content vocabulary
├── images/banner-footer.png
└── README.md
```

See the [experimental protocol](experiments/README.md) and [shared utilities documentation](experiments/shared/README.md) for detailed commands and implementation notes.

## Models

| CLI alias | Hugging Face model | Configured dimensions | Initial batch size |
|---|---|---:|---:|
| `all-mini` | [all-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L12-v2) | 384 | 64 |
| `gte-modernbert` | [gte-modernbert-base](https://huggingface.co/Alibaba-NLP/gte-modernbert-base) | 768 | 16 |
| `bge-large` | [bge-large-en-v1.5](https://huggingface.co/BAAI/bge-large-en-v1.5) | 1024 | 32 |
| `snowflake` | [snowflake-arctic-embed-m-v2.0](https://huggingface.co/Snowflake/snowflake-arctic-embed-m-v2.0) | 768 | 16 |
| `qwen3-8b` | [Qwen3-Embedding-8B](https://huggingface.co/Qwen/Qwen3-Embedding-8B) | 4096 | 4 |
| `giga` | [Giga-Embeddings-instruct-10B-A1.8B-0826](https://huggingface.co/ai-sage/Giga-Embeddings-instruct-10B-A1.8B-0826) | 1536 | 2 |

Dimensions are registry expectations checked when loading each model, not independently benchmarked measurements. The current implementation provisionally sets a common context length of 256 tokens; overlength inputs are truncated by the encoder rather than excluded by a separate row-filtering policy.

## Installation

Use Python 3.11 in an isolated environment. Run all module commands from the repository root.

```bash
git clone https://github.com/amorejon6/eval-text-embeddings-in-tables.git
cd eval-text-embeddings-in-tables
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Datasets

| Corpus | Tables | Rows in original article | Modified tables (preprocessing log) |
|---|---:|---:|---:|
| WikiTables | 50,000 | 1,411,313 | 1,059 |
| Dublin | 423 | 63,939 | 1 |
| Sensors | 104 | 236,740 | 0 |
| Total | 50,527 | 1,711,992 | 1,060 |

WikiTables contains web tables from Wikipedia, Dublin contains open government data and Sensors contains predominantly numerical sensor data. 

Both original and preprocessed archives are supplied. Extract the preprocessed archives to run experiments directly:

```bash
cd datasets_preprocessed
cat wikitables.tar.gz.part0 wikitables.tar.gz.part1 > /tmp/wikitables.tar.gz
tar -tzf /tmp/wikitables.tar.gz | head
tar -tzf dublin.tar.gz | head
tar -tzf sensors.tar.gz | head
```

The required layout is `datasets_preprocessed/{wikitables,dublin,sensors}/*.csv`, with CSVs immediately inside each directory. To regenerate preprocessing, extract the original archives similarly under `datasets/` and follow the [shared documentation](experiments/shared/README.md).

## Quick start

Start with a small pilot and separate output directories:

```bash
python -m experiments.exp1_row_tests.index -i sensors -m all-mini -t all -e yes --limit-files 10 --cache-dir cache_embeddings/pilot_exp1 --result results/pilot_exp1

python -m experiments.exp2_retrieval_eval.index --input-dir datasets_preprocessed/sensors --out-pickle cache_embeddings/pilot_exp2/all-mini.pkl --model all-mini --limit-files 10

python -m experiments.exp2_retrieval_eval.eval2 --pickle cache_embeddings/pilot_exp2/all-mini.pkl --out-dir results/pilot_exp2/all-mini
```

Experiment 1 compares mean-pooled table embeddings under four controlled transformations. Experiment 2 evaluates retrieval using disjoint row partitions, clustering, random subsampling and header queries. See [experiments/README.md](experiments/README.md) for parameters, output formats and caveats.

## Reproducibility and contributions

Use the same corpus, vocabulary, seed and preprocessing for every model. Keep pilot and full-run outputs separate. Regenerate caches after changes to model revisions, serialization or context length.

## Funding and acknowledgements

- **Project:** Descubrimiento de datos basado en CatáLogos Inteligentes para espacios de datOs (CLIO).
- **Funding organization:** Ministerio para la Transformación Digital y de la Función Pública.
- **Programme:** Convocatoria 2024 para la concesión de ayudas, en el ámbito de la digitalización, para la transformación digital de los sectores productivos estratégicos mediante el desarrollo de productos y servicios tecnológicos para espacios de datos.
- **Project reference:** TSI-100130-2024-69.
- **Co-funding:** European Union – NextGenerationEU.

<p align="center">
  <img src="images/banner-footer.png" alt="Funding institutions and acknowledgements" width="100%">
</p>
