# Shared utilities

[Repository overview](../../README.md) · [Experiments](../README.md)

This directory contains the common model-loading, serialization, preprocessing and vocabulary-generation code. Both experiments depend on these modules so that representations remain comparable.

## Module overview

| Module | Responsibility |
|---|---|
| `models.py` | Model registry, device/precision selection and context configuration |
| `utils.py` | CSV format detection, strict loading, serialization and batched embedding generation |
| `preprocess_datasets.py` | Replace reserved pipe characters in dataset copies and report counts |
| `abstract_words.py` | Build and validate the synthetic vocabulary |

Both experiments use `utils.load_table` for consistent CSV parsing and cleaning.

## Model loading

`MODEL_CONFIGS` maps six aliases to `ModelConfig(model_id, dimensions, batch_size, trust_remote_code, large_model)`. `MODELS` lists those aliases. `get_model(name)` returns `(model, tokenizer, dimensions)` and checks the configured embedding dimension against the loaded model.

Small/intermediate models use FP32 and CUDA when available, otherwise CPU. Large models require CUDA and use BF16 when supported, otherwise FP16. All models run in evaluation mode, with no default prompt and a 256-token context. Model files are cached under `models/`.

## CSV reading and serialization

`detect_csv_format(filename)` returns `(delimiter, encoding)`. It validates decoding across the file, trying UTF-8 with BOM support, CP1252 and Latin-1. It evaluates comma, semicolon, tab and pipe delimiters on up to 100 nonblank logical CSV records using quote-aware parsing. Candidates are ranked by column-count consistency, header agreement and width. A comma is used when no multicolumn candidate is detected. Format detection is heuristic; explicit overrides are recommended for ambiguous inputs.

`load_table(path, *, delimiter=None, encoding=None)` uses the detected format unless overrides are supplied. It treats the first record as the header, checks record widths, reads values as strings, treats empty fields as missing, and drops entirely missing rows and columns. Literal `NA`, `NULL`, `nan` and numeric formatting such as `00123` are preserved. Malformed or empty tables raise an error instead of silently dropping invalid records. Header-only files are not valid content tables.

```python
from experiments.shared.utils import detect_csv_format, load_table, serialize_rows

delimiter, encoding = detect_csv_format("example.csv")
df = load_table("example.csv", delimiter=delimiter, encoding=encoding)
rows = serialize_rows(df)
```

`find_delimiter(filename)` returns the delimiter alone; `load_clean_csv(file_path)` delegates to `load_table`.

| Function | Output |
|---|---|
| `serialize_row(row)` | Cell values joined by ` | `; embedded pipes replaced with `/` |
| `serialize_rows(df)` | List of independently serialized data rows |
| `serialize_header(df)` | One string containing column names |
| `serialize_table(df)` | All data rows joined by ` || `; helper only, not the primary embedding input |

Example: `Alicante | Spain | 350000`. No row identifiers or header prefixes are included in content inputs. Missing values are serialized as empty strings, preserving column positions without adding artificial text. For example, a missing middle cell produces `Alicante |  | 350000`.

`content_embeddings(model, df, size, model_name, tokenizer=None, header=False, randow_row=False)` encodes serialized rows (or a single header) as normalized FP32 vectors, using the registry batch size and an explicit empty prompt. On CUDA OOM it halves the batch size and retries; a failure at batch size one propagates. The optional `tokenizer` and `randow_row` parameters do not affect encoding. The function validates batch shape and finite values and returns an n × d matrix, or 1 × d for headers; it does not pool rows or explicitly discard long rows.

`_encode_text(model, text)` returns a normalized FP32 vector for a single string. `load_embeddings(model_name, dataset, path, file_base)` loads a trusted joblib file named `<file_base>.pkl` from `path`.

## Dataset preprocessing

The script performs byte-level replacement of `|` with `/`, retaining file paths under a separate output directory. 

```bash
python -m experiments.shared.preprocess_datasets \
  --input datasets --output datasets_preprocessed --dataset all
```

`--dataset` accepts `all`, `wikitables`, `dublin`, `sensors`. Input and output directories must be separate, non-nested paths. CSV discovery is recursive and case-sensitive (`*.csv`). Existing output files are overwritten; obsolete files are not removed. The JSON report is replaced on each invocation, including single-dataset runs.

## Abstract noun vocabulary

The fixed vocabulary supports Experiment 1, Test 3. It is derived from Brysbaert, Warriner and Kuperman (2014), *Concreteness ratings for 40 thousand generally known English word lemmas*, Behavior Research Methods 46, 904–911. [DOI](https://doi.org/10.3758/s13428-013-0403-5).

The generator reads a tab-separated source, keeps nonempty single-word terms (`Bigram == 0`, no whitespace) with predominant grammatical category `Dom_Pos == "Noun"`, sorts by ascending `Conc.M` and then alphabetically, and selects 1,000 unique terms. The committed CSV contains 1,000 unique terms with scores 1.07–1.91. The source statistics report 14,592 noun candidates, of which 1,230 score below 2. Predominant grammatical category does not guarantee every possible use is nominal, and low concreteness does not guarantee semantic unrelatedness to every original table.

```bash
# Optional regeneration from the configured mirror
python -m experiments.shared.abstract_words
# Or use a local copy of the source TSV
python -m experiments.shared.abstract_words --source Concreteness_ratings_Brysbaert_et_al_BRM.txt
```

Default output: `resources/abstract_words/abstract_words_1000.csv` (`Word`, `Conc.M`), with companion `.stats.json` containing selection statistics and source SHA-256. `--output` overrides the CSV path. `load_vocabulary(path)` checks count, uniqueness and whitespace and returns `(words, vocabulary_sha256)`. It does not revalidate grammatical categories or scores against the original source. Keep the committed vocabulary unchanged across comparative runs.
