import argparse
import hashlib
import os
import pickle
from pathlib import Path

import numpy as np
from tqdm import tqdm

from experiments.shared.models import MODELS, MODEL_CONFIGS, get_model
from experiments.shared.utils import content_embeddings
from experiments.exp1_row_tests.common import load_table

SCHEMA = 'exp2'
# TO-DO The context window for all models is provisionally limited to the smallest (all-mini)
CONTEXT = 256

def atomic_pickle(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('wb') as f:
        pickle.dump(obj, f, protocol=4)
    os.replace(tmp, path)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def validate(x, n, d):
    x = np.asarray(x, dtype=np.float32)
    if x.shape != (n, d) or not np.isfinite(x).all():
        raise ValueError(f'Invalid embeddings: {x.shape}; expected {(n,d)}')
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError('Zero embedding')
    return x / norms

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input_dir', '--input-dir', type=Path, required=True)
    p.add_argument('--out_pickle', '--out-pickle', type=Path, required=True)
    p.add_argument('-m', '--model', choices=MODELS, default='all-mini')
    p.add_argument('--limit_files', '--limit-files', type=int, default=0)
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--exclude-file', type=Path, help='One excluded CSV filename per line; identical across models')
    args = p.parse_args()
    if args.limit_files < 0:
        p.error('limit_files must be nonnegative')
    files = sorted(x for x in args.input_dir.iterdir() if x.is_file() and x.suffix.lower() == '.csv')
    excluded = set(args.exclude_file.read_text(encoding='utf-8').splitlines()) if args.exclude_file else set()
    excluded = {x.strip() for x in excluded if x.strip()}
    files = [x for x in files if x.name not in excluded]
    if args.limit_files:
        files = files[:args.limit_files]
    if not files:
        raise ValueError('No CSV files')
    model, tokenizer, d = get_model(args.model)
    if model.max_seq_length < CONTEXT:
        raise ValueError(f'Model context smaller than {CONTEXT}')
    model.max_seq_length = CONTEXT
    out = args.out_pickle
    out.parent.mkdir(parents=True, exist_ok=True)
    shards = out.parent / (out.name + '.rows')
    shards.mkdir(exist_ok=True)
    # Source fingerprints protect against stale input files on resume.
    fingerprints = {f.name: digest(f) for f in files}
    meta = dict(schema=SCHEMA, model_name=args.model,
                model_id=MODEL_CONFIGS[args.model].model_id,
                embedding_dim=int(d), context_length=CONTEXT,
                separator=' | ', include_header=False, normalize=True,
                input_dir=str(args.input_dir.resolve()), fingerprints=fingerprints,
                excluded_files=sorted(excluded))
    if out.exists() and not args.overwrite:
        with out.open('rb') as f:
            data = pickle.load(f)
        if data.get('meta') != meta:
            raise ValueError('Cache configuration or source files changed; use a new cache or --overwrite')
    else:
        data = dict(meta=meta, tables={}, skipped={}, complete=False)
        atomic_pickle(out, data)
    for pos, file in enumerate(tqdm(files, desc=args.model), start=1):
        if file.name in data['skipped']:
            continue
        shard = shards / (hashlib.sha256(file.name.encode()).hexdigest() + '.npz')
        if file.name in data['tables'] and shard.is_file():
            continue
        df = load_table(file)
        if len(df) < 2:
            data['skipped'][file.name] = 'fewer_than_two_rows_after_cleaning'
            if pos % 100 == 0:
                atomic_pickle(out, data)
            continue
        rows = validate(content_embeddings(model, df, d, args.model, tokenizer), len(df), d)
        header = validate(content_embeddings(model, df, d, args.model, tokenizer, header=True), 1, d)[0]
        tmp = shard.with_suffix('.tmp')
        with tmp.open('wb') as f:
            np.savez(f, rows=rows, header=header)
        os.replace(tmp, shard)
        data['tables'][file.name] = dict(shard=str(shard.relative_to(out.parent)), n_rows=len(df), n_cols=df.shape[1])
        if pos % 100 == 0:
            atomic_pickle(out, data)
    data['complete'] = True
    atomic_pickle(out, data)
    print(f"Cached {len(data['tables'])} tables; skipped {len(data['skipped'])}; explicitly excluded {len(excluded)}")


if __name__ == '__main__':
    main()
