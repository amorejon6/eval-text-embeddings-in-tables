import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from tqdm import tqdm

SCHEMA = 'exp2'
APPROACHES = ['baseline', 'cluster10', 'random10', 'colnames_query']

def rng_for(seed, key, purpose):
    h = hashlib.sha256(f'{seed}:{key}:{purpose}'.encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], 'big'))

def split_rows(n, seed, key, ratio=.1):
    if n < 2 or not 0 < ratio < 1:
        raise ValueError('Need at least two rows and 0 < ratio < 1')
    k = min(n - 1, max(1, int(n * ratio)))
    q = np.sort(rng_for(seed, key, 'query').choice(n, k, replace=False))
    mask = np.ones(n, dtype=bool)
    mask[q] = False
    return q, np.flatnonzero(mask)

def unit(v):
    v = np.asarray(v, dtype=np.float64)
    norm = np.linalg.norm(v)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError('Invalid or zero table vector')
    return (v / norm).astype(np.float32)

def mean(rows):
    return unit(np.mean(rows, axis=0, dtype=np.float64))

def build_vectors(rows, header, seed, key, ratio, is_query, approaches):
    if is_query:
        q_idx, i_idx = split_rows(len(rows), seed, key, ratio)
        query = mean(rows[q_idx])
        indexed = rows[i_idx]
    else:
        q_idx = np.empty(0, dtype=int)
        i_idx = np.arange(len(rows))
        query = None
        indexed = rows
    k = max(1, len(indexed) // 10)
    result = {}
    sample = np.sort(rng_for(seed, key, 'random10').choice(len(indexed), k, replace=False)) if 'random10' in approaches else np.empty(0, dtype=int)
    for ap in approaches:
        if ap == 'baseline':
            result[ap] = mean(indexed)
        elif ap == 'random10':
            result[ap] = mean(indexed[sample])
        elif ap == 'cluster10':
            if k == 1:
                result[ap] = mean(indexed)
            else:
                km = KMeans(n_clusters=k, random_state=seed, n_init=10, max_iter=300)
                km.fit(indexed)
                result[ap] = mean(km.cluster_centers_)
        elif ap == 'colnames_query':
            result[ap] = mean(rows)
        else:
            raise ValueError(ap)
    return result, query, unit(header), q_idx, i_idx, i_idx[sample]

def exact_ranks(index, queries, targets, block_size=128):
    """All candidates are scored; ties resolve by sorted filename (index position)."""
    positions = np.arange(len(index))
    for start in range(0, len(queries), block_size):
        scores = queries[start:start+block_size] @ index.T
        for offset, row in enumerate(scores):
            target = targets[start+offset]
            s = row[target]
            rank = 1 + np.count_nonzero(row > s) + np.count_nonzero((row == s) & (positions < target))
            yield int(rank), row

def metrics(rank):
    return {'Hit@1': int(rank <= 1), 'Hit@5': int(rank <= 5), 'Hit@10': int(rank <= 10),
            'nDCG@10': float(1 / np.log2(rank + 1)) if rank <= 10 else 0.,
            'MRR': 1. / rank}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pickle', type=Path, required=True)
    p.add_argument('--out_dir', '--out-dir', type=Path, required=True)
    p.add_argument('--approaches', nargs='+', choices=APPROACHES, default=APPROACHES)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--limit_tables', '--limit-tables', type=int, default=0)
    p.add_argument('--q_tables_ratio', type=float, default=1.)
    p.add_argument('--q_rows_ratio', type=float, default=.1)
    p.add_argument('--block-size', type=int, default=128)
    p.add_argument('--save_ranks', action='store_true')
    p.add_argument('--top_k', type=int, default=50, help='Number of saved ranked candidates only; MRR is exact')
    p.add_argument('--reference-split', type=Path, help='Require identical split manifest from another model')
    args = p.parse_args()
    if not 0 < args.q_tables_ratio <= 1 or not 0 < args.q_rows_ratio < 1 or args.block_size < 1 or args.limit_tables < 0 or args.top_k < 1 or not 0 <= args.seed < 2**32:
        p.error('Invalid ratios, seed or limits')
    with args.pickle.open('rb') as f:
        data = pickle.load(f)
    if data['meta'].get('schema') != SCHEMA or data['meta'].get('context_length') != 256 or not data.get('complete'):
        raise ValueError('Expected complete Phase 6 cache with 256-token context')
    ids = sorted(data['tables'])
    if args.limit_tables:
        ids = ids[:args.limit_tables]
    if not ids:
        raise ValueError('No eligible tables')
    n_query = max(1, int(len(ids) * args.q_tables_ratio))
    targets = np.sort(rng_for(args.seed, 'corpus', 'query_tables').choice(len(ids), n_query, replace=False))
    target_set = set(targets.tolist())
    index_vectors = {ap: [] for ap in args.approaches}
    query_vectors = {ap: [] for ap in args.approaches}
    split = dict(seed=args.seed, q_rows_ratio=args.q_rows_ratio, q_tables_ratio=args.q_tables_ratio,
                 source_fingerprints=data['meta']['fingerprints'], excluded_files=data['meta']['excluded_files'],
                 skipped=data['skipped'], tables={})
    for i, key in enumerate(tqdm(ids, desc='Building table vectors')):
        entry = data['tables'][key]
        with np.load(args.pickle.parent / entry['shard'], allow_pickle=False) as z:
            rows, header = z['rows'], z['header']
        if rows.shape != (entry['n_rows'], data['meta']['embedding_dim']):
            raise ValueError(f'Invalid cached shape: {key}')
        result, query, h, q, ix, sample = build_vectors(rows, header, args.seed, key, args.q_rows_ratio, i in target_set, args.approaches)
        split['tables'][key] = dict(n_rows=len(rows), query_rows=q.tolist(), indexed_rows=ix.tolist())
        # Random selection is reproducible irrespective of selected approaches.
        k = max(1, len(ix)//10)
        split['tables'][key]['random_rows'] = ix[np.sort(rng_for(args.seed,key,'random10').choice(len(ix),k,replace=False))].tolist()
        for ap in args.approaches:
            index_vectors[ap].append(result[ap])
            if i in target_set:
                query_vectors[ap].append(h if ap == 'colnames_query' else query)
    if args.reference_split and json.loads(args.reference_split.read_text()) != split:
        raise ValueError('Split differs from reference model; check dataset and parameters')
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / 'split.json').write_text(json.dumps(split), encoding='utf-8')
    all_records = []
    for ap in args.approaches:
        ix = np.stack(index_vectors[ap]); qs = np.stack(query_vectors[ap])
        records = []
        rank_file = (args.out_dir / f'ranks_{ap}.jsonl').open('w', encoding='utf-8') if args.save_ranks else None
        try:
            for i, (rank, scores) in enumerate(exact_ranks(ix, qs, targets, args.block_size)):
                key = ids[targets[i]]
                records.append(dict(model=data['meta']['model_name'], approach=ap, query_table_id=key, rank=rank, **metrics(rank)))
                if rank_file:
                    order = np.lexsort((np.arange(len(ids)), -scores))[:args.top_k]
                    rank_file.write(json.dumps(dict(query_table_id=key, ranked_ids=[ids[j] for j in order], ranked_scores=scores[order].tolist()))+'\n')
        finally:
            if rank_file:
                rank_file.close()
        pd.DataFrame(records).to_csv(args.out_dir / f'perquery_{ap}.csv', index=False)
        all_records.extend(records)
    df = pd.DataFrame(all_records)
    df.to_csv(args.out_dir / 'all_per_query.csv', index=False)
    cols = list(metrics(1))
    summary = df.groupby(['model','approach'])[cols].mean().reset_index()
    summary['n_queries'] = n_query
    summary['n_candidates'] = len(ids)
    summary.to_csv(args.out_dir / 'summary.csv', index=False)
    print(summary.to_string(index=False))

if __name__ == '__main__':
    main()