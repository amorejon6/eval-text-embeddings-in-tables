import argparse
from itertools import combinations
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon

METRICS = ['Hit@1', 'Hit@5', 'Hit@10', 'nDCG@10', 'MRR']
APPROACHES = ['baseline', 'cluster10', 'random10', 'colnames_query']

def holm(values):
    p = np.asarray(values, dtype=float)
    result = np.full(len(p), np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    order = valid[np.argsort(p[valid])]
    result[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(order), 0, -1)))
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, required=True, help='One dataset directory containing one result subdirectory per model')
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--alpha', type=float, default=.05)
    args = parser.parse_args()
    
    if not 0 < args.alpha < 1:
        parser.error('alpha must be between zero and one')
    files = sorted(args.results_dir.glob('*/all_per_query.csv'))
    if len(files) < 2:
        parser.error('At least two model result directories are required')
    groups = {}
    reference = None
    for path in files:
        split = json.loads((path.parent / 'split.json').read_text(encoding='utf-8'))
        if reference is None:
            reference = split
        elif split != reference:
            raise ValueError(f'Partition differs: {path.parent}')
        df = pd.read_csv(path, dtype={'query_table_id': str, 'model': str, 'approach': str}, keep_default_na=False)
        required = {'model', 'approach', 'query_table_id', *METRICS}
        if not required.issubset(df.columns) or df.empty or df.model.nunique() != 1:
            raise ValueError(f'Invalid result format: {path}')
        model = df.model.iloc[0]
        if model in groups:
            raise ValueError(f'Duplicate model: {model}')
        if df.duplicated(['approach', 'query_table_id']).any():
            raise ValueError(f'Duplicate queries: {path}')
        if not set(df.approach).issubset(APPROACHES):
            raise ValueError(f'Unknown approach: {path}')
        for metric in METRICS:
            df[metric] = pd.to_numeric(df[metric], errors='raise')
            if not np.isfinite(df[metric]).all() or not df[metric].between(0, 1).all():
                raise ValueError(f'Invalid metric {metric}: {path}')
        groups[model] = {ap: g.set_index('query_table_id').sort_index() for ap, g in df.groupby('approach')}
    records = []
    for a, b in combinations(sorted(groups), 2):
        if groups[a].keys() != groups[b].keys():
            raise ValueError(f'Approach sets differ: {a}, {b}')
        for approach in sorted(groups[a]):
            x, y = groups[a][approach], groups[b][approach]
            if not x.index.equals(y.index) or len(x) < 2:
                raise ValueError(f'Need identical sets of at least two queries: {a}, {b}, {approach}')
            for metric in METRICS:
                u, v = x[metric].to_numpy(), y[metric].to_numpy()
                diff = u - v
                sd = diff.std(ddof=1)
                if np.all(diff == 0):
                    pt = pw = 1.0
                else:
                    pt = float(ttest_rel(u, v).pvalue)
                    pw = float(wilcoxon(diff, alternative='two-sided').pvalue)
                records.append(dict(dataset=args.dataset, approach=approach, metric=metric,
                                    model_a=a, model_b=b, n_queries=len(diff), mean_a=u.mean(), mean_b=v.mean(),
                                    delta_a_minus_b=diff.mean(), cohen_dz=diff.mean()/sd if sd > 0 else np.nan,
                                    p_ttest=pt, p_wilcoxon=pw))
    out = pd.DataFrame(records)
    for test in ('ttest', 'wilcoxon'):
        col = f'p_{test}_holm'
        out[col] = holm(out[f'p_{test}'])
        out[f'significant_{test}'] = out[col] < args.alpha
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(f'{len(out)} comparisons saved to {args.output}')

if __name__ == '__main__':
    main()