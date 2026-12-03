import argparse
import json
import pickle
from pathlib import Path

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pickle', type=Path, required=True)
    p.add_argument('--show-skipped', action='store_true')
    args = p.parse_args()
    with args.pickle.open('rb') as f:
        data = pickle.load(f)
    if not isinstance(data, dict) or data.get('meta', {}).get('schema') != 'exp2':
        raise ValueError('Expected the current exp2 manifest')
    meta, tables = data['meta'], data['tables']
    missing = [key for key, entry in tables.items()
               if not (args.pickle.parent / entry['shard']).is_file()]
    result = {key: meta.get(key) for key in ('schema', 'model_name', 'model_id', 'embedding_dim', 'context_length', 'input_dir')}
    result.update(complete=data['complete'], cached_tables=len(tables),
                  cached_rows=sum(entry['n_rows'] for entry in tables.values()),
                  skipped_tables=len(data['skipped']), explicitly_excluded=len(meta['excluded_files']),
                  missing_shards=len(missing), missing_shard_tables=missing)
    if args.show_skipped:
        result['skipped'] = data['skipped']
        result['excluded_files'] = meta['excluded_files']
    print(json.dumps(result, indent=2))
    if missing:
        raise SystemExit(1)

if __name__ == '__main__':
    main()