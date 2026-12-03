import argparse
import csv
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

SOURCE = 'https://raw.githubusercontent.com/ArtsEngine/concreteness/master/Concreteness_ratings_Brysbaert_et_al_BRM.txt'
DEFAULT = Path('resources/abstract_words/abstract_words_1000.csv')

def select_words(raw):
    rows = list(csv.DictReader(raw.decode('utf-8-sig').splitlines(), delimiter='\t'))
    candidates = [(r["Word"], float(r["Conc.M"])) for r in rows
    if r["Bigram"] == "0" and r["Dom_Pos"] == "Noun" and r["Word"] and not any(c.isspace() for c in r["Word"])]

    if len({w for w, _ in candidates}) != len(candidates):
        raise ValueError('Duplicate words in source')
        
    selected = sorted(candidates, key=lambda x: (x[1], x[0]))[:1000]
    if len(selected) != 1000 or not all(1 <= s <= 5 for _, s in candidates):
        raise ValueError('Invalid source vocabulary')
    stats = {'total_terms': len(rows), 'single_words': len(candidates),
             'excluded_terms': len(rows)-len(candidates),
             'exactly_1': sum(s == 1 for _, s in candidates),
             'below_1_5': sum(s < 1.5 for _, s in candidates),
             'below_2': sum(s < 2 for _, s in candidates),
             'at_most_2': sum(s <= 2 for _, s in candidates),
             'selected': len(selected), 'min_selected': selected[0][1],
             'max_selected': selected[-1][1], 'source_sha256': hashlib.sha256(raw).hexdigest(),
             'source_url': SOURCE, 'selection': 'Conc.M ascending, Word ascending; Bigram=0; no whitespace'}
    return selected, stats

def load_vocabulary(path=DEFAULT):
    raw = Path(path).read_bytes()
    rows = list(csv.DictReader(raw.decode('utf-8-sig').splitlines()))
    words = [r['Word'] for r in rows]
    if len(words) != 1000 or len(set(words)) != 1000 or any(not w or any(c.isspace() for c in w) for w in words):
        raise ValueError('Expected exactly 1000 unique single words')
    return words, hashlib.sha256(raw).hexdigest()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, help='Local original TSV; otherwise download the mirror')
    p.add_argument('--output', type=Path, default=DEFAULT)
    args = p.parse_args()
    if args.source:
        raw = args.source.read_bytes()
    else:
        with urlopen(SOURCE, timeout=60) as response:
            raw = response.read()
    selected, stats = select_words(raw)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Word', 'Conc.M'])
        writer.writerows(selected)
    args.output.with_suffix('.stats.json').write_text(json.dumps(stats, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()