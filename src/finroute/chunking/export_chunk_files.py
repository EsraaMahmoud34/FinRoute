"""Export each saved chunk as readable JSON, grouped by its source document."""
import json
from collections import defaultdict
from pathlib import Path


from finroute.core.config import PROJECT_ROOT as ROOT


def export_chunks(folder=ROOT / 'contextual retrieval'):
    counts = {}
    for version, filename in [('baseline', 'dataset_a.baseline.jsonl'),
                              ('contextualized', 'dataset_b.contextualized.jsonl')]:
        records = [json.loads(line) for line in (folder / 'chunked' / filename)
                   .read_text(encoding='utf-8').splitlines() if line.strip()]
        seen = set()
        per_source = defaultdict(int)
        for record in records:
            if record['chunk_id'] in seen:
                raise ValueError(f"Duplicate chunk ID: {record['chunk_id']}")
            seen.add(record['chunk_id'])
            source = Path(record['metadata']['source'].replace('\\', '/')
                          .replace('Monetary Policy Committee/json/jsons/',
                                   'Monetary Policy Committee/'))
            if source.is_absolute() or '..' in source.parts or ':' in str(source):
                raise ValueError(f'Invalid source path: {source}')
            per_source[source] += 1
            target = folder / version / source.with_suffix('') / f'chunk_{per_source[source]:04d}.json'
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')
        counts[version] = len(records)
    return counts


if __name__ == '__main__':
    print(json.dumps(export_chunks(), indent=2))
