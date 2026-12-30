#!/usr/bin/env python3
"""Audit rendered C15 development prompts with the historical C15 tokenizer."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import importlib.util
import json
from pathlib import Path

from build_c15_synthetic_pilot import canonical_json, digest


C15_TOKENIZER_SHA256 = '9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--tokenizer', type=Path, required=True)
    parser.add_argument('--jko-source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    options = parser.parse_args()
    tokenizer_hash = digest(options.tokenizer.read_bytes())
    if tokenizer_hash != C15_TOKENIZER_SHA256:
        parser.error('tokenizer hash differs from the C15 input manifest')
    spec = importlib.util.spec_from_file_location('c15_jko_tokenizer_source', options.jko_source)
    if spec is None or spec.loader is None:
        parser.error('cannot load JKO tokenizer source')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    tokenizer = module.ExactBPETokenizer(str(options.tokenizer))
    corpus = json.loads(options.corpus.read_bytes())
    rows = corpus['rows']
    manifest = corpus['manifest']
    aliases = [entry['alias'] for entry in manifest['alias_eligibility']]
    if digest(canonical_json(rows)) != manifest['rows_canonical_sha256']:
        parser.error('canonical rows do not match corpus manifest')
    if digest(canonical_json(aliases)) != manifest['candidate_bank_canonical_sha256']:
        parser.error('alias bank does not match corpus manifest')
    by_alias = defaultdict(list)
    for row in rows:
        prompt = row['prompt'].encode('utf-8')
        start, end = row['subject_utf8_span']
        alias = row['alias']
        if not 0 < start < end <= len(prompt) or prompt[start:end].decode('utf-8') != alias:
            parser.error(f"invalid subject span: {row['id']}")
        context_start = start - int(prompt[start - 1:start] == b' ')
        prefix = tokenizer.encode(prompt[:context_start].decode('utf-8'))
        subject_text = prompt[context_start:end].decode('utf-8')
        subject_tokens = tokenizer.encode(subject_text)
        suffix = tokenizer.encode(prompt[end:].decode('utf-8'))
        exact = (tokenizer.encode(row['prompt']) == prefix + subject_tokens + suffix
                 and ''.join(tokenizer.decode_token(token) for token in subject_tokens) == subject_text)
        by_alias[alias].append({'row_id': row['id'], 'tokens': subject_tokens, 'boundary_exact': exact,
                                'token_start': len(prefix) if exact else None})
    if set(by_alias) != set(aliases) or len(aliases) != len({alias.casefold() for alias in aliases}):
        parser.error('rendered aliases and candidate bank do not match uniquely')
    eligible_tokens = {}
    for alias, observations in by_alias.items():
        token_sets = {tuple(entry['tokens']) for entry in observations}
        if all(entry['boundary_exact'] and len(entry['tokens']) == 1 for entry in observations) and len(token_sets) == 1:
            eligible_tokens[alias] = next(iter(token_sets))[0]
    token_counts = Counter(eligible_tokens.values())
    eligible = {alias: token for alias, token in eligible_tokens.items() if token_counts[token] == 1}
    report = {
        'schema': 'c15.synthetic-tokenizer-audit.v1', 'scope': 'rendered_development_prompts_only',
        'corpus_rows_sha256': manifest['rows_canonical_sha256'], 'tokenizer_sha256': tokenizer_hash,
        'jko_source_sha256': digest(options.jko_source.read_bytes()),
        'row_count': len(rows), 'alias_count': len(aliases), 'eligible_alias_count': len(eligible),
        'single_token_row_count': sum(entry['boundary_exact'] and len(entry['tokens']) == 1
                                      for observations in by_alias.values() for entry in observations),
        'alias_token_count_histogram': dict(Counter(len(entry['tokens']) for observations in by_alias.values() for entry in observations)),
        'eligible_alias_token_ids': eligible, 'per_alias': dict(by_alias),
        'ready_for_model_pilot': False,
    }
    with options.output.open('x', encoding='utf-8') as output:
        json.dump(report, output, indent=2, sort_keys=True, allow_nan=False)
        output.write('\n')
    print(f'{len(eligible)}/{len(aliases)} eligible aliases; {report["single_token_row_count"]}/{len(rows)} eligible rendered spans')


if __name__ == '__main__':
    main()
