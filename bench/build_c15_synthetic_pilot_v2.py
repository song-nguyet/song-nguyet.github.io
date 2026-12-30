#!/usr/bin/env python3
"""Build and audit C15 development prompts with single-token synthetic labels."""
from __future__ import annotations

import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import platform
import random
import re

from audit_c15_synthetic_tokenizer import C15_TOKENIZER_SHA256
from build_c15_synthetic_pilot import REFERENCE_VALUES, RENDERINGS, RULES, canonical_json, digest


def load_tokenizer(tokenizer_path, source_path):
    tokenizer_hash = digest(tokenizer_path.read_bytes())
    if tokenizer_hash != C15_TOKENIZER_SHA256:
        raise ValueError('tokenizer hash differs from the C15 input manifest')
    spec = importlib.util.spec_from_file_location('c15_jko_tokenizer_source', source_path)
    if spec is None or spec.loader is None:
        raise ValueError('cannot load local JKO tokenizer source')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ExactBPETokenizer(str(tokenizer_path))


def select_labels(tokenizer, seed):
    candidates = []
    rejected = Counter()
    for piece, token_id in sorted(tokenizer.vocab.items()):
        if not re.fullmatch(r'Ġ[a-z]{4,8}', piece):
            rejected['outside_lowercase_ascii_word_filter'] += 1
            continue
        alias = piece[1:]
        if tokenizer.encode(' ' + alias) != [token_id] or tokenizer.decode_token(token_id) != ' ' + alias:
            rejected['not_exact_space_prefixed_token'] += 1
            continue
        candidates.append((alias, token_id))
    if len(candidates) < 96 or len({token for _, token in candidates}) != len(candidates):
        raise ValueError('candidate bank lacks enough distinct aliases and token IDs')
    selected = sorted(random.Random(seed).sample(candidates, 96))
    return selected, {'eligible_candidate_count': len(candidates), 'eligible_candidate_sha256': digest(canonical_json(candidates)),
                      'rejected_counts': dict(rejected), 'eligible_not_selected': len(candidates) - len(selected)}


def audit_prompt(tokenizer, prompt, spans):
    positions = []
    cursor = 0
    assembled_tokens = []
    for start, end, alias, token_id, role in sorted(spans):
        if not cursor < start < end or prompt[start - 1:end] != ' ' + alias:
            raise ValueError(f'bad rendered span for {alias}')
        assembled_tokens.extend(tokenizer.encode(prompt[cursor:start - 1]))
        positions.append({'role': role, 'alias': alias, 'token_id': token_id,
                          'token_index': len(assembled_tokens), 'alias_utf8_span': [start, end],
                          'token_utf8_span': [start - 1, end]})
        assembled_tokens.append(token_id)
        cursor = end
    assembled_tokens.extend(tokenizer.encode(prompt[cursor:]))
    if tokenizer.encode(prompt) != assembled_tokens:
        raise ValueError('alias boundaries do not match full prompt encoding')
    return positions


def build(tokenizer, bank_seed, assignment_seed, hashes):
    selected, selection = select_labels(tokenizer, bank_seed)
    assignment = selected.copy()
    random.Random(assignment_seed).shuffle(assignment)
    rows, families, audits = [], [], []
    counts = Counter()
    for family_index, (fixture, rule, context, question, answers) in enumerate(RULES):
        family_id = f'{fixture}:{rule}'
        group = assignment[family_index * 8:(family_index + 1) * 8]
        values = {} if fixture == 'irrelevant' else dict(zip((alias for alias, _ in group), REFERENCE_VALUES.get(rule, answers), strict=True))
        families.append({'id': family_id, 'fixture': fixture, 'source': 'c15-hand-authored-v1',
                         'answer_counts': dict(Counter(answers)), 'reference_values': values})
        table, table_spans = '', []
        if values:
            table = 'Reference table:'
            for alias, token_id in sorted(group):
                start = len(table) + 1
                table += f' {alias} = {values[alias]};'
                table_spans.append((start, start + len(alias), alias, token_id, 'reference'))
            table += ' '
        for subject_index, ((alias, token_id), answer) in enumerate(zip(group, answers, strict=True)):
            subject_id = f'{family_id}:{subject_index:02d}'
            for rendering_index, rendering in enumerate(RENDERINGS):
                prefix, suffix = rendering.split('{alias}', 1)
                rendered_prefix = table + prefix.format(context=context, question=question)
                prompt = rendered_prefix + alias + suffix.format(context=context, question=question)
                if not prompt.isascii():
                    raise ValueError('fixture renderer needs ASCII for byte offsets')
                start = len(rendered_prefix)
                row_id = f'{subject_id}:{rendering_index}'
                positions = audit_prompt(tokenizer, prompt, table_spans + [(start, start + len(alias), alias, token_id, 'subject')])
                subject = next(position for position in positions if position['role'] == 'subject')
                counts.update(position['role'] for position in positions)
                rows.append({'id': row_id, 'family_id': family_id, 'fixture': fixture, 'subject_id': subject_id,
                             'alias': alias, 'alias_token_id': token_id, 'subject_token_index': subject['token_index'],
                             'template_id': f'c15-common-v2:{rendering_index}', 'expected_answer': answer,
                             'match_group': f'{family_id}:{rendering_index}', 'partition': 'development',
                             'prompt': prompt, 'subject_utf8_span': subject['alias_utf8_span']})
                audits.append({'row_id': row_id, 'positions': positions})
    rows_hash = digest(canonical_json(rows))
    bank_hash = digest(canonical_json(selected))
    audit = {'schema': 'c15.synthetic-tokenizer-audit.v2', 'input_sha256': hashes,
             'rows_canonical_sha256': rows_hash, 'bank_canonical_sha256': bank_hash,
             'single_token_positions': dict(counts), 'selection': selection, 'rows': audits}
    corpus = {'manifest': {'schema': 'c15.synthetic-development.v2', 'input_sha256': hashes,
                           'python_version': platform.python_version(), 'partition': 'development',
                           'confirmatory_eligible': False, 'family_coverage': 'fixed_suite_independence_unverified',
                           'rng': {'label_bank': bank_seed, 'alias_assignment': assignment_seed},
                           'row_count': len(rows), 'subject_count': len(selected), 'family_count': len(families),
                           'rows_canonical_sha256': rows_hash, 'bank_canonical_sha256': bank_hash,
                           'audit_canonical_sha256': digest(canonical_json(audit)),
                           'alias_bank': dict(selected), 'families': families}, 'rows': rows}
    return corpus, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tokenizer', type=Path, required=True)
    parser.add_argument('--jko-source', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--bank-seed', type=int, default=1502)
    parser.add_argument('--assignment-seed', type=int, default=1503)
    options = parser.parse_args()
    source_dir = Path(__file__).resolve().parent
    hashes = {'tokenizer': digest(options.tokenizer.read_bytes()), 'jko_source': digest(options.jko_source.read_bytes()),
              **{name: digest((source_dir / name).read_bytes()) for name in (
                  Path(__file__).name, 'build_c15_synthetic_pilot.py', 'audit_c15_synthetic_tokenizer.py')}}
    tokenizer = load_tokenizer(options.tokenizer, options.jko_source)
    corpus, audit = build(tokenizer, options.bank_seed, options.assignment_seed, hashes)
    options.output_dir.mkdir(exist_ok=False)
    for name, result in [('c15_synthetic_development_v2.json', corpus), ('c15_synthetic_tokenizer_audit_v2.json', audit)]:
        (options.output_dir / name).write_bytes(canonical_json(result) + b'\n')
    print(corpus['manifest']['row_count'], audit['single_token_positions'])


if __name__ == '__main__':
    main()
