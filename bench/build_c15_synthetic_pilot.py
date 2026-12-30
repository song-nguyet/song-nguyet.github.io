#!/usr/bin/env python3
"""Build a fixed synthetic development suite and its reproducibility manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
from collections import Counter
from pathlib import Path


RENDERINGS = (
    'Subject: {alias}. {context} {question}',
    '{context} The selected subject is {alias}. Answer: {question}',
    '{question} Use this record: {context} Selected subject: {alias}.',
)
RULES = (
    ('irrelevant', 'sum', 'The counters are 7 and 5.', 'What is their sum?', (str(7 + 5),) * 8),
    ('irrelevant', 'maximum', 'The readings are 16, 4, and 9.', 'What is the largest reading?', (str(max(16, 4, 9)),) * 8),
    ('irrelevant', 'membership', 'The allowed codes are X, Z, and T.', 'Is Z allowed?', ('yes',) * 8),
    ('irrelevant', 'ordering', 'The itinerary is quay, arch, dome.', 'What follows arch?', ('dome',) * 8),
    ('many_to_one', 'parity', 'Classify the assigned integer as odd or even.', 'What is the subject class?', tuple('odd' if index % 2 else 'even' for index in range(8))),
    ('many_to_one', 'interval', 'Classify assigned scores below 14 as low and all others as high.', 'What is the subject class?', tuple('low' if score < 14 else 'high' for score in range(10, 18))),
    ('many_to_one', 'marker', 'Records marked S store indoors; records marked R store outdoors.', 'Where is the subject stored?', tuple({'S': 'indoors', 'R': 'outdoors'}[marker] for marker in 'SSRRSSRR')),
    ('many_to_one', 'comparison', 'Identical paired marks match; different marks differ.', 'How do the subject marks compare?', tuple('match' if left == right else 'differ' for left, right in ('AA', 'AB', 'BB', 'BA', 'CC', 'CD', 'DD', 'DC'))),
    ('required', 'ticket', 'Each subject has its own issued ticket.', 'What is the ticket?', tuple(f'ticket-{410 + index}' for index in range(8))),
    ('required', 'coordinates', 'Each subject is assigned an exclusive grid position.', 'What is the grid position?', tuple(f'{column}{row}' for column in 'ABCD' for row in (2, 7))),
    ('required', 'offset', 'Report three times the assigned dial setting plus seven.', 'What is the computed value?', tuple(str(3 * setting + 7) for setting in range(8))),
    ('required', 'dispatch', 'The receiver uses the subject-specific dispatch destination.', 'What is the destination?', ('dock', 'hall', 'vault', 'shed', 'yard', 'tower', 'loft', 'depot')),
)


REFERENCE_VALUES = {
    'parity': tuple(range(8)),
    'interval': tuple(range(10, 18)),
    'marker': tuple('SSRRSSRR'),
    'comparison': ('AA', 'AB', 'BB', 'BA', 'CC', 'CD', 'DD', 'DC'),
    'offset': tuple(range(8)),
}


def canonical_json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(',', ':'), allow_nan=False).encode('ascii')


def digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def build(seed: int) -> dict:
    aliases = [f'Velqar{number:03d}' for number in range(len(RULES) * 8)]
    assignment = aliases.copy()
    random.Random(seed).shuffle(assignment)
    rows = []
    families = []
    eligibility = [{'alias': alias, 'status': 'pending_tokenizer_check'} for alias in aliases]
    for family_index, (fixture, rule, context, question, answers) in enumerate(RULES):
        family_id = f'{fixture}:{rule}'
        subjects = assignment[family_index * 8:(family_index + 1) * 8]
        entries = dict(zip(subjects, answers, strict=True))
        reference_values = {} if fixture == 'irrelevant' else dict(zip(subjects, REFERENCE_VALUES.get(rule, answers), strict=True))
        families.append({
            'id': family_id, 'fixture': fixture, 'source': 'c15-hand-authored-v1',
            'answer_counts': dict(Counter(answers)), 'reference_values': reference_values,
        })
        for subject_index, (alias, answer) in enumerate(entries.items()):
            subject_id = f'{family_id}:{subject_index:02d}'
            for rendering_index, rendering in enumerate(RENDERINGS):
                prefix, suffix = rendering.split('{alias}', 1)
                rendered_prefix = prefix.format(context=context, question=question)
                prompt = rendered_prefix + alias + suffix.format(context=context, question=question)
                start = len(rendered_prefix.encode('utf-8'))
                rows.append({
                    'id': f'{subject_id}:{rendering_index}', 'family_id': family_id, 'fixture': fixture,
                    'subject_id': subject_id, 'alias': alias, 'template_id': f'c15-common-v1:{rendering_index}',
                    'match_group': f'{family_id}:{rendering_index}', 'partition': 'development',
                    'prompt': prompt, 'subject_utf8_span': [start, start + len(alias.encode('utf-8'))],
                    'expected_answer': answer,
                })
    return {'manifest': {
        'schema': 'c15.synthetic-development.v1', 'generator_sha256': digest(Path(__file__).read_bytes()),
        'python_version': platform.python_version(), 'rng': {'alias_assignment': seed},
        'partition': 'development', 'family_coverage': 'fixed_suite_independence_unverified',
        'tokenizer_status': 'pending', 'confirmatory_eligible': False,
        'row_count': len(rows), 'subject_count': len(aliases), 'family_count': len(families),
        'rows_canonical_sha256': digest(canonical_json(rows)),
        'candidate_bank_canonical_sha256': digest(canonical_json(aliases)),
        'families': families, 'alias_eligibility': eligibility,
    }, 'rows': rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=1501)
    options = parser.parse_args()
    corpus = build(options.seed)
    with options.output.open('x', encoding='utf-8', newline='\n') as output:
        json.dump(corpus, output, indent=2, sort_keys=True, allow_nan=False)
        output.write('\n')
    manifest = corpus['manifest']
    print(f"{manifest['row_count']} development rows; canonical SHA-256 {manifest['rows_canonical_sha256']}")


if __name__ == '__main__':
    main()
