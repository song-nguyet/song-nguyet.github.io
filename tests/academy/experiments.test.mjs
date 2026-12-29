import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import test from 'node:test';
import { LESSON_MANIFEST } from '../../academy/content.mjs';
import { EXPERIMENTS, UnknownExperimentError, runExperiment } from '../../academy/experiments.mjs';

const evidenceCards = LESSON_MANIFEST.find(lesson => lesson.id === 'evidence').evidence;

test('all experiment results are deterministic for the same input', () => {
  const cases = {
    vector: { x: 4, y: 4 },
    relay: { comparedPaths: ['raw', 'learned'] },
    wire: { frameSize: 76, tamper: true },
    firewall: { conclusion: 'scoped-probe' },
    evidence: { cardIndex: 1, answer: evidenceCards[1] },
  };
  assert.deepEqual(Object.keys(EXPERIMENTS).sort(), Object.keys(cases).sort());
  for (const [id, input] of Object.entries(cases)) {
    assert.deepEqual(runExperiment(id, input), runExperiment(id, input), id);
  }
});

test('vector movement changes distance, exposes the lost dimension, and resets to baseline', () => {
  const baseline = runExperiment('vector');
  assert.deepEqual(baseline.vector, [1, 0]);
  assert.equal(baseline.distance, 0);
  assert.equal(baseline.complete, false);

  const moved = runExperiment('vector', { x: 4, y: 4 });
  assert.deepEqual(moved.vector, [4, 4]);
  assert.equal(moved.distance, 5);
  assert.equal(moved.directionDegrees, 45);
  assert.deepEqual(moved.projection, [4]);
  assert.equal(moved.complete, true);
  assert.equal(runExperiment('vector', { x: 0, y: 0 }).directionDegrees, null);
  assert.deepEqual(runExperiment('vector', { x: 4, y: 4, reset: true }), baseline);
});

test('relay compares three toy paths from a fixed state and requires the raw and learned paths', () => {
  const baseline = runExperiment('relay');
  assert.equal(baseline.status, 'demo');
  assert.deepEqual(baseline.paths.raw, baseline.sender);
  assert.notDeepEqual(baseline.paths.raw, baseline.paths.learned);
  assert.notDeepEqual(baseline.paths.linear, baseline.paths.learned);
  assert.equal(baseline.complete, false);
  assert.equal(runExperiment('relay', { comparedPaths: ['learned'] }).complete, false);
  const compared = runExperiment('relay', { comparedPaths: ['raw', 'linear', 'learned'] });
  assert.deepEqual(compared.paths, baseline.paths);
  assert.equal(compared.complete, true);
});

test('both educational frame sizes reject exactly one changed byte and reset cleanly', () => {
  for (const [frameSize, offsets, lengths] of [
    [52, [0, 28, 44], [28, 16, 8]],
    [76, [0, 44, 60], [44, 16, 16]],
  ]) {
    const clean = runExperiment('wire', { frameSize });
    assert.equal(clean.bytes.length, frameSize);
    assert.deepEqual(clean.sections.map(section => section.offset), offsets);
    assert.deepEqual(clean.sections.map(section => section.length), lengths);
    assert.equal(clean.verification, 'accepted');
    assert.equal(clean.complete, false);
    assert.match(clean.limitation.en, /educational.*SDK.*NTP inspector/i);

    const changed = runExperiment('wire', { frameSize, tamper: true, byteIndex: frameSize - 1 });
    const changedIndices = clean.bytes.flatMap((byte, index) => byte === changed.bytes[index] ? [] : [index]);
    assert.deepEqual(changedIndices, [frameSize - 1]);
    assert.equal(changed.tamperedIndex, frameSize - 1);
    assert.equal(changed.verification, 'rejected');
    assert.equal(changed.complete, true);
    assert.deepEqual(runExperiment('wire', { frameSize }), clean);
  }
  assert.throws(() => runExperiment('wire', { frameSize: 53 }), RangeError);
  assert.throws(() => runExperiment('wire', { tamper: true, byteIndex: -1 }), RangeError);
});

test('firewall demo limits observable bit recovery to its toy probe', () => {
  const result = runExperiment('firewall');
  assert.equal(result.status, 'demo');
  assert.equal(result.before.recovered, 8);
  assert.equal(result.after.recovered, 4);
  assert.equal(result.totalBits, 8);
  assert.match(result.limitation.en, /specific probe.*does not establish general privacy/i);
  assert.equal(result.complete, false);
  assert.equal(runExperiment('firewall', { conclusion: 'general-privacy' }).complete, false);
  assert.equal(runExperiment('firewall', { conclusion: 'scoped-probe' }).complete, true);
});

test('evidence matches all declared fields for the selected card', () => {
  for (const [cardIndex, answer] of evidenceCards.entries()) {
    assert.equal(runExperiment('evidence', { cardIndex, answer }).matches, true);
    for (const [field, otherValue] of Object.entries(evidenceCards[(cardIndex + 1) % evidenceCards.length])) {
      const wrong = { ...answer, [field]: otherValue };
      assert.equal(runExperiment('evidence', { cardIndex, answer: wrong }).matches, false, field);
    }
  }
  assert.equal(runExperiment('evidence', { cardIndex: -1, answer: evidenceCards[0] }).matches, false);
  assert.equal(runExperiment('evidence').matches, false);
});

test('manifest experiment and check configs resolve through the experiment API', () => {
  const passingInputs = [
    { x: 0, y: 1 },
    { comparedPaths: ['raw', 'learned'] },
    { tamper: true },
    { conclusion: 'scoped-probe' },
    { cardIndex: 0, answer: evidenceCards[0] },
  ];
  for (const [index, lesson] of LESSON_MANIFEST.entries()) {
    const { experimentId } = lesson.steps.find(step => step.kind === 'experiment');
    const check = lesson.steps.find(step => step.id === lesson.completion.stepIds[0]);
    assert.equal(check.check.experimentId, experimentId);
    const { resultKey, expected } = check.check;
    assert.equal(runExperiment(experimentId)[resultKey], false);
    assert.equal(runExperiment(experimentId, passingInputs[index])[resultKey], expected);
  }
});

test('unknown and inherited experiment IDs throw a typed error', () => {
  for (const id of ['missing', 'constructor', '__proto__']) {
    assert.throws(() => runExperiment(id), { name: 'UnknownExperimentError', experimentId: id });
    assert.throws(() => runExperiment(id), UnknownExperimentError);
  }
});

test('experiments load and run without browser or network globals', () => {
  const moduleUrl = new URL('../../academy/experiments.mjs', import.meta.url).href;
  execFileSync(process.execPath, ['--input-type=module', '--eval', `
    for (const key of ['fetch', 'XMLHttpRequest', 'WebSocket', 'window', 'document',
      'navigator', 'localStorage', 'caches', 'Worker']) {
      Object.defineProperty(globalThis, key, {
        get() { throw new Error('Unexpected access: ' + key); },
      });
    }
    const { EXPERIMENTS, runExperiment } = await import(${JSON.stringify(moduleUrl)});
    for (const id of Object.keys(EXPERIMENTS)) runExperiment(id);
    runExperiment('wire', { tamper: true });
  `]);
});
