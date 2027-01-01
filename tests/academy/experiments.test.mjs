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
    wire: { frameSize: 76, tamper: true, answer: { before: 'accepted', after: 'rejected' } },
    firewall: { conclusion: 'scoped-probe' },
    evidence: { cardIndex: 1, answer: evidenceCards[1] },
    depth: { senderLayer: 18, targetLayer: 24, tested: [8, 24] },
    multislot: { mode: 'repeat', compared: ['k4', 'repeat'] },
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

    const changed = runExperiment('wire', {
      frameSize,
      tamper: true,
      byteIndex: frameSize - 1,
      answer: { before: 'accepted', after: 'rejected' },
    });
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

test('wire completion requires the correct before/after verification answer for both frame sizes', () => {
  const correct = { before: 'accepted', after: 'rejected' };
  for (const [frameSize, tamperInput] of [
    [52, { tamper: true }],
    [76, { tamper: true, byteIndex: 75 }],
  ]) {
    const clean = runExperiment('wire', { frameSize });
    assert.equal(clean.verification, 'accepted');
    assert.equal(clean.tamperedIndex, null);

    const changed = runExperiment('wire', { frameSize, ...tamperInput });
    assert.equal(changed.verification, 'rejected');
    assert.equal(changed.tamperedIndex, tamperInput.byteIndex ?? (frameSize === 52 ? 28 : 44));

    const solved = runExperiment('wire', { frameSize, ...tamperInput, answer: correct });
    assert.equal(solved.complete, true);
    assert.equal(solved.verification, 'rejected');
    assert.equal(solved.tamperedIndex, changed.tamperedIndex);
    assert.deepEqual(solved.bytes, changed.bytes);

    // Display keeps tracking the fixture even when the answer is missing.
    assert.equal(runExperiment('wire', { frameSize }).complete, false);
    assert.equal(runExperiment('wire', { frameSize, ...tamperInput }).complete, false);

    const wrongAnswers = [
      undefined,
      null,
      'rejected',
      {},
      { before: 'accepted' },
      { after: 'rejected' },
      { before: 'rejected', after: 'accepted' },
      { before: 'accepted', after: 'accepted' },
      { before: 'rejected', after: 'rejected' },
      { before: 'accepted', after: 'unknown' },
      { before: 'ACCEPTED', after: 'REJECTED' },
    ];
    for (const answer of wrongAnswers) {
      const result = runExperiment('wire', { frameSize, ...tamperInput, answer });
      assert.equal(result.complete, false, `${frameSize} ${JSON.stringify(answer)}`);
      assert.equal(result.verification, 'rejected');
    }

    // A correct answer cannot substitute for actually tampering with the frame.
    const untampered = runExperiment('wire', { frameSize, answer: correct });
    assert.equal(untampered.verification, 'accepted');
    assert.equal(untampered.complete, false);
  }

  // An explicit answer field is accepted even though display data is tamper-driven.
  const viaAnswer = runExperiment('wire', { answer: correct, tamper: true });
  assert.equal(viaAnswer.complete, true);
  assert.equal(viaAnswer.verification, 'rejected');
  assert.equal(viaAnswer.tamperedIndex, 28);
  // Answers must match the observed state: a matching "accepted/accepted" is still wrong.
  assert.equal(runExperiment('wire', { answer: { before: 'accepted', after: 'accepted' } }).complete, false);
  assert.equal(runExperiment('wire', { answer: { before: 'rejected', after: 'rejected' }, tamper: true }).complete, false);
});

test('depth explorer requires an early and a late layer trial and labels the toy scope', () => {
  const baseline = runExperiment('depth');
  assert.equal(baseline.status, 'demo');
  assert.equal(baseline.remainingLayers, 13);
  assert.equal(baseline.complete, false);
  assert.equal(runExperiment('depth', { targetLayer: 8, tested: [8] }).complete, false);
  const compared = runExperiment('depth', { targetLayer: 24, tested: [8, 24] });
  assert.equal(compared.complete, true);
  assert.equal(compared.remainingLayers, 5);
  assert.match(compared.limitation.en, /toy formula/i);
  assert.throws(() => runExperiment('depth', { targetLayer: 30 }), RangeError);
});

test('multislot explorer compares equal budgets and requires both modes', () => {
  const k4 = runExperiment('multislot', { mode: 'k4', compared: ['k4'] });
  const repeat = runExperiment('multislot', { mode: 'repeat', compared: ['k4', 'repeat'] });
  assert.equal(k4.matchedBytes, repeat.matchedBytes);
  assert.equal(k4.distinctValues, 4);
  assert.equal(repeat.distinctValues, 1);
  assert.equal(k4.complete, false);
  assert.equal(repeat.complete, true);
  assert.match(repeat.limitation.en, /does not claim/i);
  assert.throws(() => runExperiment('multislot', { mode: 'other' }), RangeError);
});

test('firewall demo limits observable bit recovery to its toy probe', () => {
  const result = runExperiment('firewall');
  assert.equal(result.status, 'demo');
  assert.equal(result.before.recovered, 8);
  assert.equal(result.after.recovered, 4);
  assert.equal(result.totalBits, 8);
  assert.match(result.limitation.en, /specific probe.*does not establish general privacy/i);
  assert.match(result.limitation.en, /simplified 8-bit illustration.*distinct from the measured 16-bit C02 probe/i);
  assert.match(result.limitation.vi, /minh họa 8-bit đơn giản hóa.*C02 16-bit/i);
  assert.equal(result.totalBits, 8);
  assert.equal(result.scope.simplifiedBits, 8);
  assert.match(result.scope.measuredProbe, /16-bit/);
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
    { tamper: true, answer: { before: 'accepted', after: 'rejected' } },
    { conclusion: 'scoped-probe' },
    { cardIndex: 0, answer: evidenceCards[0] },
    { senderLayer: 18, targetLayer: 24, tested: [8, 24] },
    { mode: 'k4', compared: ['k4', 'repeat'] },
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
