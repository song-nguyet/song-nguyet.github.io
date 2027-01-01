import assert from 'node:assert/strict';
import test from 'node:test';
import { EVIDENCE_STATUSES, LESSON_MANIFEST, validateLessonManifest } from '../../academy/content.mjs';

function assertBilingual(text) {
  for (const language of ['vi', 'en']) {
    assert.ok(text[language]?.trim(), `Missing ${language} text`);
  }
}

test('the Academy has seven ordered bilingual lessons with valid steps and evidence', () => {
  assert.deepEqual(LESSON_MANIFEST.map(({ id }) => id), ['vectors', 'relay', 'wire', 'firewall', 'evidence', 'depth', 'multislot']);
  assert.deepEqual(EVIDENCE_STATUSES, ['measured (internal)', 'demo', 'formal model', 'open question']);
  for (const lesson of LESSON_MANIFEST) {
    assertBilingual(lesson.title);
    assertBilingual(lesson.summary);
    assert.deepEqual(lesson.steps.map(({ kind }) => kind), ['concept', 'experiment', 'evidence', 'check']);
    for (const step of lesson.steps) assertBilingual(step.text);
    const required = lesson.completion.stepIds;
    assert.equal(new Set(required).size, required.length);
    assert.deepEqual(required, lesson.steps.filter(({ kind }) => kind === 'check').map(({ id }) => id));
    assert.ok(lesson.evidence.length);
    for (const item of lesson.evidence) {
      assert.ok(EVIDENCE_STATUSES.includes(item.status));
      assert.match(item.sourceUrl, /^https:\/\//);
      assert.ok(item.sourceRef.trim());
      assertBilingual(item.limitation);
    }
  }
  assert.deepEqual(validateLessonManifest(LESSON_MANIFEST), []);
});

const invalidChanges = [
  ['duplicate lesson ID', lessons => lessons.push(lessons[0])],
  ['missing lesson version', ([lesson]) => delete lesson.version],
  ['missing lesson title translation', ([lesson]) => delete lesson.title.vi],
  ['missing lesson summary translation', ([lesson]) => delete lesson.summary.en],
  ['duplicate step ID', ([lesson]) => lesson.steps.push(lesson.steps[0])],
  ['unsupported step kind', ([lesson]) => { lesson.steps[0].kind = 'video'; }],
  ['missing step translation', ([lesson]) => delete lesson.steps[0].text.en],
  ['missing evidence', ([lesson]) => { lesson.evidence = []; }],
  ['invalid evidence status', ([lesson]) => { lesson.evidence[0].status = 'verified'; }],
  ['missing evidence URL', ([lesson]) => delete lesson.evidence[0].sourceUrl],
  ['unsafe evidence URL', ([lesson]) => { lesson.evidence[0].sourceUrl = 'javascript:void(0)'; }],
  ['missing evidence reference', ([lesson]) => { lesson.evidence[0].sourceRef = ' '; }],
  ['missing evidence limitation', ([lesson]) => delete lesson.evidence[0].limitation.vi],
  ['missing completion steps', ([lesson]) => { lesson.completion.stepIds = []; }],
  ['duplicate completion step ID', ([lesson]) => lesson.completion.stepIds.push(lesson.completion.stepIds[0])],
  ['unknown completion step ID', ([lesson]) => lesson.completion.stepIds.push('unknown')],
];

for (const [label, change] of invalidChanges) {
  test(`manifest validation rejects ${label}`, () => {
    const lessons = structuredClone(LESSON_MANIFEST);
    change(lessons);
    assert.ok(validateLessonManifest(lessons).length > 0);
  });
}

test('manifest validation reports errors for non-manifest values', () => {
  for (const value of [null, {}, [], [null]]) {
    assert.ok(validateLessonManifest(value).length > 0);
  }
});
