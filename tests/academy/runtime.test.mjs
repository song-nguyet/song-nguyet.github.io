import assert from 'node:assert/strict';
import test from 'node:test';
import { LESSON_MANIFEST } from '../../academy/content.mjs';
import {
  ACADEMY_PROGRESS_EXPORT_FORMAT,
  ACADEMY_PROGRESS_EXPORT_VERSION,
  ACADEMY_PROGRESS_KEY,
  createPlatformAdapter,
  createProgressStore,
  exportProgressJson,
  parseProgressImport,
} from '../../academy/runtime.mjs';

const defaults = { version: 1, language: 'vi', lastLesson: null, completedSteps: {}, completedLessons: [] };

function localStorage(initialValue = null) {
  const data = new Map(initialValue === null ? [] : [[ACADEMY_PROGRESS_KEY, initialValue]]);
  return {
    getItem: key => data.get(key) ?? null,
    setItem: (key, value) => data.set(key, String(value)),
    removeItem: key => data.delete(key),
  };
}

function setGlobal(context, name, value) {
  const previous = Object.getOwnPropertyDescriptor(globalThis, name);
  Object.defineProperty(globalThis, name, { configurable: true, value });
  context.after(() => {
    if (previous) Object.defineProperty(globalThis, name, previous);
    else delete globalThis[name];
  });
}

test('a fresh store has no completed lessons and does not write storage', () => {
  const storage = localStorage();
  const progress = createProgressStore(storage);
  assert.equal(ACADEMY_PROGRESS_KEY, 'neuralese.academy.progress.v1');
  assert.deepEqual(progress.load(), defaults);
  assert.equal(progress.isPathComplete(), false);
  assert.equal(progress.isLessonComplete('vectors'), false);
  assert.equal(storage.getItem(ACADEMY_PROGRESS_KEY), null);
});

test('markStep persists only known checks and records duplicates once', () => {
  const storage = localStorage();
  const progress = createProgressStore(storage);
  progress.markStep('unknown', 'vectors-check');
  progress.markStep('vectors', 'relay-check');
  progress.markStep('__proto__', 'constructor');
  progress.markStep('vectors', 'vectors-concept');
  progress.markStep('vectors', 'vectors-experiment');
  progress.markStep('vectors', 'vectors-evidence');
  assert.equal(storage.getItem(ACADEMY_PROGRESS_KEY), null);

  assert.equal(progress.isLessonComplete('vectors'), false);
  progress.markStep('vectors', 'vectors-check');
  progress.markStep('vectors', 'vectors-check');
  assert.deepEqual(createProgressStore(storage).load(), {
    ...defaults,
    completedSteps: { vectors: ['vectors-check'] },
    completedLessons: ['vectors'],
  });
});

test('malformed JSON, invalid shapes, and old versions read as defaults', () => {
  for (const raw of ['{', 'null', '[]', '{"version":0,"language":"en"}']) {
    assert.deepEqual(createProgressStore(localStorage(raw)).load(), defaults);
  }
});

test('load filters unknown IDs and non-check steps from previous payloads', () => {
  const storage = localStorage(JSON.stringify({
    version: 1,
    language: 'fr',
    lastLesson: 'unknown',
    completedSteps: {
      vectors: ['vectors-concept', 'vectors-experiment', 'vectors-evidence', 'vectors-check', 'vectors-check', 'relay-check'],
      relay: 'relay-check',
      unknown: ['check'],
    },
    completedLessons: ['relay', 'firewall', 'unknown'],
    extra: 'ignored',
  }));
  assert.deepEqual(createProgressStore(storage).load(), {
    ...defaults,
    completedSteps: { vectors: ['vectors-check'] },
    completedLessons: ['vectors'],
  });
});

test('path completion requires all seven lessons’ checks', () => {
  const storage = localStorage();
  const progress = createProgressStore(storage);
  for (const lesson of LESSON_MANIFEST) {
    assert.equal(progress.isPathComplete(), false);
    for (const stepId of lesson.completion.stepIds) progress.markStep(lesson.id, stepId);
    assert.equal(progress.isLessonComplete(lesson.id), true);
  }
  assert.equal(progress.isLessonComplete('unknown'), false);
  assert.equal(createProgressStore(storage).isPathComplete(), true);
});

test('language and last lesson round-trip and invalid settings do not replace them', () => {
  const storage = localStorage();
  const progress = createProgressStore(storage);
  progress.setLanguage('en');
  progress.setLastLesson('wire');
  progress.setLanguage('fr');
  progress.setLastLesson('unknown');
  assert.deepEqual(createProgressStore(storage).load(), { ...defaults, language: 'en', lastLesson: 'wire' });
});

test('reset removes only the Academy key and restores defaults in a fresh store', () => {
  const storage = localStorage();
  storage.setItem('another-app', 'keep');
  const progress = createProgressStore(storage);
  progress.markStep('vectors', 'vectors-check');
  progress.setLanguage('en');
  assert.equal(progress.reset(), true);
  assert.equal(progress.reset(), true);
  assert.equal(storage.getItem(ACADEMY_PROGRESS_KEY), null);
  assert.equal(storage.getItem('another-app'), 'keep');
  assert.deepEqual(progress.load(), defaults);
  assert.deepEqual(createProgressStore(storage).load(), defaults);
});

test('stores sharing working storage preserve interleaved updates', () => {
  const storage = localStorage();
  const first = createProgressStore(storage);
  const second = createProgressStore(storage);
  first.setLanguage('en');
  second.setLastLesson('wire');
  assert.deepEqual(first.load(), { ...defaults, language: 'en', lastLesson: 'wire' });
});

test('blocked storage transparently falls back to in-memory progress', () => {
  function blocked() { throw new Error('Storage access denied'); }
  const progress = createProgressStore({ getItem: blocked, setItem: blocked, removeItem: blocked });
  progress.markStep('vectors', 'vectors-check');
  const snapshot = progress.load();
  snapshot.completedSteps.vectors.length = 0;
  assert.equal(progress.isLessonComplete('vectors'), true);
  progress.reset();
  assert.deepEqual(progress.load(), defaults);
});

test('failed writes retain the last loaded data and subsequent in-memory changes', () => {
  const storage = localStorage(JSON.stringify({ ...defaults, language: 'en' }));
  storage.setItem = () => { throw new Error('Quota exceeded'); };
  const progress = createProgressStore(storage);
  progress.markStep('vectors', 'vectors-check');
  assert.equal(progress.load().language, 'en');
  assert.equal(progress.isLessonComplete('vectors'), true);
  progress.reset();
  assert.equal(storage.getItem(ACADEMY_PROGRESS_KEY), null);
  assert.deepEqual(progress.load(), defaults);
});

test('reset reports failed persistent removal and can be retried after storage recovers', () => {
  const storage = localStorage(JSON.stringify({ ...defaults, language: 'en' }));
  const removeItem = storage.removeItem;
  storage.removeItem = () => { throw new Error('Storage access denied'); };
  const progress = createProgressStore(storage);
  assert.equal(progress.reset(), false);
  assert.deepEqual(progress.load(), defaults);
  assert.equal(createProgressStore(storage).load().language, 'en');

  storage.removeItem = removeItem;
  assert.equal(progress.reset(), true);
  assert.deepEqual(createProgressStore(storage).load(), defaults);
});

test('reset succeeds for a memory-only store', () => {
  const progress = createProgressStore(null);
  progress.markStep('vectors', 'vectors-check');
  assert.equal(progress.reset(), true);
  assert.deepEqual(progress.load(), defaults);
});

test('browser and PWA adapter report capabilities without reading an Android bridge', context => {
  let bridgeReads = 0;
  setGlobal(context, 'window', {
    get AndroidPocketBridge() { bridgeReads += 1; throw new Error('Bridge is not available'); },
  });
  setGlobal(context, 'navigator', { gpu: {} });
  setGlobal(context, 'WebAssembly', {});
  setGlobal(context, 'document', { createElement: () => ({ getContext: type => type === 'webgl2' ? {} : null }) });
  const storage = localStorage();
  const openExternal = url => url;
  const browser = createPlatformAdapter({ storage, openExternal });
  assert.equal(browser.platform, 'browser');
  assert.equal(browser.storage, storage);
  assert.equal(browser.openExternal, openExternal);
  assert.deepEqual(browser.capabilities, { webAssembly: true, webGL: true, webGPU: true, androidBridge: false });
  assert.equal(createPlatformAdapter({ platform: 'pwa' }).platform, 'pwa');
  assert.equal(bridgeReads, 0);
});

test('the adapter reports missing graphics and tolerates blocked default storage', context => {
  setGlobal(context, 'window', {
    get localStorage() { throw new Error('Storage access denied'); },
  });
  setGlobal(context, 'navigator', undefined);
  setGlobal(context, 'WebAssembly', undefined);
  setGlobal(context, 'document', { createElement: () => ({ getContext() { throw new Error('Graphics unavailable'); } }) });
  const adapter = createPlatformAdapter({ platform: 'android' });
  assert.deepEqual(adapter.capabilities, { webAssembly: false, webGL: false, webGPU: false, androidBridge: false });
  assert.deepEqual(createProgressStore(adapter.storage).load(), defaults);
});

test('Android mode detects an optional native bridge', context => {
  setGlobal(context, 'window', { AndroidPocketBridge: {} });
  assert.equal(createPlatformAdapter({ platform: 'android', storage: null }).capabilities.androidBridge, true);
});

test('export JSON carries an explicit format/version and only normalized progress fields', () => {
  const exported = JSON.parse(exportProgressJson({
    ...defaults,
    language: 'en',
    lastLesson: 'wire',
    completedSteps: {
      vectors: ['vectors-check', 'vectors-check', 'vectors-concept', 'unknown'],
      unknown: ['check'],
    },
    extra: 'ignored',
  }));
  assert.equal(ACADEMY_PROGRESS_EXPORT_FORMAT, 'neuralese-academy-progress');
  assert.equal(ACADEMY_PROGRESS_EXPORT_VERSION, 1);
  assert.equal(exported.format, ACADEMY_PROGRESS_EXPORT_FORMAT);
  assert.equal(exported.version, ACADEMY_PROGRESS_EXPORT_VERSION);
  assert.deepEqual(exported.progress, {
    ...defaults,
    language: 'en',
    lastLesson: 'wire',
    completedSteps: { vectors: ['vectors-check'] },
    completedLessons: ['vectors'],
  });
});

test('import JSON round-trips and filters unknown checks while preserving valid state', () => {
  const storage = localStorage();
  const source = createProgressStore(storage);
  source.setLanguage('en');
  source.setLastLesson('wire');
  source.markStep('vectors', 'vectors-check');
  source.markStep('relay', 'relay-check');
  const exported = source.exportData();

  const targetStorage = localStorage();
  const target = createProgressStore(targetStorage);
  target.markStep('vectors', 'vectors-check');
  const result = target.importData(exported);
  assert.equal(result.ok, true);
  assert.deepEqual(target.load(), {
    ...defaults,
    language: 'en',
    lastLesson: 'wire',
    completedSteps: { vectors: ['vectors-check'], relay: ['relay-check'] },
    completedLessons: ['vectors', 'relay'],
  });
  assert.deepEqual(createProgressStore(targetStorage).load(), target.load());
});

test('import JSON rejects malformed, wrong-format, wrong-version, and invalid-shape payloads without overwriting', () => {
  const storage = localStorage();
  const progress = createProgressStore(storage);
  progress.markStep('vectors', 'vectors-check');
  for (const [raw, error] of [
    ['{', 'invalid-json'],
    ['null', 'invalid-shape'],
    [JSON.stringify({ format: 'something-else', version: 1, progress: defaults }), 'unsupported-format'],
    [JSON.stringify({ format: ACADEMY_PROGRESS_EXPORT_FORMAT, version: 99, progress: defaults }), 'unsupported-version'],
    [JSON.stringify({ format: ACADEMY_PROGRESS_EXPORT_FORMAT, version: 1, progress: { ...defaults, version: 99 } }), 'unsupported-version'],
    [JSON.stringify({ format: ACADEMY_PROGRESS_EXPORT_FORMAT, version: 1, progress: { ...defaults, completedSteps: [] } }), 'invalid-shape'],
    [JSON.stringify({ format: ACADEMY_PROGRESS_EXPORT_FORMAT, version: 1, progress: { ...defaults, completedSteps: { vectors: 'vectors-check' } } }), 'invalid-shape'],
    [JSON.stringify({ format: ACADEMY_PROGRESS_EXPORT_FORMAT, version: 1, progress: { ...defaults, completedSteps: { vectors: [42] } } }), 'invalid-shape'],
    [JSON.stringify({ format: ACADEMY_PROGRESS_EXPORT_FORMAT, version: 1, progress: { ...defaults, language: 3 } }), 'invalid-shape'],
  ]) {
    const result = parseProgressImport(raw);
    assert.equal(result.ok, false, raw);
    assert.equal(result.error, error, raw);
    assert.equal(progress.importData(raw).ok, false);
  }
  assert.deepEqual(progress.load(), {
    ...defaults,
    completedSteps: { vectors: ['vectors-check'] },
    completedLessons: ['vectors'],
  });
});
