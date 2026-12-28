import { LESSON_MANIFEST } from './content.mjs';

const PROGRESS_VERSION = 1;
export const ACADEMY_PROGRESS_KEY = 'neuralese.academy.progress.v1';

const knownSteps = new Map(LESSON_MANIFEST.map(({ id, steps }) => [id, new Set(steps.map(step => step.id))]));

function isLanguage(language) {
  return language === 'vi' || language === 'en';
}

function completedLessonIds(completedSteps) {
  return LESSON_MANIFEST.filter(({ id, completion }) => (
    completion.stepIds.every(stepId => completedSteps[id]?.includes(stepId))
  )).map(({ id }) => id);
}

function parseProgress(raw) {
  let saved;
  try {
    saved = JSON.parse(raw);
  } catch {
    saved = null;
  }
  if (saved?.version !== PROGRESS_VERSION) saved = null;

  const completedSteps = {};
  for (const [id, validSteps] of knownSteps) {
    const storedSteps = saved?.completedSteps?.[id];
    if (!Array.isArray(storedSteps)) continue;

    const steps = new Set(storedSteps.filter(stepId => validSteps.has(stepId)));
    if (steps.size) completedSteps[id] = [...steps];
  }

  return {
    version: PROGRESS_VERSION,
    language: isLanguage(saved?.language) ? saved.language : 'vi',
    lastLesson: knownSteps.has(saved?.lastLesson) ? saved.lastLesson : null,
    completedSteps,
    completedLessons: completedLessonIds(completedSteps),
  };
}

export function createProgressStore(storage) {
  // Keep the last serialized snapshot so a failed read or write can switch to
  // memory without losing the learner’s current state.
  let snapshot = null;
  let useStorage = Boolean(storage);

  function load() {
    if (useStorage) {
      try {
        snapshot = storage.getItem(ACADEMY_PROGRESS_KEY);
      } catch {
        useStorage = false;
      }
    }
    return parseProgress(snapshot);
  }

  function save(progress) {
    snapshot = JSON.stringify(progress);
    if (useStorage) {
      try {
        storage.setItem(ACADEMY_PROGRESS_KEY, snapshot);
      } catch {
        useStorage = false;
      }
    }
  }

  return {
    load,
    markStep(lessonId, stepId) {
      if (!knownSteps.get(lessonId)?.has(stepId)) return;
      const progress = load();
      const steps = progress.completedSteps[lessonId] ?? [];
      if (steps.includes(stepId)) return;

      progress.completedSteps[lessonId] = [...steps, stepId];
      progress.completedLessons = completedLessonIds(progress.completedSteps);
      save(progress);
    },
    setLanguage(language) {
      if (isLanguage(language)) save({ ...load(), language });
    },
    setLastLesson(lessonId) {
      if (knownSteps.has(lessonId)) save({ ...load(), lastLesson: lessonId });
    },
    isLessonComplete(lessonId) {
      return load().completedLessons.includes(lessonId);
    },
    isPathComplete() {
      return load().completedLessons.length === LESSON_MANIFEST.length;
    },
    reset() {
      snapshot = null;
      if (!storage) return;
      try {
        storage.removeItem(ACADEMY_PROGRESS_KEY);
        useStorage = true;
      } catch {
        useStorage = false;
      }
    },
  };
}

function defaultStorage() {
  try {
    return globalThis.window?.localStorage ?? null;
  } catch {
    return null;
  }
}

function detectWebGL() {
  try {
    const canvas = globalThis.document?.createElement('canvas');
    return Boolean(canvas?.getContext('webgl2') || canvas?.getContext('webgl'));
  } catch {
    return false;
  }
}

function detectAndroidBridge() {
  try {
    return Boolean(globalThis.window?.AndroidPocketBridge);
  } catch {
    return false;
  }
}

export function createPlatformAdapter({
  storage = defaultStorage(),
  platform = 'browser',
  openExternal = url => globalThis.window?.open?.(url, '_blank', 'noopener,noreferrer'),
} = {}) {
  return {
    platform,
    storage,
    openExternal,
    capabilities: {
      webAssembly: Boolean(globalThis.WebAssembly),
      webGL: detectWebGL(),
      webGPU: Boolean(globalThis.navigator?.gpu),
      androidBridge: platform === 'android' && detectAndroidBridge(),
    },
  };
}
