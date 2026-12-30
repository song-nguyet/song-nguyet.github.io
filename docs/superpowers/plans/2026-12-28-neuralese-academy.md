# Neuralese Academy Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a bilingual, offline-first Neuralese Academy that runs from the hub in a PC browser/PWA and is mirrored into the Neuralese Pocket Lab Android WebView, with five guided lessons, deterministic experiments, local progress, and an embedded lab area.

**Architecture:** The hub repository is the canonical source for the Academy's static lesson app, content manifest, runtime, experiments, and service-worker asset list. A small sync script mirrors the `academy/` directory into `neuralese-pocket-lab/app/src/main/assets/academy/`; the existing Pocket Lab root page is opened through a same-origin embedded lab view, so the browser, PWA, and APK use the same Academy code and content while retaining the existing observatory and NTP inspector.

**Tech Stack:** Static HTML/CSS/ES modules, browser `localStorage`, Service Worker Cache API, Node.js `node:test` for content/runtime tests, Python standard library for the Pocket Lab asset sync script, and the existing Android WebView/Gradle build.

**Spec:** `docs/superpowers/specs/2026-12-28-neuralese-academy-design.md`

## Global Constraints

- The same lesson content and interaction contracts run in PC browser, PWA, and Android WebView/APK modes.
- The first successful online PWA setup caches the complete five-lesson curriculum, all experiment assets, and the embedded lab assets so an unopened lesson works after an offline relaunch.
- Lessons do not fetch model weights, invoke remote services, send analytics, or require an account.
- Android-only bridge capabilities are optional; no lesson may depend on the Android bridge.
- Progress stores only completed lesson IDs, lesson checks, language, and last-opened lesson under a versioned local key; reset must clear it.
- Every evidence card uses an explicit status such as `measured (internal)`, `demo`, `formal model`, or `open question` and links to a source/ref and limitation.
- The final checkpoint confirms completion of all five lesson checks; it is not a separate exam in this release.
- The existing eight-mode observatory and NTP inspector remain available inside the Academy's `Explore the lab` area.
- Core content remains usable without WebGL or WebGPU, with keyboard focus, visible labels, reduced-motion handling, and text fallbacks.

## Review Focus

- **Offline first launch:** an installed PWA must open an unopened lesson and the embedded lab after going offline; pin this with a complete service-worker asset-list test and an offline-cache smoke test.
- **Hub/Pocket Lab drift:** the APK mirror must contain the exact Academy files and build ID from the hub; pin this with a required-file and SHA-256 manifest test in the Pocket Lab repo.
- **Evidence inflation:** invalid or missing evidence status/source/limitation must fail manifest validation, and rendered cards must show the declared status rather than a generic success label.
- **Corrupt progress:** malformed local progress, unknown lesson IDs, and a stale schema must recover to a clean state; reset must remove every Academy key.
- **Capability failure:** missing WebGL/WebGPU or Android bridge must leave lessons and deterministic experiments usable and show a textual fallback instead of a blank screen.

---

### Task 1: Define and validate the Academy lesson contract

**Files:**
- Create: `academy/content.mjs`
- Create: `academy/runtime.mjs`
- Create: `tests/academy/content.test.mjs`
- Create: `tests/academy/runtime.test.mjs`
- Modify: `.gitignore` only if test output needs a repository-local ignore rule

**Interfaces:**
- Produces `LESSON_MANIFEST`, `EVIDENCE_STATUSES`, `validateLessonManifest(lessons)`, `createProgressStore(storage)`, `createPlatformAdapter(options)`, and `ACADEMY_PROGRESS_KEY` for later tasks.
- `createProgressStore(storage)` returns `{ load(), markStep(lessonId, stepId), setLanguage(language), setLastLesson(lessonId), isLessonComplete(lessonId), isPathComplete(), reset() }`.
- `createPlatformAdapter({ storage, platform, openExternal })` returns `{ platform, storage, openExternal, capabilities }` and never requires `window.AndroidPocketBridge`.

- [ ] **Step 1: Write failing manifest tests**

  Add tests that assert the manifest contains exactly the five lesson IDs `vectors`, `relay`, `wire`, `firewall`, and `evidence`; every lesson has Vietnamese and English title/summary/text; every step has a supported `kind`; completion step IDs are unique; every evidence item has a valid status, non-empty `sourceUrl`, `sourceRef`, and both bilingual limitations; and duplicate IDs or missing fields make `validateLessonManifest()` return errors.

- [ ] **Step 2: Run the manifest tests and verify the expected failure**

  Run `node --test tests/academy/content.test.mjs`. Expected result: failure because the Academy manifest and validator do not exist.

- [ ] **Step 3: Implement `academy/content.mjs` and `validateLessonManifest()`**

  Add the five bilingual lesson records from the approved design. Keep the first experiments deterministic and pedagogical; mark them as `demo` or `formal model` where appropriate. Link measured numbers to the existing hub `CLAIMS.md`, `MEASURED.md`, `MEASURED.vi.md`, `REPRO.md`, SDK docs, and Pocket Lab release pages without implying independent validation.

- [ ] **Step 4: Write failing progress and capability tests**

  Test that a fresh store has no completed lessons, `markStep()` persists only known lesson/step IDs, malformed JSON and an old schema reset to defaults, `isPathComplete()` becomes true only after all five lesson checks, `reset()` removes the versioned key, language and last lesson round-trip, and a platform adapter reports browser capabilities without touching an Android bridge.

- [ ] **Step 5: Run the progress tests and verify the expected failure**

  Run `node --test tests/academy/runtime.test.mjs`. Expected result: failure because the progress store and adapter do not exist.

- [ ] **Step 6: Implement `academy/runtime.mjs`**

  Use a versioned JSON payload under `neuralese.academy.progress.v1`; validate loaded data against the manifest; ignore unknown IDs; catch storage access errors and use an in-memory fallback; expose capability booleans for WebAssembly, WebGL, WebGPU, and the Android bridge; and make reset deterministic.

- [ ] **Step 7: Run both test files**

  Run `node --test tests/academy/content.test.mjs tests/academy/runtime.test.mjs`. Expected result: all manifest, progress, corruption, reset, and adapter tests pass.

- [ ] **Step 8: Commit the hub contract**

  ```bash
  git add academy/content.mjs academy/runtime.mjs tests/academy/content.test.mjs tests/academy/runtime.test.mjs
  git commit -m "feat(academy): add lesson manifest and local progress contract"
  ```

### Task 2: Implement deterministic lesson experiments

**Files:**
- Create: `academy/experiments.mjs`
- Create: `tests/academy/experiments.test.mjs`
- Modify: `academy/content.mjs` to reference experiment IDs and check configs

**Interfaces:**
- Produces `EXPERIMENTS` and `runExperiment(id, input)`.
- `runExperiment("vector", input)` returns deterministic vector values, distance, and a completion predicate.
- `runExperiment("relay", input)` returns raw/linear/learned pedagogical paths with fixed toy values and an explicit `demo` status.
- `runExperiment("wire", input)` returns a fixed 52/76-byte frame view, a one-byte tamper operation, and verification status; it must state that the lesson simulator is educational and defer production conformance to the SDK/NTP inspector.
- `runExperiment("firewall", input)` returns before/after toy covert-bit values and a threat-model limitation; it must not claim general privacy.
- `runExperiment("evidence", input)` returns whether a selected evidence card matches its declared status/source/limitation fields.

- [ ] **Step 1: Write failing experiment tests**

  Assert that repeated calls with the same input return deep-equal results; vector reset returns the baseline; wire tampering changes verification from accepted to rejected; firewall output includes a limitation; unknown experiment IDs throw a typed error; and none of the experiments call `fetch`, download weights, or require browser globals.

- [ ] **Step 2: Run the experiment tests and verify the expected failure**

  Run `node --test tests/academy/experiments.test.mjs`. Expected result: failure because `academy/experiments.mjs` is absent.

- [ ] **Step 3: Implement the minimal deterministic experiments**

  Keep all values small, deterministic, and explainable. Use no trained model or network dependency. Reuse the existing published metric values only as evidence-card references; the interactive relay and firewall examples are clearly marked as pedagogical demos.

- [ ] **Step 4: Run the full Academy unit suite**

  Run `node --test tests/academy/*.test.mjs`. Expected result: all content, runtime, and experiment tests pass.

- [ ] **Step 5: Commit the experiment layer**

  ```bash
  git add academy/content.mjs academy/experiments.mjs tests/academy/experiments.test.mjs
  git commit -m "feat(academy): add deterministic learning experiments"
  ```

### Task 3: Build the responsive Academy shell and lesson renderer

**Files:**
- Create: `academy/index.html`
- Create: `academy/app.mjs`
- Create: `academy/styles.css`
- Create: `tests/academy/static-shell.test.mjs`
- Modify: `index.html` to add a prominent `Neuralese Academy` entry point

**Interfaces:**
- `academy/app.mjs` consumes the manifest, runtime, and experiments and renders the lesson shell without global product-specific state.
- The shell must expose stable IDs: `academy-language`, `academy-progress`, `academy-nav`, `academy-content`, `academy-evidence`, `academy-experiment`, `academy-next`, `academy-reset`, and `academy-lab-link`.
- Hash navigation uses `#lesson/<lesson-id>` and falls back to the first incomplete lesson.

- [ ] **Step 1: Write failing static-shell tests**

  Parse `academy/index.html` and assert it loads the ES module, has the stable IDs, includes both language controls, has a reset action, links to `lab.html`, and contains no remote script or stylesheet URL. Assert the root hub index links to `./academy/`.

- [ ] **Step 2: Run the static-shell tests and verify the expected failure**

  Run `node --test tests/academy/static-shell.test.mjs`. Expected result: failure because the Academy shell does not exist.

- [ ] **Step 3: Implement the static shell and renderer**

  Build a mobile-first dark shell with a clear “Start the path” action, lesson navigation, bilingual toggle, progress indicator, concept/experiment/evidence/continue sections, visible evidence status badges with text and icon, reset progress, and keyboard-visible focus. Render a text fallback whenever a capability is missing. Keep the final checkpoint as a completion summary after the five lesson checks.

- [ ] **Step 4: Add the root entry point and basic reduced-motion behavior**

  Add a single Academy button to the existing hub without replacing the observatory. Respect `prefers-reduced-motion` and do not make animation necessary for reading or completing a lesson.

- [ ] **Step 5: Run static tests and inspect the generated page**

  Run `node --test tests/academy/*.test.mjs`. Open `academy/index.html` through a local static server and verify that a user can select a language, open all five lessons, complete checks, reload, and reset progress using keyboard and pointer input.

- [ ] **Step 6: Commit the Academy shell**

  ```bash
  git add academy/index.html academy/app.mjs academy/styles.css tests/academy/static-shell.test.mjs index.html
  git commit -m "feat(academy): add bilingual lesson shell"
  ```

### Task 4: Embed the existing observatory and NTP inspector as Explore the Lab

**Files:**
- Create: `academy/lab.html`
- Create: `tests/academy/lab.test.mjs`
- Modify: `academy/index.html` and `academy/app.mjs` to open and return from the lab

**Interfaces:**
- `academy/lab.html` provides a same-origin shell with an iframe whose source is `../index.html`, plus a visible back-to-Academy control and a text explanation of the available observatory/NTP tools.
- The iframe must work in both deployments: hub `/academy/lab.html -> /index.html` and Pocket Lab `android_asset/academy/lab.html -> android_asset/index.html`.
- No lesson completion depends on the iframe, WebGL, WebGPU, WASM, or Android bridge.

- [ ] **Step 1: Write failing lab integration tests**

  Assert that `academy/lab.html` has a same-origin relative iframe source, a back link to `./`, an accessible title, and text fallbacks for unavailable graphics. Assert that the Academy shell links to `lab.html` and does not link to an external lab domain.

- [ ] **Step 2: Run the lab tests and verify the expected failure**

  Run `node --test tests/academy/lab.test.mjs`. Expected result: failure because the lab shell does not exist.

- [ ] **Step 3: Implement the embedded lab shell**

  Use a responsive iframe/card layout. Preserve the existing 8-mode observatory, WASM audit, split-privacy demo, NTP inspector, and Tuned Lens by loading the package root page; do not duplicate or rewrite those tools in the Academy. Ensure the back action works with browser history and Android WebView navigation.

- [ ] **Step 4: Run all Academy tests and perform a local same-origin smoke test**

  Run `node --test tests/academy/*.test.mjs`. Serve the hub root with `python3 -m http.server` and verify `/academy/lab.html` loads `/index.html` in the iframe. Verify the Academy remains usable when the iframe reports a graphics failure.

- [ ] **Step 5: Commit the lab integration**

  ```bash
  git add academy/lab.html academy/index.html academy/app.mjs tests/academy/lab.test.mjs
  git commit -m "feat(academy): embed the observatory and NTP lab"
  ```

### Task 5: Make the PWA cache the complete Academy on first setup

**Files:**
- Modify: `sw.js`
- Create: `tests/academy/service-worker-assets.test.mjs`
- Modify: `manifest.webmanifest` only if the root install metadata needs an Academy label

**Interfaces:**
- `sw.js` exports no module API, but its `CORE_ASSETS` list must include the root page, `academy/index.html`, `academy/app.mjs`, `academy/content.mjs`, `academy/runtime.mjs`, `academy/experiments.mjs`, `academy/styles.css`, `academy/lab.html`, and every local asset they load.
- The cache version must change when the Academy asset set changes.

- [ ] **Step 1: Write failing service-worker asset tests**

  Parse `sw.js`, extract the core asset list, assert every required Academy file is listed and exists, assert the cache name is versioned, and assert no listed Academy asset is an external URL. Add a static check that the install handler calls `cache.addAll(CORE_ASSETS)`.

- [ ] **Step 2: Run the service-worker tests and verify the expected failure**

  Run `node --test tests/academy/service-worker-assets.test.mjs`. Expected result: failure because the Academy assets are not in `CORE_ASSETS`.

- [ ] **Step 3: Update the service worker**

  Add all Academy and embedded-lab core files to the install list, bump the cache version, and preserve the current same-origin cache-first/network-update behavior. Do not cache remote releases, model weights, or API responses.

- [ ] **Step 4: Run the tests and verify offline behavior**

  Run `node --test tests/academy/*.test.mjs`. In a browser/PWA smoke test, install/open the root app once online, disable network, reload `/academy/`, open an unopened lesson, open `lab.html`, and confirm text fallback still works when graphics APIs are disabled.

- [ ] **Step 5: Commit offline caching**

  ```bash
  git add sw.js tests/academy/service-worker-assets.test.mjs manifest.webmanifest
  git commit -m "feat(academy): precache the complete offline curriculum"
  ```

### Task 6: Mirror the Academy into the Pocket Lab APK

**Files in `neuralese-pocket-lab`:**
- Create: `scripts/sync_academy_assets.py`
- Create: `tests/academy_assets.test.js`
- Create/update generated: `app/src/main/assets/academy/**`
- Modify: `app/src/main/assets/index.html` to add an Academy entry point
- Modify: `docs/index.html` to link the Academy in the web preview
- Modify: `.github/workflows/build_android_apk.yml` to run the Academy asset smoke test
- Modify: `README.md` with the Academy entry point and offline behavior

**Interfaces:**
- `python3 scripts/sync_academy_assets.py --source /path/to/song-nguyet.github.io --destination app/src/main/assets/academy` copies only the canonical `academy/` directory, rejects missing required files, and writes `ACADEMY_BUILD.json` containing source commit (when available), file paths, sizes, and SHA-256 hashes.
- `tests/academy_assets.test.js` validates the generated mirror, required lesson files, the build manifest, the `../index.html` lab iframe path, and the Academy link in the Android root asset.

- [ ] **Step 1: Write failing mirror tests**

  Add tests for the required Academy file set, build manifest schema, non-empty hashes, no absolute/local-machine paths, no external script references, and an Android root link to `academy/index.html`.

- [ ] **Step 2: Run the mirror tests and verify the expected failure**

  Run `node tests/academy_assets.test.js` in `neuralese-pocket-lab`. Expected result: failure because the sync script and generated `app/src/main/assets/academy/` mirror do not exist.

- [ ] **Step 3: Implement the sync script and generate the mirror**

  Copy the hub Academy directory without rewriting relative paths. Add the Academy button to the existing Pocket Lab root page and web preview. Generate the mirror from the current hub worktree, then inspect `ACADEMY_BUILD.json` for the source commit and hashes.

- [ ] **Step 4: Run Pocket Lab tests and the existing NTP test**

  Run `node tests/academy_assets.test.js` and `node tests/ntp_inspector.test.js`. Expected result: both pass; the existing 15-vector NTP test remains unchanged.

- [ ] **Step 5: Add the CI smoke step**

  Add the mirror test before Android Gradle assembly in `.github/workflows/build_android_apk.yml`. The workflow must fail if the committed mirror is incomplete or malformed.

- [ ] **Step 6: Build and inspect the Android asset bundle**

  Run the available local test/build command for the Pocket Lab; if the Android SDK is available, run `gradle assembleRelease --no-daemon`, inspect the APK archive for `assets/academy/index.html`, `assets/academy/content.mjs`, and `assets/academy/lab.html`, and verify the root page links to the Academy.

- [ ] **Step 7: Commit the Pocket Lab mirror**

  ```bash
  git add scripts/sync_academy_assets.py tests/academy_assets.test.js app/src/main/assets/academy app/src/main/assets/index.html docs/index.html .github/workflows/build_android_apk.yml README.md
  git commit -m "feat(pocket-lab): bundle Neuralese Academy offline"
  ```

### Task 7: Add cross-surface verification and user documentation

**Files in the hub:**
- Create: `.github/workflows/academy.yml`
- Modify: `README.md`
- Modify: `MEASURED.md` and `MEASURED.vi.md` only to add links to the educational layer, without changing research results
- Create: `academy/README.md`

**Interfaces:**
- The Academy workflow runs the Node unit/static tests and validates that all links and local assets used by the Academy exist.
- `academy/README.md` documents browser/PWA use, the five lessons, offline setup, reset progress, and the distinction between educational demos and measured research.

- [ ] **Step 1: Write failing documentation/link checks**

  Add a static test that all Academy source links resolve to a local file or a known public repository URL, the README mentions PC browser, PWA, Android APK, offline setup, and evidence labels, and the hub README links to `/academy/`.

- [ ] **Step 2: Run the documentation checks and verify the expected failure**

  Run the Academy test command. Expected result: failure until the workflow, README, and links are added.

- [ ] **Step 3: Add the workflow and documentation**

  Use a pinned Node setup consistent with the repository's existing Actions style. Document that the first online PWA setup caches all lessons and lab assets; describe Android as the offline package; and explicitly state that internal measurements, demos, formal models, and open questions are different categories.

- [ ] **Step 4: Run the full hub verification**

  Run:

  ```bash
  node --test tests/academy/*.test.mjs
  git diff --check
  ```

  Then run the repository's existing evidence/CI test commands that are affected by changed files. Expected result: all Academy tests pass and no evidence gate or claims-ledger test changes its research interpretation.

- [ ] **Step 5: Commit documentation and CI**

  ```bash
  git add .github/workflows/academy.yml README.md MEASURED.md MEASURED.vi.md academy/README.md tests/academy
  git commit -m "docs(academy): document cross-platform learning path"
  ```

### Task 8: Final cross-repository review and release smoke test

**Files:** No new production files; review the hub and Pocket Lab commits together.

**Interfaces:** The release candidate must expose the same five lesson IDs, evidence statuses, completion behavior, and lab entry point in both browser/PWA and Android assets.

- [ ] **Step 1: Verify clean status and changed-file scope in both repositories**

  Confirm that pre-existing user changes were not overwritten, generated APKs/keystores are not accidentally tracked, and only Academy files plus explicitly related entry points/workflows changed.

- [ ] **Step 2: Run the complete hub test/build checks**

  Run the Academy unit/static tests, the existing evidence validation tests, `git diff --check`, and a local static-server smoke test. Record browser capability fallback and offline cache observations.

- [ ] **Step 3: Run the complete Pocket Lab checks**

  Run `node tests/academy_assets.test.js`, `node tests/ntp_inspector.test.js`, and the Android build/assembly if the local toolchain is available. Inspect the APK asset list and verify the Academy can open the embedded lab path.

- [ ] **Step 4: Request final code review**

  Review the hub and Pocket Lab diff against this plan and the approved design. Fix Critical and Important findings before publishing a release or claiming the ecosystem is complete.

- [ ] **Step 5: Prepare a release note**

  Report the exact hub commit, Pocket Lab commit, browser/PWA offline result, APK build result, test counts, and known limitations. Do not describe the Academy as independently validating Neuralese research claims.

## Self-review checklist

- Spec coverage: the plan covers lesson content, shared runtime, deterministic experiments, PWA precaching, embedded lab, local progress/privacy, accessibility fallbacks, Pocket Lab mirroring, CI, docs, and final verification.
- Interface consistency: `academy/content.mjs` is the source for the renderer, progress store, and mirror; `academy/lab.html` uses the same relative `../index.html` path in both deployments; the Pocket Lab sync manifest records the exact copied files.
- Review focus coverage: offline cache is Task 5; mirror drift is Task 6; evidence inflation is Task 1/3/7; corrupt progress is Task 1; capability failure is Task 1/3/4.
- Scope control: no model training, cloud accounts, analytics, new research claims, or native desktop client is introduced.
