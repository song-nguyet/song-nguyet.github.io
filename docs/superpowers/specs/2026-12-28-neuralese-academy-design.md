# Neuralese Academy Ecosystem Design

**Status:** Draft for approval
**Date:** 2026-12-28

## Intent

Turn the existing Neuralese repositories into one understandable learning
journey. A new learner should be able to open the experience on a PC browser,
install it as a PWA, or use the same content inside the Android Pocket Lab APK;
learn the core ideas through short lessons and interactive experiments; and
leave each lesson knowing what was measured, what was only a demo, and what is
still an open research question.

The first product is an educational layer over the existing ecosystem, not a
new research claim or a replacement for the SDK, Pocket Lab, or the research
repositories.

## Goals

- Provide a guided, bilingual Vietnamese/English learning path for Neuralese.
- Make the first useful interaction possible without installing software or
  downloading model weights.
- Use the same lesson content and interaction contracts in PC browser, PWA,
  and Android WebView/APK modes.
- Cache the complete five-lesson curriculum and experiment assets on the first
  successful online setup so the PWA can relaunch and run every lesson offline,
  even if a learner has not opened the lesson before going offline.
- Explain vector states, latent relay, NTP frames, SSPJ/firewall boundaries,
  and evidence limits with runnable small examples.
- Link every research number to its source repository, artifact, and evidence
  status.
- Track local lesson progress without requiring an account or sending telemetry.
- Preserve full offline use for the Android APK after installation.
- Keep the existing Pocket Lab observatory and NTP inspector available as
  advanced tools after the learning path.

## Non-goals

- Training or shipping a large language model inside the browser or APK.
- Presenting formal mathematical studios as empirical proof of Neuralese.
- Calling author-run measurements independent reproductions.
- Building a cloud account system, social network, public chat, or paid course
  in the first release.
- Maintaining separate native PC, web, and Android implementations.
- Replacing the existing research hub, SDK CLI, or Pocket Lab functionality.

## Anti-goals

- A dashboard full of unexplained claims, scores, or jargon.
- A single opaque leaderboard score used as the definition of understanding.
- Silent network calls, analytics, or model downloads from a lesson.
- A lesson that says a protocol is secure merely because a local self-test
  passed.
- A release that works only in one browser or only inside the APK.

## Product shape

The hub becomes the public entry point at `/academy/` (the exact path may be
adjusted to fit the current site structure). The Academy is a responsive static
web application served by GitHub Pages and installable as a PWA. The Android
Pocket Lab packages the same Academy assets alongside its current offline lab.

### Learner flow

```text
Landing page
  -> choose Vietnamese or English
  -> choose “Start the path” or “Explore the lab”
  -> lesson 1: vectors as information
  -> lesson 2: a latent relay
  -> lesson 3: bandwidth and NTP framing
  -> lesson 4: firewall, covert channel, and limits
  -> lesson 5: read an evidence card
  -> final local checkpoint confirming all five lesson checks
  -> links to SDK / Pocket Lab / research repos
```

Each lesson has four parts:

1. **Concept:** no more than one idea per screen, with bilingual terminology.
2. **Experiment:** a deterministic browser-side interaction with visible input,
   output, and a reset action.
3. **Evidence card:** source commit or release, metric scope, and a plain label
   such as `measured (internal)`, `demo`, `formal model`, or `open question`.
4. **Continue:** a short check that unlocks the next lesson locally.

### Initial lesson set

| Lesson | Learner question | Interaction | Source boundary |
| --- | --- | --- | --- |
| 01. Vector state | What is being transmitted? | Drag a small vector and compare distance, direction, and compression | Conceptual demo; no empirical claim |
| 02. Relay | Can one model state guide another model? | Send a fixed toy state through a deterministic bridge and compare raw, linear, and learned paths | Link to JKO/relay artifacts; display the tested task set |
| 03. Wire frame | How does a state become a packet? | Pack and inspect a 52/76-byte frame; tamper one byte and verify rejection | SDK NTP vectors; implementation status is explicit |
| 04. Firewall | What does SSPJ block, and what does it not prove? | Compare a controlled covert-bit toy probe before/after sanitization | Security result is threat-model scoped; no universal privacy wording |
| 05. Evidence | How do we know what a number means? | Read three cards and classify measured, demo, formal, or unknown | Hub `CLAIMS.md`, `MEASURED*.md`, and `REPRO.md` |

The current eight-mode 3D observatory and NTP inspector are available inside
the Academy shell under **Explore the lab**. They are not required to complete
the learning path and should not be the only way to understand the system.
Their existing functionality and offline assets become part of the browser,
PWA, and Android compatibility surface; Academy lessons may link to them as
optional deeper experiments without requiring an Android bridge.

## Architecture

### Shared lesson package

Create a small, versioned content manifest in the hub repository. Each lesson
contains stable IDs, bilingual copy, ordered sections, experiment type, source
links, and evidence metadata. The manifest is static JSON or TypeScript data;
lesson rendering is separate from lesson content.

Required fields:

- `id`, `version`, `title.vi`, `title.en`, `summary.vi`, `summary.en`
- ordered `steps` with `kind`, bilingual text, and optional experiment config
- `evidence[]` with `status`, `sourceUrl`, `sourceRef`, and `limitation.vi/en`
- `completion` with the deterministic checks needed to unlock the next lesson

### Shared runtime

The browser and Android WebView use the same small TypeScript/JavaScript
runtime. Experiments must be deterministic and bounded in memory and CPU.
They may use the existing pure-JS NTP inspector and small vector math. They do
not fetch model weights or invoke a remote service during a lesson.

The runtime exposes a narrow adapter boundary:

- `platform`: `browser`, `pwa`, or `android`
- `storage`: local progress and language preference
- `openExternal(url)`: source links outside the bundled app
- `capabilities`: WebAssembly, WebGPU, and Android bridge availability

No lesson is allowed to depend on the Android bridge. Android-only tools such
as device information and the local proxy scanner remain optional capabilities.

### Delivery surfaces

- **PC browser:** GitHub Pages static site; keyboard and pointer support.
- **PWA:** same static app and local storage; install prompt when supported.
  The first successful online setup caches the full lesson manifest, all five
  lesson assets, and the embedded Explore-the-lab assets. A later offline
  launch can open any lesson and the lab regardless of what the learner opened
  before disconnecting.
- **Android APK:** bundled Academy assets in the existing Pocket Lab WebView;
  offline lesson path and experiments must work without Internet permission
  being used by the Academy.

The initial implementation should reuse Pocket Lab's asset layout and visual
language where practical, while using a clearer lesson navigation model than
the current tool-oriented tab strip.

## Progress and privacy

- Progress is stored locally with a versioned key, for example
  `neuralese.academy.progress.v1`.
- Stored data contains completed lesson IDs, quiz/experiment checks, language,
  and the last-opened lesson only.
- There is no account, analytics, background sync, or identifier upload in the
  first release.
- A visible “Reset progress” action clears local Academy data.
- The final local checkpoint is completion bookkeeping: it confirms that all
  five lesson checks passed. It is not a separate exam and has no additional
  assessment content in the first release.
- Export/import of progress is deferred until a later design; do not invent a
  cloud sync protocol in this phase.

## Accessibility and compatibility

- All core content is usable without WebGL or WebGPU.
- Controls have keyboard focus, visible focus state, labels, and text output.
- Color is not the only signal for evidence status.
- Reduced-motion preferences disable decorative animation.
- Layout works from a narrow phone viewport through a wide desktop window.
- The app reports unsupported browser features in the lesson area rather than
  failing with a blank screen.

## Verification plan

The first implementation is accepted only when:

- lesson manifest validation catches duplicate IDs, missing translations,
  broken evidence metadata, and invalid step types;
- deterministic experiments produce the same output after reset;
- progress survives reload and reset removes it;
- the PWA caches the complete curriculum and Explore-the-lab assets on first
  setup, and an offline relaunch can open an unopened lesson;
- the browser build works with WebGL/WebGPU unavailable;
- the browser/PWA and Android asset copy pass the same content and interaction
  smoke tests, including the embedded observatory and NTP inspector;
- `pnpm test`, TypeScript checking, and the static build pass;
- the generated APK or WebView bundle is inspected for the Academy assets;
- no test or UI label upgrades internal evidence to external validation.

## Approaches considered

### A. One shared Academy runtime (selected)

Build the learning layer once as a static web/PWA module and bundle the same
assets into Pocket Lab. This gives one lesson source, one test suite, and one
privacy model while still serving PC, browser, PWA, and Android users.

### B. Separate native desktop and Android applications

Build platform-specific clients around the Rust SDK. This could provide deeper
native integration later, but it duplicates lesson UI, accessibility behavior,
and content tests before there is a proven learner workflow.

### C. Only reorganize the existing hub and studios

Add a course index that links to current demos without a shared lesson runtime.
This is cheap, but it leaves Android and PC experiences inconsistent and does
not provide deterministic checks or local progress.

Approach A is selected because the existing Pocket Lab and hub already share a
static WebView-friendly surface. It delivers the requested Android, PC, and
online reach with the smallest long-term maintenance surface. Native clients
and cloud sync remain possible later behind explicit design decisions.

## Remaining builder decisions

- exact Academy URL and asset directory within the hub;
- whether the Pocket Lab APK copies the Academy at build time or consumes a
  release artifact;
- final visual treatment for the lesson shell within the existing dark theme;
- the exact deterministic toy-vector and NTP experiment parameters;
- browser matrix for CI and the minimum Android WebView version;
- whether an existing SDK playground component can be reused directly or
  should be wrapped behind the Academy experiment adapter.

The builder-check questions have been resolved: the PWA caches all five
lessons and their assets up front; Explore the lab runs the existing
observatory and NTP inspector inside the Academy shell; and the final
checkpoint confirms the five lesson checks rather than introducing a separate
exam.

These decisions may be made during implementation as long as they preserve the
shared-runtime, offline-first, evidence-labelled design above.
