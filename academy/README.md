# Neuralese Academy

Neuralese Academy is the bilingual, offline-first learning path for the Neuralese
ecosystem. It runs from the hub at **PC browser**, installs as a **PWA**, and is
bundled inside the signed **Android APK** Pocket Lab app (`academy/index.html`
under the app assets). No account, telemetry, or network call is required to
read or complete a lesson.

**Open the Academy:** [`./`](./) (hub path `/academy/`) · **Explore the lab:**
[`./lab.html`](./lab.html) · **Advanced appendix:** [`./appendix.html`](./appendix.html) · **Glossary & claims:** [`./reference.html`](./reference.html) · **Back to the hub:** [`../index.html`](../index.html)

## The seven lessons

1. **Vector states** — what information is being transmitted?
2. **Latent relay** — how can one model's state guide another?
3. **NTP wire frames** — how does a state become a packet?
4. **SSPJ firewall and its limits** — what does a covert-channel probe tell us?
5. **Reading evidence cards** — how do we know what a number means?
6. **Depth and layer position** — how does receiver layer position change remaining computation?
7. **Multiple slots and matched budgets** — do four distinct slots beat four copies of one slot at the same budget?

Each lesson has a short concept, a deterministic toy experiment, an evidence
card, and a local check. Completing the check opens the next lesson; the final
checkpoint is only a local completion summary (no extra exam).

## Platform use

- **PC browser:** open the hub and choose **Neuralese Academy**. Keyboard,
  pointer, and visible focus states are supported; `prefers-reduced-motion`
  disables decorative animation.
- **PWA / offline setup:** the first successful online visit installs the
  service worker, which caches every lesson, module, stylesheet, and the
  embedded lab page (`academy/lab.html` → `../index.html`) up front, plus
  192px/512px PNG install icons declared in the manifest. Afterwards
  `/academy/` opens even for an unopened lesson and the lab loads offline. Local
  progress is stored in `localStorage` under `neuralese.academy.progress.v1`;
  choose **Reset progress** (Đặt lại tiến độ) to clear it. Choose **Export
  progress** (Xuất tiến độ) to copy or download a versioned JSON snapshot, and
  **Import progress** (Nhập tiến độ) to paste or load that JSON on another
  device without an account. Importing validates the format and replaces local
  progress only after an explicit **Apply import** action. In the Android APK,
  **Download JSON file** saves through the native bridge into
  `Download/NeuraleseAcademy/` instead of relying on browser Blob downloads.
- **Android APK:** Pocket Lab ships the same `academy/` files in its asset
  bundle, so the lessons work offline in the WebView without depending on
  WebGL, WebGPU, WebAssembly, or the optional Android bridge. The bundled
  `academy/lab.html` iframe points at `../index.html` in both the hub and the
  APK layout.

Optional deeper tools live under **Explore the lab** (the existing 8-mode
observatory, WASM audit, split-privacy demo, NTP v0.1–v0.4 inspector, and
Tuned Lens). The **Advanced appendix** (`appendix.html`) offers a toy layer-position explorer,
and **Glossary & claims** (`reference.html`) collects bilingual terms plus the
complete **C01–C56 Claim Explorer** generated from `CLAIMS.md` with search and
status filters. None of these optional pages is required for lesson completion.
The Claim Explorer data is the static local module `claims-data.mjs`; after
editing `CLAIMS.md`, run `node scripts/build_academy_claims.mjs --write` (or
`--check` in CI) so the offline copy stays in sync. Lesson completion never
requires the lab frame or graphics APIs; if a capability is missing, readable
text fallbacks remain available.

## Evidence labels: demos are not measurements

The Academy teaches you to read evidence, not to inflate it. Labels mean
different things and are never interchangeable:

- `measured (internal)` — an author-run measurement with its stated scope.
- `demo` — a deterministic educational illustration or toy fixture; it does
  not establish a research claim.
- `formal model` — a result on a synthetic/formal system, not empirical
  evidence about a real language model.
- `open question` — something not established or not independently reproduced.

The interactive experiments in these lessons use small fixed values and are
educational demos. Measured results, limitations, and rerun instructions live
in the hub's [`../CLAIMS.md`](../CLAIMS.md), [`../MEASURED.md`](../MEASURED.md),
[`../MEASURED.vi.md`](../MEASURED.vi.md), and [`../REPRO.md`](../REPRO.md).
No Academy card upgrades an internal measurement into independent validation.

## Why this works without packaged models

The lesson runtime depends only on browser-standard APIs and the local static
files in this directory (`app.mjs`, `content.mjs`, `runtime.mjs`,
`experiments.mjs`, `styles.css`, `index.html`, `lab.html`, `appendix.html`,
`appendix.mjs`, `reference.html`, `reference.mjs`, `claims-data.mjs`,
`manifest.webmanifest`). The Academy opens the existing observatory and NTP
inspector through `lab.html` rather than duplicating or rewriting them.
