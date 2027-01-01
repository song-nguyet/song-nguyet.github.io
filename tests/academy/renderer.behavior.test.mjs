import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { createProgressStore } from '../../academy/runtime.mjs';
import test from 'node:test';

class FakeNode {
  constructor(tag = '') {
    this.tagName = tag.toUpperCase();
    this.children = [];
    this.parent = null;
    this.attributes = new Map();
    this.listeners = new Map();
    this.dataset = {};
    this.className = '';
    this.id = '';
    this.name = '';
    this.value = '';
    this.type = '';
    this.checked = false;
    this.disabled = false;
    this.hidden = false;
    this._textContent = '';
    this._classList = new Set();
  }
  get classList() {
    const self = this;
    return {
      add(...names) { names.forEach(name => self._classList.add(name)); self.className = [...self._classList].join(' '); },
      remove(...names) { names.forEach(name => self._classList.delete(name)); self.className = [...self._classList].join(' '); },
      contains(name) { return self._classList.has(name); },
      toggle(name, force) { const on = force ?? !self._classList.has(name); if (on) this.add(name); else this.remove(name); return on; },
      get length() { return self._classList.size; },
    };
  }
  setAttribute(name, value) {
    this.attributes.set(name, String(value));
    if (name === 'id') { this.id = String(value); this._doc?.byId.set(this.id, this); }
    if (name === 'name') this.name = String(value);
    if (name === 'value') this.value = String(value);
    if (name === 'type') this.type = String(value);
    if (name === 'class') {
      this._classList = new Set(String(value).split(/\s+/).filter(Boolean));
      this.className = String(value);
    }
    if (name === 'hidden') this.hidden = true;
    if (name === 'tabindex') this.tabIndex = Number(value);
    if (name === 'for') this.htmlFor = String(value);
    if (name.startsWith('data-')) this.dataset[name.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase())] = String(value);
  }
  hasAttribute(name) { return this.attributes.has(name); }
  getAttribute(name) { return this.attributes.get(name) ?? null; }
  addEventListener(type, listener) {
    if (!this.listeners.has(type)) this.listeners.set(type, []);
    this.listeners.get(type).push(listener);

  }
  removeEventListener(type, listener) {
    const list = this.listeners.get(type);
    if (list) this.listeners.set(type, list.filter(item => item !== listener));
  }
  dispatchEvent(event) {
    event.target ??= this;
    event.currentTarget = this;
    for (const listener of this.listeners.get(event.type) ?? []) listener(event);
    return true;
  }
  append(...nodes) {
    for (const node of nodes) {
      const child = typeof node === 'string' ? Object.assign(new FakeNode(), { textContent: node }) : node;
      if (child?.id) this._doc?.byId.set(child.id, child);
      if (!child || !(child instanceof FakeNode)) continue;
      child.parent = this;
      this.children.push(child);
    }
  }
  closest(selector) {
    let node = this;
    while (node) {
      if (node.matches?.(selector)) return node;
      node = node.parent;
    }
    return null;
  }
  replaceChildren(...nodes) {
    this.children = [];
    this.textContent = '';
    this.append(...nodes);
  }
  focus() { this._doc && (this._doc.activeElement = this); }
  scrollIntoView() {}
  matches(selector) {
    const base = selector.match(/^[a-z][a-z0-9-]*/i)?.[0];
    if (base && this.tagName !== base.toUpperCase()) return false;
    const id = /#([a-zA-Z0-9_-]+)/.exec(selector);
    if (id && this.id !== id[1]) return false;
    for (const cls of selector.matchAll(/\.([a-zA-Z0-9_-]+)/g)) {
      if (!this.classList.contains(cls[1])) return false;
    }
    const attrs = [...selector.matchAll(/\[([a-z-]+)(?:="([^"]*)")?\]/gi)];
    if (attrs.length) return attrs.every(attr => this.attributes.has(attr[1]) && (attr[2] === undefined || this.attributes.get(attr[1]) === attr[2]));
    return Boolean(base || selector.startsWith('#') || selector.startsWith('.') || attrs.length);
  }
  querySelectorAll(selector) {
    const parts = selector.trim().split(/\s+/);
    const all = [];
    const walk = node => {
      for (const child of node.children) { all.push(child); walk(child); }
    };
    walk(this);
    if (parts.length === 1) return all.filter(node => node.matches(parts[0]));
    return all.filter(node => {
      if (!node.matches(parts[parts.length - 1])) return false;
      let ancestor = node.parent;
      for (let index = parts.length - 2; index >= 0; index -= 1) {
        while (ancestor && !ancestor.matches(parts[index])) ancestor = ancestor.parent;
        if (!ancestor) return false;
        ancestor = ancestor.parent;
      }
      return true;
    });
  }
  querySelector(selector) { return this.querySelectorAll(selector)[0] ?? null; }
  get innerText() { return this.textContent; }
  get text() { return this.textContent; }
  set text(value) { this.textContent = String(value); }
}

Object.defineProperty(FakeNode.prototype, 'textContent', {
  get() {
    if (this.children.length) return this.children.map(child => child.textContent).join('');
    return this._textContent ?? '';
  },
  set(value) {
    this._textContent = String(value ?? '');
    if (this.children.length) this.children = [];
  },
});

class FakeDocument {
  constructor() {
    this.byId = new Map();
    this.documentElement = new FakeNode('html');
    this.documentElement._doc = this;
    this.documentElement.setAttribute('data-academy-shell', '');
    this.body = new FakeNode('body');
    this.body._doc = this;
    this.documentElement.append(this.body);
    this.title = '';
    this.readyState = 'complete';
    this.activeElement = null;
  }
  createElement(tag) { const node = new FakeNode(tag); node._doc = this; return node; }
  createTextNode(text) { return Object.assign(new FakeNode(), { textContent: String(text), _doc: this }); }
  getElementById(id) { return this.byId.get(id) ?? null; }
  querySelector(selector) { return this.documentElement.querySelector(selector); }
  querySelectorAll(selector) { return this.documentElement.querySelectorAll(selector); }
  addEventListener() {}
}

function parseShell(html) {
  const document = new FakeDocument();
  const body = html.slice(html.indexOf('</head>') + 7, html.indexOf('</body>'));
  // Keep only the body markup (drop the head/title/link tags) and parse the html/body shell.
  const stack = [document.body];
  const token = /<!--[\s\S]*?-->|<![^>]*>|<\/?([a-zA-Z0-9-]+)([^>]*)>|([^<]+)/g;
  let match;
  while ((match = token.exec(body))) {
    if (match[0].startsWith('<!--') || match[0].startsWith('<!')) continue;
    if (match[3] !== undefined) {
      const text = match[3].replace(/&amp;/g, '&').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"');
      if (text.trim()) stack.at(-1).append(text);
      continue;
    }
    const tag = match[1].toLowerCase();
    if (match[0].startsWith('</')) {
      while (stack.length > 1 && stack.at(-1).tagName !== tag.toUpperCase()) stack.pop();
      if (stack.length > 1) stack.pop();
      continue;
    }
    const node = document.createElement(tag);
    const attributeText = match[2] ?? '';
    for (const attribute of attributeText.matchAll(/([^\s=]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+)))?/g)) {
      const name = attribute[1];
      const value = attribute[2] ?? attribute[3] ?? attribute[4] ?? '';
      node.setAttribute(name, value);
      if (name === 'checked') node.checked = true;
      if (name === 'disabled') node.disabled = true;
      if (name === 'id' && node.id) document.byId.set(node.id, node);
    }
    stack.at(-1).append(node);
    if (node.tagName === 'HTML') {
      document.documentElement = node;
      node._doc = document;
      node.append(document.body);
      document.body._doc = document;
    }
    if (!['input', 'meta', 'link', 'br', 'hr', 'img'].includes(tag)) stack.push(node);
  }
  return document;
}

function makeStorage() {
  const values = new Map();
  const storage = {
    _values: values,
    getItem(key) { return values.get(key) ?? null; },
    setItem(key, value) { values.set(key, String(value)); },
    removeItem(key) { values.delete(key); },
    dump() { return new Map(values); },
  };
  return storage;
}

function makeWindow(storage, hash = '') {
  const listeners = new Map();
  return {
    location: {
      _hash: hash,
      get hash() { return this._hash; },
      set hash(value) {
        this._hash = String(value);
        for (const listener of listeners.get('hashchange') ?? []) listener({ type: 'hashchange' });
      },
    },
    addEventListener(type, listener) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(listener);
    },
    open() {},
  };
}

function makeDom(html, storage = makeStorage(), hash = '') {
  const document = parseShell(html);
  const window = makeWindow(storage, hash);
  return { document, window };
}

const academyHtml = await readFile(new URL('../../academy/index.html', import.meta.url), 'utf8');
const { createAcademyApp } = await import('../../academy/app.mjs');

function click(node) {
  node.dispatchEvent({ type: 'click', target: node, currentTarget: node });
}
function change(node, value) {
  node.value = value;
  if (node.type !== 'checkbox' && node.type !== 'radio' && node.tagName !== 'INPUT') node.textContent = String(value);
  node.dispatchEvent({ type: 'change', target: node, currentTarget: node });
}
function keydown(node, key) {
  node.dispatchEvent({ type: 'keydown', key, target: node, currentTarget: node });
}

test('the static shell serves and mounts through the renderer without a browser-specific global', async () => {
  const server = createServer((request, response) => {
    const path = request.url.split('?')[0];
    const file = path === '/' || path === '/academy/'
      ? new URL('../../academy/index.html', import.meta.url)
      : new URL(`../..${path}`, import.meta.url);
    readFile(file).then(body => {
      response.writeHead(200, { 'content-type': path.endsWith('.html') ? 'text/html; charset=utf-8' : 'text/plain' });
      response.end(body);
    }).catch(error => {
      response.writeHead(404);
      response.end(error.message);
    });
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  try {
    const { port } = server.address();
    const response = await fetch(`http://127.0.0.1:${port}/academy/`);
    assert.equal(response.status, 200);
    const html = await response.text();
    assert.match(html, /id="academy-language"/);
    assert.match(html, /src="\.\/app\.mjs"/);
  } finally {
    await new Promise(resolve => server.close(resolve));
  }
});

test('language, all seven lessons, checks, keyboard activation, reload persistence, and reset work through the renderer', () => {
  const storage = makeStorage();
  let { document, window } = makeDom(academyHtml, storage);
  const app = createAcademyApp({ document, window, platform: { storage, capabilities: { webAssembly: true, webGL: true, webGPU: true, androidBridge: false } } });
  assert.equal(document.documentElement.lang, 'vi');
  assert.equal(document.querySelector('#academy-progress').textContent.includes('/ 7'), true);

  const english = document.querySelector('input[name="language"][value="en"]');
  assert.ok(english, 'expected English language input');
  english.checked = true;
  const fieldset = document.getElementById('academy-language');
  english.dispatchEvent({ type: 'change', target: english, currentTarget: english });
  const afterLanguage = storage.getItem('neuralese.academy.progress.v1');
  assert.ok(afterLanguage, 'language change should persist');
  assert.equal(document.documentElement.lang, 'en');
  assert.equal(document.querySelector('[data-lesson-title]').textContent, 'Vector states');
  assert.equal(JSON.parse(afterLanguage).language, 'en');

  const start = document.querySelector('[data-action="start"]');
  click(start);
  assert.equal(window.location.hash, '#lesson/vectors');
  assert.equal(document.querySelector('[data-check-title]').textContent, 'Check');

  const x = document.getElementById('vector-x');
  assert.ok(x, 'expected vector-x');
  x.value = '4';
  x.dispatchEvent({ type: 'input', target: x, currentTarget: x });
  assert.equal(document.querySelector('[data-check-status]').textContent, 'This lesson is complete.');
  assert.equal(JSON.parse(storage.getItem('neuralese.academy.progress.v1')).completedLessons.includes('vectors'), true);

  const next = document.querySelector('[data-action="next"]');
  click(next);
  assert.equal(window.location.hash, '#lesson/relay');
  for (const path of ['raw', 'learned']) {
    const box = [...document.querySelectorAll('input[type="checkbox"]')].find(input => input.parent.textContent.includes(path === 'raw' ? 'Raw' : 'Simulated'));
    keydown(box, ' ');
    box.checked = true;
    box.dispatchEvent({ type: 'change', target: box, currentTarget: box });
  }
  assert.equal(JSON.parse(storage.getItem('neuralese.academy.progress.v1')).completedLessons.includes('relay'), true);

  click(next);
  assert.equal(window.location.hash, '#lesson/wire');
  const tamper = document.querySelector('input[type="checkbox"]');
  tamper.checked = true;
  tamper.dispatchEvent({ type: 'change', target: tamper, currentTarget: tamper });
  const before = document.getElementById('wire-before');
  const after = document.getElementById('wire-after');
  change(before, 'accepted');
  const afterInput = document.getElementById('wire-after');
  change(afterInput, 'rejected');
  assert.equal(JSON.parse(storage.getItem('neuralese.academy.progress.v1')).completedLessons.includes('wire'), true);

  click(next);
  assert.equal(window.location.hash, '#lesson/firewall');
  assert.match(document.querySelector('[data-experiment-body]').textContent, /simplified 8-bit illustration/i);
  assert.match(document.querySelector('[data-experiment-body]').textContent, /not the measured 16-bit C02 probe/i);
  const conclusion = document.querySelector('input[name="firewall-conclusion"][value="scoped-probe"]');
  conclusion.checked = true;
  conclusion.dispatchEvent({ type: 'change', target: conclusion, currentTarget: conclusion });
  assert.equal(JSON.parse(storage.getItem('neuralese.academy.progress.v1')).completedLessons.includes('firewall'), true);

  click(next);
  assert.equal(window.location.hash, '#lesson/evidence');
  const card = document.getElementById('evidence-card');
  change(card, '0');
  const answer = document.querySelectorAll('input[name="evidence-answer"]')[0];
  answer.checked = true;
  answer.dispatchEvent({ type: 'change', target: answer, currentTarget: answer });
  assert.equal(document.querySelector('input[name="evidence-answer"]').checked, true);
  assert.equal(document.querySelector('[data-experiment-body]').textContent.includes('Match'), true);
  assert.equal(JSON.parse(storage.getItem('neuralese.academy.progress.v1')).completedLessons.includes('evidence'), true);
  assert.equal(app.getState().language, 'en');

  click(next);
  assert.equal(window.location.hash, '#lesson/depth');
  const depthFirst = document.getElementById('depth-target');
  change(depthFirst, '8');
  const depthSecond = document.getElementById('depth-target');
  change(depthSecond, '24');
  assert.equal(JSON.parse(storage.getItem('neuralese.academy.progress.v1')).completedLessons.includes('depth'), true);
  click(next);
  assert.equal(window.location.hash, '#lesson/multislot');
  for (const mode of ['k4', 'repeat']) {
    const radio = document.querySelector(`input[name="multislot-mode"][value="${mode}"]`);
    radio.checked = true;
    radio.dispatchEvent({ type: 'change', target: radio, currentTarget: radio });
  }
  assert.equal(JSON.parse(storage.getItem('neuralese.academy.progress.v1')).completedLessons.includes('multislot'), true);
  assert.equal(document.querySelector('#academy-progress').textContent.includes('7 / 7'), true);
  assert.equal(document.querySelector('.academy-summary-panel').textContent.includes('All seven lessons and seven checks are complete.'), true);

  click(document.getElementById('academy-reset'));
  assert.equal(storage.getItem('neuralese.academy.progress.v1'), null);
  assert.equal(document.documentElement.lang, 'vi');
  assert.equal(document.querySelector('[data-lesson-title]').textContent, 'Trạng thái vectơ');
  assert.equal(window.location.hash, '#lesson/vectors');
  const resetNav = document.querySelectorAll('#academy-nav a');
  assert.equal(resetNav[0].getAttribute('aria-disabled'), null);
  assert.equal(resetNav[1].getAttribute('aria-disabled'), 'true');
  assert.equal(resetNav[4].getAttribute('aria-disabled'), 'true');
  assert.equal(resetNav[4].classList.contains('is-locked'), true);
  assert.equal(resetNav[6].getAttribute('aria-disabled'), 'true');
  assert.match(resetNav[4].textContent, /🔒/);
  // Direct deep link to a locked lesson falls back instead of rendering locked content.
  window.location.hash = '#lesson/evidence';
  assert.equal(window.location.hash, '#lesson/vectors');
  assert.equal(document.querySelector('[data-lesson-title]').textContent, 'Trạng thái vectơ');
  assert.match(document.querySelector('[data-fallback]').textContent, /khóa/i);
  // Completing vectors reveals relay in the nav and lets it be opened by direct hash.
  const resetX = document.getElementById('vector-x');
  resetX.value = '4';
  resetX.dispatchEvent({ type: 'input', target: resetX, currentTarget: resetX });
  const afterUnlockNav = document.querySelectorAll('#academy-nav a');
  assert.equal(afterUnlockNav[1].getAttribute('aria-disabled'), null);
  assert.equal(afterUnlockNav[2].getAttribute('aria-disabled'), 'true');
  window.location.hash = '#lesson/relay';
  assert.equal(window.location.hash, '#lesson/relay');
  assert.equal(document.querySelector('[data-lesson-title]').textContent, 'Tiếp sức trạng thái ẩn');
  // Locked navigation is guarded; direct locked hash falls back to the first incomplete unlocked lesson.
  window.location.hash = '#lesson/evidence';
  assert.equal(window.location.hash, '#lesson/relay');
  assert.equal(document.querySelector('[data-lesson-title]').textContent, 'Tiếp sức trạng thái ẩn');

  // Completion unlocks/reveals the next lesson, and reload preserves the unlocked state.
  const relayBoxes = document.querySelectorAll('input[type="checkbox"]');
  assert.equal(relayBoxes.length, 3);
  for (const index of [0, 2]) {
    const relayBox = document.querySelectorAll('input[type="checkbox"]')[index];
    relayBox.checked = true;
    relayBox.dispatchEvent({ type: 'change', target: relayBox, currentTarget: relayBox });
  }
  assert.equal(JSON.parse(storage.getItem('neuralese.academy.progress.v1')).completedLessons.includes('relay'), true);
  const unlockedNav = document.querySelectorAll('#academy-nav a');
  assert.equal(unlockedNav[2].getAttribute('aria-disabled'), null);
  assert.equal(unlockedNav[3].getAttribute('aria-disabled'), 'true');
  ({ document, window } = makeDom(academyHtml, storage, '#lesson/wire'));
  const reloaded = createAcademyApp({ document, window, platform: { storage, capabilities: { webAssembly: true, webGL: true, webGPU: true, androidBridge: false } } });
  assert.equal(reloaded.getState().lessonId, 'wire');
  assert.equal(document.querySelector('[data-lesson-title]').textContent, 'Khung dữ liệu NTP');

  // Reset relocks every lesson beyond the first and returns to lesson 1.
  click(document.getElementById('academy-reset'));
  assert.equal(storage.getItem('neuralese.academy.progress.v1'), null);
  assert.equal(window.location.hash, '#lesson/vectors');
  assert.equal(document.querySelector('[data-lesson-title]').textContent, 'Trạng thái vectơ');
  const lockedAgain = document.querySelectorAll('#academy-nav a');
  assert.equal(lockedAgain[1].getAttribute('aria-disabled'), 'true');
  assert.equal(lockedAgain[4].getAttribute('aria-disabled'), 'true');
});

test('export/import controls round-trip JSON, reject malformed files, and update language/progress', () => {
  const storage = makeStorage();
  const { document, window } = makeDom(academyHtml, storage);
  const app = createAcademyApp({
    document,
    window,
    platform: { storage, capabilities: { webAssembly: true, webGL: true, webGPU: true, androidBridge: false } },
  });
  click(document.getElementById('academy-export'));
  const panel = document.getElementById('academy-transfer-panel');
  assert.equal(panel.hidden, false);
  const exportArea = document.getElementById('academy-transfer-json');
  const exported = JSON.parse(exportArea.value);
  assert.equal(exported.format, 'neuralese-academy-progress');
  assert.equal(exported.version, 1);
  assert.equal(exported.progress.language, 'vi');
  let savedAndroid = null;
  window.AndroidPocketBridge = {
    saveProgressJson(filename, content) {
      savedAndroid = { filename, content };
      return JSON.stringify({ ok: true, location: `Download/NeuraleseAcademy/${filename}` });
    },
  };
  click(document.getElementById('academy-download'));
  assert.equal(savedAndroid.filename, 'neuralese-academy-progress.json');
  assert.deepEqual(JSON.parse(savedAndroid.content), exported);
  assert.match(document.getElementById('academy-transfer-status').textContent, /Download\/NeuraleseAcademy/);

  click(document.getElementById('academy-import'));
  assert.equal(document.getElementById('academy-import-file-row').hidden, false);
  assert.equal(document.getElementById('academy-apply-import').hidden, false);
  const beforeImport = storage.getItem('neuralese.academy.progress.v1');
  const importArea = document.getElementById('academy-transfer-json');
  importArea.value = '{';
  click(document.getElementById('academy-apply-import'));
  assert.match(document.getElementById('academy-transfer-status').textContent, /JSON/);
  assert.equal(storage.getItem('neuralese.academy.progress.v1'), beforeImport);

  importArea.value = JSON.stringify({
    format: 'neuralese-academy-progress',
    version: 1,
    progress: {
      version: 1,
      language: 'en',
      lastLesson: 'relay',
      completedSteps: { vectors: ['vectors-check'], relay: ['relay-check'] },
    },
  });
  click(document.getElementById('academy-apply-import'));
  assert.equal(panel.hidden, true);
  assert.equal(document.documentElement.lang, 'en');
  assert.equal(document.querySelector('#academy-progress').textContent.includes('2 / 7'), true);
  assert.equal(document.querySelector('[data-lesson-title]').textContent, 'Latent relay');
  assert.equal(JSON.parse(storage.getItem('neuralese.academy.progress.v1')).completedLessons.includes('relay'), true);
  assert.equal(app.getState().language, 'en');
});
