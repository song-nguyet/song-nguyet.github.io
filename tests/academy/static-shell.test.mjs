import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';

const shellUrl = new URL('../../academy/index.html', import.meta.url);
const shellCssUrl = new URL('../../academy/styles.css', import.meta.url);
const hubUrl = new URL('../../index.html', import.meta.url);

const stableIds = [
  'academy-language',
  'academy-progress',
  'academy-nav',
  'academy-content',
  'academy-evidence',
  'academy-experiment',
  'academy-next',
  'academy-reset',
  'academy-export',
  'academy-import',
  'academy-transfer-panel',
  'academy-transfer-json',
  'academy-import-file',
  'academy-download',
  'academy-apply-import',
  'academy-close-transfer',
  'academy-lab-link',
];

function tags(html, name) {
  return [...html.matchAll(new RegExp(`<${name}\\b[^>]*>`, 'gi'))].map(match => match[0]);
}

function attributes(tag) {
  return Object.fromEntries(
    [...tag.matchAll(/([^\s=]+)(?:\s*=\s*("([^"]*)"|'([^']*)'|([^\s>]+)))?/g)]
      .filter(match => !match[1].startsWith('<'))
      .map(match => [match[1].toLowerCase(), match[3] ?? match[4] ?? match[5] ?? '']),
  );
}

test('academy shell loads local ES modules and styles with the stable IDs and controls', async () => {
  const html = await readFile(shellUrl, 'utf8');
  const moduleScripts = tags(html, 'script').filter(tag => attributes(tag).type === 'module');
  assert.equal(moduleScripts.length, 1, 'expected one module script');
  assert.equal(attributes(moduleScripts[0]).src, './app.mjs');

  for (const id of stableIds) {
    assert.equal((html.match(new RegExp(`\\bid=["']${id}["']`, 'g')) ?? []).length, 1, `expected one #${id}`);
  }

  const language = tags(html, 'fieldset').find(tag => attributes(tag).id === 'academy-language');
  assert.ok(language, 'expected a #academy-language fieldset');
  const languageSection = html.slice(html.indexOf(language), html.indexOf('</fieldset>', html.indexOf(language)));
  for (const value of ['vi', 'en']) {
    assert.match(languageSection, new RegExp(`<input\\b[^>]*type=["']radio["'][^>]*name=["']language["'][^>]*value=["']${value}["']`));
  }

  const reset = tags(html, 'button').find(tag => attributes(tag).id === 'academy-reset');
  assert.ok(reset);
  const resetScope = html.slice(html.indexOf(reset), html.indexOf('</form>', html.indexOf(reset)));
  assert.match(resetScope, /type=["']reset["']|data-action=["']reset["']|id=["']academy-reset["'][^>]*>[^<]*(Reset|Đặt lại)/i);

  const lab = tags(html, 'a').find(tag => attributes(tag).id === 'academy-lab-link');
  assert.equal(attributes(lab).href, './lab.html');
  assert.ok(tags(html, 'button').some(tag => attributes(tag).id === 'academy-export'));
  assert.ok(tags(html, 'button').some(tag => attributes(tag).id === 'academy-import'));
  assert.match(html, /id=["']academy-transfer-panel["'][^>]*\bhidden\b/);
  assert.match(html, /id=["']academy-import-file["'][^>]*type=["']file["']/);
  assert.ok(tags(html, 'link').some(tag => attributes(tag).rel === 'stylesheet' && attributes(tag).href === './styles.css'));
  assert.ok(tags(html, 'link').some(tag => attributes(tag).rel === 'manifest' && attributes(tag).href === './manifest.webmanifest'));
});

test('academy shell has no remote script or stylesheet URL', async () => {
  const html = await readFile(shellUrl, 'utf8');
  for (const tag of [...tags(html, 'script'), ...tags(html, 'link')]) {
    const url = attributes(tag).src ?? attributes(tag).href ?? '';
    assert.doesNotMatch(url, /^(https?:)?\/\//i, `remote asset: ${tag}`);
  }
});

test('root hub keeps the observatory and links to the Academy', async () => {
  const html = await readFile(hubUrl, 'utf8');
  const academyLinks = tags(html, 'a').filter(tag => attributes(tag).href === './academy/');
  assert.equal(academyLinks.length, 1, 'expected one Academy entry point');
  assert.match(html.slice(html.indexOf(academyLinks[0]), html.indexOf('</a>', html.indexOf(academyLinks[0]))), /Neuralese Academy/);
  assert.match(html, /id=["']cv3D["']/);
});

test('academy styles define dark mobile-first layout, visible focus, status badges, and reduced motion', async () => {
  const css = await readFile(shellCssUrl, 'utf8');
  assert.match(css, /@media\s*\(\s*prefers-reduced-motion:\s*reduce\s*\)/);
  assert.match(css, /:focus-visible/);
  assert.match(css, /min-width:\s*48rem|min-width:\s*768px/);
  assert.match(css, /--academy-bg/);
});
