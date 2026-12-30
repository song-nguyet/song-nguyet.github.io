import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';

const labUrl = new URL('../../academy/lab.html', import.meta.url);
const academyUrl = new URL('../../academy/index.html', import.meta.url);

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

test('academy lab shell embeds the same-origin package root and back link', async () => {
  const html = await readFile(labUrl, 'utf8');
  assert.match(html, /<html\b[^>]*\blang=["'](?:vi|en)["']/i);
  assert.match(html, /<title>[^<]*Neuralese[^<]*<\/title>/i);

  const frames = tags(html, 'iframe');
  assert.equal(frames.length, 1, 'expected one lab iframe');
  const frame = attributes(frames[0]);
  assert.equal(frame.src, '../index.html');
  assert.ok(frame.title && frame.title.trim(), 'iframe needs an accessible title');
  assert.match(html, /sandbox=["'][^"']*allow-same-origin/i);

  const backLinks = tags(html, 'a').filter(tag => attributes(tag).href === './');
  assert.ok(backLinks.length >= 1, 'expected a back-to-Academy link');
  assert.ok(html.includes('Back to the Academy') || html.includes('Quay lại Academy'));
  assert.equal(tags(html, 'html').length, 1);
  assert.match(html, /@media\s*\([^)]*min-width/i);
});

test('lab shell explains the observatory and NTP tools and text fallback', async () => {
  const html = await readFile(labUrl, 'utf8');
  for (const term of ['8-mode', 'observatory', 'NTP', 'WASM', 'split-privacy', 'Tuned Lens', 'WebGL', 'WebGPU', 'Text fallback']) {
    assert.match(html, new RegExp(term, 'i'), `expected lab explanation to mention ${term}`);
  }
  assert.match(html, /sha-256|SHA-256/);
  assert.doesNotMatch(html, /(?:src|href)=["']https?:\/\//i, 'lab shell must not load remote assets');
});

test('academy shell links only to its local lab and not to an external lab domain', async () => {
  const html = await readFile(academyUrl, 'utf8');
  const labLinks = tags(html, 'a').filter(tag => (attributes(tag).id ?? '') === 'academy-lab-link');
  assert.equal(labLinks.length, 1);
  assert.equal(attributes(labLinks[0]).href, './lab.html');
  for (const tag of [...tags(html, 'script'), ...tags(html, 'link'), ...tags(html, 'iframe')]) {
    const url = attributes(tag).src ?? attributes(tag).href ?? '';
    assert.doesNotMatch(url, /^(https?:)?\/\//i, `unexpected remote lab asset: ${tag}`);
  }
  assert.doesNotMatch(html, /lab\.neuralese\./i);
});

test('lab shell navigation and lesson completion do not depend on iframe capabilities', async () => {
  const html = await readFile(academyUrl, 'utf8');
  assert.match(html, /id=["']academy-lab-link["']/);
  assert.match(html, /id=["']academy-content["']/);
  const lab = await readFile(labUrl, 'utf8');
  assert.doesNotMatch(lab, /fetch\(|XMLHttpRequest|import\(/);
  assert.match(lab, /history\.length|history\.back|location\.assign|location\.replace/);
});
