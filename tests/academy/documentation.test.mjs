import assert from 'node:assert/strict';
import { access, readFile } from 'node:fs/promises';
import test from 'node:test';

const root = new URL('../../', import.meta.url);
const readmeUrl = new URL('academy/README.md', root);
const hubReadmeUrl = new URL('README.md', root);
const measuredUrl = new URL('MEASURED.md', root);
const measuredViUrl = new URL('MEASURED.vi.md', root);
const workflowUrl = new URL('.github/workflows/academy.yml', root);
const contentUrl = new URL('academy/content.mjs', root);

const knownPublicUrls = /^https:\/\/github\.com\/song-nguyet\/[a-z0-9._-]+(?:\/|$)/i;

test('academy README, hub links, workflow, and measured links document the learning path', async () => {
  const readme = await readFile(readmeUrl, 'utf8');
  const hubReadme = await readFile(hubReadmeUrl, 'utf8');

  for (const term of ['PC browser', 'PWA', 'Android APK', 'offline', 'evidence']) {
    assert.match(readme, new RegExp(term, 'i'), `academy/README.md must mention ${term}`);
  }
  for (const term of ['measured (internal)', 'demo', 'formal model', 'open question']) {
    assert.match(readme, new RegExp(term.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'), 'i'), `academy/README.md must name the ${term} evidence label`);
  }
  assert.match(readme, /reset progress/i, 'academy/README.md must explain reset progress');
  assert.match(readme, /offline setup|first (?:successful )?online/i, 'academy/README.md must explain offline setup');
  assert.match(readme, /five lessons|5 lessons|lesson 1|Lesson 01/i, 'academy/README.md must document the five lessons');

  assert.match(hubReadme, /\]\((?:\.\/)?academy\//, 'hub README must link to /academy/');
  for (const [label, url] of [['MEASURED.md', measuredUrl], ['MEASURED.vi.md', measuredViUrl]]) {
    const text = await readFile(url, 'utf8');
    assert.match(text, /\]\((?:\.\/)?academy\//, `${label} must link to the educational layer`);
  }

  const workflow = await readFile(workflowUrl, 'utf8');
  assert.match(workflow, /node --test tests\/academy\/\*\.test\.mjs/);
  assert.match(workflow, /actions\/checkout@[0-9a-f]{40}/);
  assert.match(workflow, /actions\/setup-node@[0-9a-f]{40}/);
  assert.match(workflow, /node-version:/);
  assert.match(workflow, /link|asset/i, 'Academy workflow must mention link/asset validation');
  assert.match(workflow, /node tests\/academy\/documentation\.test\.mjs/);
});

test('academy source links resolve locally or to known public repository URLs', async () => {
  const content = await readFile(contentUrl, 'utf8');
  const urls = [];
  for (const match of content.matchAll(/https:\/\/[^\s'"`]+/g)) urls.push(match[0]);
  for (const url of urls) {
    assert.match(url, knownPublicUrls, `unknown public Academy source URL: ${url}`);
    if (url.includes('/song-nguyet.github.io/')) {
      const path = url.split('/song-nguyet.github.io/blob/main/')[1];
      if (path) {
        const local = new URL(path.split('#')[0], root);
        await access(local);
      }
    }
  }
  assert.ok(urls.length >= 4, 'expected Academy source URLs');

  for (const file of ['academy/index.html', 'academy/lab.html']) {
    const html = await readFile(new URL(file, root), 'utf8');
    for (const match of html.matchAll(/\b(?:href|src)=["']([^"'#?]+)(?:[?#][^"']*)?["']/gi)) {
      const value = match[1];
      if (/^(?:https?:)?\/\//i.test(value)) continue;
      const target = new URL(value, new URL(file, root));
      await access(target);
    }
  }
});
