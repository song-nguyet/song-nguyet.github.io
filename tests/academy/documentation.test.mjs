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
  assert.match(readme, /seven lessons|7 lessons|lesson 1|Lesson 01/i, 'academy/README.md must document the seven lessons');
  assert.match(readme, /appendix|reference|glossary/i, 'academy/README.md must document the appendix and reference');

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
  assert.doesNotMatch(workflow, /^\s*run:\s*node\s+tests\/academy\/documentation\.test\.mjs\s*$/m, 'documentation test must not run a second time; the Node test suite already includes it');
});

function stripUrlSuffix(value) {
  return value.split('#')[0].split('?')[0];
}

async function assertLocalTarget(file, value) {
  if (!value || value.startsWith('#') || /^(?:https?:)?\/\//i.test(value) || /^mailto:/i.test(value) || /^tel:/i.test(value)) return;
  const relative = stripUrlSuffix(value);
  if (!relative) return;
  const base = new URL(file, root);
  const resolved = relative.startsWith('/')
    ? new URL(`.${relative}`, root)
    : new URL(relative, base);
  const pathname = decodeURIComponent(resolved.pathname);
  const repoRoot = new URL('.', root).pathname;
  assert.ok(pathname.startsWith(repoRoot), `${file}: link escapes the hub repository: ${value}`);
  await access(resolved).catch(() => {
    assert.fail(`${file}: broken local link ${value}`);
  });
}

test('all local links in Academy pages, Academy README, and hub docs resolve to files', async () => {
  const htmlFiles = ['academy/index.html', 'academy/lab.html', 'academy/appendix.html', 'academy/reference.html'];
  for (const file of htmlFiles) {
    const html = await readFile(new URL(file, root), 'utf8');
    for (const match of html.matchAll(/\b(?:href|src)\s*=\s*["']([^"']+)["']/gi)) {
      await assertLocalTarget(file, match[1]);
    }
  }

  const markdownFiles = ['academy/README.md', 'README.md', 'MEASURED.md', 'MEASURED.vi.md'];
  for (const file of markdownFiles) {
    const text = await readFile(new URL(file, root), 'utf8');
    for (const match of text.matchAll(/\]\(([^)\s]+)(?:\s+"[^"]*")?\)/g)) {
      const value = match[1];
      if (/^(?:https?:)?\/\//i.test(value) || /^mailto:/i.test(value)) continue;
      if (value === '/academy/') {
        await access(new URL('academy/index.html', root));
        continue;
      }
      await assertLocalTarget(file, value);
    }
  }
});

test('academy source URLs are local files or known public repository URLs', async () => {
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

  const readme = await readFile(readmeUrl, 'utf8');
  const readmeUrls = [];
  for (const match of readme.matchAll(/https:\/\/[^\s)>'"`]+/g)) readmeUrls.push(match[0]);
  for (const url of readmeUrls) {
    assert.match(url, knownPublicUrls, `unknown public Academy README URL: ${url}`);
  }
});
