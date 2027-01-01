import assert from 'node:assert/strict';
import { access, readFile } from 'node:fs/promises';
import test from 'node:test';

const rootUrl = new URL('../..', import.meta.url);
const swUrl = new URL('../../sw.js', import.meta.url);

const requiredAcademyAssets = [
  './',
  './index.html',
  './manifest.webmanifest',
  './academy/',
  './academy/index.html',
  './academy/app.mjs',
  './academy/content.mjs',
  './academy/runtime.mjs',
  './academy/experiments.mjs',
  './academy/styles.css',
  './academy/lab.html',
  './academy/manifest.webmanifest',
  './academy/icon-192.png',
  './academy/icon-512.png',
  './academy/appendix.html',
  './academy/appendix.mjs',
  './academy/reference.html',
  './academy/reference.mjs',
  './academy/claims-data.mjs',
];

async function readServiceWorker() {
  return readFile(swUrl, 'utf8');
}

function coreAssetList(source) {
  const match = /const\s+CORE_ASSETS\s*=\s*\[([\s\S]*?)\];/.exec(source);
  assert.ok(match, 'expected const CORE_ASSETS = [...] in sw.js');
  return [...match[1].matchAll(/['"]([^'"]+)['"]/g)].map(item => item[1]);
}

test('service worker CORE_ASSETS includes every required Academy and lab asset that exists', async () => {
  const assets = coreAssetList(await readServiceWorker());
  for (const asset of requiredAcademyAssets) {
    assert.ok(assets.includes(asset), `CORE_ASSETS is missing ${asset}`);
  }
  for (const asset of assets) {
    assert.doesNotMatch(asset, /^(?:[a-z][a-z0-9+.-]*:)?\/\//i, `external URL in CORE_ASSETS: ${asset}`);
    assert.ok(asset.startsWith('./') || asset.startsWith('/'), `non-local asset path: ${asset}`);
    const local = asset === './' ? '.' : `.${asset.slice(1)}`;
    await access(new URL(local, rootUrl));
  }
});

test('service worker cache name is versioned and distinct from the old observatory v6.1.0 cache', async () => {
  const source = await readServiceWorker();
  const match = /const\s+CACHE_NAME\s*=\s*['"]([^'"]+)['"]/.exec(source);
  assert.ok(match, 'expected const CACHE_NAME');
  assert.match(match[1], /v\d+(?:\.\d+)*/);
  assert.notEqual(match[1], 'neuralese-observatory-pwa-v6.1.0');
  assert.notEqual(match[1], 'neuralese-observatory-pwa-v6.2.0');
  assert.notEqual(match[1], 'neuralese-observatory-pwa-v6.3.0');
  assert.notEqual(match[1], 'neuralese-observatory-pwa-v6.4.0');
});

test('service worker install handler calls cache.addAll(CORE_ASSETS) and keeps same-origin cache-first updates', async () => {
  const source = await readServiceWorker();
  assert.match(source, /addEventListener\(\s*['"]install['"]/);
  assert.match(source, /cache\.addAll\(\s*CORE_ASSETS\s*\)/);
  assert.match(source, /event\.request\.method\s*!==\s*['"]GET['"]/);
  assert.match(source, /new URL\(event\.request\.url\)/);
  assert.match(source, /url\.origin\s*!==\s*self\.location\.origin/);
  assert.match(source, /caches\.match\(event\.request\)/);
  assert.match(source, /fetch\(event\.request\)/);
});

test('service worker does not precache remote releases, model weights, or API responses', async () => {
  const source = await readServiceWorker();
  const assets = coreAssetList(source);
  for (const asset of assets) {
    assert.doesNotMatch(asset, /safetensors|huggingface|jsdelivr|github|api\.|\.onnx/i, `forbidden cached asset: ${asset}`);
    assert.doesNotMatch(asset, /^https?:/i);
  }
});
