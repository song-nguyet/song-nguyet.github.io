import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { GLOSSARY } from '../../academy/reference.mjs';

test('reference glossary has unique bilingual terms and definitions', () => {
  assert.ok(GLOSSARY.length >= 10);
  assert.equal(new Set(GLOSSARY.map(entry => entry.id)).size, GLOSSARY.length);
  for (const entry of GLOSSARY) {
    assert.ok(entry.id.trim());
    for (const language of ['vi', 'en']) {
      assert.ok(entry.term[language].trim(), `${entry.id}: missing ${language} term`);
      assert.ok(entry.definition[language].trim(), `${entry.id}: missing ${language} definition`);
    }
  }
});

test('appendix and reference pages load local modules, manifest, and bilingual controls', async () => {
  const appendix = await readFile(new URL('../../academy/appendix.html', import.meta.url), 'utf8');
  const reference = await readFile(new URL('../../academy/reference.html', import.meta.url), 'utf8');

  for (const [label, html, moduleName] of [
    ['appendix', appendix, 'appendix.mjs'],
    ['reference', reference, 'reference.mjs'],
  ]) {
    assert.match(html, /<link rel="manifest" href="\.\/manifest\.webmanifest" \/>/, `${label}: manifest link`);
    assert.match(html, new RegExp(`<script type="module" src="\\./${moduleName}"><\\/script>`), `${label}: module script`);
    assert.match(html, /name="[a-z]+-language" value="vi"/, `${label}: Vietnamese language control`);
    assert.match(html, /name="[a-z]+-language" value="en"/, `${label}: English language control`);
    assert.doesNotMatch(html, /src="https?:\/\//, `${label}: remote script`);
    assert.doesNotMatch(html, /href="https?:\/\/[^"]+\.css/, `${label}: remote stylesheet`);
  }
  assert.match(appendix, /id="appendix-target"/);
  assert.match(appendix, /id="appendix-sender"/);
  assert.match(appendix, /id="appendix-remaining"/);
  assert.match(reference, /id="reference-glossary"/);
  assert.match(reference, /id="reference-claims"/);
  assert.match(reference, /id="reference-search"/);
  assert.match(reference, /id="reference-status"/);
});
