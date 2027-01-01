import assert from 'node:assert/strict';
import { access, readFile } from 'node:fs/promises';
import test from 'node:test';
import { CLAIMS_DATA } from '../../academy/claims-data.mjs';
import { GLOSSARY } from '../../academy/reference.mjs';
import { parseClaimsLedger, renderClaimsModule } from '../../scripts/build_academy_claims.mjs';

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

test('claim explorer dataset covers every CLAIMS.md row and stays in sync with the ledger', async () => {
  const markdown = await readFile(new URL('../../CLAIMS.md', import.meta.url), 'utf8');
  const parsed = parseClaimsLedger(markdown);
  assert.ok(parsed.claims.length >= 56, `expected at least 56 claims, got ${parsed.claims.length}`);
  assert.equal(parsed.claims[0].id, 'C01');
  assert.equal(parsed.claims.at(-1).id, `C${String(parsed.claims.length).padStart(2, '0')}`);
  assert.deepEqual(CLAIMS_DATA.claims, parsed.claims);
  assert.equal(renderClaimsModule(parsed), await readFile(new URL('../../academy/claims-data.mjs', import.meta.url), 'utf8'));
  assert.equal(new Set(parsed.claims.map(claim => claim.id)).size, parsed.claims.length);
  for (const claim of parsed.claims) {
    assert.match(claim.id, /^C\d+$/);
    assert.ok(claim.title.trim());
    assert.ok(claim.claim.trim());
    assert.ok(claim.headline.trim());
    assert.ok(parsed.statuses.includes(claim.status));
    assert.ok(claim.detail.trim(), `${claim.id}: missing detail`);
    assert.match(claim.sourceUrl, /^https:\/\/github\.com\/song-nguyet\/song-nguyet\.github\.io\/blob\/main\/CLAIMS\.md#/);
    assert.doesNotMatch(claim.title + claim.detail + claim.headline, /`|\*\*|\]\(/);
  }
  assert.ok(parsed.claims.some(claim => claim.status === 'measured (internal)'));
  assert.ok(parsed.claims.some(claim => claim.status === 'demo'));
  assert.ok(parsed.claims.some(claim => claim.status === 'formal model'));
  assert.ok(parsed.claims.some(claim => claim.limits.length > 0));
  assert.equal(CLAIMS_DATA.ledgerVersion, parsed.ledgerVersion);
  assert.equal(CLAIMS_DATA.ledgerUpdated, parsed.ledgerUpdated);
});

test('PWA manifests declare installable 192/512 PNG icons that exist', async () => {
  for (const [manifestPath, iconPrefix] of [
    ['../../academy/manifest.webmanifest', './'],
    ['../../manifest.webmanifest', 'academy/'],
  ]) {
    const manifest = JSON.parse(await readFile(new URL(manifestPath, import.meta.url), 'utf8'));
    for (const size of ['192x192', '512x512']) {
      const icon = manifest.icons.find(item => item.sizes === size && item.type === 'image/png');
      assert.ok(icon, `${manifestPath}: missing ${size} PNG icon`);
      assert.equal(icon.src.startsWith(iconPrefix) || icon.src.startsWith(`./${iconPrefix}`), true, `${manifestPath}: unexpected icon path ${icon.src}`);
      await access(new URL(`../../academy/icon-${size.split('x')[0]}.png`, import.meta.url));
    }
    assert.ok(manifest.icons.some(item => item.purpose?.includes('maskable')), `${manifestPath}: missing maskable icon`);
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
  assert.match(reference, /id="claims-count"/);
  assert.match(reference, /C01–C56|CLAIMS\.md/);
});
