#!/usr/bin/env node
// Adds the Google Tag Manager container to every page in dist/, after build.sh has
// stitched the site together, so no page or sub-project repo carries it itself.
// GTM_ID (e.g. GTM-XXXXXXX) names the container; unset, empty, "0" or "off" adds nothing,
// so local builds and dev servers never count as visits. The deploy sets it (deploy.yml).
//
// A page is an .html file with a <head>: the snippet goes right after its <meta charset>
// (or the <head> tag), the <noscript> fallback right after <body>. A page that already
// loads this container is left alone.
import { readdir, readFile, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const DIST = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'dist');
const id = (process.env.GTM_ID ?? '').trim();

if (id === '' || id === '0' || id.toLowerCase() === 'off') {
  console.log('    GTM_ID not set: no analytics tag');
  process.exit(0);
}
if (!/^GTM-[A-Z0-9]+$/.test(id)) {
  console.error(`analytics: GTM_ID must look like GTM-XXXXXXX, got ${JSON.stringify(id)}`);
  process.exit(1);
}

const HEAD = `<!-- Google Tag Manager -->
<script>(function(w,d,s,l,i){w[l]=w[l]||[];w[l].push({'gtm.start':
new Date().getTime(),event:'gtm.js'});var f=d.getElementsByTagName(s)[0],
j=d.createElement(s),dl=l!='dataLayer'?'&l='+l:'';j.async=true;j.src=
'https://www.googletagmanager.com/gtm.js?id='+i+dl;f.parentNode.insertBefore(j,f);
})(window,document,'script','dataLayer','${id}');</script>
<!-- End Google Tag Manager -->`;
const BODY = `<!-- Google Tag Manager (noscript) -->
<noscript><iframe src="https://www.googletagmanager.com/ns.html?id=${id}"
height="0" width="0" style="display:none;visibility:hidden"></iframe></noscript>
<!-- End Google Tag Manager (noscript) -->`;

async function htmlFiles(dir) {
  const out = [];
  for (const e of await readdir(dir, { withFileTypes: true })) {
    const p = path.join(dir, e.name);
    if (e.isDirectory()) out.push(...(await htmlFiles(p)));
    else if (e.name.endsWith('.html')) out.push(p);
  }
  return out;
}

let tagged = 0;
const skipped = [];
for (const file of await htmlFiles(DIST)) {
  const rel = path.relative(DIST, file);
  let html = await readFile(file, 'utf8');
  if (html.includes(`id=${id}`) || html.includes(`'${id}'`)) {
    skipped.push(`${rel} (already tagged)`);
    continue;
  }
  const head = html.match(/<head(\s[^>]*)?>/i);
  if (!head) {
    skipped.push(`${rel} (no <head>)`);
    continue;
  }
  const headEnd = html.indexOf('</head>', head.index);
  const charset = html.slice(head.index, headEnd < 0 ? undefined : headEnd).match(/<meta\s+charset[^>]*>/i);
  const at = charset ? head.index + charset.index + charset[0].length : head.index + head[0].length;
  html = `${html.slice(0, at)}\n${HEAD}\n${html.slice(at)}`;
  const body = html.match(/<body(\s[^>]*)?>/i);
  if (body) {
    const b = body.index + body[0].length;
    html = `${html.slice(0, b)}\n${BODY}\n${html.slice(b)}`;
  }
  await writeFile(file, html);
  tagged++;
}

console.log(`    ${id} added to ${tagged} page(s)`);
for (const s of skipped) console.log(`    skipped ${s}`);
