/**
 * Validates and builds the room in Node and writes what a production bundle
 * needs instead of the YAML: the resolved definition, its diagnostics (with
 * file and line) and the room hash the pre-baked lighting is keyed by.
 * Run by vite.config.ts during `vite build`; exits 1 on errors.
 *   tsx scripts/room-data.ts <out.json>
 */
import { readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join, relative } from 'node:path';
import { fileURLToPath } from 'node:url';
import { isDeepStrictEqual } from 'node:util';
import { parseRoom, type Diagnostic } from '../src/room/loader';
import { buildRoom } from '../src/builder/build';

const out = process.argv[2];
if (!out) {
  console.error('usage: tsx scripts/room-data.ts <out.json>');
  process.exit(2);
}

// same set as src/room/files.ts (room/**/*.yaml) and scripts/bake-room.ts
const dir = fileURLToPath(new URL('../room/', import.meta.url));
const files: Record<string, string> = {};
for (const f of readdirSync(dir, { recursive: true }) as string[]) {
  if (/\.yaml$/.test(f)) files[relative(dir, join(dir, f)).split('\\').join('/')] = readFileSync(join(dir, f), 'utf8');
}

const parsed = parseRoom('room.yaml', files);
const diagnostics: Diagnostic[] = [...parsed.diagnostics];
if (parsed.def) {
  const room = buildRoom(parsed.def);
  for (const i of room.issues) diagnostics.push({ level: i.level, message: i.message, where: parsed.locate(i.path) });
  room.dispose();
}
const errors = diagnostics.filter((d) => d.level === 'error');
if (!parsed.def || errors.length > 0) {
  for (const d of errors) console.error(`error: ${d.where}: ${d.message}`);
  process.exit(1);
}

// The bundle builds from the JSON copy: it must be exactly the validated definition
// (no undefined, NaN/Infinity, Maps or class instances that JSON would change).
const json = JSON.stringify(parsed.def);
if (!isDeepStrictEqual(JSON.parse(json), parsed.def)) {
  console.error('error: the room definition does not survive a JSON round trip (a non-JSON value in the schema output?)');
  process.exit(1);
}

writeFileSync(out, `{"diagnostics":${JSON.stringify(diagnostics)},"def":${json}}`);
