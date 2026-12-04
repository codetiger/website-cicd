/**
 * Validates room/room.yaml and every component file it references (schema,
 * file references, material clashes), then builds the scene in Node to catch
 * expression errors and generator warnings (e.g. a monitor the arm cannot
 * reach). No browser needed; textures are skipped. Exit code 1 on errors.
 *   npm run check
 */
import { readdirSync, readFileSync } from 'node:fs';
import { join, relative } from 'node:path';
import { fileURLToPath } from 'node:url';
import { loadRoom, parseRoom } from '../src/room/loader';

const dir = fileURLToPath(new URL('../room/', import.meta.url));
const files: Record<string, string> = {};
for (const f of readdirSync(dir, { recursive: true }) as string[]) {
  if (/\.ya?ml$/.test(f)) files[relative(dir, join(dir, f)).split('\\').join('/')] = readFileSync(join(dir, f), 'utf8');
}

const { def, diagnostics } = parseRoom('room.yaml', files);
for (const d of diagnostics) console.log(`${d.level}: ${d.where}: ${d.message}`);
if (!def) process.exit(1);
const used = new Set(Object.keys(def.components ?? {}));
const unused = Object.keys(files).filter((f) => f.startsWith('components/') && ![...used].some((n) => f === `components/${n}.yaml`));
for (const f of unused) console.log(`warning: ${f} is not referenced`);
const built = loadRoom('room.yaml', files);
for (const d of built.diagnostics) console.log(`${d.level}: ${d.where}: ${d.message}`);
if (!built.room || built.diagnostics.some((d) => d.level === 'error')) process.exit(1);
console.log(`ok: ${Object.keys(files).length} files, ${used.size} components, ${Object.keys(def.materials ?? {}).length} materials`);
