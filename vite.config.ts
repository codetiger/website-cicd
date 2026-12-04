import { spawnSync } from 'node:child_process';
import { mkdtempSync, readdirSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig, type Plugin } from 'vite';
import { BAKE_CODE_FILES, hashBakeCode } from './src/viewer/lighting/bakeCache';

const root = fileURLToPath(new URL('.', import.meta.url));

/**
 * Production builds ship the room as JSON validated at build time instead of
 * YAML parsed and validated in the browser.
 *
 * - `vite` (dev): nothing changes. src/room/source.ts loads room/**\/*.yaml with
 *   zod validation, and editing a file hot-reloads the room.
 * - `vite build`: src/room/source.ts is swapped for a generated module with the
 *   same API. scripts/room-data.ts validates and builds the room in Node first;
 *   errors fail the build, warnings are printed and still shown in the overlay.
 *   The build also fails if zod or yaml reach the client bundle (e.g. a value
 *   import from src/room/schema.ts or loader.ts added to runtime code).
 */
function prebuiltRoom(): Plugin {
  const SOURCE = join(root, 'src/room/source.ts');
  const PREBUILT = '\0room-source-prebuilt';
  const FORBIDDEN = ['/node_modules/zod/', '/node_modules/yaml/'];

  return {
    name: 'prebuilt-room',
    apply: 'build',
    enforce: 'pre',

    async resolveId(id, importer, options) {
      if (!/room\/source(\.ts)?$/.test(id)) return null;
      const resolved = await this.resolve(id, importer, { ...options, skipSelf: true });
      return resolved?.id === SOURCE ? PREBUILT : null;
    },

    load(id) {
      if (id !== PREBUILT) return null;
      for (const f of readdirSync(join(root, 'room'), { recursive: true }) as string[]) {
        if (f.endsWith('.yaml')) this.addWatchFile(join(root, 'room', f));
      }
      const dir = mkdtempSync(join(tmpdir(), 'room-data-'));
      try {
        const out = join(dir, 'room.json');
        const run = spawnSync(process.execPath, ['--import', 'tsx', 'scripts/room-data.ts', out], {
          cwd: root,
          encoding: 'utf8',
        });
        if (run.status !== 0) {
          const msg = (run.stderr || run.error?.message || '').split('\n').filter((l) => !/DeprecationWarning|require\("three"\)|trace-deprecation/.test(l));
          this.error(`room validation failed:\n${msg.join('\n').trim()}`);
        }
        const json = readFileSync(out, 'utf8');
        const data = JSON.parse(json) as { diagnostics: { level: string; where: string; message: string }[] };
        for (const d of data.diagnostics) this.warn(`room: ${d.where}: ${d.message}`);
        // JSON.parse of a string literal parses faster than the same data as a JS object literal
        return [
          `import { buildRoom } from '/src/builder/build.ts';`,
          `const data = JSON.parse(${JSON.stringify(json)});`,
          `export function load() {`,
          `  return { room: buildRoom(data.def), diagnostics: data.diagnostics };`,
          `}`,
        ].join('\n');
      } finally {
        rmSync(dir, { recursive: true, force: true });
      }
    },

    generateBundle(_options, bundle) {
      for (const chunk of Object.values(bundle)) {
        if (chunk.type !== 'chunk') continue;
        const leaked = chunk.moduleIds.filter((m) => FORBIDDEN.some((f) => m.includes(f)));
        if (leaked.length > 0) {
          this.error(
            `${chunk.fileName} includes ${[...new Set(leaked.map((m) => m.match(/node_modules\/([^/]+)/)?.[1]))].join(', ')}; ` +
              'runtime code must not import values from src/room/schema.ts or src/room/loader.ts (types are fine)',
          );
        }
      }
    },
  };
}

/**
 * `virtual:bake-code-hash`: hash of the bake algorithm's source files, part of
 * the pre-baked lighting's inputs hash (see bakeCache.ts). Dev and build.
 */
function bakeCodeHash(): Plugin {
  const ID = 'virtual:bake-code-hash';
  const RESOLVED = '\0' + ID;
  const files = BAKE_CODE_FILES.map((f) => join(root, f));
  return {
    name: 'bake-code-hash',
    resolveId: (id) => (id === ID ? RESOLVED : null),
    load(id) {
      if (id !== RESOLVED) return null;
      for (const f of files) this.addWatchFile(f);
      return `export const bakeCodeHash = ${JSON.stringify(hashBakeCode(files.map((f) => readFileSync(f, 'utf8'))))};`;
    },
    handleHotUpdate({ file, server }) {
      // editing bake code reloads the page; make sure it then gets the new hash
      if (files.includes(file)) {
        const mod = server.moduleGraph.getModuleById(RESOLVED);
        if (mod) server.moduleGraph.invalidateModule(mod);
      }
    },
  };
}

export default defineConfig({
  plugins: [prebuiltRoom(), bakeCodeHash()],
  // the repo root also holds the sub-project submodules (projects/) and the stitched site (dist/):
  // keep Vite's dependency scan and file watcher out of them
  optimizeDeps: { entries: ['index.html'] },
  server: { watch: { ignored: ['**/projects/**', '**/dist/**'] } },
});
