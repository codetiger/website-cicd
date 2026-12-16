import { spawnSync } from 'node:child_process';
import { createReadStream, existsSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { extname, join, normalize, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig, loadEnv, type Plugin } from 'vite';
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

/**
 * A build without the character (VITE_CHARACTER unset or not '1'; the deploy sets it to 1)
 * leaves its code out of the bundle (main.ts) and its models and clips (public/humans/,
 * ~10 MB) out of dist/.
 */
function characterFiles(enabled: boolean): Plugin {
  let outDir = '';
  return {
    name: 'character-files',
    apply: 'build',
    configResolved(config) {
      outDir = config.build.outDir;
    },
    closeBundle() {
      if (!enabled) rmSync(join(outDir, 'humans'), { recursive: true, force: true });
    },
  };
}

/** Sub-project mounts: built with their own toolchains and copied into dist/ by scripts/build.sh. */
const MOUNTS = ['blog', 'avarta', 'resume', 'tamil', 'earth'];
const MIME: Record<string, string> = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.mjs': 'text/javascript',
  '.css': 'text/css', '.json': 'application/json', '.wasm': 'application/wasm', '.svg': 'image/svg+xml',
  '.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.webp': 'image/webp', '.gif': 'image/gif',
  '.ico': 'image/x-icon', '.woff2': 'font/woff2', '.woff': 'font/woff', '.txt': 'text/plain; charset=utf-8',
  '.xml': 'application/xml', '.glb': 'model/gltf-binary', '.bin': 'application/octet-stream',
};

/**
 * The rest of the site in the dev server. Vite answers every unknown path with the
 * room's index.html, so the room's links (/blog/, /projects/, /resume/resume)
 * opened the room again. In dev:
 *
 * - /projects/ and other public/<dir>/ pages: their index.html (Vite serves public
 *   files, but not a directory's index).
 * - /blog/, /resume/ and the other sub-project mounts: served from dist/<mount>/
 *   as scripts/build.sh left it, or a 404 saying to run it. Like Cloudflare Pages,
 *   /resume/resume serves resume.html.
 */
function devSiteMounts(): Plugin {
  const pub = join(root, 'public');
  const dist = join(root, 'dist');
  /** A file under `dir` (a directory means its index.html; no extension also tries .html), or null; never outside `dir`. */
  const fileIn = (dir: string, rel: string) => {
    let p = normalize(join(dir, rel));
    if (p !== dir && !p.startsWith(dir + sep)) return null;
    if (existsSync(p) && statSync(p).isDirectory()) p = join(p, 'index.html');
    else if (!existsSync(p) && extname(p) === '') p += '.html';
    return existsSync(p) && statSync(p).isFile() ? p : null;
  };
  return {
    name: 'dev-site-mounts',
    apply: 'serve',
    configureServer(server) {
      // added directly (not returned), so this runs before Vite's index.html fallback
      server.middlewares.use((req, res, next) => {
        const url = new URL(req.url ?? '/', 'http://localhost');
        let path: string;
        try {
          path = decodeURIComponent(url.pathname);
        } catch {
          return next();
        }
        const top = path.split('/')[1] ?? '';
        const isMount = MOUNTS.includes(top);
        const isPublicPage = top !== '' && !isMount && existsSync(join(pub, top, 'index.html'));
        if (!isMount && !isPublicPage) return next();
        if (path === `/${top}`) {
          res.writeHead(301, { Location: `/${top}/${url.search}` });
          return res.end();
        }
        if (isPublicPage) {
          if (path.endsWith('/') && fileIn(join(pub, top), path.slice(top.length + 2))) {
            req.url = `${path}index.html${url.search}`;
          }
          return next();
        }
        const base = join(dist, top);
        const file = fileIn(base, path.slice(top.length + 2));
        if (file) {
          res.writeHead(200, { 'Content-Type': MIME[extname(file).toLowerCase()] ?? 'application/octet-stream', 'Cache-Control': 'no-cache' });
          return void createReadStream(file).pipe(res);
        }
        res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
        res.end(
          existsSync(base)
            ? `${path} is not in dist/${top}/.\n`
            : `/${top}/ is a sub-project (projects/), built only by the full site build.\n` +
                `Run ./scripts/build.sh once; the dev server then serves it from dist/${top}/.\n`,
        );
      });
    },
  };
}

export default defineConfig(({ mode }) => ({
  plugins: [prebuiltRoom(), bakeCodeHash(), devSiteMounts(), characterFiles(loadEnv(mode, root, 'VITE_').VITE_CHARACTER === '1')],
  // the repo root also holds the sub-project submodules (projects/), the stitched site (dist/)
  // and the Python human generator with its virtualenv (human/):
  // keep Vite's dependency scan and file watcher out of them
  optimizeDeps: { entries: ['index.html'] },
  server: { watch: { ignored: ['**/projects/**', '**/dist/**', '**/human/**'] } },
}));
