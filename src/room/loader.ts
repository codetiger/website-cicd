import { LineCounter, parseDocument, isNode, type Document } from 'yaml';
import { ComponentFileS, RoomS, type MaterialDef, type NodeDef, type ResolvedRoomDef } from './schema';
import { buildRoom, type BuiltRoom, type YPath } from '../builder/build';

export interface Diagnostic {
  level: 'error' | 'warning';
  message: string;
  where: string; // "components/desk.yaml: children[0].geo (line 12)"
}

export interface LoadResult {
  room: BuiltRoom | null;
  diagnostics: Diagnostic[];
}

export interface ParseResult {
  def: ResolvedRoomDef | null;
  diagnostics: Diagnostic[];
  /** Maps a build path (['components', name, ...]) back to the file it came from. */
  locate(path: YPath): string;
}

/** Room files keyed by path relative to the room folder, e.g. "room.yaml", "components/desk.yaml". */
export type RoomFiles = Record<string, string>;

interface Source {
  file: string;
  doc: Document;
  lines: LineCounter;
}

/** Parse, validate and build a room definition and the component files it references. */
export function loadRoom(entry: string, files: RoomFiles): LoadResult {
  const parsed = parseRoom(entry, files);
  if (!parsed.def) return { room: null, diagnostics: parsed.diagnostics };
  const room = buildRoom(parsed.def);
  const diagnostics = [...parsed.diagnostics];
  for (const i of room.issues) diagnostics.push({ level: i.level, message: i.message, where: parsed.locate(i.path) });
  return { room, diagnostics };
}

/**
 * Parses the room file, then every component file listed under `components:`
 * (paths are relative to the file that lists them, and component files may
 * list their own). Component materials are merged into the room's library;
 * a material defined in the room file overrides one of the same name.
 */
export function parseRoom(entry: string, files: RoomFiles): ParseResult {
  const diagnostics: Diagnostic[] = [];
  const sources = new Map<string, Source>();
  const componentFile = new Map<string, string>(); // component name -> file it is defined in

  const at = (src: Source, path: YPath) => locateIn(src, path, src.file === entry ? '' : `${src.file}: `);
  const error = (message: string, where: string) => diagnostics.push({ level: 'error', message, where });

  function load(file: string): { src: Source; data: unknown } | null {
    const text = files[file];
    if (text === undefined) return null;
    const lines = new LineCounter();
    const doc = parseDocument(text, { lineCounter: lines, prettyErrors: true });
    const src = { file, doc, lines };
    sources.set(file, src);
    for (const e of doc.errors) {
      error(e.message.split('\n')[0], `${file}${e.linePos ? `: line ${e.linePos[0].line}` : ''}`);
    }
    return doc.errors.length ? { src, data: null } : { src, data: doc.toJS() };
  }

  const root = load(entry);
  if (!root) {
    error(`room file "${entry}" not found`, entry);
    return { def: null, diagnostics, locate: () => entry };
  }
  const locate = (path: YPath) => {
    const name = path[0] === 'components' ? String(path[1]) : '';
    const file = componentFile.get(name);
    const src = file && file !== entry ? sources.get(file) : undefined;
    return src ? at(src, path.slice(2)) : at(root.src, path);
  };
  if (root.data === null) return { def: null, diagnostics, locate };

  const room = RoomS.safeParse(root.data);
  if (!room.success) {
    for (const issue of room.error.issues) error(issue.message, at(root.src, issue.path as YPath));
    return { def: null, diagnostics, locate };
  }

  const components: Record<string, NodeDef> = {};
  const componentMaterials: Record<string, MaterialDef> = {};
  const materialFile = new Map<string, string>();

  function resolve(list: Record<string, string | NodeDef>, from: Source, yp: YPath, chain: string[]) {
    for (const [name, ref] of Object.entries(list)) {
      const here = at(from, [...yp, name]);
      if (typeof ref !== 'string') {
        if (componentFile.has(name)) { error(`component "${name}" is defined twice`, here); continue; }
        components[name] = ref;
        componentFile.set(name, from.file);
        continue;
      }
      const file = joinPath(dirname(from.file), ref);
      const known = componentFile.get(name);
      if (known === file) continue; // listed by more than one file: load once
      if (known) { error(`component "${name}" is defined twice (${known} and ${file})`, here); continue; }
      if (chain.includes(file)) { error(`component files include each other: ${[...chain, file].join(' -> ')}`, here); continue; }

      const loaded = load(file);
      if (!loaded) { error(`component file "${file}" not found`, here); continue; }
      componentFile.set(name, file);
      if (loaded.data === null) continue;
      const parsed = ComponentFileS.safeParse(loaded.data);
      if (!parsed.success) {
        for (const issue of parsed.error.issues) error(issue.message, at(loaded.src, issue.path as YPath));
        continue;
      }
      const { component, materials, components: uses, ...node } = parsed.data;
      if (component !== name) {
        error(`file defines component "${component}" but is listed as "${name}"`, at(loaded.src, ['component']));
      }
      components[name] = node;
      for (const [m, mdef] of Object.entries(materials ?? {})) {
        const other = materialFile.get(m);
        if (other && JSON.stringify(componentMaterials[m]) !== JSON.stringify(mdef)) {
          error(`material "${m}" is also defined differently in ${other}; rename one or move it to the room file`, at(loaded.src, ['materials', m]));
          continue;
        }
        componentMaterials[m] = mdef;
        materialFile.set(m, file);
      }
      if (uses) resolve(uses, loaded.src, ['components'], [...chain, file]);
    }
  }
  resolve(room.data.components ?? {}, root.src, ['components'], [entry]);

  if (diagnostics.some((d) => d.level === 'error')) return { def: null, diagnostics, locate };
  const def: ResolvedRoomDef = {
    ...room.data,
    materials: { ...componentMaterials, ...room.data.materials },
    components,
  };
  return { def, diagnostics, locate };
}

function locateIn(src: Source, path: YPath, prefix: string): string {
  const label = path.reduce<string>((s, p) => (typeof p === 'number' ? `${s}[${p}]` : s ? `${s}.${p}` : p), '') || 'root';
  // Walk up the path until a node with a source range exists.
  for (let n = path.length; n >= 0; n--) {
    const node = src.doc.getIn(path.slice(0, n), true);
    if (isNode(node) && node.range) {
      return `${prefix}${label} (line ${src.lines.linePos(node.range[0]).line})`;
    }
  }
  return `${prefix}${label}`;
}

const dirname = (p: string) => (p.includes('/') ? p.slice(0, p.lastIndexOf('/')) : '');

function joinPath(dir: string, rel: string): string {
  const out: string[] = [];
  for (const seg of `${dir}/${rel}`.split('/')) {
    if (!seg || seg === '.') continue;
    if (seg === '..') out.pop();
    else out.push(seg);
  }
  return out.join('/');
}
