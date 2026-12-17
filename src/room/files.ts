/**
 * Every YAML file under room/, keyed by its path inside that folder
 * ("room.yaml", "components/desk.yaml"). Editing any of them hot-reloads this
 * module (through source.ts), and roomApp.ts rebuilds the room. Dev only: production
 * builds ship the room as JSON instead (vite.config.ts).
 */
const raw = import.meta.glob('../../room/**/*.yaml', { query: '?raw', import: 'default', eager: true }) as Record<string, string>;

export const roomFiles: Record<string, string> = Object.fromEntries(
  Object.entries(raw).map(([path, text]) => [path.replace(/^\.\.\/\.\.\/room\//, ''), text]),
);

export const ROOM_ENTRY = 'room.yaml';
