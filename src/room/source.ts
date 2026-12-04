/**
 * Where the room comes from.
 *
 * In dev this is the YAML under room/ (files.ts), parsed, validated and built in
 * the browser, so editing a file hot-reloads the room with diagnostics.
 *
 * In a production build vite.config.ts replaces this module with one that holds
 * the definition already validated at build time as JSON (scripts/room-data.ts),
 * so zod, yaml and the YAML text stay out of the bundle. Both export the same API.
 */
import { loadRoom, type LoadResult } from './loader';
import { ROOM_ENTRY, roomFiles } from './files';

/** Builds the room (and lists what is wrong with its definition). */
export function load(): LoadResult {
  return loadRoom(ROOM_ENTRY, roomFiles);
}
