import { readdirSync, readFileSync } from 'node:fs';
import { join, relative } from 'node:path';

/** Reads all room `.yaml` files relative to `roomDir` (same filter as `src/room/files.ts`). */
export function readRoomFiles(roomDir: string): Record<string, string> {
  const files: Record<string, string> = {};
  for (const f of readdirSync(roomDir, { recursive: true }) as string[]) {
    if (/\.yaml$/.test(f)) {
      const rel = relative(roomDir, join(roomDir, f)).split('\\').join('/');
      files[rel] = readFileSync(join(roomDir, f), 'utf8');
    }
  }
  return files;
}
