/**
 * Writes room/room.schema.json and room/component.schema.json from the Zod schema so editors (VS Code + the
 * YAML extension) can autocomplete and validate room.yaml and the component files.
 */
import { writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { z } from 'zod';
import { ComponentFileS, RoomS } from '../src/room/schema';

for (const [file, title, s] of [
  ['room.schema.json', 'Room definition', RoomS],
  ['component.schema.json', 'Component definition', ComponentFileS],
] as const) {
  const out = fileURLToPath(new URL(`../room/${file}`, import.meta.url));
  const schema = z.toJSONSchema(s, { unrepresentable: 'any', io: 'input' });
  writeFileSync(out, JSON.stringify({ title, ...schema }, null, 2) + '\n');
  console.log(`wrote ${out}`);
}
