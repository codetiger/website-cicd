// Texture worker: runs one pixel job (src/builder/textures/pixels.ts) per message.
import { resultBuffers, runPixelJob, type PixelJob } from './pixels';

self.onmessage = (e: MessageEvent<{ id: number; job: PixelJob }>) => {
  const { id, job } = e.data;
  try {
    const result = runPixelJob(job);
    (self as unknown as Worker).postMessage({ id, result }, resultBuffers(result));
  } catch (err) {
    (self as unknown as Worker).postMessage({ id, error: String(err) });
  }
};
