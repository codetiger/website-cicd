// One worker of the browser's parallel live bake: traces the ranges the bake
// worker (bakeWorker.ts) sends it. See bakeJobs.ts.
import { workerHandler, type WorkerMessage } from './bakeJobs';

const handle = workerHandler((msg, transfer) => (self as unknown as Worker).postMessage(msg, transfer));
self.onmessage = (e: MessageEvent<WorkerMessage>) => handle(e.data);
