// One worker_threads worker of `npm run bake`: traces the ranges bake-room.ts
// sends it (see src/viewer/lighting/bakeJobs.ts).
import { parentPort } from 'node:worker_threads';
import { workerHandler, type WorkerMessage } from '../src/viewer/lighting/bakeJobs';

const handle = workerHandler((msg, transfer) => parentPort!.postMessage(msg, transfer));
parentPort!.on('message', (msg: WorkerMessage) => handle(msg));
