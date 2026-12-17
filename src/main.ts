import './style.css';
import { showNoRoom } from './quickLinks';

// Paint the useful loading screen before parsing and running the room's large bundle.
// Background tabs may pause animation frames, so the timeout also starts the room there.
let started = false;
const startRoom = () => {
  if (started) return;
  started = true;
  void import('./roomApp').catch(showNoRoom);
};
const fallback = window.setTimeout(startRoom, 100);
requestAnimationFrame(() => window.setTimeout(() => {
  window.clearTimeout(fallback);
  startRoom();
}, 0));
