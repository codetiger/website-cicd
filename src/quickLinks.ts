/** Attach the plain link menu before the 3D room bundle starts. */
const toggle = document.getElementById('quick-toggle')!;
const body = document.getElementById('quick-body')!;
const menu = document.getElementById('quick')!;

export function setQuickOpen(open: boolean) {
  if (open && document.pointerLockElement) document.exitPointerLock();
  body.hidden = !open;
  toggle.setAttribute('aria-expanded', String(open));
  if (open) body.querySelector<HTMLElement>('a')?.focus({ preventScroll: true });
}

toggle.onclick = () => setQuickOpen(toggle.getAttribute('aria-expanded') !== 'true');

// Keep the menu easy to dismiss without hiding the only navigation in fallback mode.
document.addEventListener('pointerdown', (event) => {
  if (!body.hidden && !document.body.classList.contains('no-room') && !menu.contains(event.target as Node)) setQuickOpen(false);
});
document.addEventListener('keydown', (event) => {
  if (event.key !== 'Escape' || body.hidden || document.body.classList.contains('no-room')) return;
  setQuickOpen(false);
  toggle.focus();
});

/** Show the links if WebGL or the room bundle cannot start. */
export function showNoRoom(err: unknown) {
  console.error('[room] the room could not start:', err);
  document.body.classList.add('no-room');
  document.getElementById('quick-fail')!.hidden = false;
  setQuickOpen(true);
}
