/**
 * On-screen stick for walking on touch screens (bottom left). Reports the
 * stick as x right, y down/back, each -1..1.
 */
export function addTouchStick(onMove: (x: number, y: number) => void): HTMLElement {
  const base = document.createElement('div');
  base.className = 'stick';
  base.setAttribute('aria-hidden', 'true');
  const knob = document.createElement('div');
  knob.className = 'stick-knob';
  base.append(knob);
  document.body.append(base);

  const R = 44; // px of travel
  let id = -1, cx = 0, cy = 0;
  const move = (e: PointerEvent) => {
    let dx = e.clientX - cx, dy = e.clientY - cy;
    const l = Math.hypot(dx, dy);
    if (l > R) {
      dx *= R / l;
      dy *= R / l;
    }
    knob.style.transform = `translate(${dx}px, ${dy}px)`;
    onMove(dx / R, dy / R);
  };
  base.addEventListener('pointerdown', (e) => {
    e.preventDefault();
    e.stopPropagation();
    id = e.pointerId;
    base.setPointerCapture(id);
    const r = base.getBoundingClientRect();
    cx = r.left + r.width / 2;
    cy = r.top + r.height / 2;
    base.classList.add('active');
    move(e);
  });
  base.addEventListener('pointermove', (e) => {
    if (e.pointerId === id) move(e);
  });
  const end = (e: PointerEvent) => {
    if (e.pointerId !== id) return;
    id = -1;
    knob.style.transform = '';
    base.classList.remove('active');
    onMove(0, 0);
  };
  base.addEventListener('pointerup', end);
  base.addEventListener('pointercancel', end);
  return base;
}
