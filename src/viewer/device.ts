/**
 * What kind of device the page is on, decided once at load.
 *
 * A phone or tablet is told by its main pointer being a finger, or by its user agent:
 * a desktop browser's device emulation (Safari's Responsive Design Mode in particular)
 * changes the size and the user agent but still reports a fine pointer and no touch
 * points, which left the page in desktop mode (the WASD HUD and no walk stick).
 * iPadOS Safari calls itself "Macintosh" but has touch points.
 */
const ua = navigator.userAgent;
export const HANDHELD =
  matchMedia('(pointer: coarse)').matches ||
  /iPhone|iPad|iPod|Android|Mobile/i.test(ua) ||
  (/Macintosh/.test(ua) && navigator.maxTouchPoints > 1);

/** Can be touched at all (a touchscreen laptop too): gets the walk stick. */
export const TOUCH = HANDHELD || navigator.maxTouchPoints > 0;
