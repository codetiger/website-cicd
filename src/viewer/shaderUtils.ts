/** Replaces `from` (which must occur exactly once) in a GLSL shader string. */
export function replaceOnce(src: string, from: string, to: string, context = 'shader patch'): string {
  const at = src.indexOf(from);
  if (at < 0 || src.indexOf(from, at + 1) >= 0) {
    throw new Error(`[room] ${context}: expected one "${from.slice(0, 60)}"`);
  }
  return src.slice(0, at) + to + src.slice(at + from.length);
}
