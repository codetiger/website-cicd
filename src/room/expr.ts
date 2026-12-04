/**
 * Tiny, safe arithmetic expression evaluator for schema values.
 *
 *   "$deskH - 0.02"   "max($w, 0.4) / 2"   "-$d/2 + 0.05"
 *
 * Supports + - * / %, parentheses, unary minus, variables ($name or name),
 * constants (pi) and a few functions. No property access, no eval().
 */
import type { Num } from './schema';

export type Scope = Readonly<Record<string, number>>;

const FUNCS: Record<string, (...a: number[]) => number> = {
  min: Math.min,
  max: Math.max,
  abs: Math.abs,
  floor: Math.floor,
  ceil: Math.ceil,
  round: Math.round,
  sqrt: Math.sqrt,
  sin: (d) => Math.sin((d * Math.PI) / 180),
  cos: (d) => Math.cos((d * Math.PI) / 180),
};
const CONSTS: Record<string, number> = { pi: Math.PI };

type Tok = { t: 'num'; v: number; unit?: boolean } | { t: 'id'; v: string } | { t: 'op'; v: string };

/** Length units, converted to metres. A bare number is already metres (or degrees). */
const UNITS: Record<string, number> = { ft: 0.3048, in: 0.0254, cm: 0.01, mm: 0.001, m: 1 };

function tokenize(src: string): Tok[] {
  const out: Tok[] = [];
  const re = /\s*(?:(\d+\.?\d*(?:e[+-]?\d+)?|\.\d+(?:e[+-]?\d+)?)(?:\s*(ft|in|cm|mm|m)\b)?|(\$?[A-Za-z_]\w*)|([-+*/%(),]))/iy;
  let i = 0;
  while (i < src.length) {
    if (/^\s*$/.test(src.slice(i))) break;
    re.lastIndex = i;
    const m = re.exec(src);
    if (!m) throw new Error(`unexpected character "${src.slice(i).trim()[0]}"`);
    if (m[1] !== undefined) {
      const unit = m[2]?.toLowerCase();
      const v = parseFloat(m[1]) * (unit ? UNITS[unit] : 1);
      const prev = out[out.length - 1];
      // "15ft 9in" -> one quantity
      if (unit && prev?.t === 'num' && prev.unit) prev.v += v;
      else out.push({ t: 'num', v, unit: !!unit });
    } else if (m[3] !== undefined) out.push({ t: 'id', v: m[3].replace(/^\$/, '') });
    else out.push({ t: 'op', v: m[4] });
    i = re.lastIndex;
  }
  return out;
}

export function evalExpr(src: string, scope: Scope): number {
  const toks = tokenize(src);
  let p = 0;
  const peek = () => toks[p];
  const isOp = (v: string) => peek()?.t === 'op' && peek()!.v === v;
  const expect = (v: string) => {
    if (!isOp(v)) throw new Error(`expected "${v}"`);
    p++;
  };

  function expr(): number {
    let v = term();
    while (isOp('+') || isOp('-')) {
      const op = toks[p++].v;
      const r = term();
      v = op === '+' ? v + r : v - r;
    }
    return v;
  }
  function term(): number {
    let v = unary();
    while (isOp('*') || isOp('/') || isOp('%')) {
      const op = toks[p++].v;
      const r = unary();
      v = op === '*' ? v * r : op === '/' ? v / r : v % r;
    }
    return v;
  }
  function unary(): number {
    if (isOp('-')) { p++; return -unary(); }
    if (isOp('+')) { p++; return unary(); }
    return primary();
  }
  function primary(): number {
    const tk = toks[p++];
    if (!tk) throw new Error('unexpected end of expression');
    if (tk.t === 'num') return tk.v;
    if (tk.t === 'op' && tk.v === '(') {
      const v = expr();
      expect(')');
      return v;
    }
    if (tk.t === 'id') {
      if (isOp('(')) {
        const fn = FUNCS[tk.v];
        if (!fn) throw new Error(`unknown function "${tk.v}"`);
        p++;
        const args: number[] = [];
        if (!isOp(')')) {
          args.push(expr());
          while (isOp(',')) { p++; args.push(expr()); }
        }
        expect(')');
        return fn(...args);
      }
      if (Object.prototype.hasOwnProperty.call(scope, tk.v)) return scope[tk.v];
      if (tk.v in CONSTS) return CONSTS[tk.v];
      throw new Error(`unknown variable "$${tk.v}"`);
    }
    throw new Error(`unexpected "${tk.v}"`);
  }

  const v = expr();
  if (p < toks.length) throw new Error(`unexpected "${(toks[p] as { v: unknown }).v}"`);
  if (!Number.isFinite(v)) throw new Error('result is not a finite number');
  return v;
}

export function num(v: Num, scope: Scope): number {
  if (typeof v === 'number') return v;
  try {
    return evalExpr(v, scope);
  } catch (e) {
    throw new Error(`in expression "${v}": ${(e as Error).message}`);
  }
}
