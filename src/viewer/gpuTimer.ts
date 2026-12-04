/**
 * GPU time per drawn frame, for the `?stats` readout, via
 * EXT_disjoint_timer_query_webgl2 (Chrome and Edge expose it; Safari doesn't,
 * Firefox only behind a pref). Queries are read a few frames later, when the
 * GPU has finished; samples spanning a disjoint (GPU reset, power state change)
 * are dropped. Costs nothing unless the stats overlay is visible.
 *
 * Treat the numbers as relative: compare views or settings on the same machine
 * (e.g. `?hide=reflector` for the mirror's share). Some drivers report time the
 * frame spent queued as well.
 */
interface TimerExt {
  TIME_ELAPSED_EXT: number;
  GPU_DISJOINT_EXT: number;
}

export class GpuTimer {
  private ext: TimerExt | null;
  private pending: WebGLQuery[] = [];
  private active: WebGLQuery | null = null;
  /** Smoothed GPU milliseconds per drawn frame, or null before the first sample. */
  ms: number | null = null;

  constructor(private gl: WebGL2RenderingContext) {
    this.ext = gl.getExtension('EXT_disjoint_timer_query_webgl2') as TimerExt | null;
  }

  get supported() {
    return this.ext !== null;
  }

  begin() {
    if (!this.ext || this.active || this.pending.length > 8) return;
    const q = this.gl.createQuery();
    if (!q) return;
    this.gl.beginQuery(this.ext.TIME_ELAPSED_EXT, q);
    this.active = q;
  }

  end() {
    if (!this.ext || !this.active) return;
    this.gl.endQuery(this.ext.TIME_ELAPSED_EXT);
    this.pending.push(this.active);
    this.active = null;
  }

  /** Collects finished queries; call once per animation frame. */
  poll() {
    if (!this.ext || this.pending.length === 0) return;
    const gl = this.gl;
    const disjoint = gl.getParameter(this.ext.GPU_DISJOINT_EXT) as boolean;
    while (this.pending.length > 0) {
      const q = this.pending[0];
      if (!disjoint && !gl.getQueryParameter(q, gl.QUERY_RESULT_AVAILABLE)) break;
      this.pending.shift();
      if (!disjoint) {
        const ms = (gl.getQueryParameter(q, gl.QUERY_RESULT) as number) / 1e6;
        this.ms = this.ms === null ? ms : this.ms + (ms - this.ms) * 0.1;
      }
      gl.deleteQuery(q);
    }
  }
}
