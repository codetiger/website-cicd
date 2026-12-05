/**
 * Quality levels while the camera moves. On desktops there is only one: MSAA is fixed at
 * MSAA_SAMPLES and the resolution never changes (a lower pixel ratio blurred the
 * whole view while moving). Phones and tablets get reduced levels (scaleLevels).
 * The room is fill-bound (cost scales with pixels; per-pixel lighting is most of it).
 * On an M2 Pro in Safari at 2880×1497 it moves at ~55 fps (~61 at pixel ratio 1.4;
 * ~33 before the light skips in roomShaders.ts and postprocess.ts). Render on demand means still views
 * are always drawn at full quality: once the camera has been still for SETTLE_MS
 * the full level comes back with one redraw.
 *
 * - Decisions use the median frame interval over WINDOW camera-moving frames, so
 *   one-off hitches (shader compiles, GC, physics loading) don't count.
 * - A step that doesn't cut the median by at least 10% is undone and becomes the
 *   floor: the frame is CPU-bound or vsync-bound and a lower level only costs quality.
 * - The level reached is remembered for the next move (until the window is resized),
 *   so later moves start at the right level.
 * - Only camera motion counts: an animation alone (a spinning fan) keeps full quality.
 */
export interface ScaleLevel {
  pixelRatio: number;
  samples: number;
}

/**
 * MSAA samples, never more. Measured on an M2 Pro (Chrome, 2880×1361): no MSAA
 * 20.6 ms a frame, 2× 21.3 ms, 4× 24.4 ms. 2× is close to free, 4× costs ~13%.
 */
export const MSAA_SAMPLES = 2;

/**
 * Full quality first, then the reduced levels. Desktops have none. Phones and tablets
 * (`handheld`) have a GPU many times slower driving a 2-3× screen, so they may drop
 * MSAA and then go to pixel ratio 1 while moving; the steps below keep only what helps.
 */
export function scaleLevels(base: number, handheld = false): ScaleLevel[] {
  const levels = [{ pixelRatio: base, samples: MSAA_SAMPLES }];
  if (!handheld) return levels;
  levels.push({ pixelRatio: base, samples: 0 });
  if (base > 1) levels.push({ pixelRatio: 1, samples: 0 });
  return levels;
}

/** Median frame interval above this (below ~50 fps) steps down a level. */
const SLOW_MS = 20;
/** Frame intervals per decision. */
const WINDOW = 8;
/** A step down must bring the median interval below this fraction of the previous one. */
const MIN_GAIN = 0.9;
/** Camera still this long (ms): back to full quality. */
export const SETTLE_MS = 200;
/** Intervals longer than this are gaps (tab hidden, paused), not frame times. */
const GAP_MS = 100;

export class AdaptiveScale {
  levels: ScaleLevel[] = [];
  /** Level in effect on the renderer. */
  applied = 0;
  /** Level to use while the camera moves. */
  motionLevel = 0;
  enabled = true;
  private floor = 0;
  private intervals: number[] = [];
  /** Median at the level above, while judging a step down; 0 otherwise. */
  private prevMedian = 0;
  private skip = 0;
  private lastMovingDrawAt = -Infinity;
  private lastMoveAt = -Infinity;
  private viewKey = '';

  constructor(base: number, handheld = false) {
    this.levels = scaleLevels(base, handheld);
  }

  /** Starts over when the view's size changes (a different number of pixels). */
  setViewSize(w: number, h: number) {
    const key = `${w}x${h}`;
    if (key === this.viewKey) return;
    this.viewKey = key;
    this.motionLevel = 0;
    this.floor = this.levels.length - 1;
    this.restartWindow();
  }

  /** The level this frame should be drawn at. */
  levelFor(now: number, moved: boolean): number {
    if (moved) this.lastMoveAt = now;
    if (!this.enabled) return 0;
    if (moved) return this.motionLevel;
    return now - this.lastMoveAt >= SETTLE_MS ? 0 : this.applied;
  }

  /** Records a frame drawn while the camera moved. */
  recordMovingFrame(now: number) {
    const dt = now - this.lastMovingDrawAt;
    this.lastMovingDrawAt = now;
    if (!this.enabled || dt > GAP_MS) return;
    // the first frames at a new level include its render-target reallocation
    if (this.skip > 0) {
      this.skip--;
      return;
    }
    this.intervals.push(dt);
    if (this.intervals.length < WINDOW) return;
    const median = [...this.intervals].sort((a, b) => a - b)[WINDOW >> 1];
    this.intervals.shift();

    if (this.prevMedian > 0) {
      if (median > this.prevMedian * MIN_GAIN) {
        // fewer pixels didn't help: go back up and stay there
        this.motionLevel--;
        this.floor = this.motionLevel;
        this.restartWindow();
        return;
      }
      this.prevMedian = 0;
    }
    if (median > SLOW_MS && this.motionLevel < this.floor) {
      this.motionLevel++;
      this.restartWindow();
      this.prevMedian = median;
    }
  }

  private restartWindow() {
    this.intervals.length = 0;
    this.prevMedian = 0;
    this.skip = 2;
  }
}
