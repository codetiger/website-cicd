import * as THREE from 'three';
import * as SunCalc from 'suncalc';
import type { EnvironmentDef } from '../../room/schema';

type SunDef = NonNullable<EnvironmentDef['sun']>;

export interface SunState {
  /** Unit vector pointing from the room towards the sun, in room coordinates. */
  dir: THREE.Vector3;
  altitudeDeg: number;
  /** 0 at night, 1 in full daylight. */
  daylight: number;
}

/**
 * Sun direction for a date/time at the configured location.
 * Room axes: +x east, -z north before applying `northOffsetDeg`, which is the
 * compass bearing the room's -z axis actually faces.
 */
export function sunAt(date: Date, sun: SunDef): SunState {
  // suncalc 2.x: degrees; azimuth is a compass bearing (clockwise from north)
  const { azimuth, altitude: altitudeDeg } = SunCalc.getPosition(date, sun.lat, sun.lon);
  const bearing = THREE.MathUtils.degToRad(azimuth - (sun.northOffsetDeg ?? 0));
  const alt = THREE.MathUtils.degToRad(altitudeDeg);
  const cosAlt = Math.cos(alt);
  const dir = new THREE.Vector3(Math.sin(bearing) * cosAlt, Math.sin(alt), -Math.cos(bearing) * cosAlt);
  const daylight = THREE.MathUtils.smoothstep(altitudeDeg, -6, 10);
  return { dir, altitudeDeg, daylight };
}

/** Minutes since local midnight (in the room's UTC offset) -> Date. */
export function dateAtMinutes(minutes: number, sun: SunDef): Date {
  const offsetMs = sun.utcOffset * 3600_000;
  let y: number, m: number, d: number;
  if (sun.date) {
    [y, m, d] = sun.date.split('-').map(Number);
    m -= 1;
  } else {
    const local = new Date(Date.now() + offsetMs);
    [y, m, d] = [local.getUTCFullYear(), local.getUTCMonth(), local.getUTCDate()];
  }
  return new Date(Date.UTC(y, m, d) + minutes * 60_000 - offsetMs);
}

/** Current minutes since midnight in the room's timezone. */
export function nowMinutes(sun: SunDef): number {
  const local = new Date(Date.now() + sun.utcOffset * 3600_000);
  return local.getUTCHours() * 60 + local.getUTCMinutes();
}

export function initialMinutes(sun: SunDef): number {
  if (!sun.time || sun.time === 'now') return nowMinutes(sun);
  const [h, m] = sun.time.split(':').map(Number);
  return h * 60 + m;
}
