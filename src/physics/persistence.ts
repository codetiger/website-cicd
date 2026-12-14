export const PHYSICS_SAVE_KEY = 'voxelroom:physics:v1';

export interface SavedPhysicsState {
  rest: string;
  loose: Record<string, number[][]>;
  arms: Record<string, number[][]>;
}

const isFiniteTuple = (v: unknown, len: number): v is number[] =>
  Array.isArray(v) && v.length === len && v.every((n) => typeof n === 'number' && Number.isFinite(n));

export function savePhysicsState(data: SavedPhysicsState) {
  try {
    localStorage.setItem(PHYSICS_SAVE_KEY, JSON.stringify(data));
  } catch {
    /* storage full or blocked: positions just aren't remembered */
  }
}

export function clearPhysicsState() {
  try {
    localStorage.removeItem(PHYSICS_SAVE_KEY);
  } catch {
    /* private mode */
  }
}

export function loadPhysicsState(restKey: string): SavedPhysicsState | null {
  let raw: unknown = null;
  try {
    raw = JSON.parse(localStorage.getItem(PHYSICS_SAVE_KEY) ?? 'null');
  } catch {
    return null;
  }
  if (!raw || typeof raw !== 'object') return null;
  const data = raw as Partial<SavedPhysicsState>;
  if (data.rest !== restKey) return null;
  const loose: Record<string, number[][]> = {};
  if (data.loose && typeof data.loose === 'object') {
    for (const [k, list] of Object.entries(data.loose)) {
      if (Array.isArray(list) && list.every((t) => isFiniteTuple(t, 7))) loose[k] = list;
    }
  }
  const arms: Record<string, number[][]> = {};
  if (data.arms && typeof data.arms === 'object') {
    for (const [k, list] of Object.entries(data.arms)) {
      if (Array.isArray(list) && list.every((t) => isFiniteTuple(t, 5))) arms[k] = list;
    }
  }
  return { rest: restKey, loose, arms };
}
