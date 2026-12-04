/**
 * Constants shared by the schema and the builder. Kept apart from schema.ts so
 * runtime code can use them without pulling zod into the production bundle
 * (vite.config.ts fails the build if zod or yaml reach the client bundle).
 */
export type FaceName = 'right' | 'left' | 'top' | 'bottom' | 'front' | 'back';
/** BoxGeometry material-group order. */
export const BOX_FACES: FaceName[] = ['right', 'left', 'top', 'bottom', 'front', 'back'];
