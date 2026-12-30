# CLAUDE.md

Guidance for Claude Code in this repository.

## What this repo is

codetiger's website, deployed as one `dist/` to **Cloudflare Pages**. The repo root is the
home page, **a first-person 3D walk through my room** (Vite + three.js + TypeScript, no
framework). The other pages are independent repos pulled in as **git submodules** under
`projects/`. `scripts/build.sh` builds each one with its own toolchain and copies it under
its own path. A change to a sub-project's behaviour belongs in that repo (each has its own
`CLAUDE.md`); here we only bump the submodule pointer.

```
index.html, src/, vite.config.ts    the room app
room/                               the room in YAML (room.yaml + components/), format in room/README.md
public/                             copied into dist/ by Vite:
  projects/                           /projects/ (plain static HTML)
  design-system/                      /design-system/ tokens.css + design-system.css, linked by every page
  screens/                            what the monitors and the paper show (blog/projects/résumé images)
  room-bake.bin                       pre-baked lighting
  humans/harishankar.glb              the character (built by human/, committed: CI has no Python)
  humans/harishankar.motions.json     its Mixamo clips as ragdoll joint targets (`npm run motions`)
  _headers                            Cloudflare headers (year-long cache for /assets/*)
  404.html, robots.txt, sitemap.xml   site-wide SEO files (see below)
  og.jpg, favicon.svg, *.png          link-preview image and icons, shared by the other pages
scripts/                            build.sh + minify.mjs (site); *.ts (room tooling, run with tsx)
projects/                           submodules: blog, avarta, resume, tamil, vishwakarma, gametiger
human/                              Python: parametric rigged humans (YAML -> .glb), not in the site build yet
```

## Commands

```sh
npm run dev        # room dev server on :5173; editing room/**/*.yaml hot-rebuilds the scene
npm run check      # validate + build the room in Node; exit 1 on errors
npm run typecheck  # tsc --noEmit (src/ and scripts/)
npm run build      # room only -> dist/ (validates the room in Node, ships it as JSON)
npm run bake       # raytraced lighting -> public/room-bake.bin (~25 s). -- --threads 1 --out f
npm run schema     # regenerate room/*.schema.json after changing src/room/schema.ts
npm run motions    # Mixamo clips in human/clips/ (git-ignored) -> public/humans/buddy.motions.json

./scripts/build.sh                    # whole site -> dist/ (needs rust + wasm-pack + zola); MINIFY=0 skips minify
python3 -m http.server 8000 -d dist   # serve it at the root so /blog/ etc. resolve

git submodule update --init --recursive                 # first checkout
git -C projects/blog pull && git add projects/blog       # bump one sub-project, commit, push -> deploys
```

There is no test suite: `npm run check` and `npm run typecheck` are the checks. Room URL
params: `?view=plan`, `?cam=x,y,z&look=x,y,z`, `?hide=id,id` (forces a live bake), `?time=18:30`,
`?bounds`, `?stats`, `?fullres`, `?still=N` (frames averaged when still; 0 off). The ragdoll character
loads by default (`src/character/character.ts`; `?character=0` hides it, and setting `VITE_CHARACTER=0` at
build time leaves its code and `public/humans/` out of the site; C stands it in front of you). It stands on motors and
puppet strings (`src/character/controller.ts`), playing the Mixamo clips;
`?character=procedural` uses the hand-made poses in `pose.ts`, `?character=limp` none.
Held while standing it is tugged (a soft pull; only the held limb gives) until it is pulled
over or lifted off its feet; knocked down, it gets up by following a get-up clip. It looks
at you when it can see you (eyes, head, spine, then a turn clip), and has a face (the mesh's
ARKit morphs, `face.ts`) and a synthesized Web Audio voice (`voice.ts`, no sound files),
both driven by `personality.ts`. Its clothes are cloth (`garment.ts`): coarse proxies from
the .glb (`human/humangen/drape.py`), bound to the skin, stepped like the curtains and drawn
on the GPU; they sleep when the body does. Click the floor and it walks there, or as near as it can get;
click furniture and it walks to the floor beside it (`walk.ts`: a 10 cm grid of `canStand`
cells searched from where it stands, then the walk clip followed along the path, its last
step landing with both feet down).

`human/` is separate from the npm build: a Python 3.12 venv on the Anny body model (Apache-2.0
code, CC0 MakeHuman assets; never use its non-commercial SMPL converters). See `human/README.md`.

```sh
cd human && python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m humangen build people/example.yaml   # -> out/example.glb + report
.venv/bin/python -m humangen check                       # its tests; `catalog` after bumping anny
.venv/bin/python -m humangen build people/buddy.yaml -o ../public/humans/buddy.glb   # the character
```

## The site

| URL | Source | Build |
| --- | --- | --- |
| `/` | this repo | `vite build`, base `/` (runs first: it empties `dist/`) |
| `/projects/`, `/design-system/` | `public/` | copied by Vite |
| `/blog/` | `projects/blog` | Astro, `base: '/blog'` |
| `/avarta/` | `projects/avarta` | wasm-pack → Vite, base `./` |
| `/resume/` | `projects/resume` (`master`) | Vite, base `/resume/` (game `index.html` + static `resume.html`) |
| `/tamil/` | `projects/tamil` | wasm-pack, flat copy of `web/` (relative paths) |
| `/earth/` | `projects/vishwakarma` | `web/` Vite, base `./` |
| `/gametiger/` | `projects/gametiger` | Zola (`--base-url https://codetiger.in/gametiger`; coexists with `public/gametiger/*.wasm`) |

- Mount paths only work because of each project's base config. Moving a mount means changing
  its base in its own repo.
- `scripts/minify.mjs` minifies every html/css/js in `dist/` except the bundler-built mounts
  (`EXCLUDE_TOPLEVEL`: blog, avarta, resume, earth, assets). Add a new bundler-built mount there.
- `/earth/` never bundles its tiles (~3.2 GB) or labels (~0.4 GB): they stream from R2 via
  `VITE_TILE_BASE` / `VITE_LABELS_BASE`, set from `VISHWAKARMA_TILE_BASE` /
  `VISHWAKARMA_LABELS_BASE` (repo variables in CI; defaults in `build.sh`). `VITE_LABELS_BASE`
  must be set or every label 404s. Pages limits: 20,000 files, 25 MiB per file.
- **Analytics:** `build.sh` runs `scripts/analytics.mjs` on the stitched `dist/`, which adds the
  Google Tag Manager container `GTM_ID` (set in `deploy.yml`) to every page, sub-projects
  included. Never put the tag in a page or a sub-project. Cloudflare Web Analytics is also on,
  injected by Cloudflare itself.
- `public/design-system/` is the one visual source of truth for every page. `build.sh` exports
  `DESIGN_SYSTEM_DIR` so the sub-projects' dev servers can serve it.
- **SEO files in `public/`:** `404.html` must exist, or Pages answers every unknown path
  (`robots.txt`, `favicon.ico` included) with the room and a 200. `sitemap.xml` lists the
  top-level pages: add a new mount there. `robots.txt` points to it and to the blog's own
  `/blog/sitemap-index.xml` (a sitemap may not list another sitemap index). `og.jpg` (1200×630)
  is a hand-captured frame of the room's start view with the UI hidden, so it goes stale like
  `screens/`.
- The room page's `index.html` carries the plain-HTML version of the room's links ("Just the
  links", `#quick`): it is what crawlers and screen readers see, and `quickLinks.ts` opens it in the
  middle when the room can't start (`body.no-room`; `<noscript>` without JavaScript). Keep its
  links in step with the room's `link:` nodes.
- `main.ts` sets up the links and waits for one paint before importing `roomApp.ts`, so the
  loading screen and its links are usable while the room bundle downloads and parses.
- `_headers` caches `/assets/*` for a year: only Vite's hashed files may live there, never add
  `public/assets/`.

## Deploy

`.github/workflows/deploy.yml` runs `build.sh` and `wrangler pages deploy` (project
`codetiger-website`) on push to `main` or a manual run only. Node 24, Rust stable with the
`wasm32-unknown-unknown` target. `.gitmodules` uses SSH URLs: CI loads read-only deploy keys
from `SSH_SUBMODULE_KEYS` (blog, Avarta, resume) and `SSH_SUBMODULE_KEYS_2` (tamil,
vishwakarma), each key's comment being its repo's SSH URL. A new submodule needs a deploy key
added to its repo and its private key appended to one of these secrets. Other secrets:
`CLOUDFLARE_API_TOKEN`, `CLOUDFLARE_ACCOUNT_ID`.

## The room

- **Links:** the left monitor → `/blog/`, the right → `/projects/`, the paper on the desk →
  `/resume/resume`, as `link:` nodes. Clicking one opens a plain-DOM popover
  (`src/interaction/linkPopover.ts`) whose button opens a new tab. `public/screens/*.jpg` are
  captured by hand from the live pages, so they go stale.
- **Phones and tablets** (`HANDHELD` in `src/viewer/device.ts`: a coarse pointer or a mobile
  user agent, so Safari's Responsive Design Mode counts; `body.touch`): no HUD (reset is in the
  bottom bar); a stick (`src/viewer/touchStick.ts`) walks, and a finger is a mouse button:
  dragging from the chair/ball/monitor/curtain moves it, dragging from anything else looks.
  The dot in the middle names what it points at and its label is a button. The switchboard panel is
  flat DOM there (`BoardPanel` `flat`): iOS Safari draws the CSS3D one about a toolbar's
  height from where its hit test expects it. They also get reduced
  quality levels while moving, a 1024 shadow map, and a wider fov in narrow portrait. Hint
  texts say "Click": `touchWords()` turns it into "Tap".
- **Start view:** behind the desk chair, facing the TV unit and monitors (`camera.start` in
  `room/room.yaml`). R and the ↺ button reset everything to how the page opens.
- **Pipeline:** YAML → `src/room/loader.ts` (parse, resolve component files, Zod
  validation) → `src/builder/build.ts` → `src/viewer/viewer.ts`. In dev, `src/room/source.ts`
  loads YAML in the browser. In a build, the `prebuilt-room` plugin in `vite.config.ts` swaps it
  for JSON made by `scripts/room-data.ts`. Runtime code may import only **types** from
  `src/room/schema.ts` and `loader.ts`: a value import pulls zod back in and fails the build.
- **Bake:** anything that changes static geometry, material colours, lights or the bake code
  needs `npm run bake` and the new `public/room-bake.bin` committed (CI never bakes). The file
  holds a hash of its inputs. On a mismatch the viewer logs `pre-baked lighting is for other
  bake inputs` and bakes live (~4.5 s). Bake output must stay byte-identical for any worker
  count: no shared random state. It holds the bounced light (`giAtlas.ts`): multi-bounce
  radiosity in a 256 px atlas (`aRoomGiUv`), one layer for the sky, each light group, and the
  sun at a grid of declinations × hours (blended for today's sun), and a coarse volume
  gathered from the same solution for curved and moving things. Moving things are not in it:
  they neither block nor bounce baked light.
- **Rendering is on demand:** a frame is drawn only when the camera moves, `viewer.onFrame`
  returns true, or `viewer.requestRender()` is called. Anything new that changes the image must
  do one of these (async loads too). Then, while nothing changes, 32 frames (16 on phones) with
  the camera jittered by a sub-pixel and the sun across its disc are averaged (`drawView` in
  `viewer.ts`, the mean in `postprocess.ts`), and after that nothing is drawn: a change that
  doesn't ask for a frame stays unseen until something else does.
- **Doors and drawers:** `interact: { action: door, swing }` (hinged, origin on the hinge line) and
  `{ action: drawer, travel | pull }` (sliding: `travel` back from a modelled pulled-out
  position, `pull` out from a modelled closed one), both in `src/interaction/interactions.ts`.
  Every drawer opens: the desk's, the TV unit's, the dressing table's and the wardrobe's (empty
  boxes; contents go in each drawer's `box`) and the keyboard drawer. The wall
  cupboard's three doors open (the right one hinged on its right, into the W2 curtain: a door in
  a curtain's `cloth.colliders` pushes the cloth); each `bay` in `wallCupboard.yaml` is one
  cupboard (a shelf, two layers) and is where its contents go. The F10 loft's six doors open in pairs
  in front of one open space (`inside` in `loft.yaml`); its leftmost door stops at 33°, against the W1 curtain rail's end. The F9 wardrobe's
  sliding doors are drawers turned along their track: the outer two meet on the back track, the
  middle one slides left. A sliding door pushes the other door on its track along, but an open
  drawer in its way stops it: it bumps and slides back (`slide` in `interactions.ts`). Inside are three areas (`inside/left|centre|right` in `wardrobe.yaml`), each with
  a drawer, plus shelves on the left and hanging rods in the centre and right.
- **Moving things** must be `movable` (or cloth, or `physics:`). They stay out of the static
  merge and the bake. Meshes whose vertices change need `userData.cloth` or
  `userData.dynamicGeometry`. They still shade the room. The loose things (`physics:`: the
  chair's base and seat, the ball, the two pillows on the cot) by a top-down picture of each, taken once at load in four
  height slices with mipmaps (`casterShadows.ts`). Rays to each light are followed through
  them by the occlusion map (below) on the atlas surfaces, only when one has moved; on static
  surfaces off the atlas (the mattress, the cushions) by the room shader, once a pixel, the
  downlights taken as one overhead light, in just the materials drawn there (`ROOM_CASTERS`).
  Doing it a pixel and a light at a time everywhere cost ~11 ms a frame. Each takes away
  half what it covers (`ROOM_CASTER_DARKNESS`); moving receivers don't take them (three
  defines `USE_SKINNING` only in the vertex shader: the fragment learns it from a varying). The ball's picture follows its centre, not its origin (at its
  bottom), so it doesn't swing as the ball rolls; a picture seen upside down (a pillow on its
  back) is read from below. At most `MAX_CASTERS` (5) of them.
  `carry: true` (default for `shape: sphere`) makes a loose thing one you pick up and throw,
  and a click tosses it; otherwise it is pushed along the floor (the chair). The pillows
  (`pillow.yaml`, the `pillow` generator, in the mattress's striped `mattress` material) are
  `shape: hull`: their convex hull, thin at the seam, so they fall flat and can't stand on an
  edge. Held, a pillow hangs from the point you took it by (the ball is held by its centre).
  The rest, by boxes `occluders.ts` fits to them (one per drawer or door; not `animated`
  parts, cables or cloth): `occlusionMap.ts` works out, in the surface atlas's layout, their
  ambient occlusion and soft shadows from each light group, again only when one has moved.
  Both live in one texture array (`uRoomMovingTex`): the room materials are at the
  16-sampler limit. The room
  shader multiplies that into the AO and shadowmasks. A drawer or door counts in proportion
  to how far it is open (`userData.occluderWeight`, set in `interactions.ts`): when it is
  closed, the baked carcass around it already casts that shadow.
- `scripts/*.ts` import from `src/`, so builder code must stay Node-safe.
- **Room files:** each component file starts with `# yaml-language-server:
  $schema=../component.schema.json`, has `component:` matching its listed name, and a `note:`
  with the item's ID (D1, W1, F1…). Inside a component, use its `params`, not room `vars`.
  Reuse the two laminate materials (`#AB9B91`, `#F5F4F0`) instead of adding near-duplicates.
  A material with `rough` ≥ 0.7 and no metal, clearcoat or sheen is matte (`ROOM_MATTE` in
  `roomShaders.ts`): its direct light skips the specular lobe's shape, which is cheaper. Cupboard
  insides and the inner sides of doors and drawer fronts are matte white (`cupboardWhite`, `deskInner`).
- In dev, `window.viewer` and `window.interactions` are exposed for the console. Switch
  state and moved objects persist in localStorage (`voxelroom:electrical:v1`,
  `voxelroom:physics:v1`).
