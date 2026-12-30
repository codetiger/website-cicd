# website-cicd

codetiger's website. The home page is a first-person 3D walk through my room (three.js); the
blog, projects and résumé are on its monitors and desk. The other pages live in their own repos
as submodules under `projects/` and are built into one `dist/` deployed to Cloudflare Pages.

```sh
git submodule update --init --recursive
npm install
npm run dev                          # the room, with live reload of room/**/*.yaml
./scripts/build.sh                   # the whole site -> dist/ (needs rust + wasm-pack + zola)
python3 -m http.server 8000 -d dist
```

| URL | Source |
| --- | --- |
| `/` | the room: `index.html`, `src/`, `room/` |
| `/projects/`, `/design-system/` | `public/` |
| `/blog/` `/avarta/` `/resume/` `/tamil/` `/earth/` `/gametiger/` | `projects/*` submodules |

A push to `main` deploys. To publish a sub-project change, bump its submodule pointer here and
push. The room's YAML format is in [`room/README.md`](room/README.md).

Controls: click to look, WASD or arrows to walk, click a switchboard, drawer or curtain to use
it, drag the chair, ball or a monitor. R resets everything.
