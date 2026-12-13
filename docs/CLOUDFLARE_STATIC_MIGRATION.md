# Cloudflare static deployment

The React dashboard runs as a static Cloudflare Pages site. GitHub Actions
precomputes the dashboard JSON snapshots from the repository's data artifacts,
commits them under `frontend/public/data/`, and Cloudflare Pages builds and
deploys the frontend after those commits reach `main`.

## One-time Cloudflare setup

1. Connect the `gmalbert/college-football-predictions` GitHub repository in
   Cloudflare Pages and name the project `tailgate-edge`.
2. Set the production branch to `main`.
3. Set the root directory to `frontend`, build command to
   `npm ci && test -s public/data/snapshots/manifest.json && npm run build`,
   and build output directory to `dist`.
4. Add the Pages environment variable `VITE_STATIC_DATA_ONLY=true` for
   production and preview builds.
5. Add the production custom domain after the first successful deployment.

The manifest check prevents Cloudflare from publishing a frontend before the
first complete catalog is committed. The weekly pipeline creates the full
catalog; the market snapshot workflow refreshes the live market pages while
retaining the historical catalogs. Cloudflare's Git integration deploys each
snapshot commit without exposing any source API key to the browser.

`CFBD_API_KEY` remains a GitHub Actions secret because the Win Probability
snapshots are compiled from CFBD responses. The existing Render blueprint and
FastAPI application remain available for local development during the
migration. Keep the Render service until the Cloudflare site has been checked
across the dashboard routes and interactive selectors.

## Pipeline guards

- Both data workflows run `scripts/verify_static_site.py` between the export
  and the commit step. It fails the job when any manifest URL does not
  resolve on disk, a page snapshot's bytes/SHA-256 drift from the manifest
  (normalized for the exporter's trailing newline and Windows CRLF
  checkouts), or the static logo is missing — so a broken catalog cannot
  reach the Pages build.
- Commits that change `frontend/public/data/` (weekly and market pipelines)
  intentionally trigger the Git-connected Pages build — the data **is** the
  site's payload. The closing-quote archive commits touch only
  `data_files/raw/` evidence, so they carry `[CI Skip]` and Cloudflare
  skips the identical-bundle rebuild.
- `frontend/public/_redirects` provides the SPA fallback so bookmarked
  routes such as `/Value_Bets` resolve on direct visits (the app uses
  BrowserRouter), and `frontend/public/_headers` caches hashed `/assets/*`
  immutably while keeping the manifest revalidating on every visit.
- Win Probability serves three tiers: **captured CFBD charts**
  (`win-probability/cfbd/<season>/<game_id>.json`) are the authoritative
  provider curves, captured once and committed — serving them costs no
  quota, the full-scope cleanup never prunes them, and the catalog prefers
  them whenever present. In-house research charts (regenerated from cached
  play-by-play when it exists locally — the pipeline runners do not carry
  the plays cache) fill in where no capture exists, and every other game
  renders the explicit unavailable state. Extending the captured archive is
  additive: drop more captured files into the same layout.
- The static-mode sidebar renders a "Data snapshot · <UTC time>" stamp from
  the manifest's `generated_at`, so a stalled pipeline is visible on every
  page.
- `.nvmrc` and the `engines` field pin Node 22 (matching the pipeline's
  container), and `npm run build:static` produces the static bundle locally
  via Vite's `--mode static`.

