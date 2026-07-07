# Cosa Nostraa Smart Search — fresh Railway deploy (clean)

## 1) Files to put in the GitHub repo
Provided by this build:
- app.py
- Dockerfile
- gunicorn.conf.py
- requirements.txt
- railway.json
- .dockerignore

Your own data files (same ones already used on Render):
- clip_index.pkl      <- 512-dim visual index (REQUIRED for visual search)
- web_catalog.csv     <- website motif tags + clean photos

That's the whole repo. Do NOT keep a Procfile / mise.toml / runtime.txt / nixpacks
config — they are not needed (we build from the Dockerfile) and only cause the
old errors.

## 2) Create the Railway service
- New Project -> Deploy from GitHub repo -> pick this repo.
- Railway reads railway.json and builds from the Dockerfile (no mise, no Nixpacks).

## 3) Railway service settings
- Settings -> Resources -> RAM: set at least **2 GB** (local CLIP needs ~1.5-2 GB).
- Settings -> Deploy -> **Custom Start Command: leave it EMPTY**.
  (If anything is typed here it overrides the Dockerfile and re-introduces the
   "$PORT is not a valid port number" crash. It must be blank.)

## 4) Variables (Settings -> Variables)
Required:
- LOCAL_CLIP = 1        <- runs CLIP in-process; this is what makes base-data
                           visual search actually work (no external Space).
- INV_URL    = <your published inventory CSV>   (or leave unset to use the default)

Optional:
- CLIP_INDEX_URL = direct link to clip_index.pkl   (only if it's not committed)
- WEB_TAGS_URL   = published CSV of website tags    (only if web_catalog.csv isn't committed)
- COSSA_URL      = published sales CSV              (for the "Sold" numbers)
- GEMINI_KEY     = only for the AI-reference image button

You do NOT need HF_TOKEN or SPACE_ID when LOCAL_CLIP=1.
Railway injects PORT automatically — do not set it yourself.

## 5) Verify
Open:  https://<your-app>.up.railway.app/healthz?test=1
Expect:
  { "ok": true, "local_ml": true, "has_index": true, "index_dim": 512,
    "embed_test": { "ok": true, "dim": 512, "matches_index": true } }

If embed_test.ok is true -> search any motif (lion, skull, om, ganesha) and the
inventory (base-data) SKUs show up instantly.

## Notes
- First boot downloads the CLIP model (~600 MB) once; give it a minute. The app
  pre-warms it in the background so the first search is fast.
- If you truly cannot allocate 2 GB RAM: remove `transformers` from
  requirements.txt, unset LOCAL_CLIP, and set SPACE_ID + HF_TOKEN to fall back to
  the external HF Space (same behaviour as the old Render setup).
