"""
COSA NOSTRAA — Smart Search (standalone, Render free-tier friendly)
===================================================================
Text + visual catalog search.
  • Text match  : SKU / Taxon / Plating substring — needs NOTHING, always works.
  • Visual match: CLIP. Query "lion" -> lion-themed designs, ranked by confidence.

WHY THIS IS FREE-TIER SAFE
  Render free = 512 MB RAM. torch + CLIP needs ~1.5-2 GB and will OOM.
  So we split the work:
    1) BUILD the image index ONCE, offline (Colab/laptop) -> clip_index.pkl
       (see build_index.py). ~21 MB for 10k SKUs.
    2) At runtime the server only does: query text -> embedding via a FREE
       Hugging Face Inference API call -> numpy dot-product vs the index.
       No torch on Render. Fits comfortably in 512 MB.
  If torch IS installed locally, it auto-uses it (no API needed).

ENV VARS (set in Render -> Environment)
  INV_URL       (required) published-to-web CSV of the inventory sheet
  HF_TOKEN      (required for visual search on free tier) Hugging Face read token
  CLIP_INDEX_URL(optional) direct link to clip_index.pkl (if not committed in repo)
  GEMINI_KEY    (optional) only for high-quality AI reference-image generation
  PORT          (set by Render automatically)
"""

import os, io, re, json, pickle, time, threading, gc
import concurrent.futures
import numpy as np
import requests
import pandas as pd
from flask import Flask, request, jsonify, Response
from PIL import Image

# ───────────────────────── config ──────────────────────────
INV_URL = os.environ.get(
    "INV_URL",
    # default = Cosa Nostraa inventory sheet (published CSV)
    "https://docs.google.com/spreadsheets/d/e/2PACX-1vSFHmWRlOplM6iDI4JYJA6gB8UnAJliu-Nuo3av_f2hThuOItMlhhaTA_qiyAo8tbClJLiwsYrC12I-/pub?gid=1511690188&single=true&output=csv",
)
HF_TOKEN        = os.environ.get("HF_TOKEN", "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").strip()
GEMINI_KEY      = os.environ.get("GEMINI_KEY", "AQ.Ab8RN6JCWBH3yhIze0AZspKwfc9d6ptBDZSrXrIuAHAC3LzS6g").strip()
CLIP_INDEX_FILE = os.environ.get("CLIP_INDEX_FILE", "clip_index.pkl")
CLIP_INDEX_URL  = os.environ.get("CLIP_INDEX_URL", "").strip()
# Same model for BOTH the offline image index and runtime text query (768-dim, aligned).
HF_MODEL        = os.environ.get("HF_MODEL", "sentence-transformers/clip-ViT-L-14")
CATALOG_TTL     = int(os.environ.get("CATALOG_TTL", "900"))   # re-read sheet every 15 min
# Sales sheet (COSSA) — only used to show total Final Qty (units sold) per SKU.
COSSA_URL = os.environ.get(
    "COSSA_URL",
    "https://docs.google.com/spreadsheets/d/e/2PACX-1vSFHmWRlOplM6iDI4JYJA6gB8UnAJliu-Nuo3av_f2hThuOItMlhhaTA_qiyAo8tbClJLiwsYrC12I-/pub?gid=1305194055&single=true&output=csv",
)
SALES_TTL       = int(os.environ.get("SALES_TTL", "1800"))    # re-read sales every 30 min
PORT            = int(os.environ.get("PORT", "5000"))

# ── Local CLIP (recommended on Railway) ──────────────────────────────────────
# Set LOCAL_CLIP=1 to run the CLIP text encoder IN-PROCESS. This removes the
# external HF Space entirely — no cold starts, no hangs, embeddings in ~100ms —
# which is the real fix for "visual/base-data results not showing". It needs
# ~1.5-2 GB RAM (fine on Railway; too much for Render's 512 MB free tier).
# openai/clip-vit-base-patch32 is 512-dim and aligns with the 512-dim index.
_LOCAL_ML = False
if os.environ.get("LOCAL_CLIP", "").strip().lower() in ("1", "true", "yes", "on"):
    try:
        import torch
        from transformers import CLIPModel, CLIPProcessor
        _LOCAL_ML = True
        print("LOCAL_CLIP enabled — CLIP will run in-process (no Space needed).")
    except Exception as e:
        print("LOCAL_CLIP requested but torch/transformers unavailable:", str(e)[:120])
        _LOCAL_ML = False

app = Flask(__name__)

# ───────────────────────── catalog (sheet) ─────────────────────────
_CAT = {"rows": None, "ts": 0}

def find_col(cols, *names):
    low = {re.sub(r"[^a-z0-9]", "", str(c).lower()): c for c in cols}
    for n in names:
        k = re.sub(r"[^a-z0-9]", "", n.lower())
        if k in low:
            return low[k]
    for n in names:                       # loose contains
        k = re.sub(r"[^a-z0-9]", "", n.lower())
        for lk, orig in low.items():
            if k and k in lk:
                return orig
    return None

def _read_csv_url(url, timeout=25, **kw):
    """Fetch a CSV over HTTP with a hard timeout (pd.read_csv on a URL has NONE,
    so a slow Google Sheets response would hang the worker -> 502). Bounded here."""
    r = requests.get(url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    return pd.read_csv(io.StringIO(r.text), **kw)

def load_catalog(force=False):
    if not force and _CAT["rows"] is not None and (time.time() - _CAT["ts"]) < CATALOG_TTL:
        return _CAT["rows"]
    # cache-busted, time-bounded fetch
    url = INV_URL + ("&" if "?" in INV_URL else "?") + "_cb=" + str(int(time.time()))
    try:
        df = _read_csv_url(url, timeout=25, dtype=str, on_bad_lines="skip").fillna("")
    except Exception as e:
        print("catalog load failed (serving cached):", str(e)[:120])
        return _CAT["rows"] or []        # never hang or crash the request
    df.columns = [str(c).strip() for c in df.columns]
    c_sku = find_col(df.columns, "SKU") or df.columns[0]
    c_img = find_col(df.columns, "Image Link", "imagelink", "image", "img", "photo")
    c_tax = find_col(df.columns, "Taxon", "category", "collection")
    c_plt = find_col(df.columns, "Plating", "finish", "metal")
    c_sts = find_col(df.columns, "Status")
    # Inv Stock / Inv WIP — prefer columns that literally contain inv+stock / inv+wip
    c_stk = next((c for c in df.columns if "inv" in c.lower() and "stock" in c.lower()),
                 find_col(df.columns, "Inv Stock", "stock"))
    c_wip = next((c for c in df.columns if "inv" in c.lower() and "wip" in c.lower()),
                 find_col(df.columns, "Inv WIP", "wip"))

    def _num(v):
        try:
            return int(float(str(v).replace(",", "").strip() or 0))
        except Exception:
            return 0

    rows = []
    for r in df.to_dict("records"):
        sku = str(r.get(c_sku, "")).strip()
        if not sku:
            continue
        rows.append({
            "sku": sku,
            "image_url": str(r.get(c_img, "")).strip() if c_img else "",
            "taxon":   str(r.get(c_tax, "")).strip() if c_tax else "",
            "plating": str(r.get(c_plt, "")).strip() if c_plt else "",
            "status":  str(r.get(c_sts, "")).strip() if c_sts else "",
            "inv_stock": _num(r.get(c_stk, 0)) if c_stk else None,
            "inv_wip":   _num(r.get(c_wip, 0)) if c_wip else None,
        })
    del df
    gc.collect()
    _CAT["rows"], _CAT["ts"] = rows, time.time()
    print(f"Catalog loaded: {len(rows)} SKUs")
    return rows

def base_sku(s):
    return re.sub(r"[-_ ]?(set|combo|pc|pcs|\d+)$", "", str(s).strip().lower())

def canon_taxon(name):
    """Merge case/spacing/simple-plural variants into one key.
    'BRooch'/'brooch'/'Brooch' -> 'brooch'; 'Pendant'/'Pendants' -> 'pendant'."""
    s = re.sub(r"\s+", " ", str(name or "").strip()).lower()
    s = re.sub(r"s$", "", s)            # collapse simple plural
    return s

def sku_core(s):
    """Core product code, ignoring plating/variant suffix, for robust joins.
    BH-0678 / BH-0678_(P) / BH-0678-2 / BH-0678__P__  ->  'BH0678'."""
    s = str(s or "").upper().strip()
    m = re.match(r"([A-Z]{2})-?(\d{3,4})", s)
    return (m.group(1) + m.group(2)) if m else re.sub(r"[^A-Z0-9]", "", s)

# ───────────────────────── sales (Final Qty per SKU) ─────────────────────────
_SALES = {"map": None, "ts": 0}

def load_sales(force=False):
    """Read the COSSA sales sheet once, sum Final Qty per SKU -> {SKU_UPPER: total}.
    Fast: detect columns from the header, then read ONLY those 2 columns."""
    if not force and _SALES["map"] is not None and (time.time() - _SALES["ts"]) < SALES_TTL:
        return _SALES["map"]
    out = {}
    try:
        url = COSSA_URL + ("&" if "?" in COSSA_URL else "?") + "_cb=" + str(int(time.time()))
        head = _read_csv_url(url, timeout=20, nrows=0)        # header only
        cols = [str(c).strip() for c in head.columns]
        c_sku = (find_col(cols, "SKU", "item code") or (cols[2] if len(cols) > 2 else cols[0]))
        c_qty = (find_col(cols, "Final Qty", "final quantity", "qty", "quantity")
                 or (cols[5] if len(cols) > 5 else None))
        if c_qty is None:
            raise RuntimeError("Final Qty column not found in sales sheet")
        # read just the 2 needed columns -> far less download/parse/RAM for 59k rows
        df = _read_csv_url(url, timeout=30, usecols=[c_sku, c_qty], dtype=str,
                           on_bad_lines="skip").fillna("")
        df.columns = [str(c).strip() for c in df.columns]
        q = pd.to_numeric(df[c_qty].astype(str).str.replace(",", "", regex=False), errors="coerce").fillna(0)
        g = q.groupby(df[c_sku].astype(str).str.strip().str.upper()).sum()
        out = {str(k): int(v) for k, v in g.items() if str(k)}
        del df, q, g, head
        gc.collect()
        print(f"Sales loaded: Final Qty for {len(out)} SKUs")
    except Exception as e:
        print("sales load failed (Final Qty will be hidden):", e)
    _SALES["map"], _SALES["ts"] = out, time.time()
    return out

# ── website (Shopify) motif tags + clean photos, keyed by core SKU ──
WEB_TAGS_FILE = os.environ.get("WEB_TAGS_FILE",
                               os.path.join(os.path.dirname(os.path.abspath(__file__)), "web_catalog.csv"))
WEB_TAGS_URL  = os.environ.get("WEB_TAGS_URL", "")   # optional published-CSV override
_WEB = {"map": None, "ts": 0}

def load_web_tags(force=False):
    """Return {core_sku: {'tags':[...], 'image': clean_url}} from web_catalog.csv."""
    if not force and _WEB["map"] is not None:
        return _WEB["map"]
    out = {}
    try:
        df = None
        if WEB_TAGS_URL:
            df = _read_csv_url(WEB_TAGS_URL, timeout=20, dtype=str).fillna("")
        elif os.path.exists(WEB_TAGS_FILE):
            df = pd.read_csv(WEB_TAGS_FILE, dtype=str).fillna("")
        if df is not None:
            df.columns = [str(c).strip().lower() for c in df.columns]
            for r in df.to_dict("records"):
                sku = str(r.get("sku", "")).strip()
                if not sku:
                    continue
                tags = [t.strip().lower() for t in str(r.get("motif_tags", "")).split(",") if t.strip()]
                img  = str(r.get("image_url", "")).strip()
                ttl  = str(r.get("title", "")).strip()
                key  = sku_core(sku)
                if key not in out:
                    out[key] = {"tags": tags, "image": img, "title": ttl}
                else:
                    for t in tags:
                        if t not in out[key]["tags"]:
                            out[key]["tags"].append(t)
                    if not out[key]["image"] and img:
                        out[key]["image"] = img
                    if not out[key].get("title") and ttl:
                        out[key]["title"] = ttl
            print(f"Web tags loaded: {len(out)} product codes")
            del df
            gc.collect()
    except Exception as e:
        print("web tags load failed:", str(e)[:120])
    _WEB["map"] = out
    return out

# ───────────────────────── CLIP index ─────────────────────────
_IDX = {"data": None}

def _maybe_download_index():
    if os.path.exists(CLIP_INDEX_FILE) or not CLIP_INDEX_URL:
        return
    try:
        print("Downloading clip_index.pkl …")
        r = requests.get(CLIP_INDEX_URL, timeout=120)
        if r.ok and len(r.content) > 1000:
            with open(CLIP_INDEX_FILE, "wb") as f:
                f.write(r.content)
            print(f"clip_index.pkl downloaded ({len(r.content)/1e6:.1f} MB)")
    except Exception as e:
        print("index download failed:", e)

def load_index():
    if _IDX["data"] is not None:
        return _IDX["data"]
    _maybe_download_index()
    if not os.path.exists(CLIP_INDEX_FILE):
        return None
    try:
        with open(CLIP_INDEX_FILE, "rb") as f:
            raw = pickle.load(f)
        emb = np.asarray(raw["embeddings"], dtype=np.float32)
        # ensure L2-normalized (so dot = cosine)
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        emb = emb / norms
        _IDX["data"] = {"skus": [str(s) for s in raw["skus"]], "embeddings": emb}
        print(f"Index loaded: {len(_IDX['data']['skus'])} SKUs, dim={emb.shape[1]}")
    except Exception as e:
        print("index load failed:", e)
        _IDX["data"] = None
    return _IDX["data"]

# ───────────────────────── query text embedding ─────────────────────────
_LOCAL = {"model": None, "proc": None}

def _local_text_embed(text):
    if _LOCAL["model"] is None:
        _LOCAL["model"] = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").eval()
        _LOCAL["proc"]  = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    inp = _LOCAL["proc"](text=[text], return_tensors="pt", padding=True, truncation=True)
    with torch.no_grad():
        f = _LOCAL["model"].get_text_features(**inp)
    f = f / f.norm(dim=-1, keepdim=True)
    return f[0].cpu().numpy().astype(np.float32)

def _hf_text_embed(text):
    """Free Hugging Face Inference API — returns a 512-dim CLIP text embedding."""
    if not HF_TOKEN:
        raise RuntimeError("HF_TOKEN not set — needed for visual search on free tier.")
    endpoints = [
        f"https://router.huggingface.co/hf-inference/models/{HF_MODEL}/pipeline/feature-extraction",
        f"https://api-inference.huggingface.co/pipeline/feature-extraction/{HF_MODEL}",
        f"https://api-inference.huggingface.co/models/{HF_MODEL}",
    ]
    headers = {"Authorization": f"Bearer {HF_TOKEN}", "Content-Type": "application/json"}
    body = {"inputs": text, "options": {"wait_for_model": True}}
    last = ""
    for ep in endpoints:
        try:
            r = requests.post(ep, headers=headers, json=body, timeout=45)
            if not r.ok:
                last = f"HTTP {r.status_code}: {r.text[:120]}"
                continue
            v = np.asarray(r.json(), dtype=np.float32)
            if v.ndim == 2:        # token-level -> mean pool
                v = v.mean(axis=0)
            v = v.reshape(-1)
            n = np.linalg.norm(v)
            if n == 0 or v.size < 64:
                last = f"bad vector size {v.size}"
                continue
            return (v / n).astype(np.float32)
        except Exception as e:
            last = f"{type(e).__name__}: {str(e)[:80]}"
            continue
    raise RuntimeError("HF text embed failed — " + last)

def _space_host():
    sub = re.sub(r"[^a-z0-9-]", "-", SPACE_ID.strip().lower())
    return f"https://{sub}.hf.space"

def _space_rest_embed(text, budget=20):
    """Call the Gradio Space over plain HTTP with HARD requests timeouts and an
    overall time budget, so it can NEVER hang a worker (the gradio_client path
    could, which is what timed out /healthz and stalled visual search).
    Tries the Gradio 4/5 two-step 'call' API and the Gradio 3 synchronous
    endpoints, returning the first valid embedding."""
    base = _space_host()
    headers = {"Content-Type": "application/json"}
    if HF_TOKEN:
        headers["Authorization"] = "Bearer " + HF_TOKEN
    start = time.time()
    def left():
        return max(1.0, budget - (time.time() - start))
    def _vec(out):
        v = np.asarray(json.loads(out) if isinstance(out, str) else out,
                       dtype=np.float32).reshape(-1)
        n = np.linalg.norm(v)
        if n and v.size >= 64:
            return (v / n).astype(np.float32)
        return None
    last = ""
    # Gradio 4/5: POST -> event_id, then GET the SSE stream
    for call_path in ("/gradio_api/call/predict", "/call/predict"):
        if time.time() - start > budget:
            break
        try:
            r = requests.post(base + call_path, json={"data": [text]},
                              headers=headers, timeout=(6, min(12, left())))
            if r.status_code != 200:
                last = f"POST {r.status_code} {call_path}"; continue
            eid = (r.json() or {}).get("event_id")
            if not eid:
                last = "no event_id " + call_path; continue
            r2 = requests.get(f"{base}{call_path}/{eid}", headers=headers,
                              timeout=(6, min(25, left())), stream=True)
            for raw in r2.iter_lines(decode_unicode=True):
                if not raw or not raw.startswith("data:"):
                    continue
                payload = raw[5:].strip()
                if payload in ("", "null"):
                    continue
                try:
                    data = json.loads(payload)
                except Exception:
                    continue
                out = data[0] if isinstance(data, list) and data else data
                v = _vec(out)
                if v is not None:
                    return v
            last = "no vector in stream " + call_path
        except Exception as e:
            last = f"{type(e).__name__}:{str(e)[:60]}"
            continue
    # Gradio 3 (and some 4): synchronous predict endpoints
    for path in ("/api/predict", "/run/predict"):
        if time.time() - start > budget:
            break
        for body in ({"data": [text]}, {"data": [text], "fn_index": 0}):
            try:
                r = requests.post(base + path, json=body, headers=headers,
                                  timeout=(6, min(20, left())))
                if r.status_code != 200:
                    last = f"POST {r.status_code} {path}"; continue
                j = r.json()
                out = (j.get("data") or [None])[0] if isinstance(j, dict) else None
                v = _vec(out)
                if v is not None:
                    return v
            except Exception as e:
                last = f"{type(e).__name__}:{str(e)[:60]}"
                continue
    raise RuntimeError("space rest: " + (last or "no valid response"))

# kept for reference / diagnostics; NOT on the hot path (can hang)
def _space_http_embed(text):
    return _space_rest_embed(text, budget=30)

def _space_text_embed(text):
    """Reliable free path: a tiny HF Space (see hf_space/app.py) running CLIP.
    Set SPACE_ID env (e.g. 'mycn2026/osa-clip'). Needs gradio_client (in requirements)."""
    from gradio_client import Client
    try:
        cli = Client(SPACE_ID, token=(HF_TOKEN or None))   # gradio_client 2.x uses 'token'
    except TypeError:
        cli = Client(SPACE_ID)                              # older signature / public space
    try:
        out = cli.predict(text, api_name="/predict")
    except Exception:
        out = cli.predict(text)                            # single-endpoint fallback
    v = np.asarray(json.loads(out) if isinstance(out, str) else out, dtype=np.float32).reshape(-1)
    n = np.linalg.norm(v)
    if n == 0 or v.size < 64:
        raise RuntimeError(f"space bad vector {v.size}")
    return (v / n).astype(np.float32)

SPACE_ID = os.environ.get("SPACE_ID", "").strip()

# Cache the gradio client (re-creating it per call re-fetches config = slow).
_SPACE_CLIENT = {"c": None}

def _get_space_client():
    if _SPACE_CLIENT["c"] is None:
        from gradio_client import Client
        try:
            _SPACE_CLIENT["c"] = Client(SPACE_ID, token=(HF_TOKEN or None))
        except TypeError:
            _SPACE_CLIENT["c"] = Client(SPACE_ID)
    return _SPACE_CLIENT["c"]

def _space_client_embed(text):
    """Robust path: official gradio_client auto-discovers the endpoint across
    gradio versions (fixes the 405 from hand-built REST paths)."""
    cli = _get_space_client()
    try:
        out = cli.predict(text, api_name="/predict")
    except Exception:
        try:
            out = cli.predict(text)                       # single-endpoint fallback
        except Exception:
            _SPACE_CLIENT["c"] = None                     # reset stale client, retry once
            out = _get_space_client().predict(text, api_name="/predict")
    v = np.asarray(json.loads(out) if isinstance(out, str) else out, dtype=np.float32).reshape(-1)
    n = np.linalg.norm(v)
    if n == 0 or v.size < 64:
        raise RuntimeError(f"space bad vector {v.size}")
    return (v / n).astype(np.float32)

# Bounded so a cold/slow Space can never push the request past gunicorn's timeout.
# Enough workers that the keepalive, per-query background computes, and the
# /healthz diagnostic never starve each other. With only 2, a couple of slow
# gradio calls held both slots and every other embed failed with an EMPTY
# TimeoutError ("space: | hf:") — which looked like the Space was broken when it
# was really just pool contention.
_EMBED_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=8)

def _space_embed_bounded(text, timeout=25):
    # requests-based, hard-timeouted, self-bounded -> cannot hang a worker and
    # doesn't depend on the thread pool at all.
    return _space_rest_embed(text, budget=min(timeout, 25))

def _hf_client_embed(text):
    """Hugging Face InferenceClient — uses HF's CURRENT maintained routing
    (router.huggingface.co), so it survives the old api-inference host going away."""
    from huggingface_hub import InferenceClient
    client = InferenceClient(token=HF_TOKEN or None)
    out = client.feature_extraction(text, model=HF_MODEL)
    arr = np.asarray(out, dtype=np.float32)
    if arr.ndim == 2:            # token-level -> mean pool
        arr = arr.mean(axis=0)
    arr = arr.reshape(-1)
    n = np.linalg.norm(arr)
    if n == 0 or arr.size < 64:
        raise RuntimeError(f"bad vector size {arr.size}")
    return (arr / n).astype(np.float32)

def _hf_dim_matched_embed(text):
    """Space-independent visual path: call HF's serverless Inference API with a
    CLIP model whose output dim MATCHES the loaded index, so a matmul is valid.
    Index built with ViT-B-32 -> 512-dim; ViT-L-14 -> 768-dim. Picking the right
    model here means visual (base-data) results still show when the Space is asleep."""
    from huggingface_hub import InferenceClient
    idx = load_index()
    dim = int(idx["embeddings"].shape[1]) if idx is not None else 512
    model = "sentence-transformers/clip-ViT-L-14" if dim == 768 else "sentence-transformers/clip-ViT-B-32"
    client = InferenceClient(token=HF_TOKEN or None)
    out = client.feature_extraction(text, model=model)
    arr = np.asarray(out, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=0)
    arr = arr.reshape(-1)
    n = np.linalg.norm(arr)
    if n == 0 or arr.size < 64:
        raise RuntimeError(f"bad vector size {arr.size}")
    return (arr / n).astype(np.float32)

def _hf_embed_bounded(text, timeout=8):
    return _EMBED_POOL.submit(_hf_dim_matched_embed, text).result(timeout=timeout)

def text_query_embed(query):
    """Synchronous embed (used by /healthz?test=1 diagnostics). Tries every path
    with generous timeouts. The live search route does NOT use this — it uses the
    non-blocking cache below so a slow/cold Space never delays the response."""
    raw = (query or "").strip()
    text = f"a photo of a {raw} design, {raw} motif jewellery"
    errs = []
    if _LOCAL_ML:
        try:
            return _local_text_embed(text)
        except Exception as e:
            errs.append("local:" + str(e)[:80])
    if SPACE_ID:
        try:
            return _space_embed_bounded(raw, timeout=15)   # requests-bounded, no hang
        except Exception as e:
            errs.append("space:" + str(e)[:120])
    try:
        return _hf_embed_bounded(text, timeout=8)
    except Exception as e:
        errs.append("hf:" + str(e)[:120])
    raise RuntimeError(" | ".join(errs))

# ── Non-blocking query-embedding cache ──────────────────────────────────────
# The whole "server took too long / warming up" pain came from computing the
# CLIP text embedding ON the request path. A cold Space + HF fallback could take
# 18s+ and time out the browser. Instead we compute embeddings in a BACKGROUND
# thread and cache them. The request waits only a tiny moment; if the embedding
# isn't ready it returns instant tag+text results with visual_warming=true, and
# the front-end's auto-poll picks up the visual (base-data) results a moment
# later once the background compute finishes. Warm Space -> visual in the first
# response; cold -> instant text, visual fills in shortly.
_QEMB = {}                       # ql -> {"vec":arr|None,"state":str,"err":str,"ts":float}
_QEMB_LOCK = threading.Lock()

def _compute_embed_bg(ql, text):
    vec, errs = None, []
    if _LOCAL_ML:
        try: vec = _local_text_embed(text)
        except Exception as e: errs.append("local:" + str(e)[:80])
    if vec is None and SPACE_ID:
        try: vec = _space_embed_bounded(ql, timeout=25)   # requests-bounded, off request path
        except Exception as e: errs.append("space:" + str(e)[:120])
    if vec is None:
        try: vec = _hf_embed_bounded(text, timeout=20)
        except Exception as e: errs.append("hf:" + str(e)[:120])
    with _QEMB_LOCK:
        if vec is not None:
            _QEMB[ql] = {"vec": vec, "state": "ready", "err": "", "ts": time.time()}
        else:
            _QEMB[ql] = {"vec": None, "state": "failed", "err": " | ".join(errs), "ts": time.time()}

def get_query_embed(query, wait=3.5):
    """Return (vec, state). Never blocks more than `wait` seconds. Kicks off a
    background compute if needed; ready embeddings are cached for an hour."""
    ql = (query or "").strip().lower()
    if not ql:
        return None, "empty"
    text = f"a photo of a {query} design, {query} motif jewellery"
    now = time.time()
    with _QEMB_LOCK:
        ent = _QEMB.get(ql)
        if ent and ent["state"] == "ready" and now - ent["ts"] < 3600:
            return ent["vec"], "ready"
        # (re)start compute if nothing pending, or a stale failure (>20s old)
        need_start = (ent is None
                      or (ent["state"] == "failed" and now - ent["ts"] > 20))
        if need_start:
            _QEMB[ql] = {"vec": None, "state": "pending", "err": "", "ts": now}
            threading.Thread(target=_compute_embed_bg, args=(ql, text), daemon=True).start()
    # brief wait so a WARM Space delivers visual in this very response
    deadline = time.time() + max(0.0, wait)
    while time.time() < deadline:
        with _QEMB_LOCK:
            ent = _QEMB.get(ql)
        if ent and ent["state"] == "ready":
            return ent["vec"], "ready"
        if ent and ent["state"] == "failed":
            return None, "warming:" + (ent.get("err") or "")
        time.sleep(0.2)
    return None, "warming"

# ───────────────────────── search route ─────────────────────────
@app.route("/api/smart-search", methods=["POST"])
def api_smart_search():
    try:
        payload = request.get_json(silent=True) or {}
        query = (payload.get("query") or "").strip()

        # SKUs to HIDE (pasted). Applied ON TOP of the current search + filter,
        # so "lion" + 10 pasted SKUs -> lion results minus those 10.
        excl_raw = payload.get("exclude") or ""
        if isinstance(excl_raw, list):
            excl_raw = "\n".join(str(x) for x in excl_raw)
        excl_exact, excl_core = set(), set()
        for p in re.split(r"[\n\r,;\t ]+", str(excl_raw)):
            s = p.strip()
            if s:
                excl_exact.add(s.upper())
                excl_core.add(sku_core(s))

        def _is_excluded(sk):
            return sk.upper() in excl_exact or sku_core(sk) in excl_core

        # need EITHER a query OR something to exclude to do anything useful
        if not query and not (excl_exact or excl_core):
            return jsonify({"error": "Type a concept — e.g. lion, skull, eagle, om, ganesha"}), 400

        comp_all = load_catalog()
        # taxon filter — multi-select, merged by canonical key
        sel = payload.get("taxons")
        if sel is None and payload.get("taxon"):     # backward compat (single)
            sel = [payload.get("taxon")]
        sel_keys = {canon_taxon(t) for t in (sel or [])
                    if str(t).strip() and str(t).strip().lower() != "all"}
        if sel_keys:
            comp = [i for i in comp_all if canon_taxon(i.get("taxon", "")) in sel_keys]
        else:
            comp = comp_all

        # apply the pasted exclusion to the pool ONCE — every step below (tag,
        # text, visual, or the no-query listing) then automatically skips them.
        excluded_count = 0
        if excl_exact or excl_core:
            kept = []
            for i in comp:
                if _is_excluded(i["sku"]):
                    excluded_count += 1
                else:
                    kept.append(i)
            comp = kept

        N = max(1, min(int(payload.get("limit") or 50), 250))
        sales = _SALES["map"] or {}     # cached only; prewarm loads it in the background

        # No search term but SKUs were pasted -> just show the filtered catalog
        # with those SKUs removed (fast, no CLIP needed).
        if not query:
            page = comp[:N]
            results = []
            web0 = load_web_tags()
            for m in page:
                it = dict(m)
                it["final_qty"] = sales.get(str(it.get("sku", "")).upper())
                e = web0.get(sku_core(it.get("sku", "")))
                if e:
                    if e.get("image"):
                        it["image_url"] = e["image"]
                    if e.get("title"):
                        it["title"] = e["title"]
                results.append(it)
            return jsonify({"results": results, "mode": "exclude-only",
                            "tag_matches": 0, "text_matches": 0, "visual_matches": 0,
                            "excluded": excluded_count, "total_remaining": len(comp),
                            "taxons_selected": len(sel_keys)})

        ql = query.lower()
        tokens = [w for w in re.split(r"\s+", ql) if len(w) > 1]
        qwords = set(re.findall(r"[a-z]+", ql))

        web = load_web_tags()      # {core_sku: {tags, image}}

        # 0) EXACT MOTIF-TAG matches from the website (most accurate: 'lion' -> tagged lions)
        tag_hits, seen = [], set()
        for i in comp:
            e = web.get(sku_core(i["sku"]))
            if not e or not e["tags"]:
                continue
            tset = set(e["tags"])
            if ql in tset or (qwords & tset):
                it = dict(i); it["confidence"] = 100.0; it["match"] = "tag"
                if e.get("image"):
                    it["image_url"] = e["image"]
                tag_hits.append(it); seen.add(i["sku"])
                if len(tag_hits) >= N:
                    break

        # 1) instant text matches — WHOLE-WORD only (so "om" != "custOMer")
        text_hits = []
        word_re = [re.compile(r"\b" + re.escape(t) + r"\b") for t in tokens]
        for i in comp:
            if i["sku"] in seen:
                continue
            blob = f"{i['sku']} {i['taxon']} {i['plating']} {i['status']}".lower()
            if word_re and all(rx.search(blob) for rx in word_re):
                text_hits.append(i); seen.add(i["sku"])
                if len(text_hits) >= N:
                    break
        for it in text_hits:
            it["final_qty"] = sales.get(str(it.get("sku", "")).upper())

        # 2) CLIP visual matches
        idx = load_index()
        if idx is None:
            res = (tag_hits + text_hits)[:N]
            return jsonify({"results": res, "mode": "text-only",
                            "tag_matches": len(tag_hits),
                            "text_matches": len(text_hits), "visual_matches": 0,
                            "excluded": excluded_count,
                            "note": "Visual index not found — build clip_index.pkl (see build_index.py)."})
        temb, estate = get_query_embed(query, wait=3.5)
        if temb is None:
            res = (tag_hits + text_hits)[:N]
            return jsonify({"results": res, "mode": "text-only",
                            "tag_matches": len(tag_hits),
                            "text_matches": len(text_hits), "visual_matches": 0,
                            "excluded": excluded_count,
                            "visual_warming": True,
                            "embed_error": estate[:200],
                            "note": "Visual search is warming up — showing exact & text "
                                    "matches. Loading the rest automatically…"})

        # Space embedding dim MUST match the index dim, else the model on the
        # Space != the model that built the index. Fail gracefully (no matmul crash).
        if temb.shape[0] != idx["embeddings"].shape[1]:
            res = (tag_hits + text_hits)[:N]
            return jsonify({"results": res, "mode": "text-only",
                            "tag_matches": len(tag_hits),
                            "text_matches": len(text_hits), "visual_matches": 0,
                            "excluded": excluded_count,
                            "note": (f"Visual search paused: the Space model returns "
                                     f"{temb.shape[0]}-dim but the index is "
                                     f"{idx['embeddings'].shape[1]}-dim. Update the Space to "
                                     f"the same model (clip-ViT-L-14). Exact & text matches shown.")})

        sims = idx["embeddings"] @ temb
        scan = min(len(idx["skus"]), max(400, N * 10))
        order = np.argsort(sims)[::-1][:scan]        # scan wide so taxon filter still fills N
        MIN_CONF = float(payload.get("min_conf") or 0.15)   # drop clear noise; tune-able
        by_sku = {x["sku"].upper(): x for x in comp}   # only SKUs in the (filtered) pool
        visual_hits = []
        for pos in order:
            sku = idx["skus"][pos]; score = float(sims[pos])
            if score < MIN_CONF:
                break                                   # sorted desc -> rest are weaker
            m = by_sku.get(str(sku).upper())
            if m is None:
                m = next((x for x in comp if base_sku(x["sku"]) == base_sku(sku)), None)
            if m and m["sku"] not in seen:
                it = dict(m); it["confidence"] = round(max(score, 0) * 100, 1)
                visual_hits.append(it); seen.add(m["sku"])
            if len(visual_hits) >= N:
                break

        # assemble: exact tag matches first, then text, then visual
        results = (tag_hits + text_hits + visual_hits)[:N]
        for it in results:
            if "final_qty" not in it:
                it["final_qty"] = sales.get(str(it.get("sku", "")).upper())
            e = web.get(sku_core(it.get("sku", "")))
            if e:
                if e.get("image"):
                    it["image_url"] = e["image"]        # prefer clean website photo
                if e.get("title"):
                    it["title"] = e["title"]            # show the real product name
            it.setdefault("match", "visual" if it.get("confidence", 0) < 100 else "tag")
        return jsonify({"results": results, "mode": "tag+text+visual",
                        "tag_matches": len(tag_hits),
                        "text_matches": len(text_hits), "visual_matches": len(visual_hits),
                        "excluded": excluded_count,
                        "taxons_selected": len(sel_keys)})
    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route("/api/taxons")
def api_taxons():
    try:
        comp = load_catalog()
        groups = {}     # canon key -> {original spelling: count}
        for i in comp:
            t = i.get("taxon", "").strip()
            if not t:
                continue
            k = canon_taxon(t)
            groups.setdefault(k, {})
            groups[k][t] = groups[k].get(t, 0) + 1
        out = []
        for k, variants in groups.items():
            label = max(variants.items(), key=lambda kv: kv[1])[0]   # most common spelling
            out.append({"key": k, "label": label, "count": sum(variants.values())})
        out.sort(key=lambda x: x["label"].lower())
        return jsonify({"taxons": out})
    except Exception as e:
        return jsonify({"taxons": [], "error": str(e)})

# ───────────────────────── SKU paste EXCLUDE lookup ─────────────────────────
@app.route("/api/sku-lookup", methods=["POST"])
def api_sku_lookup():
    """Take a pasted blob of SKUs (newline/comma/semicolon/tab separated) and
    return every catalog row EXCEPT those SKUs — i.e. hide whatever is pasted,
    show the rest. Matches pasted entries by exact SKU first, then falls back
    to the core-code match (so plating/variant suffixes like -(P) or -2 still
    match and get excluded correctly). Paginated the same way as search
    (limit, capped at 500) since the remaining list can be thousands of rows."""
    try:
        payload = request.get_json(silent=True) or {}
        raw = payload.get("skus") or ""
        parts = re.split(r"[\n\r,;\t]+", raw)
        wanted, seen_w = [], set()
        for p in parts:
            s = p.strip()
            if not s:
                continue
            su = s.upper()
            if su in seen_w:
                continue
            seen_w.add(su)
            wanted.append(s)
        if not wanted:
            return jsonify({"error": "Paste at least one SKU"}), 400

        comp_all = load_catalog()
        wanted_exact = {w.upper() for w in wanted}
        wanted_core = {sku_core(w) for w in wanted}

        excluded_count = sum(
            1 for i in comp_all
            if i["sku"].upper() in wanted_exact or sku_core(i["sku"]) in wanted_core
        )
        remaining = [
            i for i in comp_all
            if i["sku"].upper() not in wanted_exact and sku_core(i["sku"]) not in wanted_core
        ]

        N = max(1, min(int(payload.get("limit") or 50), 250))
        page = remaining[:N]

        web = load_web_tags()
        sales = _SALES["map"] or {}   # cached only — never block this request on a fresh
                                       # 60k-row sales-sheet fetch; prewarm keeps it fresh

        results = []
        for m in page:
            it = dict(m)
            it["final_qty"] = sales.get(str(it.get("sku", "")).upper())
            e = web.get(sku_core(it.get("sku", "")))
            if e:
                if e.get("image"):
                    it["image_url"] = e["image"]
                if e.get("title"):
                    it["title"] = e["title"]
            results.append(it)

        return jsonify({"results": results, "requested": len(wanted),
                        "excluded": excluded_count,
                        "total_remaining": len(remaining),
                        "shown": len(results)})
    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({"error": str(e)}), 500

# ───────────────────────── optional: AI reference image ─────────────────────────
@app.route("/api/generate-design", methods=["POST"])
def api_generate_design():
    """FREE keyless reference image via Pollinations; Gemini if GEMINI_KEY set."""
    payload = request.get_json(silent=True) or {}
    concept = (payload.get("query") or "").strip()
    if not concept:
        return jsonify({"error": "empty"}), 400
    prompt = (f"luxury brass men's jewellery, {concept} motif, premium product photo, "
              f"dark background, gold plating, high detail, studio lighting")
    # Gemini (optional, best quality)
    if GEMINI_KEY:
        try:
            from google import genai
            cli = genai.Client(api_key=GEMINI_KEY)
            resp = cli.models.generate_content(
                model="gemini-2.5-flash-image", contents=prompt)
            for part in resp.candidates[0].content.parts:
                if getattr(part, "inline_data", None):
                    import base64
                    b64 = base64.b64encode(part.inline_data.data).decode()
                    return jsonify({"image": f"data:image/png;base64,{b64}", "engine": "gemini"})
        except Exception as e:
            print("Gemini gen failed -> Pollinations:", e)
    # Pollinations (keyless, free)
    try:
        from urllib.parse import quote
        u = f"https://image.pollinations.ai/prompt/{quote(prompt)}?width=768&height=768&nologo=true"
        r = requests.get(u, timeout=60)
        if r.ok and r.headers.get("Content-Type", "").startswith("image"):
            import base64
            b64 = base64.b64encode(r.content).decode()
            return jsonify({"image": f"data:image/png;base64,{b64}", "engine": "pollinations"})
    except Exception as e:
        print("Pollinations failed:", e)
    return jsonify({"error": "image generation unavailable"}), 502

# ───────────────────────── UI ─────────────────────────
@app.route("/healthz")
def healthz():
  try:
    try:
        import gradio_client  # noqa
        gc = True
    except Exception:
        gc = False
    idx = load_index()
    web = load_web_tags()
    web_motifs = sum(1 for v in web.values() if v.get("tags"))
    out = {"ok": True, "local_ml": _LOCAL_ML, "has_index": idx is not None,
           "index_dim": (int(idx["embeddings"].shape[1]) if idx is not None else None),
           "index_skus": (len(idx["skus"]) if idx is not None else 0),
           "web_tags_loaded": len(web), "web_tags_with_motif": web_motifs,
           "has_hf": bool(HF_TOKEN), "space_id": SPACE_ID or None,
           "space_host": (_space_host() if SPACE_ID else None),
           "gradio_client_installed": gc}
    # /healthz?test=1  ->  actually try to embed "lion" and report dim / error,
    # so you can SEE whether visual (base-data) search works and why not.
    if request.args.get("test"):
        try:
            v = text_query_embed("lion")
            out["embed_test"] = {"ok": True, "dim": int(v.shape[0]),
                                 "matches_index": (idx is not None and int(v.shape[0]) == int(idx["embeddings"].shape[1]))}
        except Exception as e:
            out["embed_test"] = {"ok": False, "error": (str(e) or repr(e))[:300]}
    return jsonify(out)
  except Exception as e:
    import traceback; traceback.print_exc()
    return jsonify({"ok": False, "healthz_error": (str(e) or repr(e))[:300]})

@app.route("/")
def home():
    return Response(PAGE, mimetype="text/html")

PAGE = r"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Cosa Nostraa — Smart Search</title>
<style>
 :root{
   --bg:#07070e;--ink:#f5f1ea;--mut:#9b94a8;
   --champ:#f0d9a8;--champ2:#d4ac5e;
   --irid:linear-gradient(110deg,#f0d9a8,#e7a3c7,#9b8cff,#67e0d6,#f0d9a8);
 }
 *{box-sizing:border-box}
 html,body{margin:0;padding:0}
 body{
   background:#07070e;color:var(--ink);min-height:100vh;overflow-x:hidden;
   font-family:'Segoe UI',system-ui,-apple-system,Arial,sans-serif;position:relative;
 }
 /* ---------- aurora background ---------- */
 .bg{position:fixed;inset:0;z-index:0;overflow:hidden;background:#07070e}
 .aur{position:absolute;border-radius:50%;filter:blur(90px);opacity:.55;
   mix-blend-mode:screen;animation:drift 26s ease-in-out infinite}
 .aur.v{width:620px;height:620px;left:-160px;top:-120px;
   background:radial-gradient(circle,#6d4bff,transparent 64%)}
 .aur.a{width:560px;height:560px;right:-160px;top:18%;
   background:radial-gradient(circle,#e3a857,transparent 64%);animation-delay:-8s}
 .aur.t{width:600px;height:600px;left:24%;bottom:-220px;
   background:radial-gradient(circle,#2fcfc0,transparent 64%);animation-delay:-15s;opacity:.4}
 .aur.m{width:480px;height:480px;right:18%;bottom:-120px;
   background:radial-gradient(circle,#c060d0,transparent 64%);animation-delay:-20s;opacity:.35}
 @keyframes drift{0%,100%{transform:translate(0,0) scale(1)}
   33%{transform:translate(60px,40px) scale(1.12)}
   66%{transform:translate(-40px,24px) scale(.94)}}
 .grain{position:fixed;inset:0;z-index:1;pointer-events:none;opacity:.045;
   background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='120' height='120'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='3'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E")}
 /* cursor spotlight */
 .spot{position:fixed;left:0;top:0;width:520px;height:520px;z-index:1;pointer-events:none;
   margin:-260px 0 0 -260px;border-radius:50%;opacity:.5;mix-blend-mode:screen;
   background:radial-gradient(circle,rgba(240,217,168,.18),rgba(155,140,255,.08) 40%,transparent 65%);
   transition:opacity .4s}
 /* sparkles */
 .spark{position:fixed;z-index:1;width:3px;height:3px;border-radius:50%;pointer-events:none;
   background:#fff;box-shadow:0 0 6px #fff,0 0 12px var(--champ);opacity:0;
   animation:tw linear infinite}
 @keyframes tw{0%{opacity:0;transform:translateY(0) scale(.6)}
   15%{opacity:.9}50%{opacity:.5}85%{opacity:.8}
   100%{opacity:0;transform:translateY(-120px) scale(1)}}

 .wrap{position:relative;z-index:2;max-width:1160px;margin:0 auto;padding:54px 22px 100px}

 /* ---------- header ---------- */
 .eyebrow{font-size:11px;letter-spacing:5px;color:var(--champ);text-transform:uppercase;
   font-weight:600;margin-bottom:16px;opacity:.85}
 .eyebrow .dot{opacity:.5;margin:0 8px}
 .head{display:flex;align-items:center;gap:16px}
 .logo{width:54px;height:54px;border-radius:16px;flex:none;display:grid;place-items:center;
   font-weight:900;letter-spacing:1px;color:#16120a;font-size:17px;position:relative;
   background:linear-gradient(145deg,#fbeecb,#d4ac5e 55%,#a87f33);
   box-shadow:0 12px 30px rgba(180,140,60,.5),inset 0 2px 4px rgba(255,255,255,.7),inset 0 -3px 7px rgba(0,0,0,.35)}
 h1{margin:0;font-weight:800;letter-spacing:1px;font-size:46px;line-height:1.02;
   background:linear-gradient(100deg,#fff 8%,#f0d9a8 32%,#fff 50%,#e7a3c7 68%,#fff 92%);
   background-size:240% 100%;-webkit-background-clip:text;background-clip:text;color:transparent;
   filter:drop-shadow(0 4px 24px rgba(240,217,168,.18));animation:shine 8s linear infinite}
 @keyframes shine{to{background-position:240% 0}}
 .sub{color:var(--mut);font-size:14px;margin:16px 0 30px;max-width:660px;line-height:1.6}
 .sub b{color:#e6dcc4;font-weight:600}

 /* ---------- iridescent glass utility ---------- */
 .irid-border{position:relative}
 .irid-border::before{content:"";position:absolute;inset:-1.5px;border-radius:inherit;padding:1.5px;
   background:var(--irid);background-size:300% 100%;animation:slide 6s linear infinite;
   -webkit-mask:linear-gradient(#000 0 0) content-box,linear-gradient(#000 0 0);
   -webkit-mask-composite:xor;mask-composite:exclude;pointer-events:none;opacity:.7}
 @keyframes slide{to{background-position:300% 0}}

 /* ---------- tab switcher ---------- */
 .tabbar{display:flex;gap:26px;margin:22px 0 18px;border-bottom:1px solid rgba(255,255,255,.08)}
 .tabbtn{font-size:12px;letter-spacing:1.8px;font-weight:800;color:#8a82a0;cursor:pointer;
   padding:0 2px 12px;border-bottom:2px solid transparent;transition:.2s}
 .tabbtn:hover{color:#f0e7d2}
 .tabbtn.active{color:#f0d9a8;border-color:#d4ac5e}

 /* ---------- search box ---------- */
 .box{display:flex;gap:12px;flex-wrap:wrap;align-items:center;border-radius:20px;padding:18px;
   background:rgba(18,16,28,.5);backdrop-filter:blur(20px);-webkit-backdrop-filter:blur(20px);
   box-shadow:0 30px 80px rgba(0,0,0,.6),inset 0 1px 0 rgba(255,255,255,.06)}
 input{flex:1;min-width:240px;background:rgba(7,7,14,.7);border:1px solid #2a2540;color:#fff;
   border-radius:13px;padding:15px 18px;font-size:15px;outline:none;transition:.25s}
 input::placeholder{color:#615a72}
 input:focus{border-color:var(--champ);box-shadow:0 0 0 3px rgba(240,217,168,.14),0 0 28px rgba(240,217,168,.22)}
 textarea{flex:1;min-width:240px;min-height:130px;background:rgba(7,7,14,.7);border:1px solid #2a2540;
   color:#fff;border-radius:13px;padding:15px 18px;font-size:14px;outline:none;transition:.25s;
   resize:vertical;font-family:inherit;line-height:1.5}
 textarea::placeholder{color:#615a72}
 textarea:focus{border-color:var(--champ);box-shadow:0 0 0 3px rgba(240,217,168,.14),0 0 28px rgba(240,217,168,.22)}
 button{border:0;cursor:pointer;border-radius:13px;padding:15px 24px;font-weight:800;
   letter-spacing:1.4px;font-size:12.5px;transition:transform .15s,box-shadow .25s,filter .2s;position:relative;overflow:hidden}
 .btn-go{color:#16120a;background:linear-gradient(145deg,#fbeecb,#dcb869 55%,#c79a45)}
 .btn-go::after{content:"";position:absolute;top:0;left:-130%;width:60%;height:100%;
   background:linear-gradient(115deg,transparent,rgba(255,255,255,.6),transparent);
   transform:skewX(-20deg);transition:left .6s}
 .btn-go:hover::after{left:150%}
 .btn-go{box-shadow:0 12px 28px rgba(199,154,69,.5),inset 0 2px 3px rgba(255,255,255,.6),inset 0 -3px 6px rgba(0,0,0,.25)}
 .btn-ghost{color:#f0e7d2;background:rgba(26,22,38,.8);border-radius:13px}
 button:hover{transform:translateY(-2px)}
 .btn-go:hover{filter:brightness(1.05);box-shadow:0 16px 36px rgba(199,154,69,.6)}
 .btn-ghost:hover{box-shadow:0 0 22px rgba(155,140,255,.25)}
 button:active{transform:translateY(0)}

 /* ---------- chips ---------- */
 .chips{margin:22px 0 6px;display:flex;gap:10px;flex-wrap:wrap}
 .chip{font-size:12.5px;color:#dcd2bd;border:1px solid rgba(240,217,168,.22);border-radius:99px;
   padding:8px 16px;cursor:pointer;background:rgba(20,16,30,.6);transition:.22s;letter-spacing:.4px}
 .chip:hover{transform:translateY(-3px);color:#fff;border-color:rgba(240,217,168,.6);
   background:rgba(240,217,168,.1);box-shadow:0 10px 22px rgba(0,0,0,.45),0 0 18px rgba(240,217,168,.22)}

 /* taxon category filter */
 .filterbar{margin:20px 0 2px}
 .filterlabel{font-size:11px;letter-spacing:2px;text-transform:uppercase;color:#8a82a0;margin-bottom:10px}
 .tfx-row{display:flex;gap:9px;flex-wrap:wrap;max-height:118px;overflow-y:auto;padding-bottom:4px}
 .tfx{font-size:12px;color:#cfc6e0;border:1px solid rgba(155,140,255,.28);border-radius:99px;
   padding:7px 14px;cursor:pointer;background:rgba(20,16,34,.6);transition:.2s;letter-spacing:.3px;white-space:nowrap}
 .tfx:hover{border-color:rgba(155,140,255,.6);color:#fff;transform:translateY(-2px)}
 .tfx.active{color:#16120a;font-weight:800;border-color:transparent;
   background:linear-gradient(135deg,#cbb8ff,#9b8cff);box-shadow:0 8px 20px rgba(155,140,255,.4)}

 .meta{color:var(--mut);font-size:12.5px;margin:26px 0 16px;letter-spacing:.3px}
 .meta b{color:#e6dcc4;font-weight:600}
 .meta .err{color:#ff9b8a}

 /* ---------- grid + 3D cards ---------- */
 .grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(176px,1fr));gap:20px;perspective:1500px}
 .card{position:relative;border-radius:18px;overflow:hidden;
   background:linear-gradient(160deg,rgba(26,22,38,.9),rgba(12,11,20,.95));
   border:1px solid rgba(255,255,255,.06);
   transform-style:preserve-3d;transition:transform .25s cubic-bezier(.2,.7,.3,1),box-shadow .3s,border-color .3s;
   box-shadow:0 14px 34px rgba(0,0,0,.5);will-change:transform;opacity:0;animation:rise .55s forwards}
 @keyframes rise{from{opacity:0;transform:translateY(26px) scale(.97)}to{opacity:1;transform:none}}
 .card:hover{border-color:rgba(240,217,168,.4);
   box-shadow:0 34px 70px rgba(0,0,0,.65),0 0 0 1px rgba(240,217,168,.35),0 0 40px rgba(240,217,168,.18),0 0 60px rgba(155,140,255,.12)}
 .card .imgwrap{position:relative;overflow:hidden;transform:translateZ(30px)}
 .card img{display:block;width:100%;height:190px;object-fit:contain;background:#0c0b14;padding:8px;transition:transform .55s ease}
 .card:hover img{transform:scale(1.09)}
 .card .imgwrap::before{content:"";position:absolute;inset:0;z-index:1;
   background:linear-gradient(to top,rgba(7,7,14,.55),transparent 45%)}
 .card .imgwrap::after{content:"";position:absolute;top:0;left:-120%;width:80%;height:100%;z-index:2;
   background:linear-gradient(115deg,transparent,rgba(255,255,255,.28),transparent);
   transform:skewX(-18deg);transition:left .65s ease}
 .card:hover .imgwrap::after{left:140%}
 .card .b{padding:12px 13px 14px;transform:translateZ(46px)}
 .sku{font-weight:800;font-size:13px;letter-spacing:.5px;color:#f7f1e4}
 .tx{color:var(--mut);font-size:11px;margin-top:3px}
 .stats{margin-top:8px;font-size:11px;color:#cfe7df;display:flex;flex-wrap:wrap;align-items:center}
 .stats b{color:#67e0d6;font-weight:800;margin-right:3px}
 .stats .d{margin:0 6px;color:#4a4458}
 .conf{display:inline-block;margin-top:10px;font-size:10.5px;color:#16120a;font-weight:800;
   letter-spacing:.6px;border-radius:99px;padding:3px 11px;
   background:linear-gradient(145deg,#fbeecb,#dcb869 60%,#c79a45);
   box-shadow:0 4px 14px rgba(199,154,69,.55),inset 0 1px 1px rgba(255,255,255,.6)}
 .ttl{color:#efe7d6;font-size:11.5px;line-height:1.35;margin-top:5px;font-weight:600;
   display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}
 .badge{position:absolute;top:9px;left:9px;z-index:4;font-size:9px;font-weight:800;letter-spacing:.8px;
   padding:4px 9px;border-radius:99px;color:#06231a;
   background:linear-gradient(145deg,#bfffdd,#5fe0a4 60%,#33c98a);
   box-shadow:0 4px 13px rgba(52,201,138,.5),inset 0 1px 1px rgba(255,255,255,.55)}
 .sk{border-radius:18px;height:286px;border:1px solid rgba(255,255,255,.05);
   background:linear-gradient(110deg,rgba(26,22,38,.75) 28%,rgba(52,46,74,.55) 50%,rgba(26,22,38,.75) 72%);
   background-size:220% 100%;animation:shim 1.25s linear infinite}
 @keyframes shim{to{background-position:-220% 0}}
 .glare{position:absolute;inset:0;pointer-events:none;border-radius:18px;opacity:0;transition:opacity .25s;z-index:3;
   background:radial-gradient(circle at var(--gx,50%) var(--gy,50%),rgba(255,255,255,.2),transparent 46%)}
 .card:hover .glare{opacity:1}

 /* ---------- AI reference ---------- */
 .gen{margin-top:34px;text-align:center}
 .gen .frame{display:inline-block;padding:16px;border-radius:22px;
   background:rgba(18,16,28,.6);backdrop-filter:blur(14px);box-shadow:0 30px 70px rgba(0,0,0,.65)}
 .gen img{display:block;max-width:360px;width:100%;border-radius:14px}
 .loader{display:inline-flex;align-items:center;gap:11px;color:#e6dcc4;font-size:13px}
 .spin{width:20px;height:20px;border:2px solid rgba(240,217,168,.22);border-top-color:var(--champ);
   border-radius:50%;animation:sp .8s linear infinite}
 @keyframes sp{to{transform:rotate(360deg)}}
 .empty{color:#5a5468;text-align:center;padding:44px 10px;font-size:13px;grid-column:1/-1}
 @media(max-width:600px){h1{font-size:34px}}
</style></head><body>
<div class="bg"><div class="aur v"></div><div class="aur a"></div><div class="aur t"></div><div class="aur m"></div></div>
<div class="grain"></div>
<div class="spot" id="spot"></div>

<div class="wrap">
 <div class="eyebrow">Cosa Nostraa <span class="dot">◆</span> Premium Atelier <span class="dot">◆</span> AI Catalog</div>
 <div class="head">
   <div class="logo">CN</div>
   <h1>Smart Search</h1>
 </div>
 <div class="sub">Type a concept — <b>"lion"</b>, <b>"skull"</b>, <b>"om"</b>, <b>"eagle"</b> — and discover matching designs visually and by text across the entire Cosa Nostraa catalog.</div>

 <div id="searchPane">
   <div class="box irid-border">
     <input id="q" placeholder="Search a design concept…" onkeydown="if(event.key==='Enter')go()">
     <button class="btn-go" onclick="go()">SEARCH</button>
     <button class="btn-ghost irid-border" onclick="gen()">✦ AI REFERENCE</button>
   </div>
   <div class="chips" id="chips"></div>
   <div class="filterbar"><div class="filterlabel">Filter by category</div><div class="tfx-row" id="taxons"></div></div>
 </div>

 <div id="pastePane" style="margin-top:26px">
   <div class="filterlabel" style="margin-bottom:10px">Optional — paste SKUs to HIDE from the results above (applied on top of your search &amp; category filter)</div>
   <div class="box irid-border" style="align-items:stretch">
     <textarea id="skuBox" placeholder="Paste SKUs to exclude — one per line, or comma/space separated…"></textarea>
     <button class="btn-go" style="align-self:flex-end" onclick="showPasted()">APPLY &amp; SEARCH</button>
   </div>
 </div>

 <div class="meta" id="meta"></div>
 <div id="toolbar" style="margin:6px 0 14px"></div>
 <div class="grid" id="grid"></div>
 <div id="more" style="text-align:center;margin-top:22px"></div>
 <div class="gen" id="gen"></div>
</div>

<script>
const CH=['lion','skull','eagle','om','ganesha','snake','cross','crown','tiger','anchor'];
chips.innerHTML=CH.map(c=>`<span class="chip" onclick="q.value='${c}';go()">${c}</span>`).join('');

/* taxon category filter — MULTI-SELECT (like a sheet filter) */
let selSet=new Set();   // canonical keys; empty = All
function refreshFilterUI(){
  taxons.querySelectorAll('.tfx').forEach(b=>{
    const k=b.getAttribute('data-key');
    if(k===''){ b.classList.toggle('active', selSet.size===0); }
    else      { b.classList.toggle('active', selSet.has(k)); }
  });
}
async function loadTaxons(){
  try{
    const r=await fetch('/api/taxons'); const d=await r.json();
    let html='<span class="tfx active" data-key="">All</span>';
    (d.taxons||[]).forEach(t=>{
      html+=`<span class="tfx" data-key="${(t.key||'').replace(/"/g,'&quot;')}">${(t.label||'').replace(/</g,'&lt;')}</span>`;
    });
    taxons.innerHTML=html;
    taxons.querySelectorAll('.tfx').forEach(b=>{
      b.addEventListener('click',()=>{
        const k=b.getAttribute('data-key');
        if(k===''){ selSet.clear(); }           // All clears everything
        else if(selSet.has(k)){ selSet.delete(k); }
        else { selSet.add(k); }
        refreshFilterUI();
        if(q.value.trim()) go();                 // re-run within selected categories
      });
    });
  }catch(e){ taxons.innerHTML='<span class="tfx active" data-key="">All</span>'; }
}
loadTaxons();

function imgUrl(u){
  if(!u) return '';
  if(u.includes('cdn.shopify.com')||u.includes('/cdn/shop/')){
    return u + (u.includes('?')?'&':'?') + 'width=420';   // fast Shopify thumbnail
  }
  let m=u.match(/[-\w]{20,}/);
  if(u.includes('drive.google')&&m) return 'https://lh3.googleusercontent.com/d/'+m[0]+'=w220';
  return u;
}

const fine = window.matchMedia('(pointer:fine)').matches;

/* cursor spotlight (smoothed) */
if(fine){
  const spot=document.getElementById('spot');
  let tx=innerWidth/2,ty=innerHeight/2,cx=tx,cy=ty;
  addEventListener('mousemove',e=>{tx=e.clientX;ty=e.clientY;});
  (function loop(){cx+=(tx-cx)*.12;cy+=(ty-cy)*.12;
    spot.style.transform=`translate(${cx}px,${cy}px)`;requestAnimationFrame(loop);})();
}
/* floating sparkles */
(function(){const n=fine?18:8;let html='';for(let i=0;i<n;i++){
  const l=Math.random()*100,d=6+Math.random()*8,delay=Math.random()*8,b=70+Math.random()*28;
  html+=`<span class="spark" style="left:${l}vw;bottom:${b}vh;animation-duration:${d}s;animation-delay:${delay}s"></span>`;}
  document.body.insertAdjacentHTML('beforeend',html);})();

function renderCards(items){
  if(!items||!items.length){grid.innerHTML='<div class="empty">No designs match that yet. Try a motif like <b>lion</b>, <b>elephant</b>, <b>skull</b>, or <b>om</b> — or pick a category above.</div>';return;}
  grid.innerHTML=items.map((i,n)=>{
    const stats=[];
    if(i.inv_stock!=null) stats.push(`<span><b>Inv</b>${i.inv_stock}</span>`);
    if(i.inv_wip!=null)   stats.push(`<span><b>WIP</b>${i.inv_wip}</span>`);
    if(i.final_qty!=null) stats.push(`<span><b>Sold</b>${i.final_qty}</span>`);
    const exact=(i.match==='tag');
    const conf = exact
       ? `<span class="conf">EXACT MATCH</span>`
       : (i.confidence!=null?`<span class="conf">${i.confidence}% MATCH</span>`:'');
    const title=(i.title&&i.title.trim())?`<div class="ttl">${i.title.replace(/</g,'&lt;')}</div>`:'';
    return `
    <div class="card" style="animation-delay:${n*50}ms">
      <span class="glare"></span>
      <div class="imgwrap">
        ${exact?'<span class="badge">EXACT</span>':''}
        <img loading="lazy" src="${imgUrl(i.image_url)}" onerror="this.style.opacity=.18">
      </div>
      <div class="b">
        <div class="sku">${i.sku}</div>
        ${title}
        <div class="tx">${[i.taxon,i.plating].filter(Boolean).join(' · ')}</div>
        ${stats.length?`<div class="stats">${stats.join('<span class="d">·</span>')}</div>`:''}
        ${conf}
      </div>
    </div>`;}).join('');

  if(!fine) return;
  grid.querySelectorAll('.card').forEach(card=>{
    const glare=card.querySelector('.glare');
    card.addEventListener('mousemove',e=>{
      const r=card.getBoundingClientRect();
      const px=(e.clientX-r.left)/r.width-.5;
      const py=(e.clientY-r.top)/r.height-.5;
      card.style.transform=`rotateY(${px*15}deg) rotateX(${-py*15}deg) translateZ(16px)`;
      glare.style.setProperty('--gx',(px+.5)*100+'%');
      glare.style.setProperty('--gy',(py+.5)*100+'%');
    });
    card.addEventListener('mouseleave',()=>{card.style.transform='';});
  });
}

function fetchWithTimeout(url, opts, ms){
  const ctrl=new AbortController();
  const id=setTimeout(()=>ctrl.abort(), ms||45000);
  return fetch(url, Object.assign({}, opts, {signal: ctrl.signal})).finally(()=>clearTimeout(id));
}

let curLimit=50;
let lastSkus=[];
let _retry=0;
let _vwTries=0, _vwTimer=null;
// silent background refetch: re-run the search WITHOUT clearing the grid/spinner,
// so warming-in visual (base-data) results simply replace what's shown.
function _vwSilent(){
  const query=q.value.trim();
  const exclude=(document.getElementById('skuBox').value||'').trim();
  fetchWithTimeout('/api/smart-search',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({query, exclude, taxons:[...selSet], limit:curLimit})}, 12000)
    .then(r=>r.json()).then(d=>{
      if(!d || d.error) return;
      const cat=(d.taxons_selected>0)?` &nbsp;·&nbsp; <b>${d.taxons_selected} categor${d.taxons_selected>1?'ies':'y'}</b>`:'';
      const tg=(d.tag_matches>0)?` &nbsp;·&nbsp; <b style="color:#7CFFB2">${d.tag_matches} exact</b>`:'';
      const hid=(d.excluded>0)?` &nbsp;·&nbsp; <span class="err">${d.excluded} pasted SKU${d.excluded===1?'':'s'} hidden</span>`:'';
      meta.innerHTML=`<b>${d.results.length}</b> results${tg} &nbsp;·&nbsp; ${d.text_matches} text &nbsp;·&nbsp; ${d.visual_matches} visual${cat}${hid}`;
      renderCards(d.results);
      lastSkus=d.results.map(r=>r.sku).filter(Boolean);
      document.getElementById('toolbar').innerHTML = lastSkus.length
        ? `<button id="copybtn" class="btn-ghost irid-border" onclick="copyAllSkus()">⧉ COPY ALL ${lastSkus.length} SKUs</button>` : '';
      const moreEl=document.getElementById('more');
      if(d.results.length>=curLimit && curLimit<250){
        moreEl.innerHTML='<button class="btn-ghost irid-border" onclick="go(true)">SHOW MORE (+50)</button>';
      }else{ moreEl.innerHTML=''; }
      if(d.visual_warming && _vwTries<6){
        _vwTries++;
        meta.innerHTML += ` <span style="color:#cdbf9e">(warming visual search… ${_vwTries}/6)</span>`;
        clearTimeout(_vwTimer);
        _vwTimer=setTimeout(_vwSilent, 7000);
      } else { _vwTries=0; }
    }).catch(()=>{});
}
function copyAllSkus(){
  if(!lastSkus.length) return;
  const txt=lastSkus.join('\n');
  const done=()=>{const b=document.getElementById('copybtn');
    if(b){const o=b.innerHTML; b.innerHTML='✓ COPIED '+lastSkus.length+' SKUs'; setTimeout(()=>b.innerHTML=o,1600);}};
  if(navigator.clipboard&&navigator.clipboard.writeText){
    navigator.clipboard.writeText(txt).then(done).catch(()=>fallbackCopy(txt,done));
  } else fallbackCopy(txt,done);
}
function fallbackCopy(txt,done){
  const ta=document.createElement('textarea'); ta.value=txt;
  ta.style.position='fixed'; ta.style.opacity='0'; document.body.appendChild(ta); ta.select();
  try{document.execCommand('copy'); done();}catch(e){} document.body.removeChild(ta);
}
async function go(more){
  const query=q.value.trim();
  const exclude=(document.getElementById('skuBox').value||'').trim();
  if(!query && !exclude) return;               // need a query OR pasted SKUs
  if(!more){ clearTimeout(_vwTimer); _vwTries=0; }   // cancel any pending warm-retry
  if(more){ curLimit=Math.min(curLimit+50,250); } else { curLimit=50; }
  if(!more){ meta.innerHTML='<span style="color:#cdbf9e">Searching the catalog…</span>'; grid.innerHTML=Array(8).fill('<div class="sk"></div>').join(''); gen.innerHTML=''; document.getElementById('more').innerHTML=''; document.getElementById('toolbar').innerHTML=''; }
  try{
    const r=await fetchWithTimeout('/api/smart-search',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({query, exclude, taxons:[...selSet], limit:curLimit})}, 12000);
    let d;
    try{ d=await r.json(); }
    catch(_){
      if(_retry<2){ _retry++;
        meta.innerHTML='<span style="color:#cdbf9e">Waking the server up… ('+_retry+'/2)</span>';
        await new Promise(s=>setTimeout(s,8000));
        return go(more);
      }
      _retry=0; grid.innerHTML=''; document.getElementById('toolbar').innerHTML='';
      meta.innerHTML='<span class="err">Server is starting up — give it ~30s and search again.</span>';
      return;
    }
    _retry=0;
    if(d.error){grid.innerHTML='';meta.innerHTML='<span class="err">'+d.error+'</span>';return;}
    const cat=(d.taxons_selected>0)?` &nbsp;·&nbsp; <b>${d.taxons_selected} categor${d.taxons_selected>1?'ies':'y'}</b>`:'';
    const tg=(d.tag_matches>0)?` &nbsp;·&nbsp; <b style="color:#7CFFB2">${d.tag_matches} exact</b>`:'';
    const hid=(d.excluded>0)?` &nbsp;·&nbsp; <span class="err">${d.excluded} pasted SKU${d.excluded===1?'':'s'} hidden</span>`:'';
    meta.innerHTML=`<b>${d.results.length}</b> results${tg} &nbsp;·&nbsp; ${d.text_matches} text &nbsp;·&nbsp; ${d.visual_matches} visual${cat}${hid}`+(d.note?` &nbsp;·&nbsp; <span class="err">${d.note}</span>`:'');
    renderCards(d.results);
    lastSkus=d.results.map(r=>r.sku).filter(Boolean);
    document.getElementById('toolbar').innerHTML = lastSkus.length
      ? `<button id="copybtn" class="btn-ghost irid-border" onclick="copyAllSkus()">⧉ COPY ALL ${lastSkus.length} SKUs</button>` : '';
    // show "load more" only if we got a full page and haven't hit the ceiling
    const moreEl=document.getElementById('more');
    if(d.results.length>=curLimit && curLimit<250){
      moreEl.innerHTML='<button class="btn-ghost irid-border" onclick="go(true)">SHOW MORE (+50)</button>';
    }else{ moreEl.innerHTML=''; }

    // Visual (base-data) search was still warming up. Keep the current text/tag
    // results on screen but AUTO-RE-FETCH in the background every few seconds so
    // the inventory (base-data) visual matches fill in by themselves once the
    // CLIP Space wakes — the user doesn't have to search again.
    if(d.visual_warming && !more && _vwTries<6){
      _vwTries++;
      const q0=query, e0=exclude;
      meta.innerHTML += ` <span style="color:#cdbf9e">(warming visual search… ${_vwTries}/6)</span>`;
      clearTimeout(_vwTimer);
      _vwTimer=setTimeout(()=>{
        // only retry if the user hasn't changed the query meanwhile
        if(q.value.trim()===q0 && (document.getElementById('skuBox').value||'').trim()===e0){
          _vwSilent();
        }
      }, 7000);
    } else if(!d.visual_warming){
      _vwTries=0;
    }
  }catch(e){
    if(e.name==='AbortError' && _retry<3){
      _retry++;
      meta.innerHTML='<span style="color:#cdbf9e">Server is waking up from sleep… ('+_retry+'/3) — this can take ~30-50s the first time.</span>';
      await new Promise(s=>setTimeout(s,6000));
      return go(more);
    }
    _retry=0;
    grid.innerHTML='';
    meta.innerHTML = e.name==='AbortError'
      ? '<span class="err">Server is taking a while to wake up. Give it ~30s and search again.</span>'
      : '<span class="err">Couldn\'t reach the search just now. Check your connection and try again.</span>';
  }
}

// paste box "apply" -> just runs the same search WITH the exclusion applied,
// so the current query + category filter stay in effect.
function showPasted(){ return go(); }

async function gen(){
  const query=q.value.trim(); if(!query) return;
  gen.innerHTML='<div class="loader"><span class="spin"></span>Generating reference image…</div>';
  try{
    const r=await fetch('/api/generate-design',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({query})});
    const d=await r.json();
    gen.innerHTML=d.image
      ?`<div class="frame irid-border"><img src="${d.image}"><div class="meta" style="margin:11px 0 0">engine: ${d.engine}</div></div>`
      :`<div class="meta"><span class="err">${d.error||'failed'}</span></div>`;
  }catch(e){gen.innerHTML='<div class="meta"><span class="err">Error: '+e+'</span></div>';}
}
</script></body></html>"""

# ── Pre-warm everything in the background so the FIRST user search is fast ──
def _prewarm():
    try:
        load_catalog()        # inventory sheet -> cached
    except Exception as e:
        print("prewarm catalog:", str(e)[:120])
    try:
        load_sales()          # 59k-row sales sheet (2 cols) -> cached, off the search path
    except Exception as e:
        print("prewarm sales:", str(e)[:120])
    try:
        load_web_tags()       # website motif tags + clean photos
    except Exception as e:
        print("prewarm web tags:", str(e)[:120])
    try:
        load_index()          # clip_index.pkl into memory
    except Exception as e:
        print("prewarm index:", str(e)[:120])
    if _LOCAL_ML:
        # load the CLIP text model into memory so the first search is instant
        try:
            _ = _local_text_embed("a warmup design")
            print("Local CLIP pre-warmed (in-process embeddings ready).")
        except Exception as e:
            print("prewarm local clip:", str(e)[:150])
    else:
        try:
            if SPACE_ID:
                _space_embed_bounded("warmup", timeout=90)
                print("Space pre-warmed.")
        except Exception as e:
            print("prewarm space:", str(e)[:120])
    gc.collect()

# ── Keep the instance awake. On Render the free tier spins down after ~15 min;
#    Railway generally stays up but a self-ping is harmless. Reads whichever
#    platform domain env var is present (Render or Railway).
def _keepalive():
    base = (os.environ.get("RENDER_EXTERNAL_URL")
            or (("https://" + os.environ["RENDER_EXTERNAL_HOSTNAME"])
                if os.environ.get("RENDER_EXTERNAL_HOSTNAME") else "")
            or (("https://" + os.environ["RAILWAY_PUBLIC_DOMAIN"])
                if os.environ.get("RAILWAY_PUBLIC_DOMAIN") else "")
            or os.environ.get("RAILWAY_STATIC_URL", ""))
    if not base:
        return
    if not base.startswith("http"):
        base = "https://" + base
    url = base.rstrip("/") + "/healthz"
    while True:
        time.sleep(720)                       # 12 minutes
        try:
            requests.get(url, timeout=20)
        except Exception:
            pass

# ── Keep the CLIP Space warm too (only relevant if you're NOT using LOCAL_CLIP).
#    It sleeps on its own schedule; a cold Space is why visual/BASE-DATA results
#    stop showing. A tiny periodic embed keeps it hot. Skipped when local CLIP is
#    on (no external Space involved).
def _space_keepalive():
    if not SPACE_ID or _LOCAL_ML:
        return
    while True:
        time.sleep(600)                       # 10 minutes
        try:
            _space_embed_bounded("keepalive", timeout=60)
        except Exception:
            pass

try:
    threading.Thread(target=_prewarm, daemon=True).start()
    threading.Thread(target=_keepalive, daemon=True).start()
    threading.Thread(target=_space_keepalive, daemon=True).start()
except Exception:
    pass

if __name__ == "__main__":
    load_catalog()
    app.run(host="0.0.0.0", port=PORT, threaded=True)
