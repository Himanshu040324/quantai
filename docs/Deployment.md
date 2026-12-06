# Deploying QuantAI on free tiers

Three pieces, three hosts, one database:

| Piece | Host | Free-tier limit that matters |
|---|---|---|
| Frontend (Vite/React) | Vercel | none for this size |
| API gateway (Express) | Render web service | sleeps after 15 min idle; ~30-60 s cold start |
| AI service (FastAPI) | Render web service | **512 MB RAM** (measured peak: 276 MB), sleeps after 15 min idle |
| Database | MongoDB Atlas M0 | 512 MB storage |
| LLM | Groq free tier | per-minute and per-day request/token caps |

Nothing here needs a credit card except what your accounts ask for. The repository ships `render.yaml` (both Render services) and `frontend/vercel.json` (single-page-app rewrite).

## 0. Before you start

- Push the repository to GitHub (Render and Vercel deploy from it). `ai-service/.env` and `backend/.env` are git-ignored; confirm with `git status` that no secret is staged.
- The exported models in `models/` (328 KB) are committed and are read from there. Nothing is trained on the server.
- Generate one random string to use as the shared secret between the two Render services, for example `python -c "import secrets; print(secrets.token_urlsafe(32))"`.

## 1. MongoDB Atlas

1. Use your existing cluster (or create an M0). Create a database user with read/write access.
2. Network Access: allow `0.0.0.0/0`. Render's free services have no fixed outbound IP, so an allow-list of specific addresses is not possible. The database user's password is the protection.
3. Copy the `mongodb+srv://...` connection string. You will paste it into both Render services.
   - The API uses the database named in the URI (add `/quantai` after the host if you want it to match the AI service; if you leave it off, Mongo uses `test`).
   - The AI service uses `MONGODB_DB_NAME` (`quantai`).

## 2. Render (API + AI service)

1. Render dashboard → New → Blueprint → select the repo. It reads `render.yaml` and proposes two services.
2. When prompted, fill the `sync: false` values:
   - `quantai-ai`: `MONGODB_URI`, `GROQ_API_KEY`, `INTERNAL_API_KEY` (the shared secret).
   - `quantai-api`: `MONGODB_URI`, `INTERNAL_API_KEY` (same secret), `FASTAPI_BASE_URL` (see below), `CORS_ORIGIN` (fill after step 3; use a placeholder and edit it later).
3. Deploy `quantai-ai` first. Its URL looks like `https://quantai-ai.onrender.com`. Check `https://quantai-ai.onrender.com/health` returns `{"status":"ok"}`. Put that URL in `quantai-api`'s `FASTAPI_BASE_URL` and deploy it.
4. Check `https://quantai-api.onrender.com/health`.

Security properties you get from this setup:
- `quantai-ai` rejects every request that lacks the correct `X-Internal-Key` (except `/health`), so the public URL cannot be used to spend your Groq quota or read data. Only the API gateway can call it.
- The gateway authenticates users and takes the risk level, capital and horizon from the stored profile, never from the browser.
- The refresh-token cookie is `HttpOnly; Secure; SameSite=None` in production, which is required because the frontend and API are on different sites.

## 3. Vercel (frontend)

1. Vercel → Add New → Project → import the repo, set **Root Directory** to `frontend`.
2. Environment variable: `VITE_API_URL` = `https://quantai-api.onrender.com` (no trailing slash). It is baked in at build time, so changing it later needs a redeploy.
3. Deploy. Copy the production URL (for example `https://quantai.vercel.app`).
4. Go back to Render → `quantai-api` → Environment → set `CORS_ORIGIN` to that exact origin and save (the service restarts). Preview deployments get different URLs and will be blocked by CORS; that is intentional.

## 4. First-run behaviour to expect

- **Cold starts.** After 15 idle minutes both services sleep. The first request wakes them and takes up to a minute. The frontend shows loading states; the gateway timeouts (90-180 s) are long enough to survive a cold ai-service.
- **First backtest/simulation is slow.** The first run downloads 2007-2026 daily prices for eight tickers from Yahoo Finance and stores them in `price_history`. Later runs read from the database (a backtest then takes about 10 s).
- **Yahoo Finance from a cloud IP can be rate-limited.** If the first fetch fails, retry after a minute. To avoid doing this live in front of an audience, warm the cache once before a demo: open the dashboard, run the simulation and the backtest.
- **Groq limits.** On the free tier the daily token cap can be reached. When it is, explanations fall back to the plain computed facts (labelled as such) and the what-if chat shows "Assistant unavailable". Nothing else breaks.
- **News and sentiment.** Headlines are fetched on demand. FinBERT is not deployed (it needs ~440 MB of model weights and does not fit in 512 MB); sentiment scoring is an offline step (`python -m scripts.score_sentiment`) whose results live in MongoDB.
- **Sentiment goes stale after 3 days, by design.** Sentiment older than 3 days no longer reflects the news, so Black-Litterman declines to build a view from it (the allocation response lists the ticker under `skipped_views` with the reason) and the API marks it `stale`. Nothing breaks: the allocation falls back to the equilibrium prior for those tickers. To keep sentiment live, run `python -m scripts.score_sentiment --refresh-news` from your own machine against the Atlas database (set `MONGODB_URI` in `ai-service/.env`) at least every 3 days, for example before a demo. Each run also appends a dated snapshot to the `sentiment_history` collection.

## 5. Verifying a deployment

Against the live URLs, run the end-to-end flow from your machine:

```
cd backend
E2E=1 E2E_BASE_URL=https://quantai-api.onrender.com npx jest tests/e2e.live.test.js --runInBand
```

It signs up a throwaway user, sets the profile, allocates, simulates, asks for an explanation, runs the what-if chat and the backtest, then deletes the user. (It needs `MONGODB_URI` in `backend/.env` to clean up.)

## 6. Costs and keys at a glance

| Secret | Where it lives | Never in |
|---|---|---|
| `GROQ_API_KEY` | Render env of `quantai-ai` | repo, frontend, API |
| `INTERNAL_API_KEY` | Render env of both services | repo, frontend |
| `JWT_*_SECRET` | Render env of `quantai-api` (generated) | repo, frontend |
| `MONGODB_URI` | Render env of both services | repo, frontend |
