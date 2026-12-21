# PawCare AI – Architecture

## System Overview

PawCare AI connects stray dog photo diagnosis, verified case tracking, outbreak clustering, NGO communication, and pet adoption.

- **Frontend:** React + TypeScript + Vite, deployed on Vercel. Proxies `/api/:path*` to the Render backend to maintain first-party HTTP-only cookie scope.
- **Backend:** Flask 3 application factory with blueprint modularity (`auth`, `cases`, `ngos`, `pets`, `admin`, `geocode`), deployed on Render.
- **Database:** Neon Serverless PostgreSQL with SQLAlchemy ORM and psycopg2.
- **Object / Image Storage:** Cloudinary only (no local disk fallback).
- **ML Serving Pipeline:**
  - **Inference Engine:** MobileNetV2 dual-output ONNX runtime model (`pawcare_mobilenetv2_with_features.onnx` + `.onnx.data` [8.74 MB combined]).
  - **Dog Gate:** ImageNet classification gate (`general_imagenet_model.onnx` [13.34 MB]) rejecting non-dog uploads.
  - **OOD Detection:** Mahalanobis distance scoring against per-class training feature centroids (`class_means.npy` [0.03 MB], `cov_inv.npy` [12.5 MB]); distances > 75.0 rejected as `not_recognized` (HTTP 422).
  - **Calibration & Rejection:** Temperature scaling calibration ($T=1.5525$) with a data-justified 0.70 minimum confidence threshold; low-confidence predictions flagged as `unable_to_classify` with null saved predictions.
  - **Performance:** `96.77%` raw accuracy (`419/433`; `98.02%` on `405` accepted) on the original Kaggle test split, and `97.01%` raw accuracy (`325/335`, `n=335`; `97.76%` on `312` accepted, macro F1 `95.93%` raw / `96.90%` accepted) on the leak-free subset after removing 98 test images with duplicates in train/val.
  - **Limitations:** Kaggle is the only validated source; the Phase 1 audit found 246 train/val/test leakage clusters in the Kaggle dataset; per-class clean test sizes are small (`Hypersensitivity` 17, `Healthy` 34, `Fungal_infections` 38); and external validation on independent RGB data is still pending.

---

## Architecture and Design Documentation

Detailed architecture specifications, component breakdowns, capacity models, and threat reviews:
- [PawCare AI System Design & Review](docs/SYSTEM_DESIGN.md)

---

## Rate Limiting & Gunicorn Worker Concurrency

Flask-Limiter is configured via `extensions.py` using `key_func=get_remote_address` alongside `werkzeug.middleware.proxy_fix.ProxyFix` (`TRUST_PROXY_HOPS`).

- **In-Memory Storage:** The rate limiter defaults to in-memory storage (`memory://`).
- **Render Deployment & Worker Count:** Render runs **1 Gunicorn worker process** (`-w 1`) on its free web service tier. Because there is only a single worker process running, in-memory rate limiting is consistent and avoids disjoint state across multiple worker memory spaces.
- **Multi-Worker / Horizontal Scaling:** If the deployment scales up to multiple Gunicorn workers (`-w > 1`) or multiple Render service instances, rate limiting state must be centralized by setting `RATELIMIT_STORAGE_URI` to a Redis instance (e.g., Upstash or Redis Cloud).

---

## Authentication & Token Revocation

- **Storage:** JWT stored in `httpOnly` secure cookies with CSRF double-submit tokens.
- **Token Expiry:** Configurable access token lifetime controlled by `JWT_ACCESS_TOKEN_HOURS` (defaults to 4 hours).
- **Logout Revocation:** Revoked tokens are persisted in the `token_blocklist` table (`TokenBlocklist` model with unique, indexed `jti`, `token_type`, `created_at`, `expires_at`).
- **Fail-Closed Policy:** `@jwt.token_in_blocklist_loader` checks the blocklist on every authenticated request. If the database lookup throws an error or connection failure, the check logs the exception and **fails closed** (treats the token as revoked), preventing unauthorized requests from bypassing security during database degradation.
- **Auto-Pruning:** On logout, expired entries in `token_blocklist` are cleaned up to prevent unbounded table growth.

---

## Security & Reliability Controls

- **Reverse-Proxy IP Attribution:** `ProxyFix(app.wsgi_app, x_for=_hops, x_proto=1, x_host=1)` with startup validation of `TRUST_PROXY_HOPS` (configured to `2` for Vercel -> Render).
- **Open-Redirect Mitigation:** `GET /uploads/<path:filename>` strictly validated via `urllib.parse.urlsplit` allowing redirects only to HTTPS `res.cloudinary.com` with no userinfo.
- **Input Sanitization & Escaping:** All user-supplied fields in transactional vet/admin emails escaped with `html.escape()`.
- **Information Disclosure Protection:** Raw inference exceptions caught and sanitized to generic `"Image analysis failed. Please try again."` while capturing full tracebacks in server-side logs.
- **Fail-Loud Startup Guarantees:** Server raises `RuntimeError` at startup if `DATABASE_URL` is omitted, eliminating silent SQLite fallback. `JWT_SECRET_KEY` enforced $\ge 32$ chars. `FIXED_ADMIN_PASSWORD` required for admin seeding.
- **PII Protection:** Dispatched notifications reference `NGO {ngo.id}` rather than plaintext email addresses in failure logs.
- **Password Policy:** `MIN_PASSWORD_LENGTH = 8` strictly enforced on registration and password updates.
- **Pet Status Validation:** `status` enumeration strictly validated against `{'available', 'adopted', 'pending'}`.
- **Gated Diagnostic Route:** `/api/_debug/ip` disabled by default (returns 404) unless `DEBUG_IP_ROUTE=true` is explicitly configured; never returns headers, cookies, or secrets.
- **Dependency Pinning:** Reproducible dependencies pinned in `requirements.txt` (`cloudinary==1.46.0`, `requests==2.33.1`, `resend==2.42.0`).
- **Test Coverage:** Full test suite of 60 automated tests passing in `tests/`.
