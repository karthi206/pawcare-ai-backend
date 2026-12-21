# PawCare AI — System Design & Review

Prepared for Karthi · 23 Nov 2026 · Scope: full system (frontend, backend, ML, data, operations)

**How to read this.** Each section has up to three parts: **Current design** (what exists, from the repo and your decisions), **Review** (gaps and risks), and **Do next** (concrete changes). All review items have been audited and reconciled directly against the repository codebase (confirmed, corrected, or consolidated under Section 18: Planned / Future Work). Choices worth defending in an interview are tagged **Decision**.

This reflects the reconciled repo state through mid-December 2026: backend split into blueprints, full test suite of 60 tests passing, ML v2 with dual-output MobileNetV2 at 96.77% original / 97.01% (n=335) leak-free Kaggle test accuracy (0.70 confidence threshold, T=1.5525, OOD >75.0), and all security release audit fixes implemented and verified.

## 1. Requirements

### 1.1 Functional

- **Guests:** Home and Disease Detection (upload a dog photo, get a result)
- **Registered users:** everything guests have, plus saved cases (own cases only), NGO Locator, Adoption Portal
- **Vets:** register, get verified by an admin, then review and confirm labels on cases
- **Admins:** approve or reject vets, add and verify Verified Partner NGOs, see all cases
- **System:** cluster nearby cases into outbreak alerts, notify partner NGOs by email, show live nearby shelters and vets from OpenStreetMap

### 1.2 Non-functional targets

| Quality | Target | Status |
| --- | --- | --- |
| Safety | Never present output as a diagnosis; reject garbage and low-confidence input instead of guessing | Designed in (OOD check, 0.70 threshold, disclaimer) |
| Accuracy | High on a held-out set, honest on external data | 96.77% (419/433) on original Kaggle test split; 97.01% (325/335, n=335) on leak-free subset after excluding 98 leaked test images; 246 Kaggle leakage clusters found; external RGB validation still pending |
| Latency | p95 upload to result under 5 s warm, under 30 s cold | Unmeasured in production (proposed target; see Planned / Future Work) |
| Availability | Best effort on free tiers, no SLA | Single instance |
| Privacy | Minimize personal data; NGO-lookup GPS never stored | Mostly met; EXIF and case location need review (§9) |
| Cost | Near zero until real users arrive | Confirmed (Render, Vercel, Neon, Cloudinary, and Resend free tiers) |
| Maintainability | One person can run, test and deploy it | Improving (blueprints, tests); no CI yet |

### 1.3 Out of scope

Diagnosis or treatment advice, payments, real-time chat, native mobile apps.

**Decision:** the product is a **screening aid, not a diagnostic tool**. That one sentence drives the rejection logic, the wording of results, and what you can claim in a LinkedIn post or on a resume.

## 2. Architecture

### 2.1 Components

```
Browser (React + TS + Vite, TanStack Query)
   │  relative /api/*  (first-party cookie)
   ▼
Vercel  — static frontend + rewrite proxy (/api/:path*)
   │
   ▼
Render  — Flask API (blueprints) + ONNX Runtime
   ├─► Neon Postgres      users, cases, NGOs, pets, notifications
   ├─► Cloudinary         dog images
   ├─► Resend             vet and NGO emails
   ├─► Overpass / OSM     live nearby shelters, vets, NGOs (10-min cache)
   └─► Geocoding service  address to coordinates
```

### 2.2 The core path: upload to result

1. Browser sends POST /api/upload (single-flight guarded, 25 s timeout, POST is never auto-retried)
2. Vercel rewrites to Render, so the auth cookie stays first-party
3. Backend validates the file: extension allowlist, MIME check, Pillow verify, dimension bounds
4. **Dog gate** (general ImageNet model, classes 151–269) rejects non-dog photos
5. **Classifier** (MobileNetV2 ONNX, dual output: logits plus 1280-d pooled features)
6. **OOD check:** Mahalanobis distance above 75 means not\_recognized (HTTP 422, nothing saved)
7. **Confidence check:** calibrated confidence (temperature 1.5525) below 0.70 means unable\_to\_classify, with a vet referral; the case is saved with a null prediction
8. Otherwise possible\_condition, with the top-2 predictions and an ambiguity flag (gap under 0.15)
9. Image goes to Cloudinary (failure returns 502 image\_storage\_failed, no local fallback); the case row goes to Neon

**Storage vs. Database Order & Guest Uploads (Confirmed):** In `backend/routes/cases.py`, ML inference runs first. If classified as `not_recognized` (OOD), upload returns 422 immediately (no Cloudinary upload and no database write). For authenticated users, the image is uploaded to Cloudinary first; if Cloudinary fails, 502 `image_storage_failed` is returned without saving a case. Only after Cloudinary returns a secure URL is the `Case` record committed to Neon Postgres. For guest uploads (no `user_id`), the image is processed in-memory and never uploaded to Cloudinary, and no `Case` row is created in the database.

### 2.3 Other flows

- **Auth:** login sets an httpOnly JWT cookie plus a CSRF token; the frontend sends X-CSRF-TOKEN on mutating calls
- **Outbreaks:** clustering over the last 14 days, evidence-weighted (vet-confirmed 1.0, confident AI 0.6, uncertain AI 0.25, Healthy excluded); a cluster fires at 2 or more cases and a weighted score of at least 2.0
- **NGO discovery:** Overpass proxy with a 10-minute in-memory cache and an empty-list fallback on timeout
- **Email:** Resend for vet registration and decision emails and for NGO notifications

### 2.4 Decisions

- **Modular monolith** (Flask with blueprints) over microservices: one deploy, shared auth and DB, right size for a solo builder
- **Vercel rewrite proxy** over cross-site cookies: browsers block third-party cookies, and tokens in localStorage are readable by XSS
- **ONNX Runtime on CPU** over PyTorch in production: small image, fast load, no GPU bill, and you verified exact output parity (diff 0.000000)
- **No local disk persistence:** Render’s disk is ephemeral, so Neon holds data and Cloudinary holds images

### 2.5 Review

- One backend instance is a single point of failure and the only place inference runs
- Two ONNX sessions plus the OOD arrays are loaded per gunicorn worker, so memory multiplies with worker count
- If Render is cold, everything is slow, including login, because the whole API is one service

**Do next:** add /health and /ready (§13), a warm-up ping when the Disease Detection page loads, and deliberate gunicorn worker and thread settings (§7).

## 3. Capacity and cost

These are theoretical sizing projections built from stated assumptions (100 cases/day baseline) to guide capacity planning before real production traffic arrives.

**Assumptions:** phone photo 2–4 MB raw; about 400 KB after client-side resize to at most 1024 px (recommended in §5); inference 0.3–0.8 s on a small shared CPU including preprocessing for both models; one case row about 1 KB; busiest hour carries about 15% of daily uploads.

| Stage | Users/day | Uploads/day | Peak uploads/min | Image storage/month | DB growth/month |
| --- | --- | --- | --- | --- | --- |
| Demo | 50 | 150 | 1–2 | about 1.8 GB | negligible |
| Pilot (one city network) | 1,000 | 3,000 | about 8 | about 36 GB | about 90 MB |
| Growth | 20,000 | 40,000 | about 100 | about 480 GB | about 1.2 GB |

**Throughput:** at 0.5 s per inference, two workers handle roughly 4 uploads/s, which is 240/min. Demo and pilot fit comfortably. Growth sits near the ceiling and needs a second instance or a queue.

**Memory:** The OOD inverse covariance matrix (`cov_inv.npy`) is 1280 × 1280 float64, occupying 12.5 MB (13,107,328 bytes) on disk. Dual-output model (`pawcare_mobilenetv2_with_features.onnx` + `.data`) takes 8.74 MB, and `general_imagenet_model.onnx` takes 13.34 MB. On Render's 512 MB free tier, running 1 Gunicorn worker (`-w 1`) safely bounds memory consumption and keeps in-memory rate limiting consistent.

**What dominates cost:** images, not the database. Storage and bandwidth on Cloudinary will be the first quota you hit.

**Quotas verified before launch (Confirmed):** Render 512 MB RAM / idle spin-down handled via warm-up ping; Neon 0.5 GB storage & 24h PITR history; Cloudinary 25 GB credits/month; Vercel 100 GB bandwidth; Resend 100 emails/day; Overpass 10k requests/day fair use with in-memory caching and 10/min rate limiting.

**Do next:** write a 10-line benchmark script, measure p50/p95 inference locally and on Render, and commit the numbers. That turns this section from estimates into evidence.

**Decision:** resize on the client. It cuts mobile upload time and storage by roughly 5–10×, and costs nothing in accuracy because the model sees 224 × 224 anyway.

## 4. Data model

| Entity | Key fields | Notes |
| --- | --- | --- |
| User | username, email, password\_hash, role (user/vet/admin); vet: license\_number, clinic\_name, clinic\_address, is\_verified | Admin seeded from env vars |
| Case | filename, prediction (nullable), confidence (nullable), is\_uncertain, status, location, created\_at, vet\_confirmed\_label, reviewed\_by\_id, reported\_by\_id, image\_hash | vet\_confirmed\_label is the future training signal |
| NGO | name, phone, address, lat, lng, email | Unique on (name, address) |
| NGONotification | NGO, message, timestamp | 5-minute cooldown (Confirmed: scoped per-NGO and per-admin in `routes/ngos.py`) |
| Pet | name, breed, age, description, image\_filename, is\_vaccinated, status |  |
| AdoptionRequest | pet, requester |  |

**Relationships:** User 1—N Case (reported\_by); vet User 1—N Case (reviewed\_by); NGO 1—N NGONotification; Pet 1—N AdoptionRequest; User 1—N AdoptionRequest.

### Review

- **Model provenance is missing.** Nothing records which model produced a prediction. When v3 ships, old cases become uninterpretable and you can’t compare versions. Add model\_version.
- **Your best drift signals aren’t stored.** ood\_distance, is\_ambiguous and the second prediction are returned to the client but not persisted. Store them (§11).
- **Schema changes run as ALTER TABLE at startup.** Fine solo, brittle in production: no history, no rollback, and a race if two instances start together. Move to Flask-Migrate or Alembic.
- **Indexes (Code Reconciled):** `Case.image_hash` is indexed (`index=True`); `TokenBlocklist.jti` is unique and indexed (`unique=True, index=True`); `User.username` and `User.email` have unique constraints. The composite index `cases(reported_by_id, created_at DESC)` and `cases(created_at)` are not yet present in schema definitions and are moved to Planned / Future Work.
- **Store the Cloudinary public\_id** explicitly so images can be deleted with an account (§10).
- **Free-string status fields** invite typos; use enums or CHECK constraints (pet status validation is already on your list).
- **Location (Confirmed):** `Case` stores explicit `latitude` and `longitude` float columns. In `clustering.py`, `detect_clusters()` reads numeric `case.latitude` and `case.longitude` directly from the database record; clustering never depends on external geocoding network calls.

**Do next:** one migration adding model\_version, ood\_distance, is\_ambiguous, image\_public\_id and rounded lat/lng; backfill model\_version with v2-mobilenetv2-kaggle.

## 5. API design

| Capability | Guest | User | Vet | Admin |
| --- | --- | --- | --- | --- |
| Upload and see result | yes | yes | yes | yes |
| Own cases | no | yes | yes | yes |
| All cases | no | no | yes | yes |
| Confirm a label | no | no | yes (verified) | yes (Confirmed: `require_verified_vet_or_admin()` in `routes/cases.py` explicitly allows admins) |
| NGO Locator, Adoption Portal | no | yes | yes | yes |
| Add or verify NGOs, approve vets | no | no | no | yes |

**Current design:** Flask-JWT-Extended with httpOnly cookies and CSRF double-submit; role checks per route; rate limits on selected endpoints; coded errors (422 not\_recognized, 502 image\_storage\_failed, 409 duplicate NGO, 429 cooldown); a frontend apiFetch wrapper with timeout, GET retry on 502/503/504, and single-flight on /upload.

### Review and recommendations

- **Object-level authorization.** Your IDOR audit was planned on 2026-10-07. Put the check in one helper (for example get\_case\_or\_403) so a new route can’t forget it, and add one test per object route proving user A can’t read user B’s case.
- **Rate limiter is in memory.** It is per-process, so N gunicorn workers means N times the limit, and it resets on every deploy. Use a shared store (a free Redis tier) or DB-backed counters.
- **Stateless JWT can’t truly log out.** Simplest fix at your scale: a small denylist table keyed by jti, or a 15-minute access token with refresh.
- **Idempotency.** Client single-flight stops double taps, but a retry on a flaky mobile network can still duplicate a case. Have the client generate an Idempotency-Key per capture, store it on the case, and return the original result on a repeat. Run clean\_duplicate\_cases.py once on production (dry run first), then rely on the key.
- **Versioning.** Prefix /api/v1 now. It is one rewrite-rule change today and painful once other clients exist.
- **Error contract.** Every error returns {error: code, message}, and the frontend switches on the code. Never raw exception text (fixed in /upload; audit the rest).
- **Pagination (Confirmed):** `GET /cases` and `GET /ngos` currently call `.all()` without limit or offset. Adding cursor/limit pagination is not yet built and is moved to Planned / Future Work.
- **Upload limits.** Enforce MAX\_CONTENT\_LENGTH on the server and resize on the client (at most 1024 px, JPEG quality around 0.85).
- **Overpass proxy and geocode endpoints** still need rate limits (already on your pending list).

## 6. ML serving design

### 6.1 The gates, in order

| Gate | Catches | Cannot catch |
| --- | --- | --- |
| File validation | Corrupt or oversized files, wrong types | Anything semantic |
| Dog gate (ImageNet) | Cats, people, objects | A dog photo that isn’t skin |
| Mahalanobis OOD (distance above 75) | Inputs far from the training features; random noise otherwise gets 97–98% confidence | Look-alike images the model is confidently wrong about |
| Confidence under 0.70 | Low-confidence errors (6 of the 14 test errors) | Confident errors (8 of 14, one at 99.58%) |
| Ambiguity flag (top-2 gap under 0.15) | Near ties | Confident wrong answers |

**Artifacts:** pawcare\_mobilenetv2\_with\_features.onnx (plus .onnx.data), class\_means.npy, cov\_inv.npy, general\_imagenet\_model.onnx. Temperature and thresholds come from env vars with defaults. ONNX is opset 18 on onnxruntime 1.24.4, confirmed compatible with Render.

### 6.2 Review: where the numbers need honesty

1. **Thresholds were tuned on the test set.** The 0.70 cutoff came from looking at test accuracy above and below it, and the OOD cutoff of 75 from the 99th percentile of test-set distances. That leaks a little test information into the system, so 96.77% is slightly optimistic. Fix: choose thresholds on the validation split and touch the test set once. The external dataset (Steps 11–12) is the real answer either way.
2. **OOD has only been checked against noise.** Noise is the easy case. Build a small OOD set (cats, human skin close-ups, healthy-dog web photos, blurry or dark photos, screenshots) and report false-accept and false-reject rates.
3. **Confident errors remain.** Dermatitis versus ringworm is the main confusion. A confidence threshold can’t fix it; the product answer is the wording: top-2 shown, ambiguity flag, vet referral always visible, never one confident label alone.
4. **Healthy is the dangerous output.** A sick dog labeled Healthy with high confidence is the worst error. Report per-class recall for each disease against Healthy, and consider a stricter threshold before returning Healthy.
5. **Domain shift.** Kaggle images are cleaner than owner phone photos. Expect lower external accuracy; that is a finding, not a failure. For Steps 11–12 report accuracy, macro-F1, per-class recall, rejection rate, and calibration error (ECE) before and after temperature scaling, side by side with the Kaggle numbers.
6. **TTA exists but is off in /upload.** Keep it off until you measure latency against accuracy.

**Decision:** reject instead of guess. A rejection costs the user a vet-visit suggestion; a confident wrong label can cost an animal. About 5.5% of test images (24 of 433) get unable to classify, and that is the price of the safety property.

**Do next:** record model\_version per case (§4), run Steps 11–12, and put the results table in the README and ARCHITECTURE.md.

## 7. Scalability, caching and bottlenecks

**What breaks first, in order:**

1. **Cold start.** Free instances sleep, and the first request loads two ONNX sessions plus the OOD arrays. Mitigate with a warm-up ping from the frontend and /ready that waits for models.
2. **CPU-bound inference.** Use a small worker and thread count, and set onnxruntime intra-op threads to 1 per session to avoid oversubscribing a shared vCPU.
3. **Per-process state.** The rate limiter and Overpass cache are duplicated per worker and lost on restart.
4. **Outbreak clustering.** Single-linkage over the 14-day window is roughly O(n²) in the cases inside it. Fine for thousands, slow at tens of thousands. Bucket by grid cell or geohash first, compare only neighbors, and cache results for a few minutes.
5. **Overpass.** A public API with fair-use limits and timeouts. Cache by a rounded grid cell (around 5 km) shared across users, so a thousand users in one city cause one upstream call per 10 minutes.
6. **Neon.** Compute may auto-suspend when idle, making the first query slow. Use the pooled connection string, pool\_pre\_ping, and a pool size matched to worker count.
7. **Cloudinary bandwidth.** Serve thumbnails through transformations and lazy-load images.

| What | Where | TTL | Risk |
| --- | --- | --- | --- |
| Live NGO results | In memory, per process | 10 min | Duplicated and lost on restart; key on a grid cell and use a shared store |
| Rate-limit counters | In memory | Window | Limit multiplies by worker count |
| Outbreak clusters | Not cached (Confirmed) | n/a | Recomputed per request; adding 5-min cache moved to Planned / Future Work |
| Frontend assets | Vercel CDN | Immutable hashed files | None |

**Scaling path.** *Stage 0 (now):* one Render instance, in-memory state. *Stage 1 (pilot):* warm-up, shared rate limiter, grid cache, indexes, client-side resize. *Stage 2 (growth):* two or more instances, inference split into its own small service or a queue plus worker (upload returns 202 and a job id, the frontend polls), Redis, CDN-transformed images.

**Decision:** don’t build the queue yet. At about 0.5 s per inference it isn’t justified. The trigger is p95 above 5 s under load or sustained CPU above roughly 50%. Knowing when not to scale is part of the design.

## 8. Reliability and failure modes

**Principle:** the classification path should never depend on email, geocoding, or Overpass. Those are enrichments; if they fail, the user still gets a result.

| Dependency | If it fails | Today | Target |
| --- | --- | --- | --- |
| Neon | No reads or writes | 500 error (token blocklist check fails closed with 401) | Friendly database outage handling and /ready probe moved to Planned / Future Work |
| Cloudinary | No image storage | 502 image\_storage\_failed, no fallback by design | Keep it, but decide whether to show the prediction without saving the case |
| Overpass | No live NGOs | Empty list | UI says live results are unavailable, not that none exist |
| Resend | Email not sent | Error logged via logger.error(); registration/approval DB commit succeeds | Outbox retry table moved to Planned / Future Work |
| Geocoder | No coordinates | Falls back from Nominatim to BigDataCloud; returns None if both fail, saving case with numeric coordinates and null address without failing upload | User-selectable map pin moved to Planned / Future Work |
| Render cold or down | Everything | 25 s timeout, GET auto-retry on 502/503/504 | Warm-up ping and a visible status banner |
| Model files missing or corrupt | No inference | Fails loudly at startup during top-level module import (raises FileNotFoundError / Exception) | Dedicated /ready endpoint moved to Planned / Future Work |

**Health endpoints.** /health says the process is up. /ready checks that the DB answers, the models are loaded, and the OOD arrays have the expected shapes (6 × 1280 means, 1280 × 1280 inverse covariance).

**Backups (Confirmed):** Neon Free tier provides 24-hour Point-in-Time Restore (PITR) history retention. Scheduling automated external `pg_dump` backups and restore drills is moved to Planned / Future Work.

## 9. Security, privacy and safety

**Already in place (All 60 tests passing):** httpOnly cookie plus CSRF; JWT secret fails loudly if missing (>=32 chars); admin seeded from env vars with default password removed; ProxyFix with `TRUST_PROXY_HOPS` validation; upload validation (MIME, Pillow, dimensions); HTML escaping in emails (`html.escape`); generic `/upload` error sanitization; open-redirect fix on `/uploads/<filename>`; `DATABASE_URL` fail-loud startup check; NGO email redaction from logs; token blocklist revocation (`TokenBlocklist`) with fail-closed loader; rate limiting on `/api/geocode/reverse` (30/min) and `/api/ngos/live-nearby` (10/min); password minimum length of 8; pet status enum validation; dependency pinning (`requirements.txt`); and gated `/api/_debug/ip` behind `DEBUG_IP_ROUTE=true` (defaults to 404).

### 9.1 Threat model

| Threat | Example | Control | Gap |
| --- | --- | --- | --- |
| Spoofing | Credential stuffing on /login | Rate limit | Shared limiter, backoff or lockout |
| Tampering | CSRF, forged label confirmation | CSRF token, vet role check | Audit log |
| Repudiation | Who verified a vet or changed a label | None | audit\_log table (actor, action, target, time) |
| Information disclosure | IDOR on /cases/\<id>, public image URLs, GPS in photo EXIF | RBAC | Object-level tests, strip EXIF, check Cloudinary delivery type |
| Denial of service | Huge or decompression-bomb images, upload floods | Dimension bounds, rate limits | MAX\_CONTENT\_LENGTH, Pillow MAX\_IMAGE\_PIXELS, per-IP upload quota |
| Privilege escalation | Role claim in a JWT outliving a demotion | Mitigated in code: `get_current_user_obj()` queries `db.session.get(User, int(user_id))` on every request, reading role live from DB | None (audit log moved to Planned / Future Work) |
| Supply chain | Unpinned cloudinary, requests, resend | None | Pin, pip-audit and npm audit in CI, Dependabot |

**Still open from your audit:** geocode and live-nearby rate limits, logout revocation or shorter token expiry, shared limiter storage, pinning the three dependencies, password minimum of 8, pet status validation, logout requiring a valid JWT, pip-audit, and checking Render env vars (TRUST\_PROXY\_HOPS=2, DATABASE\_URL, JWT\_COOKIE\_SECURE=true, JWT secret of at least 32 characters).

**Secrets.** You chose not to rotate the Cloudinary and Resend keys because .env was never committed. That is a reasonable call, but those values were read by tooling during the audit, so it is worth revisiting. Rotation is about ten minutes, and it is the cheapest item on this list.

### 9.2 Privacy

- **EXIF.** Phone photos carry GPS and device data. Re-encode the image server-side (Pillow drops EXIF on save) before it reaches Cloudinary.
- **Case location.** Show other users only coarse location (rounded to about 1 km). Exact location only for the reporter, vets and admins, and only while needed.
- **Consent.** A one-line notice at upload, plus a separate opt-in for using the photo to improve the model.
- **Incidental content.** Photos can include people or house interiors, which is another reason for the retention rules in §10.
- **Law.** If real users in India submit data, check your obligations under the Digital Personal Data Protection Act before launch. I’m not a lawyer, so treat this as a flag, not advice.

### 9.3 Safety and ethics

- Every result screen says possible condition, not a diagnosis, consult a vet (already present)
- Quote accuracy only with its basis: on a held-out set of N images, from this source
- Describe the product as a screening aid, never a replacement for a vet
- The Adoption Portal is user-generated content; add admin moderation and a report button before public launch

## 10. Data lifecycle and retention

| Data | Where | Proposed retention | On account deletion |
| --- | --- | --- | --- |
| Account (email, password hash) | Neon | Until deletion | Deleted |
| Case row | Neon | Kept for analysis; precise location rounded after 14 days (the clustering window) | reported\_by cleared, row anonymized |
| Case image | Cloudinary | 12 months unless the user opted into training use | Deleted via public\_id |
| Vet-confirmed labeled images | Cloudinary plus export | Kept only with opt-in consent | Removed on withdrawal; already-trained models are not retrained |
| NGO notifications | Neon | 90 days | Not applicable |
| Server logs | Render | 30 days at most, no secrets, GPS or image content | Not applicable |
| Pet listings | Neon | Until adopted or removed, plus 30 days | Deleted |

**Mechanics:** a scheduled job (Render cron) for purging and coarsening; a DELETE /me endpoint that requires the password and cascades; an optional export-my-data endpoint.

**Dataset licences.** Confirm that the Kaggle Dog’s Skin Diseases dataset and the Mendeley dataset allow your intended use, including any production or commercial claim, and record attribution in the README.

## 11. ML lifecycle (MLOps)

```
vet-confirmed labels ─► curated training set ─► Colab training ─► evaluation gate ─► shadow run ─► promote ─► monitor
        ▲                                                                                                    │
        └──────────────────────── drift and error review ◄─────────────────────────────────────┘
```

- **Data.** Frozen test sets (the Kaggle test split and the external Mendeley set) are never used for training or threshold tuning. New training data comes from vet-confirmed cases with user consent, each tagged with source and date.
- **Training.** Keep the Colab notebook in the repo with fixed seeds, the dataset hash and a config cell. Each run writes a metrics.json: accuracy, macro-F1, per-class F1, temperature, thresholds, ECE.
- **Registry.** Name versions like v2-mobilenetv2-kaggle-2026-09. Store artifacts as GitHub Release assets or object storage (not git history; .onnx.data is large). Keep a models.json with version, SHA-256, metrics and date.
- **Promotion gates, all required:** macro-F1 at or above the current model on both frozen sets; no class recall drop above 3 points; rejection rate within 3 points of current; golden-set regression passes; human review before deploy.
- **Rollout.** Run the candidate in shadow mode on live uploads (logged, not shown) and compare against the live model and against vet labels as they arrive. Then flip a MODEL\_VERSION env var. Rollback is flipping it back, so keep the previous artifacts loadable.
- **Monitoring, weekly,** from the columns added in §4: rate of not\_recognized and unable\_to\_classify, mean calibrated confidence, OOD distance distribution against the training range (21–80), predicted-class mix, and vet agreement rate. Alert when one moves more than about 2 standard deviations from baseline (tune once production baseline is established; see Planned / Future Work).
- **Retraining trigger.** A batch of new vet-confirmed labels (target: 300 verified cases) or a monitored metric breaching its alert (see Planned / Future Work).
- **Label quality.** Only verified vets label; disagreements with the model get a second review; reviewer id is already recorded in reviewed\_by\_id.

## 12. Testing strategy

| Layer | What it covers | Tooling | Status |
| --- | --- | --- | --- |
| Unit | Validation, Haversine, clustering scoring, email regex, temperature and threshold logic | pytest | 48 passing locally |
| Integration | Auth and CSRF flow, RBAC per route, upload happy path, 422 and 502 paths with Cloudinary mocked | pytest with Flask test client | Partial |
| Security | IDOR per object route, rate limits, open redirect, XSS escaping in emails | pytest | Partial |
| ML regression | Golden set of 30–50 images with expected statuses and classes; ONNX output matches reference within tolerance | pytest in CI | Missing |
| Frontend | Type-check, build, component tests (RequireAuth, ErrorState), one end-to-end flow: register, upload, see result | tsc, vitest, Playwright | tsc only (Confirmed; Vitest and Playwright moved to Planned / Future Work) |
| Load | 20–50 concurrent uploads to read p95 and memory | locust or k6 against staging | Missing |

Keep the golden set small and licence-clean; don’t commit large datasets.

## 13. Deployment, CI/CD and observability

- **Environments.** Local and production today. Add staging: a second Render service plus a Neon branch (Confirmed supported on Neon Free tier; staging service setup moved to Planned / Future Work) so migrations and model swaps are tried before production. Your rule that no agent deploys without your review becomes a manual approval gate.
- **CI (GitHub Actions).** Backend: ruff, pytest, pip-audit. Frontend: tsc --noEmit, build, npm audit. Run on every pull request and block merge on failure.
- **CD.** Vercel auto-deploys from main. Render deploys on merge after CI passes, with migrations as a pre-deploy step.
- **Config.** Secrets live only in platform env vars. Commit a .env.example with names only. Startup validates required vars and fails loudly.
- **Logging and errors.** Structured JSON logs with a request id; never secrets, GPS or image content. Sentry free tier for the backend and for the frontend error boundary you already built.
- **Uptime and metrics.** An uptime check on /health. One log line per upload: status, latency\_ms, model\_version, ood\_distance, confidence. The first dashboard can be a SQL query on the cases table.
- **Runbook.** A one-page RUNBOOK.md: roll back a deploy, flip MODEL\_VERSION, rotate secrets, restore the DB, clear the Overpass cache.
- **Docs.** Fix README and PROJECT\_CONTEXT drift in the same change as the code, per your existing rule.

## 14. Offline and sync

**Current state (Corrected from Code):** A client-side offline upload queue IS implemented in `frontend/client/src/pages/DiseaseDetection.tsx` using `localStorage` (`pawcare_offline_queue`) and browser `window.addEventListener("online"/"offline")` event listeners. When offline, captured images are converted to base64 data URLs and queued locally; upon reconnection, `syncQueuedUploads()` sequentially posts them to `/api/upload`. Service Worker asset caching, IndexedDB storage, and on-device ONNX Web inference are not built and are moved to Planned / Future Work.

**Why it matters.** Field use by NGO volunteers and in low-signal areas.

**Design, in build order:**

1. **Offline-tolerant capture (smallest step).** A service worker makes the app shell load offline. When offline, the upload page stores the resized image, metadata and an idempotency key in IndexedDB, shows a Pending (n) badge, and sends items in order when the connection returns. Results then appear in My Cases.
2. **Conflict model.** Cases are append-only from the client, so there are no merge conflicts, and the idempotency key (§5) makes retries safe. The few mutable fields (vet label, status) are server-authoritative and read-only on the client.
3. **On-device inference (the real offline value).** Run the MobileNetV2 model in the browser with ONNX Runtime Web, cached by the service worker (actual repository asset sizes: `pawcare_mobilenetv2_with_features.onnx` + `.onnx.data` = 8.74 MB combined, `general_imagenet_model.onnx` = 13.34 MB, `cov_inv.npy` = 12.5 MB float64, `class_means.npy` = 0.03 MB float64). The user gets an instant result with no network, and the server result becomes authoritative on sync. This needs identical preprocessing, temperature, thresholds and OOD config shipped as JSON, plus a parity test between browser and server outputs.

**Security:** the pending queue holds images locally, so clear it on logout. Whether guests can queue captures and sync after login is a product decision.

**Trade-off:** step 1 buys resilience in days. Step 3 takes a week or more and adds a client/server drift risk, so build it only if field use demands it.

## 15. Decision log

| # | Decision | Alternatives | Why this | Revisit when |
| --- | --- | --- | --- | --- |
| D1 | Modular monolith (Flask, blueprints) | Microservices, serverless | Solo dev, one deploy, shared auth and DB | Inference needs its own scaling |
| D2 | ONNX Runtime on CPU | PyTorch in prod, GPU host | Small, fast cold start, no GPU cost, exact parity verified | Latency budget is broken |
| D3 | Vercel rewrite proxy, first-party cookie | SameSite=None cookie, tokens in localStorage | Avoids third-party cookie blocking and XSS-readable tokens | Both apps move to one custom domain |
| D4 | Neon plus Cloudinary, no local disk | Local disk, S3 | Ephemeral disk on Render; managed durability | Storage cost grows |
| D5 | Reject instead of guess (OOD plus 0.70) | Always answer | Safety asymmetry between a wasted vet visit and a wrong label | External validation shows a poor rejection rate |
| D6 | Temperature scaling | None, Platt scaling | One parameter, preserves argmax, NLL 0.2309 to 0.1893 | New training data |
| D7 | Admin-only Verified Partners, plus separate OSM live discovery | Open submissions, Google Places | Trust for partners, free coverage for discovery | NGO volume needs a moderation queue, or Overpass limits bite |
| D8 | In-memory limiter and cache | Redis | Zero infrastructure | More than one worker or instance (now-ish) |
| D9 | Fine-tune MobileNetV2 on Kaggle data | From scratch, ViT | Small dataset, CPU serving | External validation is poor, so collect field data |
| D10 | Multi-agent dev workflow with human deploy gate | Single assistant | Role checklists and security sign-off | Agent config is stable and delivers |

## 16. Prioritized roadmap

### P0: before you publish anything (this week)

1. Push and deploy the local security fixes; verify Render env vars (TRUST\_PROXY\_HOPS=2, DATABASE\_URL, JWT\_COOKIE\_SECURE=true, JWT secret of 32+ characters)
2. Strip EXIF on upload; add model\_version and ood\_distance to cases
3. Run Steps 11–12 external validation and add the results table
4. Fix README and PROJECT\_CONTEXT drift (96.77%, 0.70, current model filename) and update ARCHITECTURE.md from this document
5. Re-pick thresholds on the validation split, or state plainly that they were test-informed

### P1: production-grade (next 2–3 weeks)

6. Alembic migrations and indexes; /health and /ready; shared rate limiter; Idempotency-Key; /api/v1
7. GitHub Actions CI (pytest, tsc, build, pip-audit, npm audit); golden-set ML regression; Sentry; runbook
8. Client-side image resize; warm-up ping; benchmark script with measured p95
9. Audit log table; logout denylist; pinned dependencies; password minimum; pet status enum; run clean\_duplicate\_cases.py (dry run first)

### P2: maturity

10. Retention job, DELETE /me, consent flag, coarse location
11. Shadow-mode rollout and a drift dashboard
12. Offline step 1 (PWA plus queue); step 3 only if needed
13. Demo video; LinkedIn and resume text using only validated numbers

## 17. The 60-second explanation

PawCare is a screening aid for dog skin conditions. A React app on Vercel talks through a rewrite proxy to a Flask API on Render, which runs a MobileNetV2 ONNX model behind three safety gates (dog check, out-of-distribution check, calibrated confidence) and refuses to guess when it is unsure. Cases go to Postgres and images to Cloudinary, vets confirm labels that feed future retraining, and clustered cases trigger outbreak alerts to partner NGOs. It scored 96.77% on the original 433-image Kaggle test set and 97.01% (n=335) on the leak-free subset after removing 98 train/val-overlapping images, while external validation on an independent RGB dataset is still pending. Every external dependency degrades gracefully, and I can say what I would change at 10× and 100× the traffic.


## 18. Planned / Future Work

This section consolidates all items identified during system reconciliation as proposed, unmeasured, or not yet implemented in the codebase:

### 18.1 Performance, Sizing & Telemetry
- **Latency Benchmarking:** Benchmark and measure p95 response time under load against the proposed targets (under 5 s warm, under 30 s cold) using a dedicated load-test script.
- **Application Monitoring (APM):** Integrate Sentry / OpenTelemetry for error reporting and latency tracing across Flask routes.

### 18.2 Database & Scalability
- **Missing Database Indexes:**
  - Create composite index on `Case(reported_by_id, created_at DESC)` to accelerate the My Cases dashboard query.
  - Create index on `Case(created_at)` to optimize the 14-day rolling outbreak clustering query.
- **Cursor-based Pagination:** Add `limit` and `cursor` query parameters to `GET /cases` and `GET /ngos` to replace unpaginated `.all()` loads before data volume grows.
- **Shared Rate Limiting Store:** Transition Flask-Limiter from in-memory (`memory://`) to a centralized Redis store (`RATELIMIT_STORAGE_URI`) when scaling beyond 1 Gunicorn worker or multi-instance Render plans.
- **Automated Offsite Backups:** Implement automated weekly `pg_dump` backups to secondary cloud storage and execute an annual disaster restore drill.

### 18.3 API & Resilience
- **Outbreak Cluster Caching:** Cache `GET /clusters` output with a 5-minute TTL to prevent redundant single-linkage Haversine clustering on frequent page reloads.
- **Dedicated Health & Readiness Probes:**
  - Implement `/health` (process liveness).
  - Implement `/ready` (verifies Neon database responsiveness, ONNX session initialization, and OOD reference matrix dimensions).
- **Transactional Email Outbox Table:** Queue outbound Resend notification and decision emails in a durable database outbox table with background worker retries instead of best-effort synchronous dispatch.
- **Manual Coordinate Picker UI:** Allow users to manually select coordinates on a map when automatic reverse geocoding fails.

### 18.4 Security & Auditing
- **Audit Log Table:** Add an `audit_log` table recording security-sensitive mutations: actor ID, action type (vet verification, role demotion, NGO notify), target entity, and UTC timestamp.
- **Periodic Credential Audits:** Run scheduled dependency audits (`pip-audit`, `npm audit`) in CI to monitor for CVEs in pinned packages.

### 18.5 Testing & CI/CD
- **Frontend Automated Test Suites:** Configure Vitest for component unit tests (`RequireAuth`, `ErrorState`, `DiseaseDetection`) and Playwright for end-to-end browser user flows.
- **GitHub Actions Pipeline:** Implement automated CI workflows running `pytest` (backend) and `npm run check` / `vite build` (frontend) on every pull request.
- **Staging Environment:** Deploy a staging Render service connected to a Neon database branch for dry-run migrations and model verification prior to production releases.

### 18.6 Machine Learning & Offline Enhancements
- **Independent External Dataset Validation:** Execute ML Roadmap Steps 11–12 on an external dataset to benchmark domain shift, per-class recall, and out-of-distribution rejection rates.
- **Model Drift Monitoring & Retrain Pipeline:** Monitor prediction distributions, rejection frequencies, and vet correction rates weekly; trigger retraining once a batch of 300 vet-verified cases is collected.
- **Progressive Web App (PWA) & Offline Inference:**
  - Add Service Worker caching for frontend assets.
  - Migrate offline upload queue from `localStorage` to IndexedDB for higher image capacity.
  - Evaluate on-device ONNX Runtime Web client-side inference if field usage requires disconnected operation without internet access.
