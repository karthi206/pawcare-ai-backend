# PawCare AI 🐕

**AI-powered street dog disease detection & outbreak tracking system**

[![Live Demo](https://img.shields.io/badge/Live-Vercel-brightgreen)](https://pawcare-frontend-five.vercel.app)
[![Backend API](https://img.shields.io/badge/API-Render-blue)](https://pawcare-backend-eimp.onrender.com)
[![Python](https://img.shields.io/badge/Python-3.14-blue)](https://www.python.org/)
[![React](https://img.shields.io/badge/React-18-61DAFB)](https://reactjs.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

## Overview

PawCare AI is a full-stack machine learning application that detects skin diseases in street dogs from photos. It combines computer vision with real-time outbreak detection to help NGOs, veterinarians, and animal rescue organizations identify and track disease patterns in vulnerable dog populations.

**Problem:** Street dogs suffer from untreated skin diseases. Manual diagnosis requires a vet visit, which is impractical at scale.
**Solution:** Instant AI-powered preliminary diagnosis from a photo, with built-in vet verification, calibrated confidence, and out-of-distribution rejection for safety.

---

## ✨ Features

### 🔍 Disease Detection
- Upload dog photos (JPG/PNG)
- AI predicts disease from 6 classes: Dermatitis, Fungal infections, Healthy, Hypersensitivity, Demodicosis, Ringworm
- Temperature-scaled confidence calibration (T=1.5525) with a data-justified 0.70 minimum confidence threshold
- Out-of-distribution (OOD) detection via Mahalanobis distance on penultimate-layer features — rejects garbage/unrecognizable images even when the classifier itself would report high confidence
- Dog detection gate (ImageNet-based, rejects non-dog photos)

### 👥 Multi-Role Authentication
- **User:** Report cases, view results, request adoptions
- **Vet:** Approve registrations, verify diagnoses, provide corrections
- **Admin:** Manage users, approve vets, export training data, add pets
- JWT stored in httpOnly cookies (not localStorage) with CSRF double-submit protection, persisted in Neon Postgres

### 📋 Case Management
- Complete case history with authenticated photo viewing (`GET /cases/<id>/image`)
- Vet confirmation/correction workflow
- Status tracking: pending → vet_confirmed → resolved
- Human-in-the-loop data pipeline (vet corrections become training data)

### 🗺️ Outbreak Detection
- GPS-based clustering (single-linkage, Haversine distance, 1 km radius) within a rolling 14-day window
- Duplicate images are deduplicated by `(image_hash, effective_label)` before clustering so duplicate uploads count once (keeping the vet-confirmed / higher-weighted record)
- Evidence-weighted scoring per case (vet-confirmed `1.0` > confident AI `0.6` > uncertain AI `0.25`; `Healthy` excluded)
- Cluster fires only with ≥2 cases and weighted score ≥2.0; `confirmed_outbreak` requires at least **2 distinct vet-confirmed cases** (otherwise `possible_cluster`)
- Public callers receive redacted clusters (no `case_ids`, coordinates rounded to 2 decimal places); verified vets and admins see full details
- Real-time cluster visualization (Leaflet maps)
- Auto-notifies NGOs, with a per-NGO/per-admin cooldown to prevent notification spam

### 📱 Offline Support
- Case uploads queue in browser (localStorage)
- Auto-syncs when connection returns
- Smart retry logic (distinguishes permanent vs transient failures)

### 🐾 Pet Adoption Portal
- Admin adds dogs to adoption database
- Users browse and request adoption
- NGOs notified via Resend email notifications and contact adopters directly

### 🌍 NGO Locator & Management
- Map view of nearby verified NGOs, plus live discovery of shelters/vets via OpenStreetMap Overpass
- Automatic outbreak notifications and Resend transactional emails (vet registration/decisions and NGO alerts)
- Admin-managed verified NGO database

### 🛡️ Frontend Route Guards
- Protected user, vet, and admin pages (`/ngo-locator`, `/cases`, `/adoption`, `/profile`, `/admin`) are wrapped in `<RequireAuth>` in `App.tsx`, displaying a login/signup prompt to unauthenticated guests instead of blank screens (resolving the prior "three blank routes" issue).

---

## 🏗️ Tech Stack

| Layer | Technology | Details |
|---|---|---|
| **Frontend** | React 18 + TypeScript | Vite build, wouter routing, TanStack Query, Tailwind + shadcn/ui, Leaflet maps |
| **Backend** | Flask 3 (Python) | App factory (`create_app()`), blueprint-organized routes, JWT auth (cookie-based), CORS, REST API |
| **ML Model** | MobileNetV2 ONNX ([Model Card](model/MODEL_CARD.md): `pawcare_mobilenetv2_with_features.onnx` + `class_means.npy` & `cov_inv.npy`) | Transfer learning, 6 classes, `T=1.5525`, conf `0.70`, OOD `75.0`; **`97.01%` (`n=335`) clean leak-free Kaggle subset** (headline figure) |
| **Database** | Neon Postgres | Persistent, free tier |
| **Image Storage** | Cloudinary | Persistent cloud storage, free tier — no local disk fallback |
| **Deployment** | Render + Vercel | Backend on Render, frontend on Vercel (via a rewrite proxy for first-party cookies) |

---

## 📐 Architecture and Design

Detailed specifications, component interactions, threat models, and operational capacity analyses are documented in:
- 📄 [PawCare AI System Design & Review](docs/SYSTEM_DESIGN.md) — Comprehensive technical architecture, capacity modeling, threat review, and roadmap.
- 🏛️ [Architecture Specification](ARCHITECTURE.md) — Production architecture overview, rate-limiting concurrency, and fail-closed token revocation.

---

## 🚀 Live Demo

**Try it now:**
- **Frontend:** https://pawcare-frontend-five.vercel.app
- **Backend API:** https://pawcare-backend-eimp.onrender.com

### Demo Credentials
- **Admin:** set via `FIXED_ADMIN_USERNAME` / `FIXED_ADMIN_PASSWORD` env vars
- **Test User:** Create a new account

### Quick Test Flow
1. Sign up as a user
2. Upload a dog photo → see AI prediction (or a graceful "not a dog" / "unable to classify" response)
3. Sign up as a vet → wait for admin approval
4. As vet, confirm/correct diagnoses
5. As admin, export vet corrections
6. Request pet adoption as user

---

## 🏃 Quick Start (Local Development)

**Note:** Frontend and backend are in **separate GitHub repositories**. You need to clone and run both.

### Prerequisites
- Python 3.8+
- Node.js 16+
- Git

### Backend Setup (Separate Repo)

```bash
# Clone backend repo
git clone https://github.com/karthi206/pawcare-ai-backend.git
cd pawcare-ai-backend

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Model files already live in model/:
# pawcare_mobilenetv2_with_features.onnx (+ .onnx.data), general_imagenet_model.onnx,
# class_means.npy, cov_inv.npy

# Set environment variables (create a .env file — it's auto-loaded)
JWT_SECRET_KEY=your-secret-key-here
DATABASE_URL=sqlite:///cases.db  # Local SQLite for dev
CLOUDINARY_CLOUD_NAME=your-cloud-name
CLOUDINARY_API_KEY=your-api-key
CLOUDINARY_API_SECRET=your-api-secret
FIXED_ADMIN_USERNAME=admin
FIXED_ADMIN_PASSWORD=set-a-password

# Run database migrations and explicit admin seeding (not run at app startup)
python manage_db.py upgrade
python manage_db.py seed-admin  # or: flask --app app seed-admin

# Run Flask
python app.py
```

Backend runs at: `http://localhost:5000`

### Frontend Setup (Separate Repo)

```bash
# Clone frontend repo (in a new terminal/folder)
git clone https://github.com/karthi206/pawcare-ai-frontend.git
cd pawcare-ai-frontend

# Install dependencies
npm install

# Run dev server
npm run dev
```

Frontend runs at: `http://localhost:5173`

---

## 📦 Deployment

### Backend Deployment (Render)

1. Push this repo to GitHub
2. In Render dashboard: Connect GitHub repo
3. Set environment variables:
   ```
   DATABASE_URL=postgresql://user:pass@host/dbname  # From Neon
   CLOUDINARY_CLOUD_NAME=your-cloud-name
   CLOUDINARY_API_KEY=your-api-key
   CLOUDINARY_API_SECRET=your-api-secret
   JWT_SECRET_KEY=<generate-strong-random-key>
   FIXED_ADMIN_USERNAME=admin
   FIXED_ADMIN_PASSWORD=<set-password>
   RESEND_API_KEY=<your-resend-key>
   ADMIN_EMAIL=<admin-notification-inbox>
   ```
4. Deploy (Gunicorn runs `app:app`, which uses the side-effect-free `create_app()` factory)
5. Run schema migrations and seed the admin account explicitly (not run at app startup):
   ```
   python manage_db.py upgrade
   python manage_db.py seed-admin
   ```
6. Verify liveness and readiness probes: `GET /health` (`200 ok`) and `GET /ready` (`200 ready`).

**Backend live at:** https://pawcare-backend-eimp.onrender.com

### Frontend Deployment (Vercel)

1. Push `pawcare-frontend` repo to GitHub
2. In Vercel dashboard: Connect GitHub repo
3. Set environment variable:
   ```
   VITE_API_URL=/api
   ```
   (Requests are routed through Vercel's rewrite proxy so the httpOnly auth cookie stays first-party — do not point this at the Render URL directly.)
4. Deploy

**Frontend live at:** https://pawcare-frontend-five.vercel.app

---

## 📊 Model Performance

**Documentation & published evaluation artifacts:**
- [Model Card](model/MODEL_CARD.md) · [Model Manifest](model/manifest.json)
- [Confusion Matrices (Markdown)](ml/evaluation/CONFUSION_MATRICES.md) · [Confusion Matrices (JSON)](ml/evaluation/confusion_matrices.json)
- [Split Manifest (CSV)](ml/evaluation/split_manifest.csv) · [Threshold Re-derivation Report](ml/evaluation/RESULTS_REPORT.md)

- **Architecture:** MobileNetV2 transfer learning, dual-output ONNX export (`pawcare_mobilenetv2_with_features.onnx` + `.onnx.data`: class logits + 1280-dim pooled features), paired with `class_means.npy`, `cov_inv.npy`, and `general_imagenet_model.onnx` (ImageNet dog gate)
- **Dataset:** Kaggle "Dog's Skin Diseases Image Dataset" — 4,315 images across 6 classes, predefined train/valid/test split (3022/860/433)
- **Headline figure — Clean leak-free Kaggle test subset (`n=335`):** **`97.01%` (`325/335`) raw accuracy** (`95.93%` macro F1) after excluding `98` test images that overlapped train/val in duplicate clusters; **`97.76%` (`305/312`) accepted accuracy** (`96.90%` macro F1, `93.13%` coverage; 3 OOD rejections + 20 confidence rejections)
- **Original 433-image Kaggle test set (reference only, affected by leakage):** `96.77%` (`419/433`) raw accuracy; `98.02%` (`397/405`) accepted accuracy (`93.53%` coverage; 4 OOD rejections + 24 confidence rejections)
- **Calibration:** Temperature scaling (`T=1.5525`), fit via LBFGS on validation logits
- **Confidence threshold:** `0.70`, rejecting low-confidence predictions as `unable_to_classify`
- **OOD detection:** Mahalanobis distance on pooled features vs. `class_means.npy` and `cov_inv.npy` (threshold `75.0`) — catches inputs far from training features as `not_recognized` (HTTP 422)
- **Inference time:** <100ms per image (ONNX Runtime CPU)

### Limitations
- **No successful external validation:** Kaggle is currently the only validated dataset source; external validation on independent RGB data is still pending (the Mendeley multispectral dataset was audited only, and 15 of 62 labeled RGB cases overlapped Kaggle).
- **v2 training notebook not published:** The ML v2 Google Colab training/export notebook, random seeds, pinned training dependencies, dog-gate export script, and OOD fitting script are not in the repository (archived `scripts/archive/train_model.py` is retired and does not produce the deployed `v2.0` model).
- **Dataset leakage & small test slices:** Our dataset audit found 246 train/val/test leakage clusters across the Kaggle set (98 of 433 test images overlapped with train/val), and per-class clean test sizes are small (`Hypersensitivity` n=17, `Healthy` n=34, `Fungal_infections` n=38, `Dermatitis` n=52).
- **Clinical boundary:** Even at 97%+ clean-subset accuracy, the model still misclassifies in edge cases and is a screening aid only — veterinary verification remains essential.

---

## 🔐 Security Considerations

- ✅ JWT authentication in httpOnly cookies (not localStorage) with CSRF double-submit protection, configurable 4h expiry (`JWT_ACCESS_TOKEN_HOURS`)
- ✅ Token revocation blocklist (`TokenBlocklist`) with fail-closed revocation check on every authenticated request
- ✅ Role-based access control (user/vet/admin), verified live against PostgreSQL on every protected request
- ✅ Werkzeug `ProxyFix` middleware with strict `TRUST_PROXY_HOPS` validation for real client IP attribution behind Vercel/Render
- ✅ Flask-Limiter rate limiting with **in-memory storage** (default `memory://`, consistent on the single Render worker `-w 1`; set `RATELIMIT_STORAGE_URI` if scaling beyond 1 worker): `POST /auth/login` **5/min**, `POST /auth/register` **10/min**, `POST /upload` **20/hr**, `GET /geocode/reverse` (default **30/min** via `RATELIMIT_GEOCODE_REVERSE`), and `GET /ngos/live-nearby` (default **10/min** via `RATELIMIT_NGOS_LIVE_NEARBY`); `/health` and `/ready` are exempt
- ✅ Authenticated case photo delivery via `GET /cases/<id>/image` (5-minute Cloudinary private download URL redirect for `authenticated` uploads); `GET /uploads/<filename>` requires auth, serves legacy local files only, and never redirects externally
- ✅ HTML injection / XSS prevention via `html.escape()` on all user-supplied fields in transactional vet/admin emails
- ✅ Generic error sanitization on `/upload` failure responses preventing traceback disclosure to clients
- ✅ Fail-loud startup enforcement: missing `DATABASE_URL` or missing `JWT_SECRET_KEY` halts boot (`FIXED_ADMIN_PASSWORD` is enforced only when running `seed-admin`)
- ✅ PII protection: NGO IDs logged instead of plaintext email addresses on notification dispatch failures
- ✅ Password policy strictly enforcing `MIN_PASSWORD_LENGTH = 8` on registration and password updates
- ✅ Pet status enumeration validation strictly enforced against `{'available', 'adopted', 'pending'}`
- ✅ Image upload validation: extension allowlist, MIME check, Pillow verification, EXIF/GPS metadata stripping, dimension bounds
- ✅ Cloudinary-only image storage — no local disk fallback (returns 502 if upload fails, rather than persisting locally)
- ✅ Pinned production dependencies in `requirements.txt` (`cloudinary==1.46.0`, `requests==2.33.1`, `resend==2.42.0`, `Flask-Limiter==3.8.0`, `alembic==1.20.0`, `Mako==1.4.3`)
- ✅ Comprehensive automated test suite: **165 passed tests** in `tests/` covering auth, RBAC, rate-limiting, uploads, case images, clusters, health/readiness probes, migrations, emails, and security regressions

---

## 🛠️ API Endpoints

### Health & Readiness
- `GET /health` — Liveness probe (unauthenticated, rate-limit-exempt)
- `GET /ready` — Readiness probe checking DB connectivity and loaded models (unauthenticated, rate-limit-exempt)

### Authentication
- `POST /auth/register` — Create new user/vet account (10/min)
- `POST /auth/login` — Login (5/min)
- `POST /auth/logout` — Logout (revokes JWT in `TokenBlocklist`)
- `GET /auth/me` — Get current user
- `PATCH /auth/profile` — Update profile
- `PATCH /auth/password` — Change password

### Cases
- `POST /upload` — Upload dog photo & get diagnosis (20/hr)
- `GET /cases/<id>/image` — Authorized case photo access (redirects to expiring Cloudinary private URL for authenticated uploads)
- `GET /uploads/<filename>` — Serve legacy local case photo only (auth + ownership/verified-vet/admin check; no external redirects)
- `GET /cases` — List cases (auth required; own cases for users, all for verified vets/admins)
- `GET /cases/<id>` — Get case details (auth required)
- `PATCH /cases/<id>/status` — Verified vet or admin confirms/corrects diagnosis
- `GET /clusters` — Get outbreak clusters (redacted for public callers; full details for verified vets/admins)

### Pets (Adoption)
- `GET /pets` — List available pets
- `POST /pets` — Admin adds pet (requires auth)
- `PATCH / PUT /pets/<id>` — Admin updates pet details/status (requires auth)
- `POST /pets/<id>/adopt` — User requests adoption

### Admin
- `GET /admin/pending-vets` — List pending vet applications
- `POST /admin/vets/<id>/approve` — Approve vet (sends decision email)
- `POST /admin/vets/<id>/reject` — Reject vet (sends decision email)
- `GET /admin/export-corrections` — Export vet-corrected cases (for retraining)

### NGOs
- `GET /ngos` — List verified NGOs
- `GET /ngos/nearby` — Nearby verified NGOs (Haversine distance)
- `GET /ngos/live-nearby` — Live shelter/vet/NGO discovery via OpenStreetMap Overpass
- `POST /ngos` — Admin creates NGO
- `POST /ngos/<id>/notify` — Notify NGO of outbreak (cooldown-limited)

### Geocoding
- `GET /geocode/reverse` — Reverse geocode coordinates to an address

Every route above is also available under an `/api/...` prefix (e.g. `/api/auth/login`), for environments where the frontend proxy expects an `/api` base path.

---

## 📁 Project Structure

### Backend Repo (`pawcare-ai-backend`)
```
pawcare-ai-backend/
├── app.py                     # Side-effect-free Flask app factory (create_app), /health & /ready probes, seed-admin CLI
├── manage_db.py               # Standalone DB CLI: check, stamp-baseline, upgrade, seed-admin
├── alembic.ini                # Alembic migration configuration
├── migrations/                # Versioned schema migrations (0001_baseline, 0002_case_created_at_idx)
├── config.py                  # Env-backed Config class, .env loading, DATABASE_URL & JWT_SECRET_KEY enforcement
├── extensions.py              # Shared db / jwt / limiter extension instances (in-memory rate limiter)
├── helpers.py                 # Shared auth/RBAC helpers (incl. require_verified_vet_or_admin)
├── ml.py                      # Loads ONNX models + OOD reference arrays at startup
├── models.py                  # SQLAlchemy models (Case, User, NGO, NGONotification, Pet, AdoptionRequest, TokenBlocklist)
├── clustering.py              # Outbreak detection (dedup by image hash + label, 2 vet-confirmed for confirmed outbreak)
├── email_service.py           # Resend API integration (vet registration/decision & NGO alert emails)
├── startup.py                 # Explicit seed_fixed_admin() helper (called only via manage_db.py or flask CLI, not at startup)
├── clean_duplicate_cases.py   # Standalone dedup script (dry-run by default, --execute to apply)
├── migrate_case_images.py     # Standalone Cloudinary image migration helper (dry-run by default)
├── verify_models.py           # Model/OOD artifact checksum and metadata verifier
├── requirements.txt
├── routes/
│   ├── auth.py                 # Register/login/logout/me/profile/password
│   ├── cases.py                # Upload, case images, case listing, status updates, clusters
│   ├── ngos.py                 # NGO CRUD, nearby search, live discovery, notify
│   ├── pets.py                 # Pet listing, update, adoption requests
│   ├── admin.py                # Vet approval workflow, corrections export
│   └── geocode.py              # Reverse geocoding
├── services/
│   ├── geocoding.py             # Geocoding provider integration
│   └── osm.py                   # OpenStreetMap Overpass integration
├── utils/
│   ├── case_media.py            # Authenticated Cloudinary ref helpers & legacy URL checks
│   ├── geo.py                   # Haversine + coordinate validators
│   └── validation.py            # Image validation & EXIF/GPS metadata stripping
├── ml/evaluation/              # split_manifest.csv, confusion_matrices.json, CONFUSION_MATRICES.md, RESULTS_REPORT.md
├── model/
│   ├── MODEL_CARD.md                                          # Model card & provenance gaps
│   ├── manifest.json                                          # Machine-readable artifact inventory & SHA-256s
│   ├── pawcare_mobilenetv2_with_features.onnx (+ .onnx.data)  # Disease detector, dual-output
│   ├── general_imagenet_model.onnx                            # Dog detection gate
│   ├── class_means.npy / cov_inv.npy                          # Mahalanobis OOD reference
│   └── cnn_model.py                                           # Model loading & inference logic
├── tests/                      # Automated pytest suite
├── scripts/archive/            # Retired legacy one-off scripts (incl. retired train_model.py)
├── uploads/                    # Temp folder for image processing
└── README.md
```

### Frontend Repo (`pawcare-ai-frontend`)
```
pawcare-ai-frontend/
├── client/src/
│   ├── components/
│   │   ├── CaseMap.tsx             # Outbreak clustering map (Leaflet)
│   │   ├── ErrorBoundary.tsx       # Route/root error boundary
│   │   ├── ErrorState.tsx          # Reusable error UI
│   │   ├── RequireAuth.tsx         # Route guard for logged-in-only pages
│   │   ├── layout/AppLayout.tsx    # Nav, header/footer
│   │   └── ui/                     # shadcn/ui primitives
│   ├── pages/
│   │   ├── Landing.tsx, DiseaseDetection.tsx, NgoLocator.tsx,
│   │   ├── CaseTracker.tsx, AdoptionPortal.tsx, AdminPanel.tsx,
│   │   └── Login.tsx, Register.tsx, Profile.tsx, not-found.tsx
│   ├── hooks/
│   │   ├── use-auth.tsx            # Auth context & cookie-based session state
│   │   └── use-toast.ts
│   ├── lib/
│   │   ├── api-client.ts           # Fetch wrapper: cookies, CSRF header, retries, single-flight dedup
│   │   ├── config.ts               # API_URL (relative /api by default)
│   │   ├── geocoding.ts            # Reverse geocoding helper
│   │   └── queryClient.ts, utils.ts
│   ├── App.tsx                      # Router, RequireAuth-wrapped routes
│   └── main.tsx
├── components.json, tsconfig.json, tailwind.config.ts, postcss.config.js
├── vite.config.ts, vercel.json (rewrite proxy config)
└── package.json
```

---

## 🚧 Known Limitations

| Issue | Status | Workaround / Resolution |
|---|---|---|
| Three blank routes for unauthenticated guests | **Resolved** | Protected routes (`/ngo-locator`, `/cases`, `/adoption`, `/profile`, `/admin`) wrapped with `<RequireAuth>` guard in `App.tsx` |
| No password reset | Not implemented | Contact admin |
| No email verification | Not implemented | Manual approval workflow |
| No successful external validation | ML gap | Clean Kaggle subset (`97.01%`, `n=335`) is the headline figure; external RGB validation pending |
| v2 training notebook not published | Reproducibility gap | Colab notebook, seeds, and export/OOD fitting scripts are not in the repo |
| Mobile app not available | Out of scope | Responsive web design works well |
| Model retraining manual | Not automated | Export vet corrections, retrain in Colab |

---

## 🚀 Future Enhancements

- Mobile app (React Native) with camera integration
- Automated model retraining pipeline
- Real-time push notifications
- Vet clinic dashboard for bulk case management
- Donation integration to fund NGO work
- Multi-language support
- PDF report generation

---

## 💡 How the ML Pipeline Works

1. **User uploads dog photo**
2. **Dog detection gate** (ImageNet ONNX) → rejects non-dogs with a 422 error
3. **Disease detector** (dual-output MobileNetV2 ONNX) → predicts disease + raw confidence + pooled features
4. **Out-of-distribution check** (Mahalanobis distance on pooled features) → flags inputs too far from the training distribution as `not_recognized`, before classification is trusted
5. **Temperature-scaled calibration + 0.70 confidence threshold** → flags uncertain predictions as `unable_to_classify` rather than guessing
6. **Case saved** to Neon database with Cloudinary photo URL
7. **Vet verification** → vet confirms/corrects the AI prediction
8. **Human-in-the-loop** → vet corrections exported as training data
9. **Model improves** → retrain on vet-corrected cases in Colab

---

## 📝 License

MIT License — see LICENSE file

---

## 👤 Author

**Karthi** — 3rd year CS student

---

## 🙏 Acknowledgments

- **MobileNetV2** transfer learning architecture
- **ONNX Runtime** for optimized inference
- **Neon** for free Postgres hosting
- **Cloudinary** for free image CDN
- **Render** for free backend hosting
- **Vercel** for free frontend hosting
- **OpenStreetMap / Overpass API** for live NGO discovery
- Street dog rescue organizations for inspiration

---

## 📧 Questions or Issues?

Open an issue on GitHub or reach out directly.
