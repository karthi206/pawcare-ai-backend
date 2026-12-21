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
- Complete case history with photo viewing
- Vet confirmation/correction workflow
- Status tracking: pending → vet_confirmed → resolved
- Human-in-the-loop data pipeline (vet corrections become training data)

### 🗺️ Outbreak Detection
- GPS-based clustering (single-linkage, Haversine distance) within a rolling 14-day window
- Evidence-weighted scoring per case (vet-confirmed > confident AI > uncertain AI; "Healthy" cases excluded)
- Cluster fires only with ≥2 cases and weighted score ≥2.0, tagged `confirmed_outbreak` vs `possible_cluster`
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
| **Backend** | Flask (Python) | Blueprint-organized routes, JWT auth (cookie-based), CORS, REST API |
| **ML Model** | MobileNetV2 ONNX (`pawcare_mobilenetv2_with_features.onnx` + `class_means.npy` & `cov_inv.npy`) | Transfer learning, 6 classes, `T=1.5525`, conf `0.70`, OOD `75.0`; `96.77%` orig / `97.01%` (`n=335`) leak-free |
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
git clone https://github.com/karthi206/Pawcare-backend.git
cd Pawcare-backend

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

# Run Flask
python app.py
```

Backend runs at: `http://localhost:5000`

### Frontend Setup (Separate Repo)

```bash
# Clone frontend repo (in a new terminal/folder)
git clone <frontend-repo-url>
cd pawcare-frontend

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
4. Deploy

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

- **Architecture:** MobileNetV2 transfer learning, dual-output ONNX export (`pawcare_mobilenetv2_with_features.onnx` + `.onnx.data`: class logits + 1280-dim pooled features), paired with `class_means.npy`, `cov_inv.npy`, and `general_imagenet_model.onnx` (ImageNet dog gate)
- **Dataset:** Kaggle "Dog's Skin Diseases Image Dataset" — 4,315 images across 6 classes, predefined train/valid/test split (3022/860/433)
- **Test accuracy (Original 433-image Kaggle test set):** `96.77%` (`419/433`) raw accuracy; `98.02%` (`397/405`) accepted accuracy (`93.53%` coverage; 4 OOD rejections + 24 confidence rejections)
- **Test accuracy (Leak-free Kaggle subset, `n=335`):** `97.01%` (`325/335`) raw accuracy (`95.93%` macro F1) after removing `98` test images that had duplicates in train/val; `97.76%` (`305/312`) accepted accuracy (`96.90%` macro F1, `93.13%` coverage; 3 OOD rejections + 20 confidence rejections; per-class raw F1 `0.9143–1.0000`)
- **Calibration:** Temperature scaling (`T=1.5525`), fit via LBFGS on validation logits
- **Confidence threshold:** `0.70`, rejecting low-confidence predictions as `unable_to_classify`
- **OOD detection:** Mahalanobis distance on pooled features vs. `class_means.npy` and `cov_inv.npy` (threshold `75.0`) — catches inputs far from training features as `not_recognized` (HTTP 422)
- **Inference time:** <100ms per image (ONNX Runtime CPU)

### Limitations
- **Single validated source:** Kaggle is currently the only validated dataset source; external validation on independent RGB data is still pending.
- **Dataset leakage & small test slices:** Our dataset audit found 246 train/val/test leakage clusters across the Kaggle set (98 of 433 test images overlapped with train/val), and per-class clean test sizes are small (e.g., `Hypersensitivity` n=17, `Healthy` n=34, `Fungal_infections` n=38, `Dermatitis` n=52).
- **Clinical boundary:** Even at 97%+ test accuracy, the model still misclassifies in edge cases and is a screening aid only — veterinary verification remains essential.

---

## 🔐 Security Considerations

- ✅ JWT authentication in httpOnly cookies (not localStorage) with CSRF double-submit protection, configurable 4h expiry (`JWT_ACCESS_TOKEN_HOURS`)
- ✅ Token revocation blocklist (`TokenBlocklist`) with fail-closed revocation check on every authenticated request
- ✅ Role-based access control (user/vet/admin), verified live against PostgreSQL on every protected request
- ✅ Werkzeug `ProxyFix` middleware with strict `TRUST_PROXY_HOPS` validation for real client IP attribution behind Vercel/Render
- ✅ Flask-Limiter rate limiting across mutating and third-party routes (`/auth/login`, `/upload`, `/api/geocode/reverse` [30/min], `/api/ngos/live-nearby` [10/min])
- ✅ Strict open-redirect prevention on `/uploads/<filename>` with `urllib.parse` HTTPS validation restricting redirects strictly to `res.cloudinary.com`
- ✅ HTML injection / XSS prevention via `html.escape()` on all user-supplied fields in transactional vet/admin emails
- ✅ Generic error sanitization on `/upload` failure responses preventing traceback disclosure to clients
- ✅ Fail-loud startup enforcement: missing `DATABASE_URL`, weak `JWT_SECRET_KEY` (<32 chars), or missing `FIXED_ADMIN_PASSWORD` halts boot
- ✅ PII protection: NGO IDs logged instead of plaintext email addresses on notification dispatch failures
- ✅ Password policy strictly enforcing `MIN_PASSWORD_LENGTH = 8` on registration and password updates
- ✅ Pet status enumeration validation strictly enforced against `{'available', 'adopted', 'pending'}`
- ✅ Gated diagnostic route `/api/_debug/ip` returning 404 by default unless `DEBUG_IP_ROUTE=true` is explicitly set
- ✅ Image upload validation: extension allowlist, MIME check, Pillow verification, dimension bounds
- ✅ Cloudinary-only image storage — no local disk fallback (returns 502 if upload fails, rather than persisting locally)
- ✅ Pinned production dependencies in `requirements.txt` (`cloudinary==1.46.0`, `requests==2.33.1`, `resend==2.42.0`)
- ✅ Comprehensive automated test suite: **60 passed tests** in `tests/` covering auth, rate-limiting, uploads, emails, and security regressions

---

## 🛠️ API Endpoints

### Authentication
- `POST /auth/register` — Create new user/vet account
- `POST /auth/login` — Login
- `POST /auth/logout` — Logout
- `GET /auth/me` — Get current user
- `PATCH /auth/profile` — Update profile
- `PATCH /auth/password` — Change password

### Cases
- `POST /upload` — Upload dog photo & get diagnosis
- `GET /uploads/<filename>` — Serve an uploaded image
- `GET /cases` — List cases (auth required)
- `GET /cases/<id>` — Get case details (auth required)
- `PATCH /cases/<id>/status` — Vet confirms/corrects diagnosis
- `GET /clusters` — Get outbreak clusters

### Pets (Adoption)
- `GET /pets` — List available pets
- `POST /pets` — Admin adds pet (requires auth)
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

### Backend Repo (`Pawcare-backend`)
```
Pawcare-backend/
├── app.py                     # Flask app factory: config, CORS, JWT error handlers, blueprint registration
├── config.py                  # Env-backed Config class, .env loading, JWT secret enforcement
├── extensions.py              # Shared db / jwt extension instances
├── helpers.py                 # Shared helper functions
├── ml.py                      # Loads ONNX models + OOD reference arrays at startup
├── models.py                  # SQLAlchemy models (Case, User, NGO, NGONotification, Pet, AdoptionRequest)
├── clustering.py              # Outbreak detection (weighted, time-windowed Haversine clustering)
├── email_service.py           # Resend API integration (vet registration/decision emails)
├── clean_duplicate_cases.py   # Standalone dedup script (dry-run by default, --execute to apply)
├── startup.py                 # DB migrations + fixed-admin seeding, run at app startup
├── requirements.txt
├── routes/
│   ├── auth.py                 # Register/login/logout/me/profile/password
│   ├── cases.py                # Upload, case listing, status updates, clusters
│   ├── ngos.py                 # NGO CRUD, nearby search, live discovery, notify
│   ├── pets.py                 # Pet listing, adoption requests
│   ├── admin.py                # Vet approval workflow, corrections export
│   └── geocode.py              # Reverse geocoding
├── services/
│   ├── geocoding.py             # Geocoding provider integration
│   └── osm.py                   # OpenStreetMap Overpass integration
├── utils/
│   ├── geo.py                   # Haversine + geo helpers
│   └── validation.py            # Image/input validation
├── model/
│   ├── pawcare_mobilenetv2_with_features.onnx (+ .onnx.data)  # Disease detector, dual-output
│   ├── general_imagenet_model.onnx                            # Dog detection gate
│   ├── class_means.npy / cov_inv.npy                          # Mahalanobis OOD reference
│   └── cnn_model.py                                            # Model loading & inference logic
├── scripts/archive/            # Legacy one-off scripts, kept out of active code
├── uploads/                    # Temp folder for image processing
└── README.md
```

### Frontend Repo (`pawcare-frontend`)
```
pawcare-frontend/
├── client/src/
│   ├── components/
│   │   ├── CaseMap.tsx             # Outbreak clustering map (Leaflet)
│   │   ├── ErrorState.tsx          # Reusable error UI
│   │   ├── RequireAuth.tsx         # Route guard for logged-in-only pages
│   │   ├── layout/AppLayout.tsx    # Nav, header/footer
│   │   └── ui/                     # shadcn/ui primitives
│   ├── pages/
│   │   ├── Landing.tsx, DiseaseDetection.tsx, NgoLocator.tsx,
│   │   ├── CaseTracker.tsx, AdoptionPortal.tsx, AdminPanel.tsx,
│   │   └── Login.tsx, Register.tsx, not-found.tsx
│   ├── hooks/
│   │   ├── use-auth.tsx            # Auth context & cookie-based session state
│   │   └── use-toast.ts
│   ├── lib/
│   │   ├── api-client.ts           # Fetch wrapper: cookies, CSRF header, retries, single-flight dedup
│   │   ├── config.ts                # API_URL (relative /api by default)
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
| No independent external validation dataset benchmarked | ML gap | Dataset audit complete (`97.01%`, `n=335` leak-free Kaggle); external RGB validation pending |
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
- General-purpose API rate limiting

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
