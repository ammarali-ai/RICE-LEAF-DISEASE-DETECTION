# 🌾 Rice Leaf Disease Detection

AI-powered web app to detect rice leaf diseases using MobileNetV2 + FastAPI + React.

**Live:** Frontend → Vercel | Backend → Render.com | DB → Supabase | Images → Cloudinary

---

## Detectable Diseases

| Disease | Severity | Caused By |
|---|---|---|
| Bacterial Leaf Blight | High | Xanthomonas oryzae |
| Brown Spot | Medium | Cochliobolus miyabeanus |
| Leaf Smut | Low | Entyloma oryzae |

---

## Project Structure

```
├── training/          # MobileNetV2 training script
├── backend/           # FastAPI + SQLAlchemy + JWT + Cloudinary
│   ├── routes/        # auth, predict, history, diseases
│   ├── migrations/    # Alembic migrations
│   └── model.h5       # (place here after training)
├── frontend/          # React + Vite + Tailwind + Recharts
│   └── src/
│       ├── pages/     # Home, Upload, Result, Diseases, History, Login, Register
│       └── components/
├── render.yaml        # Render.com deployment config
└── docker/            # Docker configs
```

---

## Setup & Run

### 1. Train the model

```bash
cd training
pip install -r requirements.txt

# Download Kaggle dataset
kaggle datasets download -d vbookshelf/rice-leaf-diseases -p data --unzip

# Train (saves model.h5 to backend/)
python train.py --data-dir data --epochs 20 --output ../backend/model.h5
```

### 2. Configure backend

```bash
cd backend
cp .env.example .env
# Fill in: DATABASE_URL, SECRET_KEY, CLOUDINARY_*, CORS_ORIGINS
```

### 3. Run backend locally

```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

### 4. Seed diseases table

```bash
cd backend
python seed_diseases.py
```

### 5. Run frontend locally

```bash
cd frontend
npm install
cp .env.example .env    # VITE_API_URL=http://localhost:8000
npm run dev             # http://localhost:5173
```

---

## Deployment

### Backend → Render.com

1. Push code to GitHub
2. Create a new **Web Service** on Render, connect your repo
3. Render auto-detects `render.yaml`
4. Set env vars in the Render dashboard (DATABASE_URL, Cloudinary keys, etc.)
5. Add a **Persistent Disk** (1 GB) mounted at `/opt/render/project/src/backend`
6. Upload `model.h5` to the disk via Render Shell or include it in the repo if < 100 MB

### Frontend → Vercel

1. Import the repo on Vercel, set **Root Directory** to `frontend`
2. Set `VITE_API_URL=https://your-render-app.onrender.com` in Vercel env vars
3. Deploy — Vercel auto-runs `npm run build`

### Database → Supabase

1. Create a project at supabase.com
2. Copy the **Connection String** (Session mode, port 5432) as `DATABASE_URL`
3. Run Alembic migrations: `cd backend && alembic upgrade head`
4. Seed diseases: `python seed_diseases.py`

### Images → Cloudinary

1. Create a free account at cloudinary.com
2. Copy Cloud Name, API Key, API Secret to `.env` / Render env vars

---

## API Endpoints

| Method | Endpoint | Auth | Description |
|---|---|---|---|
| POST | `/auth/register` | No | Register → JWT |
| POST | `/auth/login` | No | Login → JWT |
| GET | `/auth/me` | JWT | Current user |
| POST | `/api/predict` | JWT | Upload image → prediction |
| GET | `/api/history` | JWT | Last 20 predictions |
| GET | `/api/diseases` | No | All disease records |
| GET | `/api/diseases/{id}` | No | Single disease detail |
| GET | `/health` | No | Health check |

---

## Tech Stack

| Layer | Technology |
|---|---|
| ML Model | MobileNetV2 (TensorFlow/Keras) |
| Backend | FastAPI, SQLAlchemy, Alembic, python-jose |
| Database | PostgreSQL (Supabase) |
| Image Storage | Cloudinary |
| Frontend | React 18, Vite, Tailwind CSS, Recharts |
| Deployment | Render.com (API) + Vercel (UI) |
