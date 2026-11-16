# Predictive Maintenance Intelligence System

An end-to-end, college-level Data Science and Machine Learning project for industrial machine failure prediction, statistical condition monitoring, and live sensor simulation.

> **EDUCATIONAL & ETHICAL DISCLAIMER**  
> This system is built for educational, academic, and research demonstration purposes utilizing the benchmark UCI AI4I 2020 Predictive Maintenance dataset. Model outputs, simulated sensor streams, and failure predictions are educational statistical estimations and must **not** be used for safety-critical diagnostics, operational shutdown controls, or life-critical machinery environments.

---

## 📌 Project Overview
Industrial downtime costs manufacturing facilities thousands of dollars per hour. Predictive Maintenance (PdM) leverages machine sensor telemetries to anticipate equipment breakdown before failure occurs.

This project implements:
1. **Strict Data Leakage Prevention:** Total exclusion of identification tags (`UDI`, `Product ID`) and failure-cause indicators (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) from the predictor feature space when forecasting `Machine failure`.
2. **Reproducible Preprocessing & Modeling:** Encapsulation of scalers, one-hot encoders, and estimators in unified scikit-learn `Pipeline` artifacts, fitted strictly on training data (stratified 80/20 split).
3. **Imbalance-Aware Learning:** Baseline Logistic Regression and tuned Random Forest models calibrated using balanced class weights, evaluated through Precision-Recall AUC (PR-AUC), ROC-AUC, Precision, Recall, and Confusion Matrices.
4. **Statistical Rigor with SciPy:** Two-sample Mann-Whitney U tests with Benjamini-Hochberg False Discovery Rate (FDR) corrections, and Chi-square contingency tests evaluating operational differences across failure states.
5. **Modern Decoupled Web Application:** High-performance Next.js 14 (App Router, TypeScript, Tailwind CSS, Recharts) frontend coupled with a stateless FastAPI Python prediction backend designed for local development and dual-project Vercel serverless deployment.

---

## 🏗️ Architecture & Directory Structure
```text
predictive-maintenance-intelligence/
├── app.py                         # Root FastAPI application entrypoint (Auto-detected by Vercel)
├── .vercelignore                  # Vercel bundle optimization (excludes frontend, tests, raw data)
├── .python-version                # Explicit Python 3.12 runtime instruction for Vercel
├── .env.example                   # Backend environment configuration template (ALLOWED_ORIGINS)
├── requirements.txt               # Lean production dependencies (FastAPI, scikit-learn, etc.)
├── requirements-dev.txt           # Local development & testing dependencies (pytest, matplotlib, etc.)
├── .gitignore                     # Git rules (tracks deployable models & outputs; excludes caches)
├── README.md                      # Comprehensive project documentation
├── data/
│   ├── README.md                  # Dataset attribution, DOI citation & schema details
│   └── ai4i2020.csv               # Raw dataset
├── models/
│   ├── logistic_regression_pipeline.joblib  # Fitted baseline pipeline artifact (3.7 KB)
│   ├── random_forest_pipeline.joblib        # Fitted production pipeline artifact (2.5 MB)
│   └── metadata.json                        # Model threshold and deployment metadata
├── outputs/
│   ├── model_evaluation_metrics.json        # Machine-readable out-of-fold & test metrics (44 KB)
│   ├── statistical_analysis_report.json     # SciPy hypothesis test results & interpretations (5.6 KB)
│   ├── statistical_tests_numeric.csv        # Non-parametric tests & FDR adjustments (1.0 KB)
│   ├── contingency_table_type.csv           # Chi-Square contingency counts (67 B)
│   └── figures/                             # Publication-grade Matplotlib plots
├── src/
│   ├── __init__.py
│   ├── config.py                  # Core configuration, paths, and leakage boundaries
│   ├── data/                      # Data downloader & schema validation loader
│   ├── features/                  # FeatureEngineer (Temp diff, Power) & Stratified split
│   ├── models/                    # Pipeline factories, cross-validation, & ProductionPredictor
│   ├── stats/                     # Mann-Whitney U & Chi-Square testing engine
│   └── simulator/                 # Stateless sensor stream mean-reverting stochastic engine
├── tests/                         # 65 automated offline unit & API test suites
│   ├── test_data.py               # Schema & integrity tests (10 tests)
│   ├── test_features.py           # Feature engineering & transformation tests (8 tests)
│   ├── test_statistics.py         # SciPy statistical testing & FDR tests (6 tests)
│   ├── test_models.py             # Model fitting, scoring & serialization tests (9 tests)
│   ├── test_simulator.py          # Deterministic sensor generator tests (7 tests)
│   ├── test_predictor.py          # ProductionPredictor inference tests (9 tests)
│   └── test_api.py                # FastAPI HTTP & Vercel entrypoint tests (16 tests)
└── frontend/                      # Next.js 14 App Router Web Application
    ├── package.json               # Frontend dependencies (React 18, Tailwind, Recharts)
    ├── package-lock.json          # Deterministic lockfile for reproducible npm builds
    ├── tsconfig.json              # Strict TypeScript configuration
    ├── tailwind.config.ts         # Custom industrial & alert design palette
    ├── postcss.config.mjs         # PostCSS configuration
    ├── next.config.mjs            # Next.js configuration
    ├── .eslintrc.json             # Next.js core web vitals linting
    ├── .env.example               # Frontend template (NEXT_PUBLIC_API_BASE_URL)
    └── src/
        ├── app/
        │   ├── globals.css        # Base styling
        │   ├── layout.tsx         # Responsive HTML wrapper & metadata
        │   └── page.tsx           # Main application state container with tabbed views
        ├── components/
        │   ├── OverviewView.tsx       # Fleet overview, KPIs, class distribution, sensor envelopes
        │   ├── AssetsView.tsx         # Reference machine classes (L, M, H) & gateway state
        │   ├── MonitoringView.tsx     # Simulated sensor telemetry trends & operational boundaries
        │   ├── DiagnosticsView.tsx    # Live inference workbench & rule-based failure screening
        │   ├── IntelligenceView.tsx   # Comparative model evaluation & SciPy hypothesis tests
        │   ├── DataAuditView.tsx      # Benchmark provenance, citation, and session CSV export
        │   ├── SimulatorView.tsx      # Development telemetry simulator & stochastic testbed
        │   └── Disclaimers.tsx        # Safety disclosure and backend connection alerts
        └── lib/
            └── api.ts             # Typed REST API client
```

---

## 🚀 Local Development Setup

### 1. Backend Setup (Terminal 1)
```bash
# 1. Activate virtual environment
source .venv/bin/activate

# 2. Start FastAPI development server
uvicorn app:app --port 8000 --reload
```
* Interactive Swagger API documentation: `http://localhost:8000/docs`
* Health check: `http://localhost:8000/health`

### 2. Frontend Setup (Terminal 2)
```bash
# 1. Navigate to frontend directory
cd frontend

# 2. Configure local environment
cp .env.example .env.local

# 3. Start Next.js development server
npm run dev
```
* Interactive Web Application: `http://localhost:3000`

---

## ☁️ Vercel Deployment Guide (Dual Project Setup)

The application is architected to deploy as **two independent Vercel projects** connected to the same GitHub repository:

```mermaid
graph LR
    User[Web Browser] --> Frontend[Vercel Project 1: Next.js Frontend]
    Frontend -- NEXT_PUBLIC_API_BASE_URL --> Backend[Vercel Project 2: FastAPI Python Backend]
    Backend --> ML[Serialized Pipeline: Random Forest + Scalers]
```

### Preflight Verification Summary
* **Serverless Bundle Size:** The primary model artifact (`models/random_forest_pipeline.joblib`) is only **2.5 MB**. With all precomputed JSON metrics (<50 KB), the entire backend function package is ~2.6 MB, far below Vercel's 50 MB compressed / 250 MB uncompressed function limit.
* **Bundle Optimization:** `.vercelignore` strictly excludes `frontend/`, `tests/`, raw CSV data, and cache folders from the backend deployment bundle.
* **Portable Path Resolution:** Model and output loaders use relative path resolution with fallback to `Path(__file__)`, eliminating hardcoded local development paths.
* **Python Version:** `.python-version` pins `3.12` explicitly for Vercel's Python builder.

---

### Step 1: Push Repository to GitHub
In your local repository:
```bash
git init
git add .
git commit -m "Initial commit: Predictive Maintenance Intelligence System"
git branch -M main
git remote add origin https://github.com/<your-username>/predictive-maintenance-intelligence.git
git push -u origin main
```

---

### Step 2: Deploy Backend Project (Vercel Project 1)
1. Go to [Vercel Dashboard](https://vercel.com/dashboard) and click **Add New... > Project**.
2. Select your `predictive-maintenance-intelligence` GitHub repository.
3. Configure the Project:
   * **Project Name:** `predictive-maintenance-backend` (or your choice)
   * **Framework Preset:** `Other`
   * **Root Directory:** `./` (Leave as default root)
   * **Build & Development Settings:** Leave all defaults empty (Vercel automatically detects root `app.py` and installs `requirements.txt`).
4. **Environment Variables:**
   * `ALLOWED_ORIGINS`: Set to `*` initially, or update to your frontend Vercel URL once Project 2 is deployed.
5. Click **Deploy**.
6. Once deployed, note down the production backend URL (e.g. `https://predictive-maintenance-backend.vercel.app`).

---

### Step 3: Deploy Frontend Project (Vercel Project 2)
1. In the Vercel Dashboard, click **Add New... > Project**.
2. Select the **same** `predictive-maintenance-intelligence` GitHub repository again.
3. Configure the Project:
   * **Project Name:** `predictive-maintenance-frontend` (or your choice)
   * **Framework Preset:** `Next.js`
   * **Root Directory:** Click **Edit** and select `frontend`
4. **Environment Variables:**
   * `NEXT_PUBLIC_API_BASE_URL`: Enter your deployed backend URL from Step 2 (e.g. `https://predictive-maintenance-backend.vercel.app` without trailing slash).
5. Click **Deploy**.
6. Once deployed, copy your production frontend URL (e.g. `https://predictive-maintenance-frontend.vercel.app`).

---

### Step 4: Secure Backend CORS (Post-Deployment Step)
1. Return to your **Backend Project** on Vercel: **Settings > Environment Variables**.
2. Update `ALLOWED_ORIGINS` to your exact frontend domain:
   ```text
   ALLOWED_ORIGINS=https://predictive-maintenance-frontend.vercel.app
   ```
3. Redeploy the backend to apply the restricted CORS allowlist.

---

## 🔍 Post-Deployment Smoke Testing Checklist

Once deployed, verify each endpoint on your live Vercel backend and frontend:

| Check | Endpoint / Action | Expected Result |
|---|---|---|
| **1. Health** | `GET /health` | `{"status": "healthy", "model_ready": true, "model_name": "Random Forest"}` |
| **2. API Docs** | `GET /docs` | Interactive Swagger UI renders all legacy and v2 endpoints |
| **3. Overview** | `GET /api/overview` | Returns 10,000 total observations, 3.39% failure rate, cutoff 0.31 |
| **4. Statistics** | `GET /api/statistics` | Returns 7 numeric tests with Benjamini-Hochberg FDR adjustments |
| **5. Model Metrics** | `GET /api/model/metrics` | Returns genuine out-of-fold and held-out test evaluation scores |
| **6. Legacy Predict** | `POST /api/predict` | With valid sensor JSON, returns anomaly score and operational status |
| **7. V2 Track Config** | `GET /api/v2/config` | Returns multi-dataset track list and CWRU research gating status |
| **8. V2 Predict API** | `POST /api/v2/predict` | Executes track-aware inference for AI4I or gated CWRU models |
| **9. Simulator Step** | `POST /api/simulator/step` | With state payload, returns tick + 1, sensor reading, and prediction |
| **10. Web Dashboard** | `https://<frontend-url>.vercel.app` | Header shows service status; track switcher and all 7 views render |
| **11. Diagnostics Workbench** | Diagnostics Tab | Allows toggling between AI4I milling and CWRU bearing vibration diagnostics |
| **12. CSV Export** | Data & Audit Tab | Click **Export Session CSV**; downloads clean CSV in browser |

---

## 🏛️ Multi-Dataset Model Architecture (Stages 3C & 3D)

The platform supports independent industrial machine-learning tracks under a unified architecture governed by strict isolation boundaries:

### Supported Tracks

1. **AI4I Machine Failure Track (`ai4i_machine_failure`)**
   - **Domain:** Synthetic CNC milling machine telemetry benchmark (UCI AI4I 2020; 10,000 observations).
   - **Semantics:** Product quality variants (Type L, M, H) reflect dataset categorical tiers, not 3 independently registered physical fleet machines.
   - **Task:** Binary failure classification (`ai4i_machine_failure_classification`).
   - **Model:** `ai4i_machine_failure_rf_production` (`ACCEPTED_FOR_PRODUCTION`).
   - **Input Schema:** `ai4i_tabular_v1` (6 features: Type, Air Temp, Process Temp, RPM, Torque, Tool Wear).
   - **Calibration Status:** `STATISTICAL_ESTIMATE` (Synthetic benchmark anomaly score; not certified for physical shutdown).

2. **CWRU Bearing Fault Track (`cwru_bearing`)**
   - **Domain:** Academic test rig accelerometer vibration (Case Western Reserve University Bearing Data Center; 56 recordings, 1,609 feature windows).
   - **Semantics:** Reliance 2 hp test stand with SKF 6205-2RS bearings is a reference laboratory rig, not an operational machine owned or monitored by the user.
   - **Tasks:**
     - Four-Class Health State (`cwru_bearing_fault_4class`: Ball, Inner Race, Normal, Outer Race).
     - Three-Class Fault Mode Diagnosis (`cwru_bearing_fault_3class`: Ball, Inner Race, Outer Race; Normal strictly excluded).
   - **Models:** `cwru_bearing_fault_4class_rf_v1` and `cwru_bearing_fault_3class_rf_v1` (`ACCEPTED_RESEARCH`).
   - **Input Schema:** `cwru_time_freq_16feat_v1` (16 approved time-frequency and envelope power features).
   - **Calibration Status:** `UNCALIBRATED` (Raw tree-ensemble vote frequencies; do not interpret as true physical certainty).
   - **Research Gating:** Governed by `ENABLE_CWRU_RESEARCH_INFERENCE=true` environment variable.

### Scientific Evaluation Protocols (CWRU Track)

- **Protocol A — Recording-Disjoint Four-Class:**
  - Evaluates 4 health states (`Normal`, `Inner Race`, `Ball`, `Outer Race`) partitioned by `recording_id`.
  - Assesses generalization across separate recording runs. Does not establish unseen physical bearing generalization.
  - Balanced Accuracy: 99.39% · Macro-F1: 0.9914 · Brier Score: 0.0125.
- **Protocol B — Specimen-Disjoint Three-Class:**
  - Evaluates 3 fault modes (`Inner Race`, `Ball`, `Outer Race`; Normal excluded) partitioned by `derived_specimen_group`.
  - Assesses fault diagnosis on held-out physical bearing specimens across 3-fold cross-validation.
  - Balanced Accuracy: 78.24% · Macro-F1: 0.7780 · Brier Score: 0.7833. The two 0.014" race flaw recordings (IR_0.014 and OR_0.014) account for 93.5% of non-Ball errors (232/248) and 77.9% of total Protocol B classification errors (232/298) due to severe empirical vibration attenuation on the CWRU test bench.
- **Protocol C — Operating-Condition Holdout:**
  - Train on 0, 1, 2 HP motor loads &rarr; Test on unseen 3 HP motor load condition.
  - Evaluates transfer across operating conditions; physical bearing specimens overlap across train and test.
  - Balanced Accuracy: 98.60% · Macro-F1: 0.9800 · Brier Score: 0.0245.

### Canonical Identifiers and External Alias Mappings

| Domain | Canonical Identifier (Stage 3C Source of Truth) | Supported Aliases |
|---|---|---|
| **Dataset ID** | `ai4i_machine_failure` | `ai4i`, `ai4i_2020`, `ai4i_2020_raw` |
| **Dataset ID** | `cwru_bearing` | `cwru`, `cwru_bearing_processed_v1` |
| **Task ID** | `ai4i_machine_failure_classification` | `binary_classification`, `ai4i_failure_prediction` |
| **Task ID** | `cwru_bearing_fault_4class` | `multiclass_classification`, `4class`, `cwru_4class` |
| **Task ID** | `cwru_bearing_fault_3class` | `fault_diagnosis`, `3class`, `cwru_3class`, `three_class_fault_mode_diagnosis` |
| **Model ID** | `ai4i_machine_failure_rf_production` | `ai4i_rf_production_v1`, `ai4i_production_rf` |
| **Model ID** | `cwru_bearing_fault_4class_rf_v1` | `cwru_rf_4class_v1` |
| **Model ID** | `cwru_bearing_fault_3class_rf_v1` | `cwru_rf_3class_v1` |
| **Schema ID** | `ai4i_tabular_v1` | `ai4i_process_features_v1` |
| **Schema ID** | `cwru_time_freq_16feat_v1` | `cwru_time_freq_16feat_v1` |

### Security & Research Gating Policy

> **SECURITY DISCLOSURE:**  
> The `ENABLE_CWRU_RESEARCH_INFERENCE` setting functions strictly as a **feature availability gate**, not an authentication or authorization mechanism. When enabled, the research prediction endpoint (`/api/v2/predict`) can execute research model inference without user identity verification. Deploying this application to public environments with research inference enabled without a dedicated API gateway, token-based authentication (OAuth2/JWT), or network-level access control constitutes an operational security risk. Research inference should remain **disabled (`false`)** in public production deployments until authorization infrastructure is provisioned.

### Unified V2 REST API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/v2/config` | Platform multi-track configuration and research gating status |
| `GET` | `/api/v2/datasets` | Dataset registry catalog (licensing, availability, supported tasks) |
| `GET` | `/api/v2/models` | Model registry catalog (lifecycle states, metrics, limitations, SHA-256) |
| `GET` | `/api/v2/schemas` | Feature-schema registry (ordering, types, physical units) |
| `GET` | `/api/v2/audit` | In-memory process-level prediction request audit trail |
| `POST` | `/api/v2/predict` | Unified track-aware prediction endpoint (enforces isolation & gating) |

#### Example V2 Prediction Request (CWRU Four-Class Benchmark Observation)
```bash
curl -X POST http://localhost:8000/api/v2/predict \
  -H "Content-Type: application/json" \
  -d '{
    "dataset_id": "cwru_bearing",
    "task_id": "cwru_bearing_fault_4class",
    "records": {
      "de_rms": 0.07125,
      "de_peak_to_peak": 0.48801,
      "de_kurtosis": 2.86839,
      "de_skewness": -0.03933,
      "de_crest_factor": 3.52007,
      "de_shape_factor": 1.25177,
      "de_impulse_factor": 4.40632,
      "de_margin_factor": 5.21243,
      "spectral_centroid": 3047.08,
      "spectral_spread": 1633.81,
      "resonance_band_magnitude_kurtosis": 191.47,
      "bpfo_envelope_power": 76.13,
      "bpfi_envelope_power": 13.08,
      "two_bsf_envelope_power": 13.06,
      "shaft_harmonics_ratio": 0.000062,
      "high_freq_resonance_ratio": 0.6983
    }
  }'
```

---

## ⚡ Stage 4: Advanced Predictive Intelligence, Real-Time Telemetry & Production Readiness

The platform includes an enterprise telemetry ingestion, predictive diagnostics, remaining useful life (RUL) prognostics, and production security subsystem:

### 1. Telemetry Ingestion & Simulator Conditions

The real-time vibration simulator generates 2,048 Hz synthetic acceleration signals spanning exactly **7 deterministic operational conditions** across 4 distinct categories:

1. **Signal Operating Condition (1):**
   - `STABLE_BASELINE` (*"Nominal Baseline (Steady Operation)"*): Stationary Gaussian background noise with nominal shaft rotational harmonics.
2. **Abnormal Vibration Conditions (4):**
   - `INCREASED_AMPLITUDE` (*"Increased Vibration (Unbalance)"*): Amplified fundamental rotational harmonic ($1\times$ RPM unbalance).
   - `INCREASED_PERIODIC_VIBRATION` (*"Periodic Impacting (Outer Race Defect)"*): Repetitive outer race shock impacts at BPFO harmonics with exponentially decaying ring-down envelopes.
   - `IMPULSIVE_DISTURBANCES` (*"Impulsive Transients (Cavitation / Debris)"*): Random high-kurtosis non-periodic impulsive spikes.
   - `FREQUENCY_SHIFTED_VIBRATION` (*"Frequency Shift (Speed Variation)"*): Shifted rotational frequency modeling operational speed drift.
3. **Data-Quality Condition (1):**
   - `INTERMITTENT_SAMPLING_GAPS` (*"Telemetry Packet Loss (Sampling Gaps)"*): Periodic telemetry packet drops and sampling gaps.
4. **Sensor State Condition (1):**
   - `SENSOR_DISCONNECTION` (*"Sensor Disconnection (Flatline)"*): Zero-signal flatline simulating transducer disconnection or lead breakage.

### 2. Alert Hysteresis & Overlapping Window Debouncing

- **Windowing Parameters:** Sliding window size $N = 2,048$ samples, sampling rate $f_s = 2,048\text{ Hz}$ ($t_{\text{win}} = 1.0\text{ s}$), 50% overlap ($S = 1,024$ samples, $t_{\text{stride}} = 0.5\text{ s}$).
- **Non-Independence:** Consecutive windows share 1,024 samples (50% sample reuse), making consecutive feature vectors temporally and statistically correlated rather than independent observations.
- **Operational Debounce Mechanism ($K=3$):** The alert state machine requires $K = 3$ consecutive anomalous windows before transitioning an alert to `CREATED`.
  - *Transient Filtering:* For clean, non-ringing disturbances lasting $\tau < 0.5\text{ s}$, the perturbation appears in at most 2 consecutive overlapping windows, resetting the counter to 0 on the subsequent nominal window.
  - *Scientific Limitation & Ring-Down:* $K=3$ acts as an operational debounce filter, **NOT a mathematical guarantee of universal transient immunity or statistical independence**. Physical impacts that excite structural resonance, mechanical ringing, or transducer filter ring-down can contaminate 3 or more consecutive windows, triggering an alert.
- **Alert Timing Disambiguation (Preventing Conflation):**
  1. *Initial Window Formation Time:* $t_{\text{win}} = N / f_s = 2,048 / 2,048 = 1.0\text{ second}$ (time required to fill the first complete buffer).
  2. *Subsequent Evaluation Interval (Stride Duration):* $t_{\text{stride}} = S / f_s = 1,024 / 2,048 = 0.5\text{ seconds}$ (time between successive sliding window evaluations).
  3. *Evaluation-to-Alert Latency:* $(K - 1) \times t_{\text{stride}} = (3 - 1) \times 0.5\text{ s} = 1.0\text{ second}$ (elapsed time from the 1st anomalous evaluation to the 3rd anomalous evaluation).
  4. *Total Elapsed Signal-Onset-to-Alert Time:* $t_{\text{total}} = t_{\text{win}} + (K - 1) \times t_{\text{stride}} = 1.0\text{ s} + 2 \times 0.5\text{ s} = 2.0\text{ seconds}$ (idealized duration from the onset of a sustained abnormal vibration signal to alert creation).
  - *Operational Timing Disclaimer:* These calculated values are idealized analytical estimates under the stated synchronous windowing and stride assumptions with zero transport/queuing delays. They do NOT represent a guaranteed maximum detection latency under physical edge computing conditions where network buffering, thread scheduling jitter, or ingest backpressure may occur.

### 3. Model Explainability Formulation

- Feature attributions are computed via **Saabas greedy decision-tree path decomposition** (`treeinterpreter` formulation), satisfying the additive local attribution identity:
  $$\sum_{i=1}^{P} \phi_i + \text{Base Value} = \hat{p}(\text{Failure})$$
- *Scientific Disclaimer:* This method decomposes tree decision paths greedily. It explicitly disclaims Scott Lundberg's TreeSHAP (game-theoretic Shapley values with conditional expectations) and makes no causal assertions regarding physical failure mechanisms.

### 4. Remaining Useful Life (RUL) Prognostics & Provenance

- **Human-Readable Identity:** **Synthetic Bearing Degradation RUL** (primary ID: `synthetic_bearing_rul_rf_v1`; backward-compatible alias: `nasa_ims_bearing_rul_rf_v1`).
- **Dataset Source:** Calibrated simulation prototype (`synthetic_bearing_degradation_v1`) parameterized from published run-to-failure characteristics of Rexnord ZA-2115 rolling bearings under steady radial load.
- **Provenance Disclosure:** The RUL model was trained on physically motivated synthetic degradation trajectories, NOT raw NASA IMS ASCII/binary sensor files. The physical NASA IMS bearing dataset is registered as a planned candidate integration (`PLANNED_CANDIDATE`).
- **Evaluation:** Evaluated on held-out synthetic test bearing 4 (MAE: 57.84 hours, RMSE: 82.91 hours). Prediction intervals reflect uncalibrated tree ensemble dispersion (`TREE_ENSEMBLE_DISPERSION_UNCALIBRATED`; 10th and 90th percentiles across 100 decision trees), not calibrated coverage intervals.

### 5. Healthy Baseline & Anomaly Severity Disclosures

- **Baseline Provenance:** The default operational baseline (`PUMP-01`, Flowserve 100-80-250 slurry pump) represents an **illustrative synthetic engineering testbed mockup**, not manufacturer-certified calibration data.
- **Thresholds:** Anomaly severity tiers ($[0.0, 0.35)$ `NORMAL`, $[0.35, 0.65)$ `WARNING`, $[0.65, 1.00]$ `CRITICAL`) are development engineering heuristics, not ISO 10816 certified boundary limits.

### 6. Production Security & Token Lifecycle

- **NIST SP 800-63B-4 Password Security:**
  - Enforces a minimum of 15 characters for single-factor authentication (passwords/passphrases). (NIST permits 8 characters only when multi-factor authentication is configured).
  - Permits long passphrases up to 128 characters without arbitrary character composition rules.
  - Rejects candidate passwords against a blocklist of common, dictionary, and compromised credentials.
  - *Blocklist Scope & Extensibility Disclosure:* The built-in blocklist (`COMMON_PASSWORDS_BLOCKLIST`) is a curated static baseline (32 items) designed for defense-in-depth, NOT a comprehensive dictionary of billions of compromised credentials. For production environments requiring full coverage, operators can point `PASSWORD_BLOCKLIST_FILE` to an offline wordlist without introducing runtime external network egress.
- **Bootstrap Abort:** In `ENVIRONMENT=production`, application startup immediately aborts if `JWT_SECRET_KEY` is missing/default/short (< 32 chars) or if `BOOTSTRAP_ADMIN_PASSWORD` / `BOOTSTRAP_OPERATOR_PASSWORD` are missing, default, or fail NIST SP 800-63B requirements (< 15 chars or blocklisted).
- **PBKDF2 Auto-Upgrade:** On login, legacy 100,000-iteration PBKDF2 password hashes are transparently upgraded to 600,000 iterations with a fresh 16-byte random salt and saved in SQLite without account recreation. Failed authentication attempts never modify stored credentials.
- **Signed Tokens:** Tokens strictly encode standard JWT claims (`alg="HS256"`, `jti`, `sub`, `username`, `role`, `iss`, `aud`, `iat`, `exp`) signed via HMAC-SHA256. Verifier enforces algorithm check (`HS256` only; rejects `"none"` and asymmetric algorithms), claims validation, and key rotation rejection.
- **Single-Host SQLite Revocation Constraint:** Token revocation on logout is persisted to the local SQLite `revoked_tokens` table. Multi-host / multi-pod horizontal deployments require an external shared store (such as Redis or PostgreSQL); SQLite persistence alone is not a distributed session architecture.

---

## 🧪 Automated Test Suite Execution

```bash
# Run all Python unit, integration, compatibility, and consistency tests
PYTHONPATH=. .venv/bin/pytest

# Run frontend ESLint and Next.js static build check
cd frontend && npm run lint && npm run build
```

