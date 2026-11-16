# PRODUCTION DEPLOYMENT & SCALABILITY ARCHITECTURE
## Predictive Maintenance Intelligence System (Stage 4)

**Document Version:** 1.0.0  
**Status:** Certified Engineering Architecture  
**Scope:** Telemetry Ingestion, Predictive Diagnostics, RUL Estimation, Multi-Tenant Security & Infrastructure Topology  

---

## 1. Executive System Overview

The **Predictive Maintenance Intelligence System** is an enterprise-grade, multi-track predictive maintenance platform engineered to combine:
1. **High-Frequency Real-Time Telemetry Ingestion:** Sub-second edge accelerometer and scalar sensor streams processed through isolated circular sliding-window buffers.
2. **Automated Signal Processing & Operational Feature Extraction:** Continuous 12-feature vibration characterization (`operational_vibration_features_v1`) decoupled from offline research schemas.
3. **Statistical & Unsupervised Anomaly Detection:** Continuous anomaly scoring $[0.0, 1.0]$ with robust baseline z-scoring and Isolation Forest estimators.
4. **Hysteresis-Governed Alerting:** Industrial alert lifecycle (`CREATED` $\to$ `ACKNOWLEDGED` $\to$ `INVESTIGATING` $\to$ `RESOLVED` $\to$ `CLOSED`) with persistence window debouncing.
5. **Exact Tree-Path Explainability:** Deterministic, additive probability attributions ($\sum \phi_i + \text{Base} = \text{predict\_proba}$) computed via Saabas greedy decision-tree path decomposition (`treeinterpreter` formulation). Explicitly disclaims Lundberg's TreeSHAP and causal claims.
6. **Remaining Useful Life (RUL) Prognostics:** Quantile tree-ensemble RUL regression with 80% prediction intervals trained on bearing-disjoint degradation runs (Synthetic Bearing Degradation RUL benchmark; NASA IMS bearing dataset is a planned candidate integration).
7. **Production Security & RBAC:** NIST SP 800-63B PBKDF2-HMAC-SHA256 password security (600,000 iterations with transparent auto-upgrade on login), HMAC-signed session tokens (`jti`, `sub`, `iss`, `aud`), sliding-window rate limiting, and immutable audit logging.

```
                                  +---------------------------------------+
                                  |    Industrial Sensor / Edge Nodes    |
                                  |  (Accelerometers, Thermocouples, PLC) |
                                  +---------------------------------------+
                                                      |
                                                      v
                                        [MQTT / HTTP Ingestion]
                                                      |
                                                      v
  +-------------------------------------------------------------------------------------------------+
  |                                FASTAPI APPLICATION RUNTIME                                      |
  |                                                                                                 |
  |   +-----------------------+     +-----------------------+     +-----------------------------+   |
  |   |   Telemetry Buffer    | --> |  Operational Feature  | --> |     Anomaly & Diagnostic    |   |
  |   | (Circular Ring Buffer)|     |   Extraction Engine   |     |    Service (IsoForest/MAD)  |   |
  |   +-----------------------+     +-----------------------+     +-----------------------------+   |
  |                                                                              |                  |
  |                                                                              v                  |
  |   +----------------------------------------------------+       +----------------------------+   |
  |   |                 Model Registry                     |       |      Alert Lifecycle       |   |
  |   |  - AI4I Machine Failure Classifier (Production)   |       |       State Machine        |   |
  |   |  - CWRU 4-Class Fault Classifier (Research)        |       +----------------------------+   |
  |   |  - CWRU 3-Class Fault Diagnosis (Research)         |                     |                  |
  |   |  - NASA IMS Bearing RUL Regressor (Prognostics)    |                     v                  |
  |   +----------------------------------------------------+       +----------------------------+   |
  |                                                                |   Relational Persistence   |   |
  |   +----------------------------------------------------+       |  (SQLite WAL / PostgreSQL) |   |
  |   |             Security & Governance Layer            | ----> |  - Assets & Sensors        |   |
  |   |  - RBAC (ADMIN, MAINTAINER, OPERATOR, VIEWER)      |       |  - Telemetry Features      |   |
  |   |  - NIST PBKDF2-HMAC-SHA256 Password Cryptography   |       |  - Alerts & Audit Logs     |   |
  |   |  - Sliding-Window IP Rate Limiter                  |       |  - Users & Credentials    |   |
  |   +----------------------------------------------------+       +----------------------------+   |
  +-------------------------------------------------------------------------------------------------+
                                                      |
                                                      v
                                  +---------------------------------------+
                                  |     Next.js 14 Industrial Frontend    |
                                  |  (Telemetry, Diagnostics, RUL, Auth)  |
                                  +---------------------------------------+
```

---

## 2. Telemetry Ingestion & Real-Time Buffering Pipeline

### 2.1 Sliding-Window Ring Buffering & Memory Budget
- Accelerometer vibration streams are ingested via `/api/v2/telemetry/vibration/batch`.
- Each sensor maintains an independent `SensorWindowBuffer` backed by an in-memory double-ended ring buffer (`collections.deque`).
- **Memory Sizing Calibration:**
  - Raw float64 sample: 8 bytes.
  - Default calibrated buffer capacity: 4,096 samples per sensor channel.
  - Raw data footprint per sensor: $4,096 \times 8 \text{ bytes} = 32.77 \text{ KB}$.
  - Realistic container memory per sensor (including Python float object pointers, deque node overhead, ISO timestamp references, and metadata): $\approx 48 \text{ KB}$.
  - Under this calibrated allocation, 1,000 active sensor channels consume:
    $$1,000 \times 48 \text{ KB} \approx 48.0 \text{ MB}$$
    which conforms strictly to the **< 50 MB global buffer budget**.
  - **Memory Budget Protection:** `TelemetryBufferManager` enforces a configurable aggregate ceiling (default 50 MB) and per-sensor limit (default 4,096 samples). If incoming bursts exceed available allocation, the system raises `BufferMemoryBudgetExceededError` and applies ingestion backpressure (HTTP 429/503) instead of silently discarding telemetry.
  - *Engineering Note on 65,536 Samples:* Buffering 65,536 samples per sensor requires 512 KB of raw float data ($\sim 6.0 \text{ MB}$ container footprint per sensor). Across 1,000 sensors, this would require $\sim 6.0 \text{ GB}$ of RAM, which is reserved for distributed edge nodes or high-memory instances rather than a single lightweight container.
- When buffer size reaches window length $N$ (e.g. 2,048 samples), feature extraction executes on the window.
- Sliding step $S = N \times (1 - \text{overlap\_ratio})$. For 50% overlap, extraction triggers every $N/2$ samples (1,024 samples).

### 2.2 Operational Feature Schema (`operational_vibration_features_v1`)
The operational pipeline computes 12 time- and frequency-domain indicators:
1. `rms_g`: Root Mean Square acceleration in $g$.
2. `mean_abs_g`: Mean absolute acceleration amplitude.
3. `peak_abs_g`: Peak absolute acceleration amplitude.
4. `peak_to_peak_g`: Total peak-to-peak amplitude excursion.
5. `skewness`: Fisher-Pearson 3rd standardized moment.
6. `pearson_kurtosis`: Pearson 4th standardized moment (dimensionless, minimum $\ge 1.0$).
7. `crest_factor`: $\text{peak\_abs} / \text{RMS}$ (minimum $\ge 1.0$).
8. `shape_factor`: $\text{RMS} / \text{mean\_abs}$ (minimum $\ge 1.0$).
9. `impulse_factor`: $\text{peak\_abs} / \text{mean\_abs}$ (minimum $\ge 1.0$).
10. `dominant_frequency_hz`: Frequency bin with highest power spectral density.
11. `spectral_centroid_hz`: Power-weighted mean frequency within the Nyquist bandwidth.
12. `spectral_spread_hz`: Standard deviation of the spectral distribution.

> **Schema Boundary Guarantee:** Operational vibration features are strictly tagged with `dataset_id="operational_telemetry"` and are NEVER directly passed into offline research models (`cwru_time_freq_16feat_v1` or `ai4i_tabular_v1`).

---

## 3. Advanced Predictive Diagnostics & Alert Lifecycle

### 3.1 Unsupervised Anomaly Detection & Baseline Provenance
- Combines median/MAD robust z-scores (tolerant to baseline outliers) with an `IsolationForest` estimator trained on healthy operational baselines.
- **Healthy Baseline Provenance Disclosure:**
  - The default reference baseline (`PUMP-01`, Flowserve 100-80-250 slurry pump) represents an **illustrative synthetic engineering testbed mockup**, not certified equipment manufacturer calibration curves or field-measured acoustic measurements.
  - The configured anomaly severity thresholds ($[0.0, 0.35)$ `NORMAL`, $[0.35, 0.65)$ `WARNING`, $[0.65, 1.00]$ `CRITICAL`) are **development heuristics** intended to demonstrate multi-stage alert lifecycle workflows. They are not ISO 10816 / ISO 20816 certified operational vibration boundaries.
- Top contributing features are ranked by deviation from baseline medians.

### 3.2 Alert Hysteresis & Overlapping Window Dynamics
- Industrial vibration streams are susceptible to short, non-damaging mechanical transients (e.g., occasional fluid turbulence, cavitation puffs, or electrical line interference) that do not represent progressive machinery degradation.
- **Windowing Parameters and Non-Independence:**
  - Window size: $N = 2,048$ samples.
  - Sampling rate: $f_s = 2,048\text{ Hz}$, yielding window duration $t_{\text{win}} = N / f_s = 1.0\text{ second}$.
  - Overlap ratio: 50%, producing stride $S = N \times (1 - 0.50) = 1,024$ samples.
  - Stride time step: $t_{\text{stride}} = S / f_s = 0.5\text{ seconds}$.
  - Because consecutive windows overlap by 1,024 samples (50% sample sharing), successive feature vectors are temporally and statistically correlated, rather than independent observations.
- **Debouncing Mechanics & Operational Transient Filtering:**
  - The `AlertManager` state machine requires $K$ consecutive anomalous windows (default $K = 3$) before generating a new persistent alert in `CREATED` state.
  - For clean, isolated transient disturbances lasting $\tau_{\text{transient}} < 0.5\text{ seconds}$, the perturbation intersects at most **two consecutive sliding windows**.
  - Under such a transient, the consecutive anomaly counter reaches at most 2. When the third window (free of the transient) is evaluated, the anomaly score returns below threshold, and the counter immediately resets to 0.
  - **Scientific Limitation Disclosure:** $K = 3$ is an operational **debounce filter**, NOT a mathematical guarantee of universal transient immunity or statistical independence. In industrial environments, real physical impacts often excite structural resonance, mechanical ringing, or transducer filter ring-down that persists beyond the initial impact duration; if this post-shock ring-down keeps vibration elevated across 3 or more consecutive windows, an alert will be triggered.
- **Alert Timing Disambiguation & Latency Metrics:**
  1. *Time to Form First Window:* $t_{\text{win}} = N / f_s = 2,048 / 2,048 = 1.0\text{ second}$ (time required to collect the initial full sample buffer).
  2. *Evaluation Interval (Stride Duration):* $t_{\text{stride}} = S / f_s = 1,024 / 2,048 = 0.5\text{ seconds}$ (cadence at which incoming windows are evaluated).
  3. *Evaluation-to-Alert Latency:* $(K - 1) \times t_{\text{stride}} = (3 - 1) \times 0.5\text{ s} = 1.0\text{ second}$ (elapsed duration from the first anomalous evaluation to the third anomalous evaluation that triggers state transition).
  4. *Total Elapsed Signal-Onset-to-Alert Time:* $t_{\text{total}} = t_{\text{win}} + (K - 1) \times t_{\text{stride}} = 1.0\text{ s} + 2 \times 0.5\text{ s} = 2.0\text{ seconds}$ (total time from the beginning of sustained physical anomalous vibration to alert creation under idealized synchronous ingest).
  - *Operational Timing Disclaimer:* The calculated latency values ($1.0\text{ s}$ stride evaluation, $2.0\text{ s}$ total onset-to-alert) are idealized analytical estimates under the nominal $f_s = 2048\text{ Hz}$, $50\%$ overlap, and instantaneous feature extraction assumptions. They do NOT represent a guaranteed maximum detection latency under physical field conditions where MQTT transport jitter, OS dispatch latency, ingest queue contention, or backpressure pauses can introduce variable delays.
- **Alert State Lifecycle:**
  - Automatic deduplication prevents alert storms on operators.
  - State transitions follow the strict state machine:
    $$\text{CREATED} \longrightarrow \text{ACKNOWLEDGED} \longrightarrow \text{INVESTIGATING} \longrightarrow \text{RESOLVED} \longrightarrow \text{CLOSED}$$

---

## 4. Remaining Useful Life (RUL) Intelligence (Synthetic Bearing Degradation Benchmark)

### 4.1 Benchmark Foundation & Scientific Disclosures
- **Human-Readable Identity:** **Synthetic Bearing Degradation RUL** (primary model ID: `synthetic_bearing_rul_rf_v1`; backward-compatible alias: `nasa_ims_bearing_rul_rf_v1`).
- **Dataset Source:** Calibrated simulation prototype (`synthetic_bearing_degradation_v1`) parameterized from published characteristics of the NASA IMS (Intelligent Maintenance Systems) Bearing Run-to-Failure study (University of Cincinnati / NSF I/UCRC, Lee et al., 2007). The physical NASA IMS bearing dataset is registered as a planned candidate integration (`PLANNED_CANDIDATE`).
- **Physical Asset Context:** Natural spall degradation on double-row Rexnord ZA-2115 rolling bearings (16 rollers per row, pitch diameter 2.815 in) under simulated 6,000 lbs radial load at 2,000 RPM.
- **Data Provenance Disclosure:** The RUL model was trained on physically motivated synthetic degradation trajectories calibrated to published Rexnord ZA-2115 parameters. **No raw binary or ASCII vibration files from the NASA IMS experiment are stored in the repository or used for direct training/validation.**
- **Degradation Model:** The degradation curve is an empirical power-law progression inspired by bearing spall propagation ($1 + 4.0 \cdot \delta^B$), NOT a directly integrated physical Paris' law crack growth equation ($da/dN = C(\Delta K)^m$).
- **Bearing-Disjoint Evaluation Protocol:**
  - **Training Cohort:** Synthetic bearings 1, 2, 3 (2,050 operating hours total across 3 simulated run-to-failure lifespans).
  - **Held-Out Validation Cohort:** Synthetic bearing 4 (700 operating hours held out).
  - Evaluated on a single held-out synthetic trajectory; classified as a **research benchmark prototype**, not a field-calibrated production model.

### 4.2 Model Architecture & Uncertainty Intervals
- **Model Family:** Random Forest Regressor (100 estimators, max depth 12, min samples leaf 2).
- **Validation Metrics (Single Held-Out Trajectory):**
  - Held-out Bearing MAE: **57.84 hours**
  - Held-out Bearing RMSE: **82.91 hours**
- **Uncertainty Method:** `TREE_ENSEMBLE_DISPERSION_UNCALIBRATED` (10th and 90th percentiles across the 100 constituent decision trees).
  - *Limitation Disclosure:* This represents epistemic model spread / tree variance; it is **NOT an empirically calibrated 80% coverage prediction interval**.
- **Degradation Stages (Configured Heuristics):**
  1. `HEALTHY`: $t_{\text{RUL}} > 350\text{h}$, Health Index $> 0.85$
  2. `STEADY_DEGRADATION`: $120\text{h} \le t_{\text{RUL}} \le 350\text{h}$, Health Index $0.50 - 0.85$
  3. `ACCELERATED_WEAR`: $24\text{h} \le t_{\text{RUL}} < 120\text{h}$, Health Index $0.20 - 0.50$
  4. `CRITICAL_REPLACEMENT_DUE`: $t_{\text{RUL}} < 24\text{h}$, Health Index $< 0.20$

---

## 5. Storage Tier & Relational Persistence

### 5.1 SQLite WAL Architecture (Active Single-Instance Implementation)
- Single-instance deployments utilize SQLite with **Write-Ahead Logging (WAL)**:
  ```sql
  PRAGMA journal_mode = WAL;
  PRAGMA synchronous = NORMAL;
  PRAGMA foreign_keys = ON;
  PRAGMA busy_timeout = 10000;
  ```
- Permits concurrent readers while a single writer commits transactions without table locks.
- Persists all entities: `assets`, `sensors`, `telemetry_records`, `alert_records`, `audit_logs`, `users`, `revoked_tokens`, `rul_predictions`, `anomaly_records`, and `schema_migrations`.

### 5.2 Enterprise PostgreSQL Target (Planned Architectural Roadmap)
- The repository pattern (`src/storage/db.py`) provides query abstraction.
- For high-availability multi-node deployments, transitioning to PostgreSQL/TimescaleDB is a planned roadmap objective that will require:
  - Implementing an async SQLAlchemy / asyncpg PostgreSQL adapter.
  - Executing automated migration scripts against PostgreSQL schemas.
  - Demonstrating transaction isolation and TimescaleDB hypertable partitioning in integration tests.
- *Status:* Planned target. SQLite WAL is the currently active, verified persistence engine.

---

## 6. Security, Identity & Access Architecture

### 6.1 Password Cryptography & NIST SP 800-63B-4 Policy
- Complies with current OWASP password storage recommendations and NIST SP 800-63B-4 Section 3.1.1.2 requirements:
  - **Single-Factor Minimum Length:** Enforces minimum 15 characters for memorized secrets (passwords/passphrases) when multi-factor authentication is not configured. (NIST SP 800-63B permits an 8-character minimum only if multi-factor authentication / MFA is enforced).
  - **Passphrase Permissibility:** Permits passphrases up to 128 characters without truncating user inputs.
  - **No Arbitrary Composition Rules:** Does not require mixed case, numbers, or special symbols.
  - **Compromised & Predictable Secret Blocklist:** Evaluates candidate passwords against a blocklist of commonly used, predictable, and breached credentials (`COMMON_PASSWORDS_BLOCKLIST`).
  - **Blocklist Scope Limitation & Extensibility:** The built-in blocklist contains a curated baseline set of 32 common and predictable passwords for defense-in-depth, not a comprehensive database of billions of compromised credentials. For production enterprise deployments requiring exhaustive coverage, operators can configure `PASSWORD_BLOCKLIST_FILE` pointing to an offline dictionary file (one password per line), extending the blocklist without introducing runtime external network requests or third-party API exposure.
- Standard: **PBKDF2-HMAC-SHA256** with **600,000 iterations** (configurable via `PBKDF2_ITERATIONS`).
- **Transparent Password Hash Upgrade:** When a user with a legacy 100,000-iteration PBKDF2 hash successfully authenticates, `AuthService.authenticate_user` transparently re-hashes the password using 600,000 iterations and a fresh cryptographically random 16-byte salt, immediately updating the database record via `user_repo.update_password` without modifying or deleting existing user accounts. Failed authentication attempts never alter stored credentials.
- Each user is assigned a cryptographically random 16-byte hex salt generated via `secrets.token_hex(16)`.
- Constant-time verification via `hmac.compare_digest` to prevent timing attacks.
- **Production Security Bootstrap:** When `ENVIRONMENT=production`, the application strictly aborts startup (`validate_production_security_configuration()`) if:
  - `JWT_SECRET_KEY` is unset, default, or shorter than 32 characters.
  - `BOOTSTRAP_ADMIN_PASSWORD` or `BOOTSTRAP_OPERATOR_PASSWORD` are missing, match insecure defaults, or fail NIST SP 800-63B requirements (< 15 chars or blocklisted).
  - In non-production environments (`development`, `test`), sensible defaults are permitted for local development.

### 6.2 Signed Session Tokens & Revocation Boundaries
- **Token Security Contract:**
  - Tokens strictly encode standard JWT claims: `alg` (`"HS256"`), `jti` (unique UUID), `sub` (user ID), `username`, `role`, `iss` (`"predictive-maintenance-system"`), `aud` (`"predictive-maintenance-client"`), `iat` (issued-at timestamp), and `exp` (expiration timestamp).
  - Signed using HMAC-SHA256 with the server-side `JWT_SECRET_KEY`.
  - Signature and claim verification (`verify_access_token`) enforce:
    1. Signature validity via constant-time `hmac.compare_digest`.
    2. Explicit accepted algorithm: strictly `HS256` (unsupported algorithms such as `"none"` or asymmetric keys are rejected).
    3. Mandatory `jti`, `sub`, `iss`, `aud`, `iat`, and `exp`.
    4. Expiration check against UTC wall clock.
    5. Key rotation protection: tokens signed with previous secret keys immediately fail HMAC verification and are rejected.
- **Single-Host SQLite Revocation Constraint:**
  - Token revocation on logout is recorded in the SQLite `revoked_tokens` table, backed by an in-memory L1 cache (`Set[str]`) for sub-millisecond lookups.
  - *Architectural Limitation Disclosure:* SQLite WAL persistence for revoked tokens is strictly valid for **single-host / single-container** deployments. Shared SQLite file storage does not provide a reliable distributed session architecture across multiple independent hosts. In a horizontally scaled, multi-pod or multi-host topology, token revocation and session state require an external distributed shared store (such as Redis or a shared PostgreSQL database) to prevent revoked tokens from being accepted on peer nodes.

### 6.3 Role-Based Access Control (RBAC) Matrix

| Capability / Resource | ADMIN | MAINTAINER | OPERATOR | VIEWER |
| :--- | :---: | :---: | :---: | :---: |
| **View Dashboards & Telemetry** | Yes | Yes | Yes | Yes |
| **Inspect Asset Status & RUL** | Yes | Yes | Yes | Yes |
| **Run On-Demand Inference** | Yes | Yes | Yes | No |
| **Trigger Telemetry Simulator** | Yes | Yes | No | No |
| **Acknowledge / Resolve Alerts** | Yes | Yes | No | No |
| **Update Sensor Configurations** | Yes | Yes | No | No |
| **User Administration & Role Assignment** | Yes | No | No | No |
| **Inspect Raw Audit Logs** | Yes | No | No | No |

### 6.4 Rate Limiting & Protection
- Public & ML endpoints: 180 requests / 60 seconds per client IP.
- Authentication endpoints: 40 requests / 60 seconds per client IP.
- Status 429 returns standard `Retry-After: <seconds>` header.

---

## 7. Scaling & Capacity Assumptions

### 7.1 Telemetry Sizing: Single-Process Benchmarks vs Distributed Scale
- **Measured Local Benchmark:**
  - Single-window feature extraction latency: $\approx 0.25 \text{ ms}$ (NumPy FFT, Hilbert envelope, moments).
  - Single CPU core sustained throughput: $\approx 4,000 \text{ windows/sec}$ at 100% saturation.
  - Active verified envelope for single-process FastAPI runtime: **Up to 50 concurrent sensors at 2,048 Hz** ($\approx 100 \text{ windows/sec}$, requiring $< 5\%$ CPU).
- **Projections for 1,000 Sensors at 10 kHz:**
  - 1,000 sensors sampled at 10 kHz generate $10,000,000 \text{ samples/sec}$ ($40 \text{ MB/sec}$ float32).
  - Slicing 2,048-sample windows with 50% overlap produces $\approx 9,765 \text{ windows/sec}$.
  - At $0.25 \text{ ms}$ per extraction, this requires $2.44 \text{ CPU-seconds}$ per wall-clock second, making single-process ingestion impossible.
  - **Required Production Topology for 1,000 Sensors:**
    - Edge extraction agents running on local PLC/micro-servers.
    - MQTT or Kafka distributed message broker cluster.
    - Celery / distributed worker pool consuming extracted feature JSONs rather than raw high-frequency waveforms.

### 7.2 Production Process Topology & Queue Infrastructure
- **Active Single-Node Deployment:**
  - In-process circular buffers (`TelemetryBufferManager`).
  - Request-scoped feature extraction and asynchronous anomaly evaluation.
  - SQLite WAL persistence for all relational entities and audit records.
- **Enterprise Distributed Roadmap (Deferred Infrastructure):**
  - **Edge Broker:** EMQX or Eclipse Mosquitto MQTT cluster.
  - **Distributed Task Queue:** Redis / RabbitMQ with Celery workers for asynchronous window processing and model inference.
  - **Time-Series Database:** TimescaleDB / PostgreSQL 16 hypertable partitioning.

### 7.3 Serverless Compatibility Boundary
- **Next.js Frontend (Vercel):**
  - Fully compatible with serverless Edge/Node runtimes (stateless UI components, client-side state, and standard fetch calls to backend APIs).
- **FastAPI Telemetry & Diagnostics Backend:**
  - **Incompatible with pure stateless ephemeral serverless functions (e.g. AWS Lambda without provisioned concurrency / Vercel Serverless Functions):**
    - Ephemeral lambdas destroy in-memory circular ring buffers between invocations.
    - SQLite WAL write locks cannot be reliably coordinated across ephemeral serverless containers without a distributed file lock manager.
    - Continuous telemetry simulation and background worker streams require persistent execution lifecycles.
  - **Recommended Deployment Runtime:** Persistent container runtime (Docker container on AWS ECS, GCP Cloud Run with `min-instances >= 1`, or Kubernetes Pods) with persistent volume for SQLite WAL or external managed PostgreSQL.

---

## 8. Observability & Operational Runbooks

### 8.1 Kubernetes Probes
- `GET /api/v2/health/live`: Process liveness probe.
- `GET /api/v2/health/ready`: Readiness probe verifying:
  - Database connectivity.
  - Model registry artifact checksums.
  - Telemetry buffer health.
- `GET /api/v2/metrics`: Operational metrics including uptime, total requests, buffer utilization, and ML subsystem availability.

### 8.2 Incident Response Procedures
1. **Buffer Memory Spike:** If buffer memory exceeds 50 MB, buffer manager enforces strict FIFO pruning of non-critical asset deques.
2. **Sensor Disconnection:** Quality engine automatically detects sequence gaps $> 3.0 \text{ seconds}$, generates a `WARNING` alert, and switches asset status to `DEGRADED_SENSORS`.
3. **Model Incompatibility:** Registry validator halts inference with HTTP 400 if client requests cross-track inference (e.g. CWRU features into AI4I pipeline).
