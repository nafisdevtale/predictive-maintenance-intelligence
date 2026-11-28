# Render Deployment Guide — FastAPI Backend (Docker + Persistent Disk)

**Project:** Predictive Maintenance Intelligence System  
**Deployment Topology:** Next.js Frontend on Vercel + Stateful FastAPI Backend on Render Docker Web Service  
**Database Engine:** SQLite (WAL mode) mounted on Render Persistent Disk (`/app/data`)

---

## 1. Intended Render Service Configuration

| Setting | Required Value |
| :--- | :--- |
| Service type | Docker Web Service |
| Region | Singapore |
| Compute | 1 CPU / 2 GB RAM |
| Persistent disk | 5 GB |
| Disk mount path | `/app/data` |
| Instances | 1 (strictly single-instance; no autoscaling) |
| Uvicorn workers | 1 (`--workers 1`, enforced by container entrypoint) |
| Health check path | `/health` |
| Database path | `/app/data/production_maintenance.db` |
| Runtime container user | Non-root `appuser` (`UID 10001` / `GID 10001`) |

> [!CAUTION]
> **Single-Instance Requirement:** Never scale Render instances above **1** or override `--workers` above **1**. Telemetry ring buffers (`src/telemetry/service.py`), $K=3$ alert hysteresis state (`src/diagnostics/alerts.py`), sliding-window rate limiters (`src/security/middleware.py`), and SQLite WAL write serialization all require a single process attached to one local block disk.

---

## 2. Required Render Environment Variables

Configure these in **Render Dashboard -> Environment**. All secrets must be entered as **Render Secret Environment Variables** — never commit actual secret values to Git, documentation, or build logs.

| Variable | Value / Rule | Notes |
| :--- | :--- | :--- |
| `ENVIRONMENT` | `production` | Enables fail-closed DB & startup security validation, disables `/docs` & `/openapi.json` |
| `DATABASE_PATH` | `/app/data/production_maintenance.db` | Must point inside the Render persistent disk mount |
| `ALLOWED_ORIGINS` | Exact Vercel production origin (e.g. `https://<your-app>.vercel.app`) | Comma-separated if needed; never `*` in production |
| `ENABLE_PREVIEW_CORS` | `false` | Keep disabled in production |
| `JWT_SECRET_KEY` | **Secret** (>= 32 high-entropy random chars) | Required; startup aborts if missing, short, or default |
| `BOOTSTRAP_ADMIN_PASSWORD` | **Secret** (>= 15 chars, NIST SP 800-63B-4, non-blocklisted) | Required; used only when seeding initial `admin` account |
| `BOOTSTRAP_OPERATOR_PASSWORD` | **Secret** (>= 15 chars, NIST SP 800-63B-4, non-blocklisted) | Required; used only when seeding initial `operator` account |
| `ENABLE_CWRU_RESEARCH_INFERENCE` | `false` | Keeps research-only CWRU inference gated by default |
| `PORT` | Render-assigned or `8000` (e.g. `10000`) | Container binds `0.0.0.0:${PORT}` and probes `/health` on the same port |
| `ALLOW_INITIAL_DB_BOOTSTRAP` | `false` (normal operation) | Set to `true` **only** for first-time empty-disk provisioning (Section 4) |

---

## 3. Persistent Disk & UID `10001` Permission Findings

1. **Mount Isolation:** Render persistent disks are attached **only to the live Web Service container** at `/app/data` — Render Pre-Deploy Commands and One-Off Jobs **do not have access** to the service's persistent disk.
2. **Non-Root UID `10001` Risk:** The Dockerfile executes as non-root `USER 10001:10001` (`appuser`) and runs `chown -R appuser:appgroup /app/data` at image build time. However, image-build `chown` does **not** guarantee ownership of an externally mounted block volume if Render attaches an empty persistent disk owned by `root:root` (`0755`).
3. **Fail-Closed Verification (`src/storage/bootstrap.py`):** On every startup, `verify_volume_permissions()` tests actual file creation/deletion inside `/app/data`. If UID `10001` cannot write to `/app/data`, the container **aborts clearly with `PermissionError`** rather than falling back to ephemeral storage inside `/tmp` or `/app`.
4. **If Render Mounts `/app/data` Without UID `10001` Write Access:** Because the service executes strictly without root (`USER 10001:10001`), verify disk ownership via Render Disk/host configuration or an explicitly authorized privilege-drop wrapper (`setpriv`/`gosu` chowning `/app/data` before `exec` as `10001:10001`) if Render mounts `/app/data` read-only for `10001`.

---

## 4. First-Time Production Database Provisioning (Same Service Instance)

Normal production startup uses `auto_init=False, require_existing=True` and aborts if `/app/data/production_maintenance.db` does not exist. Because Render pre-deploy commands cannot reach `/app/data`, perform initial provisioning on the live service instance using `ALLOW_INITIAL_DB_BOOTSTRAP`:

### Step 1 — Initial Bootstrap Deploy (Empty `/app/data` Disk Only)
1. Attach the 5 GB Render Persistent Disk mounted at `/app/data`.
2. Configure all required production environment variables and secrets (Section 2).
3. Temporarily set **`ALLOW_INITIAL_DB_BOOTSTRAP=true`**.
4. Deploy the service. The entrypoint (`python -m src.storage.bootstrap`) will:
   - Probe write access on `/app/data` as UID `10001`.
   - Refuse immediately with `FileExistsError` if `/app/data/production_maintenance.db` already exists (never overwrites existing data).
   - Validate production `JWT_SECRET_KEY` and bootstrap passwords.
   - Invoke `init_production_database()` to create all 10 SQLite tables in WAL mode and verify `PRAGMA quick_check`.
   - Seed the initial `admin` and `operator` accounts.
   - Exec `uvicorn app:app --host 0.0.0.0 --port ${PORT} --workers 1`.

### Step 2 — Lock Down to Normal Fail-Closed Production Mode
1. As soon as `/health` reports `200 OK` (`{"status": "healthy"}`), change **`ALLOW_INITIAL_DB_BOOTSTRAP=false`** (or delete the variable).
2. Allow Render to restart/redeploy the service.
3. Confirm startup logs show `mode=verified_production` with `tables=10` and `/health` returns `200 OK`.

### Manual Shell Provisioning Alternative (Interactive)
If preferred with `ALLOW_INITIAL_DB_BOOTSTRAP=false`: if `/app/data` is writable by UID `10001`, open the live service Render Shell (`python -c "from src.storage.bootstrap import prepare_database_for_startup; print(prepare_database_for_startup(allow_initial_bootstrap=True))"`), then trigger a restart.

---

## 5. Verifying Persistence Across Restart & Redeploy

1. Authenticate via `POST /api/v2/auth/login` as `admin` (confirm custom admin password login succeeds).
2. Create a test user or trigger an audited action (e.g., check `/api/v2/telemetry/assets`).
3. Trigger **Manual Deploy / Restart Service** in Render (with `ALLOW_INITIAL_DB_BOOTSTRAP=false`).
4. Verify:
   - Service boots cleanly in `verified_production` mode (fails closed if DB missing).
   - `GET /health` returns HTTP `200` (`"status": "healthy"`, `"model_ready": true`).
   - `GET /api/v2/health/ready` returns HTTP `200` (`10 tables verified`).
   - Previously created user / audit / telemetry state remains intact across the restart.

---

## 6. Render Disk Limitations & Backup Requirements

- **Deploy Downtime / Swap Behaviour:** Because a Render persistent disk can only mount to one container at a time, deploys swap out the old container before attaching the disk to the new one, causing brief downtime during redeploys.
- **Filesystem Requirements:** SQLite WAL mode (`.db-wal` / `.db-shm`) requires POSIX file locking and `mmap` provided by local block disks; never swap `/app/data` to network filesystems (NFS/EFS/S3 FUSE).
- **Backup Strategy:** Use Render Disk Snapshots **plus** application-consistent SQLite online snapshots via `src.storage.db.backup_database()` before schema migrations or major upgrades (`sqlite3.Connection.backup()` safely checkpoints WAL frames without corrupting a live DB). Never copy `.db` files with `cp` while writes are occurring without WAL checkpointing.
