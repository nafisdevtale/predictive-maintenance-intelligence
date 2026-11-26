# STAGE 5A DEPLOYMENT RUNBOOK
## Backend Containerization, Persistent Volume Storage & Operations

**Project:** Predictive Maintenance Intelligence System  
**Repository:** `nafisdevtale/predictive-maintenance-intelligence`  
**Milestone:** Stage 5A  
**Architecture:** Decoupled (Next.js 14 Frontend on Vercel; FastAPI Backend in Docker Container)  
**Document Revision:** 1.0.0 (Production Verified)  

---

## 1. ARCHITECTURAL OVERVIEW & DEPLOYMENT TOPOLOGY

The Predictive Maintenance Intelligence System operates a decoupled topology:
* **Frontend:** High-performance Next.js 14 App Router dashboard deployed independently on Vercel at `https://predictive-maintenance-intelligence-gilt.vercel.app`.
* **Backend:** Stateful FastAPI Python 3.12 service containerized via Docker and mounted with a persistent block storage volume.

```
+-----------------------------------------------------------------------------------------+
|                                      Vercel Edge                                        |
|             Frontend Dashboard: https://predictive-maintenance-intelligence-gilt.vercel.app |
+-----------------------------------------------------------------------------------------+
                                           |
                                 HTTPS REST API Requests
                                 (CORS Origin Restricted)
                                           v
+-----------------------------------------------------------------------------------------+
|                         Container Host (Cloud VM / ECS / K8s)                           |
|                                                                                         |
|  +-----------------------------------------------------------------------------------+  |
|  |                 FastAPI Application Container (Single Replica)                    |  |
|  |                 User: appuser (UID: 10001, GID: 10001)                            |  |
|  |                 Runtime: Python 3.12-slim-bookworm                                |  |
|  |                 Entrypoint: uvicorn app:app --workers 1                           |  |
|  |                                                                                   |  |
|  |  +-------------------------+  +----------------------+  +----------------------+  |  |
|  |  | In-Memory Buffers       |  | In-Memory Debounce   |  | In-Memory Rate Limit |  |  |
|  |  | 2048 Hz Vibration       |  | K=3 Hysteresis State |  | Sliding Windows      |  |  |
|  |  +-------------------------+  +----------------------+  +----------------------+  |  |
|  |                               |                                                   |  |
|  |  +-----------------------------------------------------------------------------+  |  |
|  |  | SQLite Storage Engine (WAL Mode, synchronous=NORMAL, timeout=10000ms)       |  |  |
|  |  +-----------------------------------------------------------------------------+  |  |
|  +-----------------------------------------------------------------------------------+  |
|                                          |                                              |
|                               Persistent Volume Mount                                    |
|                                          v                                              |
|  +-----------------------------------------------------------------------------------+  |
|  | Persistent Block Storage (Docker Named Volume / AWS EBS / GCP Persistent Disk)    |  |
|  | Mount Path: /app/data                                                             |  |
|  | Files: production_maintenance.db, production_maintenance.db-wal, *.db-shm           |  |
|  +-----------------------------------------------------------------------------------+  |
+-----------------------------------------------------------------------------------------+
```

### 1.1 Strict Topology Rule: One Container Replica, One Worker Process
* **Replica Count:** Strictly **one (1)** backend container instance.
* **Worker Count:** Strictly **one (1)** Uvicorn worker process (`--workers 1`).

**Technical Constraints Enforcing Single-Instance Execution:**
1. **In-Memory Telemetry Buffering:** Incoming 2,048 Hz vibration samples are accumulated in process-local `CircularVibrationBuffer` instances in `src/telemetry/service.py`. Round-robin routing across multiple replicas or workers fragments time-series windows.
2. **Alert Hysteresis State Machine:** The $K=3$ consecutive anomalous window debounce filter (`src/diagnostics/alerts.py`) is tracked in-memory. Multi-instance routing resets debounce counters prematurely.
3. **In-Memory Rate Limiting:** Sliding-window IP rate limiters in `src/security/middleware.py` maintain process-local timestamps. Multiple workers multiply the allowable brute-force attempts.
4. **SQLite WAL Write Serialization:** SQLite WAL supports concurrent readers, but strictly **one writer at a time**. Concurrent multi-process writers trigger write-lock timeouts (`sqlite3.OperationalError: database is locked`). A single asynchronous worker completely eliminates multi-process write contention.

---

## 2. PERSISTENT VOLUME STORAGE & UID/GID PERMISSIONS

### 2.1 Volume Mount Path and Supported Filesystems
* **Container Volume Mount Path:** `/app/data`
* **Container Database Path:** `/app/data/production_maintenance.db`
* **Permitted Storage:** Local or cloud **block storage** (Docker named volumes, AWS EBS, GCP Persistent Disk, local NVMe/SSD). Block storage fully supports POSIX locking, `mmap`, and shared-memory synchronization required for SQLite WAL mode (`.db-shm`).
* **Strictly Prohibited Filesystems:** Network filesystems (NFS, SMB/CIFS, AWS EFS, or object store FUSE mounts like S3fs) must **never** be used. They do not reliably support the POSIX shared memory or file locking required for SQLite WAL.

### 2.2 Host Permission Configuration for UID 10001
The container runs as non-root user `appuser` with fixed UID `10001` and GID `10001`.

> [!IMPORTANT]
> A Dockerfile `RUN chown` does **not** modify permissions on an externally mounted host volume. The host directory or orchestrator must grant UID `10001` write access before launching the container.

#### Host Setup Commands:
```bash
# If using a host bind mount directory (e.g., /var/data/predictive-maintenance)
mkdir -p /var/data/predictive-maintenance
chown -R 10001:10001 /var/data/predictive-maintenance
chmod 775 /var/data/predictive-maintenance
```

#### Kubernetes Security Context:
```yaml
spec:
  securityContext:
    runAsUser: 10001
    runAsGroup: 10001
    fsGroup: 10001
```

---

## 3. REQUIRED PRODUCTION ENVIRONMENT VARIABLES

Configure the following environment variables in your container deployment environment (e.g. AWS ECS task definition, Kubernetes Secret/ConfigMap, or local `.env` file):

| Variable Name | Required Value | Purpose |
|---|---|---|
| `ENVIRONMENT` | `production` | Enables strict startup validation and disables automatic database recreation. |
| `DATABASE_PATH` | `/app/data/production_maintenance.db` | Absolute path to persistent SQLite database on the mounted volume. |
| `ALLOWED_ORIGINS` | `https://predictive-maintenance-intelligence-gilt.vercel.app` | Restricts CORS strictly to the production frontend domain. |
| `ENABLE_PREVIEW_CORS` | `false` | Disables regex matching for preview domains in production. |
| `ENABLE_CWRU_RESEARCH_INFERENCE` | `false` | Preserves research gating boundaries by keeping academic CWRU models inactive. |
| `JWT_SECRET_KEY` | High-entropy random string (32+ chars) | Cryptographic signing key for HMAC-SHA256 session tokens. |
| `BOOTSTRAP_ADMIN_PASSWORD` | NIST-compliant passphrase (15+ chars) | Used only during initial database provisioning when users table is empty. |
| `BOOTSTRAP_OPERATOR_PASSWORD` | NIST-compliant passphrase (15+ chars) | Used only during initial database provisioning when users table is empty. |

---

## 4. FIRST-TIME DATABASE PROVISIONING PROCEDURE

In production (`ENVIRONMENT=production`), the application terminates on startup if the database file is missing. The database must be provisioned explicitly before starting the service container:

### Provisioning via One-Off Container Run:
```bash
docker run --rm \
  -e ENVIRONMENT=production \
  -e DATABASE_PATH=/app/data/production_maintenance.db \
  -v predictive-maintenance-sqlite-data:/app/data \
  predictive-maintenance-backend:latest \
  python -c "from src.storage.db import init_production_database; init_production_database(); print('Production database provisioned successfully.')"
```

This procedure:
1. Verifies that UID 10001 can write to `/app/data` via a non-destructive temporary file test.
2. Creates `/app/data/production_maintenance.db`.
3. Idempotently creates all 10 core application tables and indexes.
4. Leaves existing records untouched if the database was already populated.

---

## 5. DOCKER BUILD & RUN PROCEDURES

### 5.1 Build the Docker Image
```bash
docker build -t predictive-maintenance-backend:latest .
```

### 5.2 Create the Persistent Docker Volume
```bash
docker volume create predictive-maintenance-sqlite-data
```

### 5.3 Run the Backend Container
```bash
docker run -d \
  --name predictive-maintenance-backend \
  --restart unless-stopped \
  -p 8000:8000 \
  -e ENVIRONMENT=production \
  -e DATABASE_PATH=/app/data/production_maintenance.db \
  -e ALLOWED_ORIGINS=https://predictive-maintenance-intelligence-gilt.vercel.app \
  -e ENABLE_CWRU_RESEARCH_INFERENCE=false \
  -e JWT_SECRET_KEY="generate-a-secure-32-char-random-key-here" \
  -e BOOTSTRAP_ADMIN_PASSWORD="YourSecureAdminPassphrase2026!" \
  -e BOOTSTRAP_OPERATOR_PASSWORD="YourSecureOperatorPassphrase2026!" \
  -v predictive-maintenance-sqlite-data:/app/data \
  predictive-maintenance-backend:latest
```

---

## 6. HEALTH AND READINESS PROBES

The backend exposes standardized Kubernetes/Docker health endpoints under `/api/v2`:

### 6.1 Liveness Probe (`GET /api/v2/health/live`)
* **Behavior:** Returns `HTTP 200 OK` with `{"status": "alive"}` as long as the Python process is responsive.
* **Command:** `curl -f http://localhost:8000/api/v2/health/live`

### 6.2 Readiness Probe (`GET /api/v2/health/ready`)
* **Behavior:**
  - Returns **`HTTP 200 OK`** when all required backend dependencies (database accessibility, application tables, model registry) are fully operational.
  - Returns **`HTTP 503 Service Unavailable`** if the database is missing, corrupted, or unprovisioned.
  - Does **not** silently recreate a missing database.
  - Does **not** repeatedly deserialize or hash model files on disk.
  - Discloses simulated telemetry accurately:
    `"telemetry_pipeline": "HEALTHY_SIMULATED (3 software-simulated sensors configured; physical_connection=DISCONNECTED)"`
* **Command:** `curl -i http://localhost:8000/api/v2/health/ready`

---

## 7. SQLITE ONLINE BACKUP & SAFE RESTORATION

Because SQLite operates in WAL mode, simple file copying (`cp`) of `.db` while the database is live is strictly prohibited. Uncheckpointed writes in `.db-wal` would yield an inconsistent snapshot.

### 7.1 Online Backup Procedure (Zero Downtime)
Execute an online backup using Python's native SQLite backup API, which safely checkpoints WAL pages without locking out readers or writers:

```bash
docker exec predictive-maintenance-backend python -c "
from pathlib import Path
from src.storage.db import backup_database
backup_dest = Path('/app/data/backups/backup_$(date +%Y%m%d_%H%M%S).db')
backup_database(backup_dest)
print(f'Backup created successfully: {backup_dest}')
"
```

Copy the backup snapshot outside the primary volume to secure offsite storage:
```bash
docker cp predictive-maintenance-backend:/app/data/backups/. /secure/offsite/backups/
```

### 7.2 Safe Database Restoration Procedure
1. **Stop the backend container** to prevent write traffic:
   ```bash
   docker stop predictive-maintenance-backend
   ```
2. **Move existing database and WAL/SHM files to a timestamped recovery directory** (never delete immediately):
   ```bash
   # Run recovery move inside a temporary container
   docker run --rm -v predictive-maintenance-sqlite-data:/app/data alpine sh -c "
     RECOVERY_DIR=/app/data/recovery_\$(date +%Y%m%d_%H%M%S)
     mkdir -p \$RECOVERY_DIR
     mv /app/data/production_maintenance.db* \$RECOVERY_DIR/ 2>/dev/null || true
     echo 'Moved active database files to '\$RECOVERY_DIR
   "
   ```
3. **Verify the backup file integrity** before copying:
   ```bash
   sqlite3 /secure/offsite/backups/target_backup.db "PRAGMA integrity_check;"
   # Expected output: ok
   ```
4. **Copy verified backup into the persistent volume**:
   ```bash
   docker run --rm \
     -v predictive-maintenance-sqlite-data:/app/data \
     -v /secure/offsite/backups/target_backup.db:/restore.db:ro \
     alpine sh -c "
       cp /restore.db /app/data/production_maintenance.db
       chown 10001:10001 /app/data/production_maintenance.db
       chmod 664 /app/data/production_maintenance.db
     "
   ```
5. **Start the backend container**:
   ```bash
   docker start predictive-maintenance-backend
   ```
6. **Verify readiness probe**:
   ```bash
   curl -i http://localhost:8000/api/v2/health/ready
   # Expected: HTTP/1.1 200 OK
   ```

---

## 8. ROLLBACK PROCEDURE

If unexpected issues arise during container deployment:
1. **Frontend Continuity:** The Next.js frontend on Vercel remains untouched. In the Vercel Dashboard, update `NEXT_PUBLIC_API_BASE_URL` back to the serverless backend URL and redeploy instantly.
2. **Local Workspace Safety:** The local SQLite file `data/production_maintenance.db` and repository files remain untouched.
3. **Model & API Stability:** No model weights, checksums, or public inference contracts were altered, guaranteeing full backward compatibility.

---

## 9. FUTURE POSTGRESQL & REDIS MIGRATION CONSIDERATIONS

When horizontal auto-scaling (multiple container replicas) is introduced in future milestones:
1. **Relational Persistence:** Migrate from SQLite to managed PostgreSQL (e.g., Supabase / AWS RDS). The repository patterns in `src/storage/db.py` (`UserRepository`, `AssetRepository`, etc.) are designed to swap the underlying SQL dialect cleanly.
2. **Telemetry Buffering:** Transition process-local `CircularVibrationBuffer` instances to an external shared Redis cluster or message queue (Kafka / MQTT broker) to allow round-robin telemetry ingestion across multiple container replicas.
3. **Distributed Rate Limiting:** Swap in-memory `RateLimiter` sliding windows for Redis-backed sliding-window counters.
