# Full stack on EC2 (optional, on-demand live demos)

> **This is not the always-on deployment.** The public site is the static snapshot
> (GitHub Actions → S3 → CloudFront, ≈ $0/month): see [../aws-snapshot/README.md](../aws-snapshot/README.md).
> Use this guide when you want to show the *live* system - FastAPI, Postgres, MLflow, the
> scheduler ticking every few minutes, retraining and promotions as they happen.
>
> * **Start it for a demo, stop it afterwards.** A stopped instance costs only its EBS disk
>   (30 GB gp3 ≈ $2.40/month); a running m7i-flex.large is **≈ $0.10-0.12/hour** depending on the
>   region (plus ≈ $0.005/hour for a public IPv4 address), paid from the Free plan credits. Stop: `aws ec2 stop-instances --instance-ids <id>` or EC2
>   console → Instance state → Stop. Start again before the next demo; the data volumes survive.
> * **Which code:** both the tag `v1-fullstack-ec2` (the release this guide was written for; there
>   the setup files are at `deploy/ec2-setup.sh` and `deploy/iam-policy.json`) and `main`
>   (files under `deploy/ec2/`) run the full stack.
> * The automatic deploy (`.github/workflows/deploy.yml`) stays off unless you set the
>   repository variable `DEPLOY_ENABLED=true`; for occasional demos just SSH in and
>   `git pull && docker compose up -d --build`.

The whole system runs from `docker-compose.yml` on a single EC2 instance:
nginx + React dashboard (public), FastAPI, Postgres, MLflow and the scheduler.
Raw files and model artifacts are optionally mirrored to S3. GitHub Actions can
redeploy on every push to `main` that passes CI (`.github/workflows/deploy.yml`, opt-in).

```
Internet ──80/443──> EC2 ── nginx (dashboard) ──/api/──> api ──> postgres
                         └─ scheduler (supercronic: tick every 10 min) ──> postgres, mlflow, S3
             22 (your IP only) ── ssh / MLflow tunnel (127.0.0.1:5000)
```

## 1. Instance size (free tier is not enough)

Measured on this repo's images (`docker stats` of the running stack) plus a
training probe: `ForecastModel.fit` + 28-day forecast on a synthetic store of 2,180
series × 1,851 days (730-day training window), `OMP_NUM_THREADS=2`:

| Process | Resident memory |
|---|---|
| Postgres 16 | ~45–150 MB |
| MLflow 3.18 server (1 worker, job runner disabled) | ~370 MB |
| API (uvicorn, 2 workers) | ~235 MB |
| nginx dashboard | ~12 MB |
| Scheduler idle (supercronic) | < 100 MB |
| **Scheduler during training / bootstrap / weekly retrain, one store** | **1.13 GB peak RSS measured for 2,180 series → ≈ 1.6 GB for a real M5 store (3,049 series)** |
| Docker engine + OS (Amazon Linux 2023) | ~350 MB |

Steady state is about **1.1 GB**; while one real store trains it peaks around
**2.7 GB** (1.1 GB + 1.6 GB). Training memory scales with series × training window, so
ten stores need about 16 GB for training alone.

Time: one fit (q10/q50/q90 + point + interval calibration) took 208 s at 100 boosting
rounds on 2 threads for 2,180 series (measured on a busy host). At the configured 600 rounds
expect roughly 10–20 min per weekly retrain for one real store on 2 vCPUs. A tick that
retrains takes longer than the 10-minute `TICK_SCHEDULE`; supercronic then skips the
overlapping run, so the simulated week just stretches. With real data on 2 vCPUs consider
`TICK_SCHEDULE="*/30 * * * *"`. Threads: `OMP_NUM_THREADS` in `.env` (empty = vCPUs - 1).
The demo data (`RF_DEMO=1`: 40–56 series) bootstraps in about 2 minutes and ticks in ~3 s.

| Instance | vCPU / RAM | Verdict |
|---|---|---|
| t3.micro / t2.micro (legacy free tier) | 2 / **1 GiB** | **Too small.** The idle stack alone (~1.1 GB + ~0.35 GB OS/Docker) does not fit; a one-store training needs another ~1.6 GB and is OOM-killed. With swap it thrashes: retraining would run on disk. |
| t3.small | 2 / 2 GiB | Demo only (`RF_DEMO=1`) with the 4 GB swap file. A real store (2.7 GB peak) swaps heavily. |
| **t3.medium** | 2 / 4 GiB | **Minimum for one real store** (`RF_STORES=CA_1`) with the 4 GB swap file `ec2-setup.sh` creates. ~$30/month on demand (us-east-1). |
| **t3.large** / m7i-flex.large | 2 / 8 GiB | **Recommended.** One store comfortably, 2–3 stores, no swapping. ~$61/month (t3.large). |
| r7i.xlarge or larger | 4 / 32 GiB | All 10 stores (needed for the official WRMSSE). |

Notes
* **Free tier.** The legacy 12-month free tier covers 750 h/month of t2/t3.micro
  only; accounts created after 15 July 2025 get the "Free plan" (credits, plus a
  wider list of eligible types that includes t3.small and, depending on the
  account, c7i-flex.large / m7i-flex.large). Check *Billing → Free tier* and the
  instance-type filter "Free tier eligible" in the launch wizard for your account.
  Whatever is eligible, pick at least 4 GiB of RAM.
* t3 instances are burstable: training spends CPU credits; in the default
  "unlimited" mode a sustained retrain costs a little extra instead of being throttled.
* **Disk:** 30 GB gp3 (images ≈ 3.2 GB, build cache ≈ 1.7 GB, real M5 csvs
  ≈ 0.45 GB, Postgres keeps only `db_history_days` = 180 days of item rows).
* Smaller boxes: lower `model.num_boost_round` / `features.train_window_days` in
  `config/config.yaml`, keep `API_WORKERS=1`, or use the demo data.
* Architecture: images build for both x86_64 and arm64 (Graviton t4g/m7g work).

## 2. S3 bucket and IAM role (least privilege)

```sh
REGION=us-east-1
BUCKET=retail-forecast-<account-id>          # globally unique
aws s3api create-bucket --bucket "$BUCKET" --region "$REGION" \
  $( [ "$REGION" != us-east-1 ] && echo --create-bucket-configuration LocationConstraint=$REGION )
aws s3api put-public-access-block --bucket "$BUCKET" --public-access-block-configuration \
  BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
aws s3api put-bucket-versioning --bucket "$BUCKET" --versioning-configuration Status=Enabled
```

The app only uploads (and may read back) objects under `retail-forecast/`
(`storage.s3_prefix` in `config/config.yaml`). [`iam-policy.json`](iam-policy.json)
grants exactly that: `s3:ListBucket` restricted to the prefix, and
`s3:GetObject` / `s3:PutObject` on `retail-forecast/*`. No delete, no other bucket,
no other service.

```sh
sed "s/REPLACE_WITH_BUCKET/$BUCKET/g" deploy/ec2/iam-policy.json > /tmp/rf-policy.json
cat > /tmp/trust.json <<'EOF'
{"Version":"2012-10-17","Statement":[{"Effect":"Allow",
  "Principal":{"Service":"ec2.amazonaws.com"},"Action":"sts:AssumeRole"}]}
EOF
aws iam create-role --role-name rf-ec2 --assume-role-policy-document file:///tmp/trust.json
aws iam put-role-policy --role-name rf-ec2 --policy-name rf-s3 --policy-document file:///tmp/rf-policy.json
aws iam create-instance-profile --instance-profile-name rf-ec2
aws iam add-role-to-instance-profile --instance-profile-name rf-ec2 --role-name rf-ec2
```

No access keys are stored anywhere: boto3 inside the containers gets temporary
credentials from the instance role through IMDSv2. Containers are one network
hop further away than the host, so the metadata hop limit must be **2**
(Amazon Linux 2023 AMIs default to 2; check or set it):

```sh
aws ec2 modify-instance-metadata-options --instance-id <id> \
  --http-tokens required --http-put-response-hop-limit 2
```

Optional: a lifecycle rule expiring `retail-forecast/raw/` noncurrent versions
after 30 days keeps the bucket inside the 5 GB free-tier storage.

## 3. Security group

| Direction | Port | Source | Why |
|---|---|---|---|
| Inbound | 80 | 0.0.0.0/0 (and ::/0) | dashboard (nginx) |
| Inbound | 443 | 0.0.0.0/0 (and ::/0) | only if you enable TLS (below) |
| Inbound | 22 | **your IP /32 only** | SSH, MLflow tunnel, deploys |
| Outbound | all | 0.0.0.0/0 | image pulls, git, S3 |

Nothing else is published: the compose file binds the API (8000) and MLflow
(5000) to `127.0.0.1`, and Postgres has no host port. Look at MLflow with
`ssh -L 5000:127.0.0.1:5000 ec2-user@<ip>` → <http://localhost:5000>.

**Caveat: the deploy workflow also needs port 22.** GitHub-hosted runners have no
fixed IPs, so with 22 restricted to your IP the SSH step cannot connect. Pick one:

1. *Accept key-only SSH from anywhere* (port 22 open to 0.0.0.0/0, password login is
   already disabled on Amazon Linux, host key pinned with `EC2_HOST_KEY`). Simplest;
   common for hobby projects, but a wider attack surface.
2. *Open 22 only for the duration of a deploy*: give the workflow an AWS role via
   GitHub OIDC that may call `ec2:AuthorizeSecurityGroupIngress` /
   `ec2:RevokeSecurityGroupIngress` on this one security group, add the runner's IP
   before the SSH step and revoke it in an `if: always()` step.
3. *No SSH at all*: replace the SSH step with `aws ssm send-command` (SSM agent is
   preinstalled on AL2023; add `AmazonSSMManagedInstanceCore` to the instance role)
   and close 22 entirely.

Option 1 is what `deploy.yml` does out of the box; 2 or 3 is the hardened setup.

## 4. Launch and install

1. Launch an Amazon Linux 2023 instance (t3.medium or larger, 30 GB gp3, the
   security group above, instance profile `rf-ec2`). Allocate an Elastic IP if you
   want a stable public link (free while attached to a running instance; public
   IPv4 addresses are billed hourly outside the free tier).
2. SSH in and run:
   ```sh
   curl -fsSLO https://raw.githubusercontent.com/<you>/<repo>/main/deploy/ec2/ec2-setup.sh
   REPO_URL=https://github.com/<you>/<repo>.git RF_DEMO=1 S3_BUCKET=$BUCKET bash ec2-setup.sh
   ```
   It installs Docker, the compose and buildx plugins (versions and sha256 pinned),
   creates a swap file (`SWAP_GB`, default 4), clones the repo, writes `.env`
   (random Postgres password, `DASHBOARD_PORT=80`) and starts the stack.
3. Real data instead of the demo: copy the three M5 csvs into `~/retail-forecast/data/m5/`
   (or set `KAGGLE_USERNAME`/`KAGGLE_KEY` in `.env`), set `RF_DEMO=0`, and
   re-bootstrap: `docker compose down -v && docker compose up -d`.
4. Watch the first bootstrap: `docker compose logs -f scheduler`. The scheduler turns
   healthy once it is done; afterwards one simulated day is processed every 10 minutes
   (`TICK_SCHEDULE`), and every 7th day retrains and applies the promotion rule.

## 5. Continuous deployment

Repository secrets (Settings → Secrets and variables → Actions):

| Secret | Value |
|---|---|
| `EC2_HOST` | Elastic IP or DNS name |
| `EC2_USER` | `ec2-user` |
| `EC2_SSH_KEY` | private key of a key pair allowed on the instance (use a dedicated deploy key) |
| `EC2_HOST_KEY` | optional but recommended: output of `ssh-keyscan -t ed25519 <host>` |
| `EC2_APP_DIR` | optional, default `~/retail-forecast` |

Then add the repository **variable** `DEPLOY_ENABLED` = `true` (same page, Variables tab).
Until it is set, the Deploy workflow is skipped after CI instead of failing; you can still
trigger it manually from the Actions tab (Run workflow).

`deploy.yml` runs after the `CI` workflow succeeds on a push to `main`: it SSHes in,
`git pull --ff-only`, `docker compose up -d --build`, and waits for `/health`.
Protect `main` with the CI checks (`tests`, `dashboard`, `compose`) as required status checks.

## 6. TLS (optional)

The dashboard is plain HTTP on port 80. For HTTPS with a domain name:

* **Simplest:** put the instance behind Cloudflare (proxied DNS record, "Full" mode
  with a Cloudflare origin certificate in nginx), or
* **Let's Encrypt on the box:** stop the dashboard briefly, run
  `sudo dnf install -y certbot && sudo certbot certonly --standalone -d <domain>`, then
  mount `/etc/letsencrypt` into the dashboard container and add a `listen 443 ssl`
  server block with `ssl_certificate /etc/letsencrypt/live/<domain>/fullchain.pem`
  and `ssl_certificate_key …/privkey.pem` to `dashboard/nginx.conf`, publish `443:443`,
  and renew with a monthly `certbot renew --pre-hook/--post-hook` cron entry.
* An ALB + ACM certificate also works but costs ~$16/month and is outside the free tier.

## 7. Operations cheatsheet

```sh
docker compose ps                         # health of every service
docker compose logs -f scheduler          # daily ticks, retraining, promotions
docker compose exec api python scripts/loadtest.py --duration 60   # -> data/reports/loadtest.json
docker compose run --rm scheduler python -m retail_forecast.cli backtest
docker compose exec postgres pg_dump -U forecast forecast | gzip > backup.sql.gz
docker compose down          # stop (data kept in volumes)
docker compose down -v       # stop and delete Postgres/MLflow/data volumes (full reset)
```

Costs to watch: instance hours, EBS (gp3 $0.08/GB-month), public IPv4, S3 storage and
requests (small), data transfer out beyond 100 GB/month.
