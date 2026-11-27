# Static snapshot on AWS (the always-on deployment, ≈ $0/month)

The public dashboard is a **static site**: once a day a GitHub Actions workflow runs the real
pipeline (release the next simulated day, monitor, retrain weekly, forecast, reorder), exports
every API response the dashboard needs as JSON files, builds the dashboard in static mode and
publishes it to a private S3 bucket served by CloudFront. Nothing runs on AWS between those
runs: no EC2, no database server, no NAT, no load balancer.

```
GitHub Actions (weekly, Mon 03:17 UTC, or "Run workflow")
  ├─ restore pipeline state      s3://<bucket>/state/data/   (SQLite forecast store, models, feed)
  ├─ tick  (+ bootstrap the first time, from s3://<bucket>/state/m5/ raw M5 csvs)
  ├─ export-snapshot             every /stores /items /overview /recommendations /metrics /health
  │                              and one /forecast per product, as JSON
  ├─ npm run build               dashboard with VITE_DATA_MODE=static
  ├─ aws s3 sync                 s3://<bucket>/site/  ──(Origin Access Control)──>  CloudFront ──> browser
  └─ save pipeline state         s3://<bucket>/state/data/
```

The live system (FastAPI + Postgres + MLflow + scheduler) is still available for demos on one
EC2 instance that you start and stop yourself: [../ec2/README.md](../ec2/README.md).

Files: [`stack.yml`](stack.yml) (CloudFormation: bucket, CloudFront, GitHub OIDC role),
[`.github/workflows/snapshot.yml`](../../.github/workflows/snapshot.yml),
[`scripts/snapshot_state.sh`](../../scripts/snapshot_state.sh) (state sync),
`python -m retail_forecast export-snapshot` (JSON export; layout in `docs/CONTRACTS.md`).

## What it costs

| Item | Usage (one store, CA_1, weekly run) | Price | Per month |
|---|---|---|---|
| CloudFront | a demo site: far below 1 TB out / 10 M requests | **always free** up to 1 TB + 10 M requests/month; first 1,000 invalidation paths free (the workflow uses 3/run) | $0 |
| S3 storage | site ≈ 20 MB, raw M5 csvs ≈ 0.33 GB, pipeline state ≈ 0.2 GB + ≈ 30 MB per promoted model | $0.023/GB-month | ≈ $0.01-0.03 |
| S3 requests | ≈ 3,100 PUTs per run (every forecast file changes each run) ≈ 13k/month; GETs from CloudFront negligible | $0.005 per 1,000 PUT | ≈ $0.07 |
| S3 → CloudFront transfer | | free | $0 |
| ACM certificate (custom domain) | | public certificates are free | $0 |
| GitHub Actions | ≈ 20-45 min/week on `ubuntu-24.04` | free for public repositories | $0 |
| **Total** | | | **≈ $0.10/month, paid from the $100 credit** |

The schedule is weekly to keep this low; a daily schedule (edit the `cron` line, `ticks` 1) would be ≈ $0.50/month. DNS
stays at your registrar: no Route 53 hosted zone ($0.50/month) is needed.

> **AWS Free plan:** the credits last up to 6 months. Before they run out, AWS asks you to
> upgrade to the Paid plan, otherwise the account (and the site) is closed. At ≈ $0.50/month
> the snapshot is fine to keep on the Paid plan. Check *Billing and Cost Management → Free plan*.

## Step by step (AWS console, about 20 minutes + the first pipeline run)

Use the region **US East (N. Virginia) `us-east-1`** for everything (top-right region picker).
The stack works in any region, but a custom-domain certificate must be in us-east-1 anyway, so
one region keeps it simple.

### 1. Budget alert (2 minutes)

*Billing and Cost Management → Budgets → Create budget → Use a template → **Monthly cost budget***.
Budget amount **2** (USD), your e-mail address → Create. You get an e-mail at 85% and 100% of
actual spend and when the forecast exceeds it. (Optional: also the **Zero spend budget**
template - it mails you as soon as anything at all is charged.)

### 2. Create the stack (5-10 minutes, mostly CloudFront)

1. *CloudFormation → Create stack → With new resources (standard)*.
2. *Choose an existing template → Upload a template file →* `deploy/aws-snapshot/stack.yml` → Next.
3. Stack name `retail-forecast-snapshot`; parameters:

   | Parameter | Value |
   |---|---|
   | GitHubOwner | `GaneshValtule` (exactly as in the repo URL - the trust is case-sensitive) |
   | GitHubRepo | `Retail-demand-forecasting-service` |
   | GitHubBranch | `main` |
   | CreateOidcProvider | `true` (`false` if *IAM → Identity providers* already lists `token.actions.githubusercontent.com`) |
   | BucketName | leave empty (a unique name is generated) |
   | CustomDomainName, AcmCertificateArn | leave empty for now (see [Custom domain](#custom-domain-optional-free)) |

4. Next → Next → tick **"I acknowledge that AWS CloudFormation might create IAM resources"** → Submit.
5. Wait for `CREATE_COMPLETE`, then open the **Outputs** tab. Keep it open for steps 3-6.

CLI alternative (AWS CLI v2, from the repo root):

```sh
aws cloudformation deploy --region us-east-1 --stack-name retail-forecast-snapshot \
  --template-file deploy/aws-snapshot/stack.yml --capabilities CAPABILITY_IAM \
  --parameter-overrides GitHubOwner=GaneshValtule GitHubRepo=Retail-demand-forecasting-service
aws cloudformation describe-stacks --region us-east-1 --stack-name retail-forecast-snapshot \
  --query 'Stacks[0].Outputs' --output table
```

What it creates: one private S3 bucket (all public access blocked, SSE-S3 encryption, versioning
off, HTTPS only), one CloudFront distribution (Origin Access Control → the bucket's `site/`
prefix only, `index.html` as root object, 403/404 → `/index.html` for the single-page app,
compression on, PriceClass_100), the GitHub OIDC identity provider, and one IAM role that only
workflow runs on `main` of this repository can assume. The role may list/read/write/delete
objects under `site/` and `state/` of this bucket and invalidate this distribution - nothing else.

### 3. Upload the M5 data (once, ≈ 325 MB)

Download `sales_train_evaluation.csv` (≈ 117 MB), `sell_prices.csv` (≈ 194 MB) and
`calendar.csv` from [Kaggle](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data)
(accept the competition rules first). Make sure they are the Kaggle files - the repo's local
`data/m5` may hold synthetic test data.

* **Console:** *S3 → your bucket (output `BucketName`) → Create folder* `state` → open it →
  *Create folder* `m5` → open it → *Upload* → add the three files → Upload. The keys must be
  `state/m5/sales_train_evaluation.csv`, `state/m5/sell_prices.csv`, `state/m5/calendar.csv`.
* **CLI:**
  ```sh
  BUCKET=<BucketName output>
  for f in sales_train_evaluation.csv sell_prices.csv calendar.csv; do
    aws s3 cp "path/to/m5/$f" "s3://$BUCKET/state/m5/$f"
  done
  aws s3 ls "s3://$BUCKET/state/m5/"
  ```

Alternatives: add repository **secrets** `KAGGLE_USERNAME` / `KAGGLE_KEY` and the workflow downloads
the files itself on the first run (and copies them to `state/m5/`); or set the variable
`SNAPSHOT_DEMO=true` to test the whole chain on synthetic data first (bootstraps in minutes;
re-run later with `force_bootstrap` once the real files are uploaded).

### 4. GitHub repository variables

*GitHub → repo → Settings → Secrets and variables → Actions → **Variables** tab → New repository variable*
(variables, not secrets - none of these values is secret):

| Variable | Value |
|---|---|
| `AWS_ROLE_ARN` | output `GitHubRoleArn` |
| `AWS_REGION` | output `Region` (`us-east-1`) |
| `SNAPSHOT_BUCKET` | output `BucketName` |
| `CLOUDFRONT_DISTRIBUTION_ID` | output `DistributionId` |
| `SNAPSHOT_ENABLED` | `true` (until it is set, the workflow is skipped, not failed) |
| `SNAPSHOT_STORES` | optional, default `CA_1` |
| `SNAPSHOT_DEMO` | optional, `true` = synthetic data when `state/m5/` is empty |

Or with the GitHub CLI: `gh variable set AWS_ROLE_ARN --body arn:aws:iam::...` (one per variable).

### 5. First run

*Actions → **Snapshot** → Run workflow* (branch `main`), **ticks** `1`, tick **force_bootstrap** → Run.

The first run prepares the data and trains the initial models (real CA_1 on the 4-vCPU runner:
roughly 20-40 minutes), then ticks, exports (≈ 3,050 JSON files, ≈ 17 MB, about a minute) and
uploads. The run summary shows the site URL and `snapshot.json`; the artifact
`snapshot-<run id>` holds `reports/` and `run.log`.

After that the workflow runs by itself every Monday at 03:17 UTC and releases one simulated week (7 days, including the weekly retrain and promotion check). The 90 held-back days last about 13 weeks; then run it once with `force_bootstrap` to start the replay again.
Every 7th simulated day it retrains and applies the promotion rule (that run takes ≈ 10-25 min
longer). Use **ticks** > 1 on a manual run to fast-forward. The feed holds 90 days
(`data.holdout_days`); once they are all released the site keeps showing the last day - run
once with **force_bootstrap** to start the simulation over.

### 6. Open the site

Open the output **SiteURL** (`https://dxxxxxxxxxxxx.cloudfront.net`). Deep links such as
`/order` or `/products/FOODS_3_090` work (CloudFront answers unknown paths with `index.html`).
A new snapshot is visible within ~5 minutes of the run (the workflow invalidates `/`,
`/index.html` and `/data/*`).

## Custom domain (optional, free)

Target: **`https://retail-forecast.ganesh-valtule.in`**, DNS at **GoDaddy**. A subdomain is
used on purpose: the apex (`ganesh-valtule.in`) would need ALIAS/CNAME flattening, which
GoDaddy does not offer, and the apex/`www` already serve your main site.

> **Do not change the existing `A` (`@`) or `www` records in GoDaddy** - they are your main
> site. You only *add* two CNAME records below.

**(a) Request the certificate (ACM, us-east-1).** CloudFront only accepts certificates from
**us-east-1**, whatever region the stack is in.

1. Switch the console region to **US East (N. Virginia)** → *Certificate Manager → Request →
   Request a public certificate* → Next.
2. Fully qualified domain name: `retail-forecast.ganesh-valtule.in`; validation method
   **DNS validation**; key algorithm RSA 2048 → Request.
3. Open the certificate. Under *Domains* it shows a **CNAME name** like
   `_3f1c9a...e2.retail-forecast.ganesh-valtule.in.` and a **CNAME value** like
   `_7b0d...a1.xxxxxxxxxx.acm-validations.aws.`

**(b) Add the validation record in GoDaddy.** *GoDaddy → My Products → Domains →
`ganesh-valtule.in` → DNS → Add New Record*:

| Field | Value |
|---|---|
| Type | `CNAME` |
| Name | only the part **before** `.ganesh-valtule.in`, e.g. `_3f1c9a...e2.retail-forecast` (GoDaddy appends the domain; pasting the full name would create `..ganesh-valtule.in.ganesh-valtule.in`) |
| Value | the CNAME value exactly as ACM shows it (the trailing dot may stay or be removed) |
| TTL | 1 hour |

Save, then wait until ACM shows the certificate as **Issued** (usually 5-30 minutes). Leave this
record in place: ACM uses it to renew the certificate automatically every year.

**(c) Attach the domain to CloudFront.** *CloudFormation → `retail-forecast-snapshot` → Update →
Use existing template* → Next, and set

* `CustomDomainName` = `retail-forecast.ganesh-valtule.in`
* `AcmCertificateArn` = the certificate's ARN (`arn:aws:acm:us-east-1:<account>:certificate/...`)

→ Next → Next → acknowledge IAM → Submit. CloudFront redeploys (≈ 5 minutes). The stack refuses
a domain without a certificate (or the reverse) and a certificate from another region. CLI:
`aws cloudformation deploy ... --parameter-overrides CustomDomainName=retail-forecast.ganesh-valtule.in AcmCertificateArn=arn:aws:acm:us-east-1:...`
(other parameters keep their values).

**(d) Point the subdomain at CloudFront in GoDaddy.** *DNS → Add New Record*:

| Field | Value |
|---|---|
| Type | `CNAME` |
| Name | `retail-forecast` |
| Value | output **CloudFrontDomainName**, e.g. `d1234abcd.cloudfront.net` |
| TTL | 1 hour |

**(e) Verify.**

```sh
nslookup retail-forecast.ganesh-valtule.in      # -> canonical name d1234abcd.cloudfront.net
curl -I https://retail-forecast.ganesh-valtule.in
```

DNS changes usually show up within minutes (up to an hour). Then open
<https://retail-forecast.ganesh-valtule.in>; the output **SiteURL** now shows this address and
the workflow's run summary links it. The `*.cloudfront.net` address keeps working too.

**Costs:** none. ACM public certificates are free, and DNS stays at GoDaddy (a Route 53
hosted zone would be $0.50/month).

Other DNS providers, same records: **Cloudflare** - set both CNAMEs to *DNS only* (grey cloud;
a proxied orange-cloud record breaks ACM validation and puts a second CDN in front); for an apex
domain Cloudflare's CNAME flattening works. **Namecheap** - *Domain List → Manage → Advanced DNS
→ Add new record → CNAME*, Host = the part before your domain (like GoDaddy). **Route 53** -
ACM can create the validation record for you, and use an *Alias A* record to the distribution.

## Operations

* **Run now / fast-forward:** Actions → Snapshot → Run workflow (`ticks` = days to release).
* **Start over:** Run workflow with `force_bootstrap` (re-reads `state/m5/`, retrains, resets the
  simulated feed and inventory).
* **Pause:** set the variable `SNAPSHOT_ENABLED` to `false`. The site stays online with the last
  snapshot.
* **State:** `s3://<bucket>/state/data/` mirrors the pipeline's `RF_DATA_DIR` (SQLite forecast
  store, processed data, held-back feed days, model registry, inventory, reports) - see
  `scripts/snapshot_state.sh`. It is saved right after a bootstrap and at the end of every run
  whose tick succeeded, even if the export or upload failed, so no simulated day is lost.
  `state/` is never served by CloudFront.
* **Overlap:** the workflow's `concurrency` group queues a manual run behind a running one.

Troubleshooting

| Symptom | Fix |
|---|---|
| Job skipped | `SNAPSHOT_ENABLED` is not `true`, or the run is not on `main`. |
| `Not authorized to perform sts:AssumeRoleWithWebIdentity` | `GitHubOwner`/`GitHubRepo` must match the repository exactly (case-sensitive); runs must be on `GitHubBranch`. |
| Stack fails: provider already exists | Update/create with `CreateOidcProvider=false`. |
| `no M5 data` error | Upload the csvs to `state/m5/` (step 3), add Kaggle secrets, or set `SNAPSHOT_DEMO=true`. |
| Site shows "Not in this snapshot" for a product | That product has no file in this snapshot (e.g. stores changed); the next run fixes it. |
| Browser shows an old snapshot | Wait 5 minutes (cache), or check the run's invalidation step. |

## Teardown

1. GitHub: set `SNAPSHOT_ENABLED` to `false` (or delete the variables).
2. Empty the bucket: *S3 → bucket → Empty* (type `permanently delete`), or
   `aws s3 rm "s3://$BUCKET" --recursive`.
3. *CloudFormation → `retail-forecast-snapshot` → Delete* (or
   `aws cloudformation delete-stack --region us-east-1 --stack-name retail-forecast-snapshot`).
   Deleting the CloudFront distribution takes ~10 minutes.
4. Custom domain: delete the two CNAME records in GoDaddy and the certificate in ACM (us-east-1).
5. Optional: delete the budget.
