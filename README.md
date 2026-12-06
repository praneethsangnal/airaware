# AirAware

Hourly PM2.5 forecasts (+1h, +6h, +12h, +24h) for ~10 Indian cities, built as a serverless AWS
data pipeline with automatic, gated model retraining.

```
HOURLY
EventBridge -> ingest Lambda -> S3 raw -> transform Lambda -> S3 silver (clean Parquet)
(OpenAQ + Open-Meteo)            |
                                 +-> bad rows -> S3 quarantine/
                 transform -> inference Lambda (live XGBoost model)
                                 +-> S3 predictions/  +-> SNS alert if forecast is high

DAILY (00:30 IST)
db-start Lambda -> RDS "started" event -> db-loader Lambda -> yesterday's ACTUAL readings
                                                              in RDS, then the DB is stopped

EVERY 14 DAYS
train-launcher Lambda -> builds training set from S3 -> SageMaker built-in XGBoost job
SageMaker "job finished" event -> evaluator Lambda
     candidate vs live model vs "same as now" on a week it never saw
     better -> models/current.json updated      worse -> old model stays, you get an email
```

No VPC, no NAT gateway, no always-on compute except the RDS storage.

## Design decisions worth knowing (and defending in an interview)

| Decision | Why |
|---|---|
| S3 is the source of truth, RDS only holds daily actuals | The pipeline never depends on the database, so it can be stopped to save money |
| Raw JSON is saved untouched (`raw/`) | Any cleaning bug can be fixed and replayed |
| Bad rows go to `quarantine/` with a reason | Nothing is silently dropped; quarantine rate is a CloudWatch metric |
| One feature module for training *and* inference | No training/serving skew |
| Targets are *observed* values only (never forward-filled) | The model is never graded on data we invented |
| Predicts the log-change from the current reading | Tree models otherwise struggle to beat "same as now" at +1h |
| Chronological split with **purging** | A training row's label must be earlier than the validation window, so no label crosses a boundary |
| Promotion gate (candidate must beat baseline *and* live model by >=1%) | One bad retrain (e.g. a week of broken sensors) can't silently replace a good model |
| Rollback = edit `models/current.json` | Every model version is kept in S3 |
| Missing features become `-999`, never NaN | SageMaker's docs don't say how built-in XGBoost reads missing values in CSV, so we never send any |

## Repository layout

```
src/airaware/   shared library (config, storage, OpenAQ/Open-Meteo clients, cleaning,
                features, training set, evaluation/promotion, inference, db)
src/handlers/   one thin Lambda handler per stage
sql/            schema.sql (+ queries.sql for analytics demos)
scripts/        discover_stations, backfill, tune_optuna, shap_report, demo_local
tests/          22 tests, no network needed
template.yaml   AWS SAM template (S3, SNS, RDS, 7 Lambdas, EventBridge, SageMaker role)
Dockerfile      one container image shared by all Lambdas
```

## Try it locally in 30 seconds (no AWS, no network)

```bash
pip install -r requirements-dev.txt
pytest                         # 22 tests
python scripts/demo_local.py   # synthetic data: transform -> train -> promote -> forecast -> alert
```

The demo data is synthetic, so its accuracy numbers only prove the plumbing works.

## Deploy

Prerequisites: AWS CLI configured, [SAM CLI](https://docs.aws.amazon.com/serverless-application-model/), Docker,
Python 3.12+, a free OpenAQ API key (https://explore.openaq.org).

**Set a billing alarm / AWS Budget first.** Then:

1. **Store the OpenAQ key**
   ```bash
   aws ssm put-parameter --region ap-south-1 --name /airaware/openaq_api_key \
       --type SecureString --value "YOUR_KEY"
   ```
2. **Find the SageMaker XGBoost image URI for your region** (don't use `latest`; the SageMaker
   docs list versions such as `1.7-1` and `3.0-5`):
   ```bash
   pip install sagemaker
   python -c "import sagemaker; print(sagemaker.image_uris.retrieve('xgboost','ap-south-1',version='1.7-1'))"
   ```
3. **Build and deploy** (use the stack name `airaware` so function names match the commands below)
   ```bash
   sam build
   sam deploy --guided --stack-name airaware --region ap-south-1
   # asks for AlertEmail and XGBoostImageUri; accept the defaults for the rest
   ```
   Confirm the SNS subscription email you receive.
4. **Create the station list and load history** (the hourly Lambda fails harmlessly until
   `config/stations.json` exists)
   ```bash
   export OPENAQ_API_KEY=YOUR_KEY
   BUCKET=$(aws cloudformation describe-stacks --stack-name airaware --region ap-south-1 \
       --query "Stacks[0].Outputs[?OutputKey=='BucketName'].OutputValue" --output text)
   python scripts/discover_stations.py --storage s3://$BUCKET --per-city 4
   python scripts/backfill.py          --storage s3://$BUCKET --days 90
   ```
5. *(Optional)* tune once: `python scripts/tune_optuna.py --storage s3://$BUCKET` (the 14-day
   retrain then reuses the tuned parameters).
6. **Train the first model** with the same path the automation uses:
   ```bash
   aws lambda invoke --function-name airaware-train-launcher --region ap-south-1 out.json
   ```
   The SageMaker job takes a few minutes; the evaluator then promotes the model (you get an
   email either way). Check `s3://$BUCKET/models/current.json`. From then on forecasts appear
   under `predictions/` every hour and the 14-day retrain runs by itself.
7. **Test the database path once:** `aws lambda invoke --function-name airaware-db-start ...`.
   The DB starts, the loader runs, the DB stops. Then run `sql/queries.sql` after starting
   the DB manually when you want to demo it.
8. `python scripts/shap_report.py --storage s3://$BUCKET` makes `reports/shap_summary.png`.

## Cost and security notes

- **RDS is the main cost.** The daily start/stop means you pay for storage all month but only
  ~15-20 minutes of instance time a day. Check current pricing for your region; a stopped
  instance also restarts itself after 7 days, which the daily cycle avoids.
- A **public IPv4 address** on RDS is charged too.
- SageMaker: training jobs only (about 10 minutes, twice a month). Never start a SageMaker
  endpoint or notebook instance for this project; they bill while running.
- No NAT gateway (it would cost far more than everything else combined).
- The database is **publicly reachable**: Lambdas outside a VPC have no fixed IP, so port 5432 is
  open to the internet, protected by SSL-only + a generated password in Secrets Manager.
  It holds only public air-quality readings. If you'd rather lock it down, put the loader (and
  only the loader) in a VPC with an S3 gateway endpoint and narrow `DbAllowedCidr`.
- Check whether your AWS account plan (Free vs Paid) allows SageMaker; if not, a scheduled
  Fargate task can run the same training.

## Known limitations (read before trusting the numbers)

- The build environment could not reach OpenAQ or Open-Meteo, so the API clients are tested
  against **mocked responses shaped like the documented schemas**, not live calls. Run
  discovery/backfill first and watch the output.
- Not verified against live docs: OpenAQ's maximum `limit` (we use 1000; lower `PAGE_LIMIT` in
  `openaq.py` if rejected), Open-Meteo's archive endpoint (only used for backfills over 92 days),
  and the RDS event id `RDS-EVENT-0088` (confirm under RDS > Events; if it differs, edit the
  rule in `template.yaml`).
- The Docker image was **not built** here (no Docker daemon). Dependencies do resolve to
  ready-made Linux wheels for Python 3.12.
- The model never trains on the newest 12 days (5 validation + 7 holdout); that is the price of
  an honest promotion test.
- Forecast features use only data known at issue time (no future weather forecast), so +24h
  accuracy has room to improve by adding forecast weather.
- Not implemented: flat-line sensor detection, per-horizon promotion rules (the gate uses overall MAE).
- Diwali dates are listed for 2022-2026 in `config.py`; extend the list for later years.
- The first meaningful retrain needs enough data: the launcher skips (and emails you) below
  5,000 training rows.
