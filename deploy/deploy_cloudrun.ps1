#!/usr/bin/env pwsh
# ─────────────────────────────────────────────────────────────────────────────
# SmartFarmingAI — Google Cloud Run Deploy Script
# Usage: .\deploy\deploy_cloudrun.ps1
# ─────────────────────────────────────────────────────────────────────────────

$PROJECT_ID   = "smartfarming-ai-$(Get-Random -Maximum 9999)"   # unique project id
$REGION       = "asia-south1"        # Mumbai — lowest latency from India
$SERVICE      = "smartfarming-ai"
$REPO         = "smartfarming"
$IMAGE        = "$REGION-docker.pkg.dev/$PROJECT_ID/$REPO/$SERVICE"

Write-Host "=== SmartFarmingAI — Cloud Run Deployment ===" -ForegroundColor Green
Write-Host "Project : $PROJECT_ID"
Write-Host "Region  : $REGION (Mumbai)"
Write-Host "Image   : $IMAGE"
Write-Host ""

# Step 1: Create GCP project
Write-Host "[1/8] Creating GCP project..." -ForegroundColor Cyan
gcloud projects create $PROJECT_ID --name="SmartFarmingAI"
gcloud config set project $PROJECT_ID

# Step 2: Enable required APIs
Write-Host "[2/8] Enabling Cloud Run, Artifact Registry, Cloud Build APIs..." -ForegroundColor Cyan
gcloud services enable `
    run.googleapis.com `
    artifactregistry.googleapis.com `
    cloudbuild.googleapis.com `
    secretmanager.googleapis.com

# Step 3: Create Artifact Registry repo
Write-Host "[3/8] Creating Artifact Registry repository..." -ForegroundColor Cyan
gcloud artifacts repositories create $REPO `
    --repository-format=docker `
    --location=$REGION `
    --description="SmartFarmingAI Docker images"

# Step 4: Build & push image using Cloud Build (no local Docker needed!)
Write-Host "[4/8] Building image on Cloud Build (no local Docker needed)..." -ForegroundColor Cyan
gcloud builds submit . `
    --tag "$IMAGE`:latest" `
    --timeout=30m `
    --machine-type=E2_HIGHCPU_8

# Step 5: Set secrets in Secret Manager
Write-Host "[5/8] Setting secrets..." -ForegroundColor Cyan
Write-Host "Enter your secret values (press Enter to skip optional ones):" -ForegroundColor Yellow

$SUPABASE_URL   = Read-Host "SUPABASE_URL"
$SUPABASE_KEY   = Read-Host "SUPABASE_KEY"
$OPENAI_KEY     = Read-Host "OPENAI_API_KEY"
$ADMIN_SECRET   = -join ((65..90) + (97..122) + (48..57) | Get-Random -Count 32 | % {[char]$_})
Write-Host "ADMIN_SECRET (auto-generated): $ADMIN_SECRET" -ForegroundColor Yellow

foreach ($pair in @(
    "SUPABASE_URL=$SUPABASE_URL",
    "SUPABASE_KEY=$SUPABASE_KEY",
    "OPENAI_API_KEY=$OPENAI_KEY",
    "ADMIN_SECRET=$ADMIN_SECRET",
    "BASE_URL=https://$SERVICE-$(gcloud config get-value project).run.app"
)) {
    $key, $val = $pair -split "=", 2
    if ($val) {
        Write-Host "  Setting secret: $key"
        echo $val | gcloud secrets create $key --data-file=- 2>$null
        echo $val | gcloud secrets versions add $key --data-file=- 2>$null
    }
}

# Step 6: Deploy to Cloud Run
Write-Host "[6/8] Deploying to Cloud Run..." -ForegroundColor Cyan
gcloud run deploy $SERVICE `
    --image "$IMAGE`:latest" `
    --region $REGION `
    --platform managed `
    --allow-unauthenticated `
    --memory 2Gi `
    --cpu 2 `
    --min-instances 1 `
    --max-instances 3 `
    --timeout 300 `
    --port 8080 `
    --set-env-vars "PORT=8080,USE_CUDA=0,LOW_MEMORY_MODE=1,SUPABASE_BUCKET=training-contributions" `
    --update-secrets "SUPABASE_URL=SUPABASE_URL:latest,SUPABASE_KEY=SUPABASE_KEY:latest,OPENAI_API_KEY=OPENAI_API_KEY:latest,ADMIN_SECRET=ADMIN_SECRET:latest,BASE_URL=BASE_URL:latest"

# Step 7: Get the URL
Write-Host "[7/8] Getting service URL..." -ForegroundColor Cyan
$URL = gcloud run services describe $SERVICE --region $REGION --format "value(status.url)"
Write-Host ""
Write-Host "=== DEPLOYMENT COMPLETE ===" -ForegroundColor Green
Write-Host "App URL  : $URL" -ForegroundColor Green
Write-Host "Swagger  : $URL/docs" -ForegroundColor Green
Write-Host "Health   : $URL/api/model/info" -ForegroundColor Green
Write-Host ""
Write-Host "Admin Secret: $ADMIN_SECRET" -ForegroundColor Yellow
Write-Host "(Save this! You need it to trigger retraining)" -ForegroundColor Yellow
