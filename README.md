# PDC Assignment 2 - Food-101

Student ID: `FA23-BCS-058`

Docker Hub image: `aliyan87/fa23-bcs-058-food101`

This repository contains the assignment split script, the successful Kaggle
training notebook snapshot, a Flask inference API, and Jenkins retraining
automation. Food-101 images stay on Kaggle; the repository and batch CSVs contain
image IDs and labels only.

## Files

```text
config/fa23-bcs-058.json   Instructor-provided split configuration
split.py                   Unmodified assignment split script
data/                      Batch CSVs pushed by Jenkins/grader
kaggle/Food101_Training_Notebook.ipynb  Snapshot of the successful Kaggle notebook
kaggle/splits/             Exact train/test ID lists used by the notebook
kaggle/train.py            Standalone training equivalent for the notebook
kaggle/kernel-metadata.json Kaggle notebook metadata for Jenkins retraining
app/main.py                /accuracy and /predict API
Dockerfile                 CPU inference image
jenkins/retrain.sh         Freestyle job build script
```

## Kaggle preparation

The private Kaggle notebook completed **version 3** with a ResNet-50 trained for
16 epochs. Its reported test accuracy is `0.8396039604` (83.96%), using 2 Tesla
T4 GPUs and 70.2 training minutes. The notebook code snapshot is stored at
`kaggle/Food101_Training_Notebook.ipynb`; its code cells mirror the current
Kaggle notebook, while Kaggle-only metadata and execution outputs stay out of
Git. It is a snapshot and does not change the notebook saved on Kaggle.

The notebook uses `dansbecker/food-101`, `food101-batches`, and `food101-ckpt`.
It locates Food-101 by its `meta/classes.txt` file and skips `__MACOSX` archive
folders while searching. It also locates `split_train.txt` and `split_test.txt`
among the attached inputs, trains on 70,700 IDs, and evaluates on 20,200 IDs.
Keep the instructor-reserved 10% unused. The exact ID lists used are included in
`kaggle/splits/split_train.txt` and `kaggle/splits/split_test.txt`; keep these
files in the private `food101-batches` dataset so the notebook can find them.
Jenkins preserves them when it versions that dataset with a new batch CSV. The
private dataset IDs in `kaggle/kernel-metadata.json` and Jenkins must match the
datasets in your Kaggle account.

The notebook writes `model.pt` and `metrics.json` to `/kaggle/working`.
`metrics.json` includes the ordered 101-class list used by the model, so a
separate `classes.json` is not required. The optional `sample200/` folder holds
test images for checking `/predict`. The downloaded model and metrics are
ignored by Git; place them in the repository root before building the image.

## Local API and Docker

The Docker build expects the Kaggle outputs `model.pt` and `metrics.json` at the
repository root. Run these commands in PowerShell from the repository root:

```powershell
kaggle kernels output muhammadalyanmaqsood/notebookc9f40245cb -p .
docker build -t aliyan87/fa23-bcs-058-food101:latest .
docker login
docker push aliyan87/fa23-bcs-058-food101:latest
docker tag aliyan87/fa23-bcs-058-food101:latest aliyan87/fa23-bcs-058-food101:build-1
docker push aliyan87/fa23-bcs-058-food101:build-1
docker run -d --name food101 -p 8000:8000 aliyan87/fa23-bcs-058-food101:latest
```

The `/accuracy` endpoint returns the Kaggle metrics. `/predict` accepts a
multipart image upload in the field named `image`. If the optional `sample200`
folder was included in the Kaggle output, select one sample and test it:

```powershell
curl.exe http://localhost:8000/accuracy
$sample = Get-ChildItem .\sample200\*.jpg | Select-Object -First 1
curl.exe -X POST -F "image=@$($sample.FullName)" http://localhost:8000/predict
```

Run the app on the VM:

```bash
docker run -d --name food101 --restart unless-stopped -p 8000:8000 \
  aliyan87/fa23-bcs-058-food101:latest
```

## Jenkins setup

Create a Freestyle job using this repository, enable **GitHub hook trigger for
GITScm polling**, and add `jenkins/retrain.sh` as an Execute shell build step.
For a current Kaggle API token, bind it as a Jenkins **Secret text** credential
to `KAGGLE_API_TOKEN`. For legacy Kaggle credentials, bind `KAGGLE_JSON_FILE`
to a **Secret file** credential containing `kaggle.json`. Bind the Docker Hub
username and access token as `DOCKERHUB_USR` and `DOCKERHUB_PSW`. Set the
following job environment variables to the IDs in your Kaggle account:

```text
KAGGLE_BATCH_DATASET=muhammadalyanmaqsood/food101-batches
KAGGLE_CHECKPOINT_DATASET=muhammadalyanmaqsood/food101-ckpt
KAGGLE_KERNEL_ID=muhammadalyanmaqsood/notebookc9f40245cb
DOCKER_IMAGE=aliyan87/fa23-bcs-058-food101
```

The Kaggle slugs above are the values currently recorded in
`kaggle/kernel-metadata.json`; verify they match the private datasets and
notebook visible in your account before enabling the job. Set `APP_URL` to the
deployed API base URL if Jenkins cannot reach it at `http://127.0.0.1:8000`.
Before pushing a new run, the script pulls the existing kernel and its metadata,
then stops unless its code cells and relevant metadata match the repository
snapshot. It compares the single downloaded notebook because Kaggle names that
file after the kernel slug and rewrites its metadata `code_file`; the script
validates notebook contents instead of requiring those filenames to match. It
removes old batch CSVs from the temporary dataset payload before adding the
changed CSV, so the notebook retrains on this build's batch while preserving
the split lists. It then downloads the two output artifacts, compares candidate
accuracy with the deployed model, and builds, pushes, and deploys the image.
Configure Git checkout to fetch at least two commits so `HEAD~1` is available.

The assignment requires the webhook
`http://<your-public-ip>:8080/github-webhook/` and anonymous Jenkins read access.
Use a stable public IP and a strong Jenkins administrator password.
