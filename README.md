# PDC Assignment 2 - Food-101

Student ID: `FA23-BCS-058`

Docker Hub image: `aliyan87/fa23-bcs-058-food101`

This repository contains the assignment split script, Kaggle training entry point,
Flask inference API, and Jenkins retraining script. Food-101 images stay on Kaggle;
the repository and batch CSVs contain image IDs and labels only.

## Files

```text
config/fa23-bcs-058.json   Instructor-provided split configuration
split.py                   Unmodified assignment split script
data/                      Batch CSVs pushed by Jenkins/grader
kaggle/train.py            Initial training and 5-epoch retraining entry point
kaggle/kernel-metadata.json Kaggle kernel template; replace the marked slugs
app/main.py                /accuracy and /predict API
Dockerfile                 CPU inference image
jenkins/retrain.sh         Freestyle job build script
```

## Kaggle preparation

1. Add `dansbecker/food-101` to a Kaggle Notebook and enable internet and T4 x2.
2. Run the exact split script against the Food-101 root that contains `meta/` and
   `images/`. Your known Food-101 root is:
   `/kaggle/input/datasets/dansbecker/food-101/food-101/food-101`.
3. Keep the generated `train.txt` and `test.txt` together in a private Kaggle
   splits dataset. Do not train on `test.txt` or the instructor-reserved 10%.
4. Create private Kaggle datasets for batches and checkpoints. Add their actual
   `owner/slug` values to `kaggle/kernel-metadata.json` and the environment
   variables listed in `jenkins/retrain.sh`.
5. In `kaggle/train.py`, set the three dataset slug constants to the same actual
   values. The kernel requires `train.txt`, `test.txt`, and the current batch CSV
   through Kaggle dataset inputs.
6. Push the kernel with the Kaggle CLI. Check `kaggle kernels push --help` and
   use its supported T4 x2 accelerator option. Do not guess the option.
7. Download the first run's `model.pt`, `metrics.json`, and `classes.json` with
   `kaggle kernels output`. Keep these generated artifacts out of Git.

The training script detects whether a checkpoint exists. Without one it uses
ImageNet-pretrained ResNet-50 weights and trains for 15 epochs. With one it trains
for 5 epochs on the new batch plus 30,000 randomly selected IDs from `train.txt`.
It evaluates only on `test.txt`.

## Local API and Docker

The Docker build expects the following generated files at the repository root:
`model.pt`, `metrics.json`, and `classes.json`. Copy them from Kaggle output before
building:

```bash
docker build -t aliyan87/fa23-bcs-058-food101:latest .
docker push aliyan87/fa23-bcs-058-food101:latest
docker tag aliyan87/fa23-bcs-058-food101:latest aliyan87/fa23-bcs-058-food101:build-1
docker push aliyan87/fa23-bcs-058-food101:build-1
```

Run the app on the VM:

```bash
docker run -d --name food101 --restart always -p 8000:8000 \
  aliyan87/fa23-bcs-058-food101:latest
```

## Jenkins setup

Create a Freestyle job using this repository, enable **GitHub hook trigger for
GITScm polling**, and add `jenkins/retrain.sh` as an Execute shell build step.
Store Kaggle and Docker Hub credentials in Jenkins Credentials, never in this
repository or the script. Configure all environment values documented at the top
of `jenkins/retrain.sh`, including the verified Kaggle accelerator option.
Configure Git checkout to fetch at least two commits so `HEAD~1` is available.

The assignment requires the webhook
`http://<your-public-ip>:8080/github-webhook/` and anonymous Jenkins read access.
Use a stable public IP and a strong Jenkins administrator password.
