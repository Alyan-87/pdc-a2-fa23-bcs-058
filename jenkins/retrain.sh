#!/bin/sh
set -eu

# Configure these as Jenkins job environment variables. Do not put credentials here.
: "${KAGGLE_BATCH_DATASET:?Set owner/slug for the private batch dataset}"
: "${KAGGLE_CHECKPOINT_DATASET:?Set owner/slug for the private checkpoint dataset}"
: "${KAGGLE_KERNEL_ID:?Set owner/kernel-slug for the Kaggle training kernel}"
: "${DOCKERHUB_USR:?Bind Docker Hub username as a Jenkins credential}"
: "${DOCKERHUB_PSW:?Bind Docker Hub token as a Jenkins credential}"
: "${BUILD_NUMBER:?Jenkins must provide BUILD_NUMBER}"

DOCKER_IMAGE="${DOCKER_IMAGE:-aliyan87/fa23-bcs-058-food101}"
APP_URL="${APP_URL:-http://127.0.0.1:8000}"
APP_CONTAINER="${APP_CONTAINER:-food101}"
APP_PORT="${APP_PORT:-8000}"

if [ -n "${KAGGLE_JSON_FILE:-}" ]; then
    mkdir -p "$HOME/.kaggle"
    install -m 600 "$KAGGLE_JSON_FILE" "$HOME/.kaggle/kaggle.json"
fi

if [ -z "${KAGGLE_API_TOKEN:-}" ] && [ ! -f "$HOME/.kaggle/kaggle.json" ]; then
    echo "Missing Kaggle credentials; bind KAGGLE_API_TOKEN as a secret or KAGGLE_JSON_FILE as a secret file."
    exit 1
fi

changed_files=$(git diff --name-only HEAD~1 HEAD -- data/ | grep -E '^data/.*\.csv$' || true)
if [ -z "$changed_files" ]; then
    echo "No changed batch CSV; nothing to retrain."
    exit 0
fi
if [ "$(printf '%s\n' "$changed_files" | wc -l | tr -d ' ')" -ne 1 ]; then
    echo "Expected exactly one changed batch CSV, found:"
    printf '%s\n' "$changed_files"
    exit 1
fi

batch_file=$(printf '%s\n' "$changed_files" | head -n 1)
batch_name=$(basename "$batch_file" .csv)
if [ ! -f "$batch_file" ]; then
    echo "Changed batch file is not present in the checkout: $batch_file"
    exit 1
fi

tmp_root=$(mktemp -d "${WORKSPACE:-.}/.pdc-a2-XXXXXX")
trap 'rm -rf "$tmp_root"' EXIT HUP INT TERM
batch_dir="$tmp_root/batch"
output_dir="$tmp_root/output"
checkpoint_dir="$tmp_root/checkpoint"
remote_dir="$tmp_root/remote-kernel"
mkdir -p "$batch_dir" "$output_dir" "$checkpoint_dir" "$remote_dir"

kaggle kernels pull "$KAGGLE_KERNEL_ID" -p "$remote_dir" --metadata
python3 - "$remote_dir" kaggle/kernel-metadata.json "$KAGGLE_KERNEL_ID" \
    "$KAGGLE_BATCH_DATASET" "$KAGGLE_CHECKPOINT_DATASET" <<'PY'
import json
import sys
from pathlib import Path

remote_dir, local_metadata_path = map(Path, sys.argv[1:3])
kernel_id, batch_dataset, checkpoint_dataset = sys.argv[3:]
with local_metadata_path.open(encoding="utf-8") as file:
    local_metadata = json.load(file)
if local_metadata.get("id") != kernel_id:
    raise SystemExit("KAGGLE_KERNEL_ID differs from local metadata; refusing to push.")
if not {batch_dataset, checkpoint_dataset}.issubset(set(local_metadata.get("dataset_sources", []))):
    raise SystemExit("Configured datasets differ from local metadata; refusing to push.")
remote_metadata_path = remote_dir / "kernel-metadata.json"
with remote_metadata_path.open(encoding="utf-8") as file:
    remote_metadata = json.load(file)

for key in ("id", "language", "kernel_type", "is_private",
            "enable_gpu", "enable_internet", "machine_shape"):
    if local_metadata.get(key) != remote_metadata.get(key):
        raise SystemExit(f"Kaggle kernel metadata differs for {key}; refusing to push.")
for key in ("dataset_sources", "competition_sources", "kernel_sources", "model_sources"):
    if sorted(local_metadata.get(key, [])) != sorted(remote_metadata.get(key, [])):
        raise SystemExit(f"Kaggle kernel metadata differs for {key}; refusing to push.")

local_notebook = Path("kaggle") / local_metadata["code_file"]
remote_notebooks = sorted(remote_dir.glob("*.ipynb"))
if len(remote_notebooks) != 1:
    count = len(remote_notebooks)
    raise SystemExit(
        f"Expected exactly one downloaded notebook, found {count}."
    )
remote_notebook = remote_notebooks[0]
def code_cells(path):
    with path.open(encoding="utf-8") as file:
        notebook = json.load(file)
    return [
        "".join(cell.get("source", []))
        for cell in notebook.get("cells", [])
        if cell.get("cell_type") == "code"
    ]

if code_cells(local_notebook) != code_cells(remote_notebook):
    raise SystemExit("Notebook code differs from Kaggle; refusing to push.")
PY

kaggle datasets download "$KAGGLE_BATCH_DATASET" -p "$batch_dir" --unzip
find "$batch_dir" -type f -name 'batch_*.csv' -delete
cp "$batch_file" "$batch_dir/"

cat > "$batch_dir/dataset-metadata.json" <<EOF
{
  "title": "FA23-BCS-058 Food-101 batches",
  "id": "$KAGGLE_BATCH_DATASET",
  "licenses": [{"name": "CC0-1.0"}]
}
EOF

kaggle datasets version -p "$batch_dir" -m "Add $batch_name from Jenkins build $BUILD_NUMBER"
dataset_deadline=$(( $(date +%s) + 900 ))
while :; do
    dataset_status=$(kaggle datasets status "$KAGGLE_BATCH_DATASET")
    printf '%s\n' "$dataset_status"
    if printf '%s' "$dataset_status" | grep -Eiq 'ready|complete|completed'; then
        break
    fi
    if printf '%s' "$dataset_status" | grep -Eiq 'error|failed|cancelled'; then
        echo "Kaggle batch dataset version failed."
        exit 1
    fi
    if [ "$(date +%s)" -ge "$dataset_deadline" ]; then
        echo "Timed out waiting for the batch dataset version."
        exit 1
    fi
    sleep 30
done

kaggle kernels push -p kaggle/

kernel_deadline=$(( $(date +%s) + 5400 ))
while :; do
    kernel_status=$(kaggle kernels status "$KAGGLE_KERNEL_ID")
    printf '%s\n' "$kernel_status"
    if printf '%s' "$kernel_status" | grep -Eiq 'error|failed|cancelled'; then
        echo "Kaggle training kernel failed."
        exit 1
    fi
    if printf '%s' "$kernel_status" | grep -Eiq 'complete|completed|success'; then
        break
    fi
    if [ "$(date +%s)" -ge "$kernel_deadline" ]; then
        echo "Timed out waiting for Kaggle training (90 minutes)."
        exit 1
    fi
    sleep 30
done

kaggle kernels output "$KAGGLE_KERNEL_ID" -p "$output_dir"
for artifact in model.pt metrics.json; do
    if [ ! -f "$output_dir/$artifact" ]; then
        echo "Kaggle kernel output is missing $artifact."
        exit 1
    fi
done

python3 -c 'import json,sys; p=sys.argv[1]; d=json.load(open(p)); d["model_version"]="build-"+sys.argv[2]; d["trained_on_batch"]=sys.argv[3]; json.dump(d,open(p,"w"),indent=2)' \
    "$output_dir/metrics.json" "$BUILD_NUMBER" "$batch_name"
new_accuracy=$(python3 -c 'import json,sys; print(float(json.load(open(sys.argv[1]))["accuracy"]))' "$output_dir/metrics.json")

current_accuracy=0
if current_response=$(curl --fail --silent --show-error --max-time 5 "$APP_URL/accuracy" 2>/dev/null); then
    current_accuracy=$(printf '%s' "$current_response" | python3 -c 'import json,sys; print(float(json.load(sys.stdin).get("accuracy",0)))' 2>/dev/null || printf '0')
fi
echo "Current accuracy: $current_accuracy"
echo "Candidate accuracy: $new_accuracy"

if ! python3 -c 'import sys; sys.exit(0 if float(sys.argv[1]) > float(sys.argv[2]) else 1)' \
    "$new_accuracy" "$current_accuracy"; then
    echo "model rejected"
    exit 0
fi

cp "$output_dir/model.pt" "$output_dir/metrics.json" .
printf '%s\n' "$DOCKERHUB_PSW" | docker login --username "$DOCKERHUB_USR" --password-stdin
docker build -t "$DOCKER_IMAGE:build-$BUILD_NUMBER" -t "$DOCKER_IMAGE:latest" .
docker push "$DOCKER_IMAGE:build-$BUILD_NUMBER"
docker push "$DOCKER_IMAGE:latest"

kaggle datasets download "$KAGGLE_CHECKPOINT_DATASET" -p "$checkpoint_dir" --unzip
cp "$output_dir/model.pt" "$output_dir/metrics.json" "$checkpoint_dir/"
cat > "$checkpoint_dir/dataset-metadata.json" <<EOF
{
  "title": "FA23-BCS-058 Food-101 checkpoints",
  "id": "$KAGGLE_CHECKPOINT_DATASET",
  "licenses": [{"name": "CC0-1.0"}]
}
EOF
kaggle datasets version -p "$checkpoint_dir" -m "Checkpoint from Jenkins build $BUILD_NUMBER"

if docker inspect "$APP_CONTAINER" >/dev/null 2>&1; then
    docker rm -f "$APP_CONTAINER"
fi
docker run -d --name "$APP_CONTAINER" --restart always \
    -p "$APP_PORT:8000" "$DOCKER_IMAGE:build-$BUILD_NUMBER"

echo "model deployed"
