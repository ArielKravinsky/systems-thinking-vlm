# Google Colab + Google Drive setup

This is the recommended way to run the Qwen2-VL pipeline repeatedly without downloading the model again for every Colab session.

## What is persistent

Store these under `MyDrive/systems-thinking-vlm/`:

- The repository
- Input datasets
- Pipeline outputs
- Hugging Face model cache
- pip download cache

The Colab runtime itself is temporary. Run the bootstrap cells at the beginning of each new runtime.

## One-time setup

Create a new Colab notebook and enable a GPU:

`Runtime > Change runtime type > T4 GPU` (or another NVIDIA GPU)

Run this cell once. It clones the repository into Drive and creates the persistent directories:

```python
from google.colab import drive
from pathlib import Path
import subprocess

PROJECT = Path("/content/drive/MyDrive/systems-thinking-vlm")
DRIVE_ROOT = PROJECT.parent

if not Path("/content/drive/MyDrive").exists():
    drive.mount("/content/drive")

PROJECT.parent.mkdir(parents=True, exist_ok=True)
for directory in [
    DRIVE_ROOT / "hf_cache",
    DRIVE_ROOT / "pip_cache",
    DRIVE_ROOT / "datasets",
    DRIVE_ROOT / "results",
]:
    directory.mkdir(parents=True, exist_ok=True)

if not (PROJECT / ".git").exists():
    !git clone https://github.com/YOUR_ACCOUNT/systems-thinking-vlm.git "{PROJECT}"
else:
    subprocess.run(["git", "-C", str(PROJECT), "pull", "--ff-only"], check=False)

print(f"Project: {PROJECT}")
```

Replace `https://github.com/YOUR_ACCOUNT/systems-thinking-vlm.git` with the repository URL. For a private repository, upload or copy the project into Drive instead of putting credentials in the notebook.

## Start of every Colab session

Run this cell first. It mounts Drive and points all caches to persistent storage before importing Transformers.

```python
from google.colab import drive
from pathlib import Path
import os

PROJECT = Path("/content/drive/MyDrive/systems-thinking-vlm")
DRIVE_ROOT = PROJECT.parent

drive.mount("/content/drive", force_remount=False)

os.environ["HF_HOME"] = str(DRIVE_ROOT / "hf_cache")
os.environ["HF_HUB_CACHE"] = str(DRIVE_ROOT / "hf_cache" / "hub")
os.environ["TRANSFORMERS_CACHE"] = str(DRIVE_ROOT / "hf_cache")
os.environ["PIP_CACHE_DIR"] = str(DRIVE_ROOT / "pip_cache")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTHONUNBUFFERED"] = "1"

os.chdir(PROJECT)
print(f"Using project: {PROJECT}")
print(f"Hugging Face cache: {os.environ['HF_HOME']}")
```

Install or verify dependencies. This is safe to run after a runtime reset; packages are reused from the persistent pip cache where possible.

```python
!python -m pip install -q -r requirements.txt
```

Verify the GPU before starting a long run:

```python
import torch

assert torch.cuda.is_available(), "No CUDA GPU is attached to this Colab runtime"
print(torch.cuda.get_device_name(0))
print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
```

## Put a new dataset in Drive

For the first stage, upload `DataSet 2` with images and questions only:

```text
MyDrive/datasets/DataSet 2/
    images/
        1_1.png
        1_2.png
    questions/
        1.txt
        2.txt
```

The image stem must be `question_answer`, and the matching question must be
`questions/<question>.txt`. Do not create empty `answers/` files at this stage.

After participant responses are collected, add them as:

```text
MyDrive/datasets/DataSet 2/
    answers/
        1_1_001.txt
        1_2_001.txt
```

The answer filename format is `question_answer_participant.txt`.

Before the model run, check how many images and questions will be processed:

```python
from pathlib import Path

DATASET = Path("/content/drive/MyDrive/datasets/DataSet 2")
images = [p for p in (DATASET / "images").iterdir()
          if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp"}]
questions = list((DATASET / "questions").glob("*.txt"))
print(f"Images: {len(images)}")
print(f"Questions: {len(questions)}")
missing = [p.name for p in images if not (DATASET / "questions" / f"{p.stem.split('_')[0]}.txt").exists()]
print(f"Images with missing questions: {len(missing)}")
if missing:
    print(missing[:20])
```

## Run the model

### Stage 1: generate expert responses from images

After uploading the folder to `MyDrive/datasets/DataSet 2`, run:

```python
DATASET = "/content/drive/MyDrive/datasets/DataSet 2"
OUTPUT = "/content/drive/MyDrive/results/DataSet_2_expert_responses.json"

!python run_pipeline_qwen.py \
    --dataset "{DATASET}" \
    --output "{OUTPUT}" \
    --generate-only
```

This writes the expert responses to JSON and CSV. It does not calculate SAC.

### Stage 2: calculate participant metrics later

Write outputs directly to Drive. The first run downloads Qwen2-VL-7B and the other models into the persistent cache. This can take a while; later runs reuse them.

```python
DATASET = "/content/drive/MyDrive/datasets/DataSet 2"
OUTPUT = "/content/drive/MyDrive/results/DataSet_2_participant_scores.json"

!python run_pipeline_qwen.py \
    --dataset "{DATASET}" \
    --output "{OUTPUT}"
```

The pipeline also writes a CSV next to the JSON file.

## Resume an interrupted run

Use the same output as both the output and resume file:

```python
!python run_pipeline_qwen.py \
    --dataset "{DATASET}" \
    --output "{OUTPUT}" \
    --resume "{OUTPUT}"
```

The pipeline skips completed stems and reuses its cached VLM answers.

## Operational checklist

1. Select a GPU runtime.
2. Mount Drive and set `HF_HOME` before importing model libraries.
3. Pull the latest project version if the repository is maintained remotely.
4. Install requirements.
5. Verify CUDA and the dataset sample count.
6. Run with an output path in Drive.
7. Keep the JSON and CSV result files as the checkpoint.

## Convenient one-cell runner

After setup, use the persistent runner on Drive for future datasets:

```python
!python /content/drive/MyDrive/systems-thinking-vlm/colab_run.py \
    --dataset "/content/drive/MyDrive/datasets/DataSet 2" \
    --output "/content/drive/MyDrive/results/DataSet_2_expert_responses.json" \
    --mode generate-only
```

For participant scoring, use `--mode full`.

## Simple GUI

Run the two-input GUI after uploading or selecting the dataset:

```python
get_ipython().system(
    "python gui_app.py "
    "--dataset-root '/content/drive/MyDrive/datasets/DataSet 2' "
    "--share"
)
```

The GUI has exactly:

- Input: image
- Input: question, including the concept
- Input: candidate answer
- Output: VLM answer
- Output: SAC VECTOR BOTH

For filenames such as `1.png` or `1_1.png`, the question is loaded from
`questions/1.txt`. The concept is extracted from that translated question.

## Important limitations

- Colab GPU availability is not guaranteed, especially on the free tier.
- Do not delete `MyDrive/systems-thinking-vlm/hf_cache`; it contains the downloaded models.
- The initial Qwen model download is about 16.6 GB.
- A GPU runtime is required by the current 4-bit Qwen loader. The local CPU-only laptop cannot run this configuration.
