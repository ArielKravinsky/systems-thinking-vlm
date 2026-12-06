import argparse
import os
import sys
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convenient Qwen2-VL runner for Google Colab"
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="Dataset directory containing images/, questions/, and optionally answers/",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output JSON path; the CSV is written beside it",
    )
    parser.add_argument(
        "--mode",
        choices=["generate-only", "full"],
        default="generate-only",
    )
    parser.add_argument(
        "--hf-cache",
        default="/content/drive/MyDrive/hf_cache",
        help="Persistent Hugging Face cache on Google Drive",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    hf_cache = Path(args.hf_cache)
    hf_cache.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(hf_cache)
    os.environ["HF_HUB_CACHE"] = str(hf_cache / "hub")
    os.environ["TRANSFORMERS_CACHE"] = str(hf_cache)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    sys.path.insert(0, str(Path(__file__).resolve().parent))

    import torch
    from src.pipeline_qwen import process_dataset, process_images_only

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA runtime is required for the Qwen2-VL pipeline")

    dataset = Path(args.dataset)
    output = Path(args.output)
    csv_output = output.with_suffix(".csv")
    output.parent.mkdir(parents=True, exist_ok=True)

    print(f"Dataset: {dataset}")
    print(f"Output: {output}")
    print(f"HF cache: {hf_cache}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    if args.mode == "generate-only":
        process_images_only(dataset, "cuda", output, csv_output)
    else:
        process_dataset(
            dataset,
            "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
            "cuda",
            output,
            csv_output,
        )


if __name__ == "__main__":
    main()
