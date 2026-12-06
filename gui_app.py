import argparse
import hashlib
import os
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Two-input GUI for VLM answers and SAC VECTOR BOTH"
    )
    parser.add_argument(
        "--dataset-root",
        default=None,
        help="Dataset root containing images/ and questions/",
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="Create a public Gradio link",
    )
    parser.add_argument("--port", type=int, default=7860)
    return parser.parse_args()


def infer_question_number(image_path: Path) -> str:
    stem = image_path.stem
    return stem.split("_", 1)[0]


def find_dataset_question(dataset_roots, image_path: Path):
    question_number = infer_question_number(image_path)
    for root in dataset_roots:
        question_path = root / "questions" / f"{question_number}.txt"
        if question_path.exists():
            return question_number, question_path.read_text(
                encoding="utf-8"
            ).strip(), question_path

    if image_path.exists():
        uploaded_hash = hashlib.sha256(image_path.read_bytes()).hexdigest()
        for root in dataset_roots:
            images_dir = root / "images"
            if not images_dir.exists():
                continue
            for dataset_image in sorted(images_dir.iterdir()):
                if not dataset_image.is_file():
                    continue
                if hashlib.sha256(dataset_image.read_bytes()).hexdigest() == uploaded_hash:
                    matched_question_number = infer_question_number(dataset_image)
                    question_path = root / "questions" / f"{matched_question_number}.txt"
                    if question_path.exists():
                        return matched_question_number, question_path.read_text(
                            encoding="utf-8"
                        ).strip(), question_path

    return question_number, None, None


def find_dataset_roots(dataset_root: str = None):
    roots = []
    if dataset_root:
        roots.append(Path(dataset_root))

    drive_root = Path("/content/drive/MyDrive/datasets")
    if drive_root.exists():
        roots.extend(
            p for p in sorted(drive_root.iterdir())
            if p.is_dir()
        )

    current = Path.cwd()
    if (current / "dataset").exists():
        roots.append(current / "dataset")

    unique = []
    for root in roots:
        if root not in unique:
            unique.append(root)
    return unique


def main():
    args = parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    import gradio as gr
    from PIL import Image

    sys_path = Path(__file__).resolve().parent
    import sys
    sys.path.insert(0, str(sys_path))

    from src.pipeline_qwen import (
        HE_EN_MODEL,
        EN_HE_MODEL,
        EMBED_MODEL,
        QWEN_MODEL,
        _extract_concept,
        ask_vlm,
        compute_sac_vec_both,
        load_embed,
        load_translation_model,
        load_vlm,
        translate_text,
    )

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        raise RuntimeError("Qwen2-VL GUI requires a CUDA runtime")

    local_model_dir = os.environ.get("QWEN_LOCAL_DIR")
    if local_model_dir:
        local_model_path = Path(local_model_dir)
        if not local_model_path.joinpath("config.json").exists():
            from huggingface_hub import snapshot_download
            snapshot_download(
                repo_id=QWEN_MODEL,
                local_dir=str(local_model_path),
            )

    vlm, processor = load_vlm(device)
    embed_model = load_embed(EMBED_MODEL, device)
    he_en_tokenizer, he_en_model = load_translation_model(HE_EN_MODEL, device)
    en_he_tokenizer, en_he_model = load_translation_model(EN_HE_MODEL, device)
    dataset_roots = find_dataset_roots(args.dataset_root)

    def load_question(image):
        if image is None:
            return ""

        image_path = Path(image) if isinstance(image, str) else Path("uploaded.png")
        if not isinstance(image, str):
            try:
                image_path.write_bytes(image.tobytes())
            except Exception:
                return ""

        question_number, question_he, question_path = find_dataset_question(
            dataset_roots,
            image_path,
        )
        return question_he or ""

    def evaluate(image, question_he, candidate_answer):
        if image is None:
            return "Please upload an image.", ""
        if not isinstance(question_he, str) or not question_he.strip():
            return "Please enter the question and include the concept.", ""
        if not isinstance(candidate_answer, str) or not candidate_answer.strip():
            return "Please enter the candidate answer.", ""

        if isinstance(image, str):
            image_path = Path(image)
            pil_image = Image.open(image_path).convert("RGB")
        else:
            image_path = Path("uploaded.png")
            pil_image = image.convert("RGB")

        question_he = question_he.strip()

        question_en = translate_text(
            question_he,
            he_en_tokenizer,
            he_en_model,
            device,
        )
        concept = _extract_concept(question_en)

        trace = ask_vlm(
            vlm,
            processor,
            pil_image,
            question_en,
            concept,
            en_he_tokenizer,
            en_he_model,
            device,
        )

        subject_en = translate_text(
            candidate_answer.strip(),
            he_en_tokenizer,
            he_en_model,
            device,
        )
        sac = compute_sac_vec_both(
            embed_model,
            subject_en,
            trace["vlm_answer_en"],
            concept,
        )

        return trace["vlm_answer_he"] or trace["vlm_answer_en"], f"{sac:.4f}"

    with gr.Blocks(title="Systems Thinking VLM") as demo:
        gr.Markdown(
            "# Systems Thinking VLM\n"
            "Upload an image, enter the question with its concept, and enter the candidate answer."
        )
        with gr.Row():
            image_input = gr.Image(type="filepath", label="Image")
            question_input = gr.Textbox(
                label="Question (include the concept)",
                lines=4,
                placeholder='Example: Explain why this reflects "successful completion"',
            )
            candidate_input = gr.Textbox(
                label="Candidate answer",
                lines=8,
            )
        with gr.Row():
            vlm_output = gr.Textbox(label="VLM answer", lines=10)
            sac_output = gr.Textbox(label="SAC VECTOR BOTH")

        image_input.change(
            load_question,
            inputs=[image_input],
            outputs=[question_input],
        )
        gr.Button("Run").click(
            evaluate,
            inputs=[image_input, question_input, candidate_input],
            outputs=[vlm_output, sac_output],
        )

    demo.launch(
        server_name="0.0.0.0",
        server_port=args.port,
        share=args.share,
    )


if __name__ == "__main__":
    main()
