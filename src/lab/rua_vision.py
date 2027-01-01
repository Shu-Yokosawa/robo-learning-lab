"""Local, two-choice visual question for the LIBERO bowl recovery experiment."""

import hashlib
import os
import time

from libero_run import ROOT

REPO = "HuggingFaceTB/SmolVLM-256M-Instruct"
REVISION = "d039ab0d4b9311b617e8ffec1d06c8464364aeb3"
MODEL = ROOT / ".local/rua-vlm"
QUESTION = "Is the patterned bowl overlapping the red-striped plate? Answer Yes or No."


def verify(download=False):
    for line in (ROOT / "requirements/rua.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        path = MODEL / name
        if download and not path.exists():
            from huggingface_hub import hf_hub_download

            hf_hub_download(REPO, name, revision=REVISION, local_dir=MODEL, token=False)
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected vision model file: {name}")


class Overlap:
    def __init__(self):
        os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
        verify()
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        torch.set_num_threads(min(4, os.cpu_count() or 1))
        self.processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            MODEL, local_files_only=True, dtype=torch.float32,
        ).eval()
        self.prompt = self.processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": QUESTION}]}],
            add_generation_prompt=True, tokenize=False,
        )
        ids = [self.processor.tokenizer.encode(word, add_special_tokens=False)
               for word in (" Yes", " No")]
        if any(len(tokens) != 1 for tokens in ids):
            raise ValueError("Expected single-token choices")
        self.choices = [tokens[0] for tokens in ids]

    def __call__(self, wrist):
        import torch
        from PIL import Image

        start = time.monotonic()
        batch = self.processor(text=self.prompt, images=[Image.fromarray(wrist)],
                               size={"longest_edge": 512}, return_tensors="pt", do_image_splitting=False)
        with torch.inference_mode():
            logits = self.model(**batch, use_cache=False).logits[0, -1, self.choices]
        if not torch.isfinite(logits).all():
            raise ValueError("Invalid vision model output")
        return {"answer": "Yes" if logits[0] > logits[1] else "No",
                "yes_minus_no": float(logits[0] - logits[1]),
                "input_tokens": int(batch["input_ids"].shape[1]), "output_tokens": 1,
                "seconds": round(time.monotonic() - start, 4)}


if __name__ == "__main__":
    verify(download=True)
