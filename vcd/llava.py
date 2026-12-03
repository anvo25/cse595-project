import importlib.util
MODEL_ID = "llava-hf/llava-1.5-7b-hf"
MODEL_REVISION = "05ae2434cbb430be33edcba0c5203e7023f785b7"
SYSTEM = ("A chat between a curious user and an artificial intelligence assistant. "
          "The assistant gives helpful, detailed, and polite answers to the user's questions.")
def load_llava(checkpoint, revision, device):
    import torch
    from transformers import AutoTokenizer, CLIPImageProcessor, LlavaForConditionalGeneration
    source = {"revision": revision}
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, use_fast=True, **source)
    processor = CLIPImageProcessor.from_pretrained(checkpoint, **source)
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = LlavaForConditionalGeneration.from_pretrained(
        checkpoint, torch_dtype=dtype, attn_implementation="eager",
        low_cpu_mem_usage=importlib.util.find_spec("accelerate") is not None, **source
    ).to(device)
    model.eval().requires_grad_(False)
    return model, tokenizer, processor
def encode(tokenizer, processor, image_path, question):
    from PIL import Image
    prompt = f"{SYSTEM} USER: <image>\n{question} ASSISTANT:"
    ids = tokenizer(prompt, return_tensors="pt").input_ids
    with Image.open(image_path) as image:
        pixels = processor(images=image.convert("RGB"), return_tensors="pt").pixel_values
    return ids, pixels
