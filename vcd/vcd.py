import math
import torch
def distort_image(pixels, step, generator, schedule="released"):
    if not 0 <= step <= 999:
        raise ValueError("noise step must be in [0, 999]")
    if schedule == "released":
        rates = 1e-5 + (0.005 - 1e-5) * torch.linspace(-6, 6, 1000).sigmoid()
        retention = (1 - rates).cumprod(0)[step].item()
    elif schedule == "paper":
        retention = 0.9 ** step
    else:
        raise ValueError("unknown diffusion schedule")
    noise = torch.randn(pixels.shape, dtype=torch.float32, generator=generator)
    return math.sqrt(retention) * pixels + math.sqrt(1 - retention) * noise
def blur_image(pixels, sigma=5.0):
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("blur sigma must be positive")
    radius = math.ceil(3 * sigma)
    if radius >= min(pixels.shape[-2:]):
        raise ValueError("blur kernel is wider than the image")
    offsets = torch.arange(-radius, radius + 1, dtype=torch.float32)
    kernel = torch.exp(-offsets ** 2 / (2 * sigma ** 2))
    kernel = kernel / kernel.sum()
    channels = pixels.shape[1]
    x = pixels.to(torch.float32)
    x = torch.nn.functional.pad(x, (radius, radius, 0, 0), mode="reflect")
    x = torch.nn.functional.conv2d(x, kernel.view(1, 1, 1, -1).repeat(channels, 1, 1, 1), groups=channels)
    x = torch.nn.functional.pad(x, (0, 0, radius, radius), mode="reflect")
    return torch.nn.functional.conv2d(x, kernel.view(1, 1, -1, 1).repeat(channels, 1, 1, 1), groups=channels)
def contrast_logits(clean, noisy, alpha=1.0, beta=0.1):
    if not math.isfinite(alpha) or alpha < 0 or not 0 <= beta <= 1:
        raise ValueError("alpha must be finite and nonnegative; beta must be in [0, 1]")
    clean, noisy = clean.float(), noisy.float()
    scores = clean + alpha * (clean - noisy)
    if beta > 0:
        cutoff = clean.amax(dim=-1, keepdim=True) + math.log(beta)
        scores = scores.masked_fill(clean < cutoff, -torch.inf)
    return scores
@torch.inference_mode()
def decode(model, prompt_ids, clean_pixels, *, eos_id, max_tokens, method="vcd",
           alpha=1.0, beta=0.1, noise_step=500, schedule="released",
           selection="sample", seed=42, blur_sigma=5.0):
    if method not in {"baseline", "vcd", "vcd_blur"} or selection not in {"sample", "greedy", "beam5"}:
        raise ValueError("unknown method or token selection")
    if max_tokens < 1 or prompt_ids.shape[0] != 1 or clean_pixels.shape[0] != 1:
        raise ValueError("supply one prompt, one image, and a positive token limit")
    device, dtype = model.device, model.dtype
    pixels = clean_pixels.to(device="cpu", dtype=torch.float32)
    if method == "vcd":
        noise_rng = torch.Generator(device="cpu").manual_seed(seed ^ 0x5DEECE66D)
        noisy = distort_image(pixels, noise_step, noise_rng, schedule)
        pixels = torch.cat([pixels, noisy], dim=0)
    elif method == "vcd_blur":
        pixels = torch.cat([pixels, blur_image(pixels, blur_sigma)], dim=0)
    branches = pixels.shape[0]
    ids = prompt_ids.to(device).expand(branches, -1)
    sample_rng = torch.Generator(device=device).manual_seed(seed)
    state = model(input_ids=ids, pixel_values=pixels.to(device=device, dtype=dtype),
                  attention_mask=torch.ones_like(ids), use_cache=True, return_dict=True)
    if selection == "beam5":
        return beam_decode(model, state, prompt_ids.to(device), branches, max_tokens, eos_id, alpha, beta)
    generated = []
    for position in range(max_tokens):
        logits = state.logits[:, -1, :].float()
        scores = logits[0]
        if branches == 2:
            scores = contrast_logits(logits[0], logits[1], alpha, beta)
        if selection == "sample":
            token = torch.multinomial(scores.softmax(-1), 1, generator=sample_rng)
        else:
            token = scores.argmax().reshape(1)
        token_id = token.item()
        if token_id == eos_id:
            break
        generated.append(token_id)
        if position + 1 < max_tokens:
            next_ids = token.reshape(1, 1).expand(branches, 1)
            state = model(input_ids=next_ids, past_key_values=state.past_key_values,
                          use_cache=True, return_dict=True)
    return generated
def beam_decode(model, state, prompt_ids, branches, max_tokens, eos_id, alpha, beta):
    from transformers import BeamSearchScorer
    device = prompt_ids.device
    width = 5
    prompt_len = prompt_ids.shape[1]
    history = prompt_ids.expand(width, -1)
    cumulative = torch.full((width,), -torch.inf, device=device)
    cumulative[0] = 0
    scorer = BeamSearchScorer(batch_size=1, num_beams=width, device=device,
                              length_penalty=1.0, do_early_stopping=False)
    for step in range(max_tokens):
        logits = state.logits[:, -1].float().reshape(branches, -1, state.logits.size(-1))
        active = logits.size(1)
        scores = logits[0]
        if branches == 2:
            scores = contrast_logits(scores, logits[1], alpha, beta)
        candidates = scores.log_softmax(-1) + cumulative[:, None]
        values, flat = candidates.flatten().topk(2 * width)
        parents = (flat // scores.size(-1)).unsqueeze(0)
        tokens = (flat % scores.size(-1)).unsqueeze(0)
        chosen = scorer.process(history, values.unsqueeze(0), tokens, parents,
                                eos_token_id=eos_id, pad_token_id=0, decoder_prompt_len=prompt_len)
        parent = chosen["next_beam_indices"]
        token = chosen["next_beam_tokens"]
        cumulative = chosen["next_beam_scores"]
        history = torch.cat((history[parent], token[:, None]), dim=1)
        if scorer.is_done or step + 1 == max_tokens or not cumulative.isfinite().any():
            break
        old = parent % active
        order = torch.cat([old + branch * active for branch in range(branches)])
        cache = model._reorder_cache(state.past_key_values, order)
        state = model(input_ids=token.repeat(branches)[:, None], past_key_values=cache,
                      use_cache=True, return_dict=True)
    best = scorer.finalize(history, cumulative, tokens, parents, max_length=prompt_len + max_tokens,
                           eos_token_id=eos_id, pad_token_id=0, decoder_prompt_len=prompt_len)
    result = best["sequences"][0, prompt_len:].tolist()
    return result[:result.index(eos_id)] if eos_id in result else result
