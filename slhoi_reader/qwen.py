"""Shared visual prefix, separate question continuations for Qwen3-VL-2B-Instruct."""

from contextlib import contextmanager

import numpy as np
import torch

from .model import quantize

PROMPT = (
    "Is the following description true of at least one person and object in this image? "
    "Consider the specific action. Answer only Yes or No.\n"
)


class Snapshot:
    """Read the last question token before answer generation. Use one instance per worker."""

    def __init__(self, folder, descriptions, device="cuda", max_visual=512):
        from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor

        self.processor = processor = Qwen3VLProcessor.from_pretrained(
            folder, local_files_only=True, padding_side="left"
        )
        tokenizer = processor.tokenizer
        tokenizer.padding_side = "left"
        processor.image_processor.size = {"shortest_edge": 65536, "longest_edge": max_visual * 1024}
        self.max_visual = max_visual
        self.device = device

        def render(text):
            content = [{"type": "image"}, {"type": "text", "text": PROMPT + text}]
            return processor.apply_chat_template(
                [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
            )

        self.texts = [render(text) for text in descriptions]
        if len(set(self.texts)) < 2:
            raise ValueError(
                "Provide the complete vocabulary with at least two distinct descriptions"
            )
        tokens = tokenizer(self.texts, add_special_tokens=False).input_ids
        # Split the common token prefix *after* image expansion, before the first varying token.
        cut = next(i for i, col in enumerate(zip(*tokens)) if len(set(col)) > 1)
        if cut <= tokens[0].index(tokenizer.convert_tokens_to_ids("<|vision_end|>")):
            raise ValueError("Descriptions do not share a valid image prompt")
        self.common = cut
        tails = [t[cut:] for t in tokens]
        longest = max(map(len, tails))
        self.end = torch.tensor(
            [t + [tokenizer.pad_token_id] * (longest - len(t)) for t in tails], device=device
        )
        self.last = torch.tensor([len(t) - 1 for t in tails], device=device)
        self.first_width = len(tails[0])
        model, info = Qwen3VLForConditionalGeneration.from_pretrained(
            folder,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            output_loading_info=True,
        )
        if any(
            info.get(k)
            for k in ("missing_keys", "mismatched_keys", "error_msgs", "unexpected_keys")
        ):
            raise ValueError("Incomplete or incompatible Qwen checkpoint")
        self.net = model.eval().requires_grad_(False).to(device)
        if len(self.net.model.language_model.layers) != 28 or self.net.lm_head.in_features != 2048:
            raise ValueError("Expected Qwen3-VL-2B-Instruct with 28 language layers of width 2048")
        ids = [tokenizer.encode(s, add_special_tokens=False) for s in ["Yes", "No", "yes", "no"]]
        if any(len(x) != 1 for x in ids):
            raise ValueError("The Yes/No answers must be single tokens")
        self.readout = self.net.lm_head.weight[[x[0] for x in ids]].float()

    @contextmanager
    def _capture(self, rows, last):
        states = {}

        def save(layer):
            def capture(module, inputs, output):
                x = output[0] if isinstance(output, tuple) else output
                states[layer] = x[rows, last].float()

            return capture

        language = self.net.model.language_model
        hooks = [
            language.layers[19].register_forward_hook(save(20)),
            language.norm.register_forward_hook(save(28)),
        ]
        try:
            yield states
        finally:
            for hook in hooks:
                hook.remove()

    @torch.inference_mode()
    def get(self, images, cat, check=False):
        """Return CPU tensors for [B,K] vocabulary columns. Replace padding with 0 before calling."""
        cat = np.asarray(cat)
        if (
            cat.ndim != 2
            or cat.shape[0] != len(images)
            or not cat.size
            or cat.dtype.kind not in "iu"
            or cat.min() < 0
            or cat.max() >= len(self.texts)
        ):
            raise ValueError("Expected a nonempty array of valid question columns [B,K]")
        b, k = cat.shape
        prefix = dict(
            self.processor(
                text=[self.texts[0]] * b, images=images, padding=True, return_tensors="pt"
            ).to(self.device)
        )
        for field in ("input_ids", "attention_mask", "mm_token_type_ids"):
            prefix[field] = prefix[field][:, : -self.first_width].contiguous()
        mask = prefix["attention_mask"]
        visual = prefix["image_grid_thw"].prod(-1) // 4
        if visual.max() > self.max_visual or not torch.all(visual + self.common - 1 == mask.sum(1)):
            raise ValueError("Unexpected image token count")
        prefix["position_ids"], _ = self.net.model.get_rope_index(
            input_ids=prefix["input_ids"],
            mm_token_type_ids=prefix["mm_token_type_ids"],
            image_grid_thw=prefix["image_grid_thw"],
            attention_mask=mask,
        )
        cache = self.net.model(**prefix, use_cache=True, return_dict=True).past_key_values
        cache.batch_repeat_interleave(k)
        flat = torch.tensor(cat, dtype=torch.long, device=self.device).flatten()
        suffix = self.end[flat]
        pos = prefix["position_ids"][:, :, -1:].repeat_interleave(k, 1)
        pos = pos + torch.arange(1, suffix.size(1) + 1, device=self.device)
        # Tails are right padded. Causal attention keeps padding after the answer site invisible.
        attn = torch.cat(
            [mask.repeat_interleave(k, 0), torch.ones_like(suffix, dtype=mask.dtype)], 1
        )
        rows = torch.arange(b * k, device=self.device)
        last = self.last[flat]
        with self._capture(rows, last) as states:
            out = self.net.model.language_model(
                input_ids=suffix,
                attention_mask=attn,
                position_ids=pos,
                past_key_values=cache,
                use_cache=True,
                return_dict=True,
            )
        middle, final = states[20], states[28]
        if not torch.equal(final, out.last_hidden_state[rows, last].float()):
            raise RuntimeError("Unexpected answer position")
        middle = middle * torch.rsqrt(middle.square().mean(-1, keepdim=True) + 1e-6)
        hidden = torch.stack([middle, final], 1).reshape(b, k, 2, 2048)
        scores = final @ self.readout.T
        gap = torch.stack([scores[:, 0] - scores[:, 1], scores[:, 2] - scores[:, 3]], -1).view(
            b, k, 2
        )
        if not torch.isfinite(hidden).all() or not torch.isfinite(gap).all():
            raise FloatingPointError("Nonfinite question state")
        values, scale = quantize(hidden)
        result = dict(values=values.cpu(), scale=scale.cpu(), score=gap.cpu())
        if check:
            other = self.get(images, cat[:, ::-1].copy())
            for key, value in result.items():
                torch.testing.assert_close(value, other[key].flip(1), atol=0, rtol=0)
        return result
