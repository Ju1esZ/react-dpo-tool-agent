from .model_spec import REPOSITORY, REVISION
from .protocol import Generation


class QwenGenerator:
    def __init__(self, model_path: str, device: str = "cuda", adapter: str | None = None,
                 temperature: float = 0.0, max_new_tokens: int = 160, seed: int = 42):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

        if temperature < 0:
            raise ValueError("temperature must be nonnegative")
        self.torch = torch
        torch.manual_seed(seed)
        self.device = device
        source = {"revision": REVISION} if model_path == REPOSITORY else {}
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side="left", **source)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.bfloat16, attn_implementation="sdpa",
            device_map={"": device}, **source,
        )
        if adapter:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()
        hardware = torch.cuda.get_device_name(device) if self.model.device.type == "cuda" else device
        print(f"Loaded {self.model.config.model_type} ({self.model.num_parameters():,} parameters, "
              f"{self.model.dtype}) on {hardware}", flush=True)
        eos_tokens = self.model.generation_config.eos_token_id
        self.stop_tokens = {eos_tokens} if isinstance(eos_tokens, int) else set(eos_tokens)
        self.stop_tokens.add(self.tokenizer.pad_token_id)
        self.config = GenerationConfig(
            eos_token_id=eos_tokens,
            pad_token_id=self.tokenizer.pad_token_id,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            **({"temperature": temperature, "top_p": 0.9, "top_k": 20} if temperature else {}),
        )

    def __call__(self, conversations: list[list[dict]]) -> list[Generation]:
        inputs = self.tokenizer.apply_chat_template(
            conversations, enable_thinking=False, add_generation_prompt=True,
            tokenize=True, padding=True, return_tensors="pt", return_dict=True,
        ).to(self.device)
        prefix_length = inputs["input_ids"].shape[1]
        with self.torch.inference_mode():
            tokens = self.model.generate(**inputs, generation_config=self.config,
                                         use_model_defaults=False)
        return self.decode_actions(tokens[:, prefix_length:].tolist())

    def decode_actions(self, token_rows: list[list[int]]) -> list[Generation]:
        completions = []
        generated = []
        stop_reasons = []
        for row in token_rows:
            stop = next((index for index, token in enumerate(row) if token in self.stop_tokens), len(row))
            completions.append(row[:stop])
            terminated = stop < len(row)
            generated.append(row[:stop + 1] if terminated else row)
            stop_reasons.append("eos" if terminated else "length")
        texts = self.tokenizer.batch_decode(completions, skip_special_tokens=False,
                                            clean_up_tokenization_spaces=False)
        return [Generation(text, ids, reason) for text, ids, reason in
                zip(texts, generated, stop_reasons, strict=True)]
