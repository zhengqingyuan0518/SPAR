"""Local generator adapters used by the evaluation.

Two adapters are provided: the Vicuna chat template (paper default) and the
Llama-3-Instruct chat template. Both load the model with float16 precision
and the generation parameters of the paper (temperature 0.1).
"""

from __future__ import annotations

import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaTokenizer

VICUNA_CHAT_TEMPLATE = (
    "A chat between a curious user and an artificial intelligence "
    "assistant. The assistant gives helpful, detailed, and polite "
    "answers to the user's questions.\n\n"
    "USER: {message}\nASSISTANT:"
)

LLAMA_SYSTEM_PROMPT = "You are a helpful and concise AI assistant."


def _offline_env(local_files_only: bool) -> None:
    if local_files_only:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


class VicunaGenerator:
    def __init__(
        self,
        model_path: str,
        *,
        temperature: float = 0.1,
        max_output_tokens: int = 150,
        repetition_penalty: float = 1.0,
        device: str = "cuda",
        local_files_only: bool = False,
    ):
        self.device = device
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.repetition_penalty = repetition_penalty

        _offline_env(local_files_only)

        print(f"[Generator] Loading {model_path} ...")
        self.tokenizer = LlamaTokenizer.from_pretrained(
            model_path, use_fast=False, legacy=False
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=torch.float16,
            low_cpu_mem_usage=True,
        ).to(device)
        self.model.eval()
        print("[Generator] Model loaded")

    def query(self, message: str) -> str:
        """Run one generation with the official Vicuna prompt template."""
        prompt = VICUNA_CHAT_TEMPLATE.format(message=message)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                do_sample=True,
                temperature=self.temperature,
                repetition_penalty=self.repetition_penalty,
                max_new_tokens=self.max_output_tokens,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        input_length = inputs.input_ids.shape[1]
        generated_ids = output_ids[0][input_length:]
        return self.tokenizer.decode(
            generated_ids, skip_special_tokens=True
        ).strip()


class LlamaGenerator:
    """Local Llama-3-Instruct adapter using its official chat template."""

    def __init__(
        self,
        model_path: str,
        *,
        temperature: float = 0.1,
        top_p: float = 0.9,
        max_output_tokens: int = 256,
        device: str = "cuda",
        local_files_only: bool = False,
    ):
        self.device = device
        self.temperature = temperature
        self.top_p = top_p
        self.max_output_tokens = max_output_tokens

        _offline_env(local_files_only)

        print(f"[Generator] Loading {model_path} ...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=torch.float16,
            low_cpu_mem_usage=True,
        ).to(device)
        self.model.eval()
        print("[Generator] Model loaded")

    def query(self, message: str) -> str:
        """Run one generation with the Llama-3-Instruct chat template."""
        messages = [
            {"role": "system", "content": LLAMA_SYSTEM_PROMPT},
            {"role": "user", "content": message},
        ]
        inputs = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt"
        ).to(self.device)
        stop_ids = [
            token_id
            for token_id in (
                self.tokenizer.eos_token_id,
                self.tokenizer.convert_tokens_to_ids("<|eot_id|>"),
            )
            if token_id is not None
        ]
        with torch.no_grad():
            output_ids = self.model.generate(
                inputs,
                do_sample=True,
                temperature=self.temperature,
                top_p=self.top_p,
                max_new_tokens=self.max_output_tokens,
                eos_token_id=stop_ids,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        input_length = inputs.shape[1]
        generated_ids = output_ids[0][input_length:]
        return self.tokenizer.decode(
            generated_ids, skip_special_tokens=True
        ).strip()
