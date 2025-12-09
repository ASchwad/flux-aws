"""
FLUX.2-dev (4-bit quantized) with remote text encoding via HuggingFace API.
Run: HF_TOKEN=xxx python generate.py "your prompt here" [num_inference_steps] [guidance_scale]
"""

import argparse
import io
import os

import requests
import torch
from diffusers import BitsAndBytesConfig, Flux2Pipeline


def get_remote_embeddings(prompt: str) -> torch.Tensor:
    """Get text embeddings from HuggingFace remote encoder for FLUX.2."""
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise ValueError("HF_TOKEN environment variable required")

    response = requests.post(
        "https://remote-text-encoder-flux-2.huggingface.co/predict",
        headers={"Authorization": f"Bearer {hf_token}"},
        json={"prompt": prompt},
    )

    if response.status_code != 200:
        print(f"Error {response.status_code}: {response.text}")
        response.raise_for_status()

    buffer = io.BytesIO(response.content)
    prompt_embeds = torch.load(buffer, weights_only=True)
    return prompt_embeds


def main():
    parser = argparse.ArgumentParser(description="Generate images with FLUX.2-dev")
    parser.add_argument("prompt", nargs="?", default="A cozy reading nook with plants and warm light", help="Text prompt for image generation")
    parser.add_argument("--steps", type=int, default=28, help="Number of inference steps (default: 28)")
    parser.add_argument("--guidance", type=float, default=3.5, help="Guidance scale (default: 3.5)")
    args = parser.parse_args()

    print(f"Getting text embeddings for: {args.prompt}")
    prompt_embeds = get_remote_embeddings(args.prompt)
    print(f"Got embeddings: {prompt_embeds.shape}")

    print("Loading FLUX.2-dev quantized (4-bit NF4)...")

    from diffusers import Flux2Transformer2DModel

    # 4-bit quantization config for transformer
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    # Load transformer with quantization
    transformer = Flux2Transformer2DModel.from_pretrained(
        "black-forest-labs/FLUX.2-dev",
        subfolder="transformer",
        quantization_config=quant_config,
        torch_dtype=torch.bfloat16,
    )

    pipe = Flux2Pipeline.from_pretrained(
        "black-forest-labs/FLUX.2-dev",
        text_encoder=None,
        transformer=transformer,
        torch_dtype=torch.bfloat16,
    )

    # Move VAE and other components to GPU (transformer already on GPU from quantization)
    pipe.vae.to("cuda")

    print("Generating image...")

    # Move embeddings to GPU
    prompt_embeds = prompt_embeds.to("cuda")

    image = pipe(
        prompt_embeds=prompt_embeds,
        guidance_scale=args.guidance,
        num_inference_steps=args.steps,
        generator=torch.Generator("cpu").manual_seed(42),
    ).images[0]

    image.save("output.png")
    print("Saved to output.png")


if __name__ == "__main__":
    main()
