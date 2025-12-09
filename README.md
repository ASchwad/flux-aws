# FLUX.2-dev on AWS

Simplistic setup to run FLUX.2-dev (4-bit quantized) image generation on an AWS GPU instance via EC2. Inference is done via SSH in the EC2 CLI.

Text Encoding via HF API

## Prerequisites

- AWS CLI configured with credentials
- Terraform installed
- An EC2 key pair in `eu-central-1`
- HuggingFace account with access to [FLUX.2-dev](https://huggingface.co/black-forest-labs/FLUX.2-dev)

## Quick Start

### 1. Deploy Infrastructure

```bash
cd infra
terraform init
terraform apply -var="key_name=your-key-name"
```

This creates a `g5.xlarge` instance (~$1/hr) with an NVIDIA A10G GPU.

### 2. Setup Server

SSH into the instance and run the setup script:

```bash
ssh -i your-key.pem ubuntu@<instance-ip>
git clone <this-repo>
cd flux-aws
./scripts/setup.sh
```

### 3. Generate Images

```bash
cd server
HF_TOKEN=your_token uv run python generate.py "A cozy reading nook with plants"
```

Options:

- `--steps` - Inference steps (default: 28)
- `--guidance` - Guidance scale (default: 3.5)

## Cleanup

```bash
cd infra
terraform destroy -var="key_name=your-key-name"
```
