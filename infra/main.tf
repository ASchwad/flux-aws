terraform {
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }
}

provider "aws" {
  region = var.aws_region
}

variable "aws_region" {
  default = "eu-central-1"
}

variable "instance_type" {
  default = "g5.xlarge" # 24GB A10G GPU, ~$1/hr
}

variable "key_name" {
  description = "Name of existing EC2 key pair"
  type        = string
}

# Find latest Deep Learning AMI (Ubuntu, with NVIDIA drivers pre-installed)
data "aws_ami" "deep_learning" {
  most_recent = true
  owners      = ["amazon"]

  filter {
    name   = "name"
    values = ["Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04) *"]
  }

  filter {
    name   = "architecture"
    values = ["x86_64"]
  }
}

# Security group - SSH only
resource "aws_security_group" "flux" {
  name_prefix = "flux-server-"
  description = "Allow SSH access"

  ingress {
    from_port   = 22
    to_port     = 22
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
  }

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

# EC2 instance
resource "aws_instance" "flux" {
  ami           = data.aws_ami.deep_learning.id
  instance_type = var.instance_type
  key_name      = var.key_name

  vpc_security_group_ids = [aws_security_group.flux.id]

  root_block_device {
    volume_size = 100 # GB - enough for model weights
    volume_type = "gp3"
  }

  tags = {
    Name = "flux-server"
  }
}

output "instance_ip" {
  value = aws_instance.flux.public_ip
}

output "ssh_command" {
  value = "ssh -i ${var.key_name}.pem ubuntu@${aws_instance.flux.public_ip}"
}

output "ami_used" {
  value = data.aws_ami.deep_learning.name
}
