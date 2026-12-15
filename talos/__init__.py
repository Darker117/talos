"""Talos - run giant mixture-of-experts LLMs on ordinary hardware.

Talos plans where every tensor of a model lives (VRAM, RAM or streamed from
NVMe), drives a llama.cpp kernel backend with that plan, and manages model
downloads from Hugging Face.
"""

__version__ = "0.2.0"
RELEASE_DATE = "2026-12-15"
APP_NAME = "Talos"
USER_AGENT = f"talos/{__version__}"
