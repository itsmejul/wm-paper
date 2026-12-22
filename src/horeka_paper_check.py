"""Verify both Python environments on an allocated GPU before releasing the grid."""
import os
from pathlib import Path
import subprocess


if __name__ == "__main__":
    for env, imports, transformers in (
        ("KGW_VENV_DIR", "from src.util.kgw import count_green_bigrams", "5.17.0"),
        ("EXPERIMENT_VENV_DIR", "import unsloth; from src.util.finetune import finetune", "5.5.0"),
    ):
        python = Path(os.environ[env]) / "bin/python"
        subprocess.run([python, "-c", f"""
{imports}
import torch, transformers
from src.util.watermark import init_watermarker
assert transformers.__version__ == '{transformers}'
print(torch.__version__, torch.cuda.get_device_name(), transformers.__version__)
assert torch.cuda.is_bf16_supported()
assert torch.randperm(1000, device='cuda').sum().item() == 499500
"""], check=True)
    Path(os.environ["HOREKA_READY"]).touch()
