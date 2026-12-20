"""Verify the training environment is ready.

    .venv\\Scripts\\python training/check_env.py
"""

from __future__ import annotations


def main() -> None:
    import accelerate
    import peft
    import torch
    import transformers

    print(f"torch        {torch.__version__} (cuda: {torch.cuda.is_available()})")
    print(f"transformers {transformers.__version__}")
    print(f"peft         {peft.__version__}")
    print(f"accelerate   {accelerate.__version__}")
    print("environment OK")


if __name__ == "__main__":
    main()
