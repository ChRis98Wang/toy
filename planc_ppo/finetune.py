"""Continue from a distilled student using PPO without a teacher."""
from .train import main

if __name__ == "__main__":
    main("finetune")
