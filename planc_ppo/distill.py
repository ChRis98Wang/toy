"""Collect rollouts with the current student and label them with a frozen teacher."""
from .train import main

if __name__ == "__main__":
    main("distill")
