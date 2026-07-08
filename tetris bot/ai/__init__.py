"""
AI module for DeepTrix-Z Tetris bot.
Contains MCTS, neural networks, evaluation functions, training, and the all-spin bot.
"""

# Lazy imports – heavy dependencies (torch, etc.) only loaded when accessed
def __getattr__(name):
    if name == "MCTS":
        from .mcts import MCTS
        return MCTS
    if name in ("PolicyNetwork", "ValueNetwork"):
        from .neural_net import PolicyNetwork, ValueNetwork
        return locals()[name]
    if name == "BoardEvaluator":
        from .evaluation import BoardEvaluator
        return BoardEvaluator
    if name == "Trainer":
        from .training import Trainer
        return Trainer
    raise AttributeError(f"module 'ai' has no attribute {name!r}")


try:
    from .all_spin_bot import AllSpinBot, AllSpinWeights, SpinPlacement
except ImportError:
    from ai.all_spin_bot import AllSpinBot, AllSpinWeights, SpinPlacement  # type: ignore

__all__ = [
    'MCTS', 'PolicyNetwork', 'ValueNetwork', 'BoardEvaluator', 'Trainer',
    'AllSpinBot', 'AllSpinWeights', 'SpinPlacement',
] 