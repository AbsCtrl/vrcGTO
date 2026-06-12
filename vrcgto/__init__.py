"""vrcGTO Phase 1: deterministic VEX High Stakes sim core, Tier-A
contention, scripted strategies, non-triviality harness."""
from .core import Sim, score
from .engine import run_match
from .configs import CONFIGS
from .strategies import STRATEGIES

__all__ = ['Sim', 'score', 'run_match', 'CONFIGS', 'STRATEGIES']
