"""
MolGAN-MLP: Classical Multi-Layer Perceptron Policy Baseline for Molecular Graph Generation.

Mirrors `molgan_vqp` (Jerbi et al. Softmax-PQC) with pure classical MLP Atom and Edge
policy heads (`ClassicalAtomPolicy`, `ClassicalEdgePolicy`) while preserving the exact
R-GCN encoder, Critic, Discriminator, PPO training loop, chemical masking, scaffold
memory, and composite reward engine for apples-to-apples Quantum vs Classical comparison.
"""

from molgan_mlp.policy_mlp import (
    ClassicalPolicyMLP,
    ClassicalAtomPolicy,
    ClassicalEdgePolicy,
)
from molgan_mlp.models_mlp import ActorMLP_RGCN
from molgan_mlp.solver_mlp import Solver_MLP

__all__ = [
    "ClassicalPolicyMLP",
    "ClassicalAtomPolicy",
    "ClassicalEdgePolicy",
    "ActorMLP_RGCN",
    "Solver_MLP",
]
