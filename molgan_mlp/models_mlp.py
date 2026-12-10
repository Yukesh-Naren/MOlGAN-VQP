import torch.nn as nn
from molgan_vqp.layers import RelationalGCN
from molgan_vqp.models_vqp import (
    MAX_VALENCES,
    BOND_ORDERS,
    ActorRGCN,
    CriticRGCN,
    DiscriminatorRGCN,
)
from molgan_mlp.policy_mlp import ClassicalAtomPolicy, ClassicalEdgePolicy


class ActorMLP_RGCN(ActorRGCN):
    """
    Classical MLP Autoregressive Molecular Graph Generator.

    Reuses the exact R-GCN subgraph encoder, dynamic octet valence masking,
    post-hoc connectivity enforcement, atom stability filters, rollout generation,
    and PPO trajectory log-probability evaluation from `ActorRGCN`, replacing only
    the Softmax-PQC `AtomPolicy` and `EdgePolicy` with classical MLP policy heads
    without instantiating any PennyLane quantum nodes.
    """

    def __init__(
        self,
        max_atoms=9,
        min_atoms=4,
        num_atom_types=4,
        num_edge_types=4,
        node_dim=5,
        hidden_dims=(128, 64),
        dropout_rate=0.0,
        n_layers_atom=3,
        n_layers_edge=3,
        hidden_dim_policy=64,
        output_scale=3.0,
        policy_mode="mlp",
        use_tanh_scale=True,
        use_valence_mask=True,
        enforce_connectivity=True,
        use_atom_filters=True,
    ):
        # Skip ActorRGCN.__init__ so no PennyLane QNodes are constructed.
        nn.Module.__init__(self)
        self.max_atoms = max_atoms
        self.min_atoms = min_atoms
        self.num_atom_types = num_atom_types
        self.num_edge_types = num_edge_types
        self.node_dim = node_dim
        self.use_valence_mask = use_valence_mask
        self.enforce_connectivity = enforce_connectivity
        self.use_atom_filters = use_atom_filters
        self.policy_mode = policy_mode
        self.hidden_dim_policy = hidden_dim_policy
        self.use_tanh_scale = use_tanh_scale

        # 1. Identical Relational Graph Convolutional Encoder for Subgraphs
        self.encoder = RelationalGCN(
            node_dim=node_dim,
            edge_types=num_edge_types,
            hidden_dims=list(hidden_dims),
            dropout_rate=dropout_rate,
        )

        # 2. Classical MLP Atom Policy (C, N, O, F)
        self.atom_policy = ClassicalAtomPolicy(
            in_features=self.encoder.out_dim,
            n_layers=n_layers_atom,
            hidden_dim=hidden_dim_policy,
            output_scale=output_scale,
            learnable_scale=True,
            policy_mode=policy_mode,
            use_tanh_scale=use_tanh_scale,
            dropout_rate=dropout_rate,
        )

        # 3. Classical MLP Edge/Bond Policy (None, Single, Double, Triple)
        pair_in_dim = self.encoder.out_dim * 3
        self.edge_policy = ClassicalEdgePolicy(
            in_features=pair_in_dim,
            n_layers=n_layers_edge,
            hidden_dim=hidden_dim_policy,
            output_scale=output_scale,
            learnable_scale=True,
            policy_mode=policy_mode,
            use_tanh_scale=use_tanh_scale,
            dropout_rate=dropout_rate,
        )


__all__ = [
    "MAX_VALENCES",
    "BOND_ORDERS",
    "ActorMLP_RGCN",
    "CriticRGCN",
    "DiscriminatorRGCN",
]
