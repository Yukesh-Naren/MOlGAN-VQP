import torch
import torch.nn as nn


class ClassicalPolicyMLP(nn.Module):
    """
    Classical Multi-Layer Perceptron Policy Head mirroring DataReuploadingPQC.

    Supports two architectures selectable via `policy_mode`:
      1. 'mlp' (default): Canonical feedforward MLP with `n_layers` affine+activation stages:
           Linear(in_features, hidden_dim) -> LeakyReLU(0.2)
           -> [Linear(hidden_dim, hidden_dim) -> LeakyReLU(0.2)] x (n_layers - 2)
           -> Linear(hidden_dim, n_actions)
         With `n_layers=3, hidden_dim=64`, total Atom+Edge policy parameters (25,354)
         closely match the dual Softmax-PQC policy heads in `molgan_vqp` (25,634).
      2. 'reupload_twin': Structural classical twin of DataReuploadingPQC:
         keeps the identical `n_layers` state-to-action input adapters
         `Linear(in_features, 32) -> LeakyReLU(0.2) -> Linear(32, n_actions) -> Tanh()`
         and replaces each circular CNOT + Euler-rotation quantum layer with a learned
         classical `Linear(n_actions, n_actions)` recurrent mixing stage.

    Both modes preserve the exact `(logits, readout)` return signature of DataReuploadingPQC,
    bounding `readout` in `[-1, 1]` via `tanh` and multiplying by learnable `output_scale`
    when `use_tanh_scale=True`.
    """

    def __init__(
        self,
        in_features,
        n_actions=4,
        n_layers=3,
        hidden_dim=64,
        output_scale=3.0,
        learnable_scale=True,
        policy_mode="mlp",
        use_tanh_scale=True,
        dropout_rate=0.0,
    ):
        super(ClassicalPolicyMLP, self).__init__()
        self.in_features = in_features
        self.n_actions = n_actions
        self.n_layers = max(1, int(n_layers))
        self.hidden_dim = hidden_dim
        self.policy_mode = policy_mode
        self.use_tanh_scale = use_tanh_scale

        if learnable_scale and use_tanh_scale:
            self.output_scale = nn.Parameter(torch.tensor(float(output_scale)))
        else:
            self.register_buffer(
                "output_scale",
                torch.tensor(float(output_scale) if use_tanh_scale else 1.0),
                persistent=False,
            )

        if policy_mode == "mlp":
            self._build_standard_mlp(dropout_rate)
        elif policy_mode == "reupload_twin":
            self._build_reupload_twin(dropout_rate)
        else:
            raise ValueError(
                f"Unknown policy_mode '{policy_mode}'. Expected 'mlp' or 'reupload_twin'."
            )

    def _build_standard_mlp(self, dropout_rate):
        layers = []
        if self.n_layers == 1:
            layers.append(nn.Linear(self.in_features, self.n_actions))
        else:
            layers.append(nn.Linear(self.in_features, self.hidden_dim))
            layers.append(nn.LeakyReLU(0.2))
            if dropout_rate > 0:
                layers.append(nn.Dropout(dropout_rate))
            for _ in range(self.n_layers - 2):
                layers.append(nn.Linear(self.hidden_dim, self.hidden_dim))
                layers.append(nn.LeakyReLU(0.2))
                if dropout_rate > 0:
                    layers.append(nn.Dropout(dropout_rate))
            layers.append(nn.Linear(self.hidden_dim, self.n_actions))
        self.net = nn.Sequential(*layers)

    def _build_reupload_twin(self, dropout_rate):
        # Mirror DataReuploadingPQC adapters + classical residual latent mixing
        adapter_blocks = []
        mix_blocks = []
        for _ in range(self.n_layers):
            block = [
                nn.Linear(self.in_features, 32),
                nn.LeakyReLU(0.2),
            ]
            if dropout_rate > 0:
                block.append(nn.Dropout(dropout_rate))
            block.extend([
                nn.Linear(32, self.n_actions),
                nn.Tanh(),
            ])
            adapter_blocks.append(nn.Sequential(*block))
            mix_blocks.append(nn.Linear(self.n_actions, self.n_actions))
        self.input_adapters = nn.ModuleList(adapter_blocks)
        self.mix_layers = nn.ModuleList(mix_blocks)

    def forward(self, state_features):
        """
        Args:
            state_features: Tensor of shape (Batch, in_features)
        Returns:
            logits: Action logits (Batch, n_actions)
            readout: Bounded readout in [-1, 1] (Batch, n_actions)
        """
        if self.policy_mode == "mlp":
            raw = self.net(state_features)
            readout = torch.tanh(raw)
            logits = self.output_scale * readout if self.use_tanh_scale else raw
            return logits, readout

        # reupload_twin: iterative state re-injection + classical 4-channel mixing
        state = state_features.new_zeros(state_features.size(0), self.n_actions)
        for adapter, mix in zip(self.input_adapters, self.mix_layers):
            encoded = adapter(state_features)
            state = torch.tanh(mix(state) + encoded)
        logits = self.output_scale * state if self.use_tanh_scale else state
        return logits, state


class ClassicalAtomPolicy(nn.Module):
    """
    Classical MLP Atom Policy: selects heavy atom type (C, N, O, F) from graph embedding.
    Mirrors `molgan_vqp.policy_qc.AtomPolicy`.
    """

    def __init__(
        self,
        in_features=64,
        n_layers=3,
        hidden_dim=64,
        output_scale=3.0,
        learnable_scale=True,
        policy_mode="mlp",
        use_tanh_scale=True,
        dropout_rate=0.0,
    ):
        super(ClassicalAtomPolicy, self).__init__()
        self.mlp = ClassicalPolicyMLP(
            in_features=in_features,
            n_actions=4,
            n_layers=n_layers,
            hidden_dim=hidden_dim,
            output_scale=output_scale,
            learnable_scale=learnable_scale,
            policy_mode=policy_mode,
            use_tanh_scale=use_tanh_scale,
            dropout_rate=dropout_rate,
        )

    def forward(self, graph_emb):
        return self.mlp(graph_emb)


class ClassicalEdgePolicy(nn.Module):
    """
    Classical MLP Edge/Bond Policy: selects Kekule bond type (None, Single, Double, Triple)
    from concatenated node-pair + graph embedding [h_u, h_v, h_G].
    Mirrors `molgan_vqp.policy_qc.EdgePolicy`.
    """

    def __init__(
        self,
        in_features=192,
        n_layers=3,
        hidden_dim=64,
        output_scale=3.0,
        learnable_scale=True,
        policy_mode="mlp",
        use_tanh_scale=True,
        dropout_rate=0.0,
    ):
        super(ClassicalEdgePolicy, self).__init__()
        self.mlp = ClassicalPolicyMLP(
            in_features=in_features,
            n_actions=4,
            n_layers=n_layers,
            hidden_dim=hidden_dim,
            output_scale=output_scale,
            learnable_scale=learnable_scale,
            policy_mode=policy_mode,
            use_tanh_scale=use_tanh_scale,
            dropout_rate=dropout_rate,
        )

    def forward(self, pair_feat):
        return self.mlp(pair_feat)
