import logging
import os
import time
import torch

from molgan_vqp.solver_ import Solver_VQP
from molgan_mlp.models_mlp import ActorMLP_RGCN


class _SuppressSoftmaxPQCLogFilter(logging.Filter):
    """Filters out the temporary VQP Actor init message when building Solver_MLP."""

    def filter(self, record):
        return "Softmax-PQC Actor" not in record.getMessage()


class Solver_MLP(Solver_VQP):
    """
    Classical MLP Baseline Solver mirroring `Solver_VQP`.

    Preserves the identical QM9 data loader, CompositeRewardCalculator, CriticRGCN,
    DiscriminatorRGCN, PPO training loop, chemical valence/connectivity/atom filters,
    Scaffold Memory, checkpoint format, and CSV logging while swapping the Actor's
    quantum Softmax-PQC heads for Classical MLP policy heads (`ActorMLP_RGCN`).
    """

    def __init__(
        self,
        dataset_path,
        save_dir,
        batch_size=16,
        epochs=200,
        ppo_epochs=4,
        clip_eps=0.2,
        entropy_coef=0.1,
        temperature=1.2,
        alpha=0.3,
        beta=0.2,
        gamma=0.2,
        delta=0.2,
        prop_metric="sas",
        scaffold_bucket_size=25,
        scaffold_minscore=0.3,
        scaffold_reset_epochs=3,
        lr_actor=1e-4,
        lr_critic=1e-3,
        lr_disc=1e-4,
        n_layers_atom=3,
        n_layers_edge=3,
        hidden_dim_policy=64,
        dropout_policy=0.0,
        output_scale=3.0,
        policy_mode="mlp",
        use_tanh_scale=True,
        use_valence_mask=True,
        use_filter=True,
        use_scaffold_memory=True,
        use_tanimoto=True,
        use_all_prop_factor=True,
        all_prop_mode="geom_mean",
        use_c_factor=True,
        enforce_connectivity=True,
        use_atom_filters=True,
        min_atoms=4,
        max_atoms=9,
        num_edge_types=4,
        reference_smiles=None,
        resume_checkpoint=None,
        start_epoch=None,
        device="cuda",
    ):
        self.hidden_dim_policy = hidden_dim_policy
        self.dropout_policy = dropout_policy
        self.policy_mode = policy_mode
        self.use_tanh_scale = use_tanh_scale

        # Pre-register filter before super().__init__ calls _setup_logging() so train.log
        # never records the temporary parent ActorRGCN init banner.
        logger_name = f"MolGAN_MLP_{id(self)}"
        suppress_filter = _SuppressSoftmaxPQCLogFilter()
        pre_logger = logging.getLogger(logger_name)
        pre_logger.addFilter(suppress_filter)

        try:
            super().__init__(
                dataset_path=dataset_path,
                save_dir=save_dir,
                batch_size=batch_size,
                epochs=epochs,
                ppo_epochs=ppo_epochs,
                clip_eps=clip_eps,
                entropy_coef=entropy_coef,
                temperature=temperature,
                alpha=alpha,
                beta=beta,
                gamma=gamma,
                delta=delta,
                prop_metric=prop_metric,
                scaffold_bucket_size=scaffold_bucket_size,
                scaffold_minscore=scaffold_minscore,
                scaffold_reset_epochs=scaffold_reset_epochs,
                lr_actor=lr_actor,
                lr_critic=lr_critic,
                lr_disc=lr_disc,
                n_layers_atom=n_layers_atom,
                n_layers_edge=n_layers_edge,
                output_scale=output_scale,
                use_valence_mask=use_valence_mask,
                use_filter=use_filter,
                use_scaffold_memory=use_scaffold_memory,
                use_tanimoto=use_tanimoto,
                use_all_prop_factor=use_all_prop_factor,
                all_prop_mode=all_prop_mode,
                use_c_factor=use_c_factor,
                enforce_connectivity=enforce_connectivity,
                use_atom_filters=use_atom_filters,
                min_atoms=min_atoms,
                max_atoms=max_atoms,
                num_edge_types=num_edge_types,
                reference_smiles=reference_smiles,
                resume_checkpoint=None,
                start_epoch=start_epoch,
                device=device,
            )
        finally:
            pre_logger.removeFilter(suppress_filter)

        self.resume_checkpoint = resume_checkpoint

        # Swap in Classical MLP Actor and rebind Adam optimizer to its parameters
        self.actor = ActorMLP_RGCN(
            max_atoms=self.max_atoms,
            min_atoms=self.min_atoms,
            num_atom_types=4,
            num_edge_types=self.num_edge_types,
            dropout_rate=self.dropout_policy,
            n_layers_atom=self.n_layers_atom,
            n_layers_edge=self.n_layers_edge,
            hidden_dim_policy=self.hidden_dim_policy,
            output_scale=self.output_scale,
            policy_mode=self.policy_mode,
            use_tanh_scale=self.use_tanh_scale,
            use_valence_mask=self.use_valence_mask,
            enforce_connectivity=self.enforce_connectivity,
            use_atom_filters=self.use_atom_filters,
        ).to(self.device)
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=self.lr_actor)

        enc_params = sum(p.numel() for p in self.actor.encoder.parameters())
        atom_params = sum(p.numel() for p in self.actor.atom_policy.parameters())
        edge_params = sum(p.numel() for p in self.actor.edge_policy.parameters())
        total_params = sum(p.numel() for p in self.actor.parameters())
        self.logger.info(
            f"Initialized Classical MLP Actor (mode={self.policy_mode}, "
            f"atom_layers={self.n_layers_atom}, edge_layers={self.n_layers_edge}, "
            f"hidden_dim={self.hidden_dim_policy}, tanh_scale={self.use_tanh_scale}): "
            f"Encoder={enc_params:,}, AtomMLP={atom_params:,}, EdgeMLP={edge_params:,}, "
            f"TotalActor={total_params:,}"
        )

        if self.resume_checkpoint:
            self._load_checkpoint_for_resume(self.resume_checkpoint, start_epoch)

    def _setup_logging(self):
        self.logger = logging.getLogger(f"MolGAN_MLP_{id(self)}")
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False
        if not self.logger.handlers:
            fh = logging.FileHandler(os.path.join(self.log_dir, "train.log"))
            fh.setFormatter(
                logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
            )
            self.logger.addHandler(fh)

            ch = logging.StreamHandler()
            ch.setFormatter(
                logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
            )
            self.logger.addHandler(ch)

    def train(self):
        if self.start_epoch > self.epochs:
            self.logger.warning(
                f"start_epoch ({self.start_epoch}) > epochs ({self.epochs}); nothing to train."
            )
            return
        if self.start_epoch > 1:
            self.logger.info(
                f"Resuming Classical MLP Training from Epoch {self.start_epoch} to {self.epochs} "
                f"(scaffold_reset_epochs={self.scaffold_reset_epochs})..."
            )
        else:
            self.logger.info(
                f"Starting Classical MLP Training ({self.policy_mode}) for {self.epochs} epochs..."
            )
        start_all = time.time()
        for epoch in range(self.start_epoch, self.epochs + 1):
            self.train_epoch(epoch)
        total_time = (time.time() - start_all) / 60.0
        self.logger.info(f"Classical MLP Training completed in {total_time:.2f} minutes.")
