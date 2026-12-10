# MolGAN-MLP: Classical MLP Baseline for Quantum vs Classical Policy Comparison

`molgan_mlp/` provides a pure PyTorch classical MLP counterpart to `molgan_vqp/` (Jerbi Softmax-PQC), keeping every other component identical—the R-GCN subgraph encoder (`[128, 64]`), Value Critic, WGAN Discriminator, PPO training loop, chemical valence/connectivity/atom filters, Scaffold Memory, and composite reward calculator—so that the **AtomPolicy** and **EdgePolicy** are the sole experimental variable changed.

## Classical Policy Heads (`policy_mlp.py`)

Both `ClassicalAtomPolicy` (`in_features=64 -> 4 actions: C, N, O, F`) and `ClassicalEdgePolicy` (`in_features=192 -> 4 actions: None, Single, Double, Triple`) mirror the `(logits, readout)` interface of `molgan_vqp.policy_qc`:

1. **`--policy_mode mlp` (default)**: Standard feedforward MLP with `n_layers` stages (`Linear -> LeakyReLU(0.2) -> ... -> Linear -> tanh * output_scale`), defaulting to `n_layers=3, hidden_dim=64`.
2. **`--policy_mode reupload_twin`**: Exact structural classical twin of `DataReuploadingPQC`, keeping the identical `n_layers` input-adapter blocks (`Linear(in, 32) -> LeakyReLU(0.2) -> Linear(32, 4) -> Tanh`) and replacing each quantum `[CNOT ring + Rot]` layer with a classical `Linear(4, 4)` residual mixing stage.

Pass `--no_tanh_scale` in either mode to emit unbounded raw linear logits instead of `output_scale * tanh(...)`.

## Example Usage (Apples-to-Apples vs `molgan_vqp`)

```bash
PYTHONPATH=. /home/cse-sdpl/miniconda3/envs/molgan-torch/bin/python -u molgan_mlp/main_mlp.py \
    --dataset_path data/qm9_5k_kekulized.sparsedataset \
    --save_dir Results/molgan_classical_mlp \
    --prop_metric sas \
    --epochs 200 \
    --batch_size 16 \
    --ppo_epochs 4 \
    --device cuda
```
