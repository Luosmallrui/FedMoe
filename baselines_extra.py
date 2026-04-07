"""
==========================================================================
Three Additional Baselines for FedAM-LoRA Paper
==========================================================================

Usage:
  1. Copy the classes/functions below into your real_data_validate.py
  2. Copy the main loop sections into your main() function
  3. Update the summary section to include the new methods

Or run this file standalone (it imports from real_data_validate.py):
  python baselines_extra.py --num_rounds 40 --samples_per_client 500

Baselines implemented:
  - FedProx + LoRA:  FedAvg + proximal term (mu/2)*||w - w_global||^2
  - FFA-LoRA:        Freeze A, only train B (fixes aggregation bias)
  - Local-only:      Each client trains independently, no federation
==========================================================================
"""

import argparse
import os
import copy
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from datetime import datetime

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# Import everything from your main file
from real_data_validate import (
    setup_datasets, tokenize_data,
    LoRALayer, SingleLoRAClassifier,
    evaluate_model, naive_fedavg_real,
)


# ============================================================
# Baseline 1: FedProx + LoRA
# ============================================================
# FedProx adds a proximal term to the local loss:
#   L_total = L_task + (mu/2) * ||w_local - w_global||^2
# This penalizes local updates that deviate too far from the
# global model, reducing client drift under Non-IID.
# Paper: Li et al., "Federated Optimization in Heterogeneous
#        Networks", MLSys 2020.
# ============================================================

def train_fedprox(model, data, lr, epochs, device, global_params, mu=0.01, batch_size=32):
    """
    FedProx local training: standard task loss + proximal regularization.

    The ONLY difference from FedAvg is the proximal term.
    global_params: list of (name, param) from the global model before local training.
    mu: proximal coefficient. Typical values: 0.001 - 0.1
    """
    model.train()
    model.to(device)

    input_ids = data['input_ids'].to(device)
    attn_mask = data['attention_mask'].to(device)
    labels = data['labels'].to(device)
    num_labels = data['num_labels']

    params = model.get_trainable_params()
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    n = input_ids.size(0)

    for epoch in range(epochs):
        perm = torch.randperm(n, device=device)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            idx = perm[start:end]

            optimizer.zero_grad()
            logits = model(input_ids[idx], attn_mask[idx], num_labels=num_labels)
            loss_task = criterion(logits, labels[idx])

            # --- FedProx proximal term ---
            loss_prox = torch.tensor(0.0, device=device)
            for (name, local_p), (_, global_p) in zip(
                    model.named_parameters(), global_params
            ):
                if local_p.requires_grad:
                    loss_prox += ((local_p - global_p.to(device)) ** 2).sum()
            loss = loss_task + (mu / 2.0) * loss_prox

            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()


# ============================================================
# Baseline 2: FFA-LoRA
# ============================================================
# FFA-LoRA (Freeze-A LoRA) fixes the LoRA A matrix after
# initialization and only trains B. This eliminates the
# "aggregation bias" caused by averaging products BA:
#   avg(B_k * A_k) ≠ avg(B_k) * avg(A_k)
# By freezing A (shared across all clients), we get:
#   avg(B_k) * A = avg(B_k * A)
# which makes FedAvg aggregation exact.
# Paper: Sun et al., "Improving LoRA in Privacy-preserving
#        Federated Learning", ICLR 2024.
# ============================================================

class FFALoRAClassifier(nn.Module):
    """FFA-LoRA: Frozen RoBERTa + LoRA with A frozen, only B trained."""

    def __init__(self, base_model, rank=16, max_num_labels=3):
        super().__init__()
        self.base = base_model
        self.base.requires_grad_(False)

        self.lora_layers = nn.ModuleList()
        for layer in self.base.encoder.layer:
            q_lora = LoRALayer(
                layer.attention.self.query.in_features,
                layer.attention.self.query.out_features, rank
            )
            v_lora = LoRALayer(
                layer.attention.self.value.in_features,
                layer.attention.self.value.out_features, rank
            )

            # KEY DIFFERENCE: Freeze A matrices
            q_lora.A.weight.requires_grad_(False)
            v_lora.A.weight.requires_grad_(False)

            self.lora_layers.extend([q_lora, v_lora])

            layer.attention.self._orig_query = layer.attention.self.query
            layer.attention.self._orig_value = layer.attention.self.value
            layer.attention.self._q_lora = q_lora
            layer.attention.self._v_lora = v_lora

        self.classifier = nn.Linear(base_model.config.hidden_size, max_num_labels)
        self._patch_attention()

    def _patch_attention(self):
        for layer in self.base.encoder.layer:
            attn = layer.attention.self
            orig_q = attn._orig_query
            orig_v = attn._orig_value
            q_lora = attn._q_lora
            v_lora = attn._v_lora

            class LoRALinear(nn.Module):
                def __init__(self, orig, lora):
                    super().__init__()
                    self.orig = orig
                    self.lora = lora
                    self.orig.requires_grad_(False)
                    self.in_features = orig.in_features
                    self.out_features = orig.out_features

                def forward(self, x):
                    return self.orig(x) + self.lora(x)

            attn.query = LoRALinear(orig_q, q_lora)
            attn.value = LoRALinear(orig_v, v_lora)

    def forward(self, input_ids, attention_mask, num_labels=None):
        outputs = self.base(input_ids=input_ids, attention_mask=attention_mask)
        pooled = outputs.last_hidden_state[:, 0]
        logits = self.classifier(pooled)
        if num_labels is not None and num_labels < logits.size(-1):
            logits = logits[:, :num_labels]
        return logits

    def get_trainable_params(self):
        # Only B matrices + classifier (A is frozen)
        params = []
        for lora in self.lora_layers:
            params.extend(lora.B.parameters())  # Only B, not A
        params.extend(self.classifier.parameters())
        return params


def train_ffa_lora(model, data, lr, epochs, device, batch_size=32):
    """Standard training — A is already frozen via requires_grad_(False)."""
    model.train()
    model.to(device)
    input_ids = data['input_ids'].to(device)
    attn_mask = data['attention_mask'].to(device)
    labels = data['labels'].to(device)
    num_labels = data['num_labels']

    params = model.get_trainable_params()
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    n = input_ids.size(0)

    for epoch in range(epochs):
        perm = torch.randperm(n, device=device)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            idx = perm[start:end]
            optimizer.zero_grad()
            logits = model(input_ids[idx], attn_mask[idx], num_labels=num_labels)
            loss = criterion(logits, labels[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()


def fedavg_ffa_lora(global_model, client_models, device):
    """FedAvg for FFA-LoRA: average B matrices + classifier (A is shared & frozen)."""
    n = len(client_models)

    # Average only B weights (A is frozen and identical across clients)
    all_lora = [m.lora_layers.state_dict() for m in client_models]
    avg_lora = {}
    for k in all_lora[0]:
        # Only average B parameters, keep A as-is
        if '.A.' in k:
            avg_lora[k] = all_lora[0][k].to(device)  # A is same everywhere
        else:
            avg_lora[k] = sum(s[k].to(device) for s in all_lora) / n
    global_model.lora_layers.load_state_dict(avg_lora)

    # Average classifier
    cls_states = [m.classifier.state_dict() for m in client_models]
    avg_cls = {}
    for k in cls_states[0]:
        avg_cls[k] = sum(s[k].to(device) for s in cls_states) / n
    global_model.classifier.load_state_dict(avg_cls)


# ============================================================
# Baseline 3: Local-only (no federation)
# ============================================================
# Each client trains independently. No aggregation.
# This is the personalization upper bound — shows the best
# each client can do with only its own data.
# If federated methods can't beat this, federation has no value.
# ============================================================

def run_local_only(base_model, tokenized_data, client_test_data, lr, epochs,
                   num_rounds, device, rank, max_labels, batch_size):
    """Train each client independently for num_rounds * epochs total.
    Evaluate on held-out test data, NOT training data."""
    print("\n" + "=" * 60)
    print(">>> [UPPER BOUND] Local-only (no federation)")
    print("=" * 60)

    local_accs = {}
    total_epochs = num_rounds * epochs

    for k in range(8):
        model = SingleLoRAClassifier(
            copy.deepcopy(base_model), rank=rank, max_num_labels=max_labels
        ).to(device)

        # Train on client's LOCAL training data
        model.train()
        input_ids = tokenized_data[k]['input_ids'].to(device)
        attn_mask = tokenized_data[k]['attention_mask'].to(device)
        labels = tokenized_data[k]['labels'].to(device)
        num_labels = tokenized_data[k]['num_labels']

        params = model.get_trainable_params()
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()
        n = input_ids.size(0)

        for ep in range(total_epochs):
            perm = torch.randperm(n, device=device)
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                idx = perm[start:end]
                optimizer.zero_grad()
                logits = model(input_ids[idx], attn_mask[idx], num_labels=num_labels)
                loss = criterion(logits, labels[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()

        # Evaluate on TEST data (not train!)
        acc = evaluate_model(model, client_test_data[k], device, is_moe=False)
        local_accs[k] = acc
        task_name = tokenized_data[k].get('task_name', f'domain_{k}')
        print(f"  Client {k} ({task_name}): {acc:.4f}")

        del model
        torch.cuda.empty_cache()

    avg_acc = np.mean(list(local_accs.values()))
    worst_acc = min(local_accs.values())
    print(f"  Average: {avg_acc:.4f} | Worst: {worst_acc:.4f}")

    return local_accs


# ============================================================
# Main: Run all three baselines
# ============================================================

def main(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    print(f"Config: {vars(args)}")

    # Load data (now returns test_data too)
    print("\n=== Loading datasets ===")
    client_data_raw, client_domains, tasks, test_data_raw = setup_datasets(
        args.samples_per_client, args.seed
    )

    print("\n=== Loading RoBERTa ===")
    from transformers import RobertaTokenizer, RobertaModel
    tokenizer = RobertaTokenizer.from_pretrained('roberta-base')
    print("Tokenizing data...")
    tokenized_data = tokenize_data(client_data_raw, tokenizer, args.max_length)

    # Tokenize test data
    tokenized_test = tokenize_data(test_data_raw, tokenizer, args.max_length)
    client_test_data = {}
    for client_id in range(8):
        domain_id = client_domains[client_id]
        client_test_data[client_id] = tokenized_test[domain_id]

    max_labels = max(t['num_labels'] for t in tasks.values())

    base = RobertaModel.from_pretrained('roberta-base')
    results = {}

    # ==========================================
    # Baseline 1: FedProx + LoRA
    # ==========================================
    print("\n" + "=" * 60)
    print(">>> [BASELINE] FedProx + LoRA (mu={})".format(args.mu))
    print("=" * 60)

    global_prox = SingleLoRAClassifier(
        copy.deepcopy(base), rank=args.rank * 2, max_num_labels=max_labels
    ).to(device)

    results['fedprox'] = []
    for t in range(args.num_rounds):
        # Save global params BEFORE local training (for proximal term)
        global_params = [(n, p.detach().clone())
                         for n, p in global_prox.named_parameters()]

        client_models = []
        for k in range(8):
            local = copy.deepcopy(global_prox)
            train_fedprox(
                local, tokenized_data[k], args.lr, args.local_epochs,
                device, global_params, mu=args.mu, batch_size=args.batch_size
            )
            client_models.append(local)

        # Standard FedAvg aggregation (FedProx only changes the LOCAL loss)
        naive_fedavg_real(global_prox, client_models, device, is_moe=False)

        accs = {}
        for k in range(8):
            accs[k] = evaluate_model(global_prox, client_test_data[k], device, is_moe=False)

        global_acc = np.mean(list(accs.values()))
        worst = min(accs.values())
        results['fedprox'].append({'global': global_acc, 'per_client': accs})

        if t % 5 == 0 or t == args.num_rounds - 1:
            print(f"  R{t:3d} | Global: {global_acc:.4f} | Worst: {worst:.4f}")

        del client_models
        torch.cuda.empty_cache()

    # ==========================================
    # Baseline 2: FFA-LoRA
    # ==========================================
    print("\n" + "=" * 60)
    print(">>> [BASELINE] FFA-LoRA (freeze A, train B only)")
    print("=" * 60)

    global_ffa = FFALoRAClassifier(
        copy.deepcopy(base), rank=args.rank * 2, max_num_labels=max_labels
    ).to(device)

    # Verify A is frozen
    n_trainable = sum(p.numel() for p in global_ffa.get_trainable_params())
    n_total_lora = sum(p.numel() for p in global_ffa.lora_layers.parameters())
    print(f"  Trainable params: {n_trainable:,} (LoRA B + classifier)")
    print(
        f"  Frozen LoRA A params: {n_total_lora - n_trainable + sum(p.numel() for p in global_ffa.classifier.parameters()):,}")

    results['ffa_lora'] = []
    for t in range(args.num_rounds):
        client_models = []
        for k in range(8):
            local = copy.deepcopy(global_ffa)
            train_ffa_lora(local, tokenized_data[k], args.lr, args.local_epochs,
                           device, batch_size=args.batch_size)
            client_models.append(local)

        fedavg_ffa_lora(global_ffa, client_models, device)

        accs = {}
        for k in range(8):
            accs[k] = evaluate_model(global_ffa, client_test_data[k], device, is_moe=False)

        global_acc = np.mean(list(accs.values()))
        worst = min(accs.values())
        results['ffa_lora'].append({'global': global_acc, 'per_client': accs})

        if t % 5 == 0 or t == args.num_rounds - 1:
            print(f"  R{t:3d} | Global: {global_acc:.4f} | Worst: {worst:.4f}")

        del client_models
        torch.cuda.empty_cache()

    # ==========================================
    # Baseline 3: Local-only (evaluate on TEST data)
    # ==========================================
    local_accs = run_local_only(
        base, tokenized_data, client_test_data, args.lr, args.local_epochs,
        args.num_rounds, device, args.rank * 2, max_labels, args.batch_size
    )
    results['local_only'] = local_accs

    # ==========================================
    # Summary
    # ==========================================
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY (New Baselines)")
    print("=" * 60)

    for name, key in [("FedProx + LoRA", "fedprox"),
                      ("FFA-LoRA", "ffa_lora")]:
        best = max(r['global'] for r in results[key])
        final = results[key][-1]['global']
        worst_final = min(results[key][-1]['per_client'].values())
        print(f"  {name:<30} Best: {best:.4f}  Final: {final:.4f}  Worst: {worst_final:.4f}")

    avg_local = np.mean(list(results['local_only'].values()))
    worst_local = min(results['local_only'].values())
    print(f"  {'Local-only':<30} Avg: {avg_local:.4f}  Worst: {worst_local:.4f}")

    # Save
    os.makedirs('results', exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    path = f'results/baselines_extra_{ts}.json'
    with open(path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nSaved to {path}")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--num_rounds', type=int, default=40)
    p.add_argument('--local_epochs', type=int, default=3)
    p.add_argument('--samples_per_client', type=int, default=500)
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--rank', type=int, default=8)
    p.add_argument('--max_length', type=int, default=128)
    p.add_argument('--mu', type=float, default=0.01,
                   help='FedProx proximal coefficient')
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    main(args)