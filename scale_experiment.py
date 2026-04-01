"""
==========================================================================
Scaling Experiment: 16 / 32 clients
==========================================================================
Tests whether FedAM-LoRA's advantage grows with more clients.

Key hypothesis: With more clients, FedAvg interference worsens because
more conflicting updates are averaged. Expert-wise aggregation should
benefit more because each expert's implicit cluster becomes more
domain-coherent.

Usage:
  # 16 clients (4 per domain, 300 samples each)
  python scale_experiment.py --clients_per_domain 4 --samples_per_client 300 --num_rounds 40

  # 32 clients (8 per domain, 200 samples each)
  python scale_experiment.py --clients_per_domain 8 --samples_per_client 200 --num_rounds 40

  # Original 8 clients (for reference)
  python scale_experiment.py --clients_per_domain 2 --samples_per_client 500 --num_rounds 40
==========================================================================
"""

import argparse
import os
import sys
import copy
import json
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from datetime import datetime

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# ============================================================
# Data loading: flexible number of clients per domain
# ============================================================

TASKS = {
    0: {'name': 'sst2', 'dataset': 'glue', 'config': 'sst2',
        'text_key': 'sentence', 'text_key2': None, 'num_labels': 2,
        'val_split': 'validation'},
    1: {'name': 'mnli', 'dataset': 'glue', 'config': 'mnli',
        'text_key': 'premise', 'text_key2': 'hypothesis', 'num_labels': 3,
        'val_split': 'validation_matched'},
    2: {'name': 'qqp', 'dataset': 'glue', 'config': 'qqp',
        'text_key': 'question1', 'text_key2': 'question2', 'num_labels': 2,
        'val_split': 'validation'},
    3: {'name': 'qnli', 'dataset': 'glue', 'config': 'qnli',
        'text_key': 'question', 'text_key2': 'sentence', 'num_labels': 2,
        'val_split': 'validation'},
}


def setup_datasets_scaled(clients_per_domain=2, samples_per_client=500, seed=42):
    """
    Load 4 GLUE tasks, each distributed to `clients_per_domain` clients.
    Total clients = 4 * clients_per_domain.
    """
    from datasets import load_dataset
    rng = np.random.RandomState(seed)

    num_domains = len(TASKS)
    total_clients = num_domains * clients_per_domain

    client_data = {}
    client_domains = {}
    test_data = {}

    client_id = 0
    for domain_id, task_info in TASKS.items():
        print(f"Loading {task_info['name']}...")
        ds_train = load_dataset(task_info['dataset'], task_info['config'], split='train')
        ds_val = load_dataset(task_info['dataset'], task_info['config'],
                              split=task_info['val_split'])

        indices = rng.permutation(len(ds_train))
        needed = clients_per_domain * samples_per_client
        if needed > len(ds_train):
            print(f"  WARNING: need {needed} but only {len(ds_train)} available for {task_info['name']}")

        for i in range(clients_per_domain):
            start = i * samples_per_client
            end = start + samples_per_client
            selected = indices[start:end].tolist()

            subset = ds_train.select(selected)
            client_data[client_id] = {
                'data': subset,
                'task': task_info,
                'domain': domain_id,
            }
            client_domains[client_id] = domain_id
            print(f"  Client {client_id}: {task_info['name']}, {len(subset)} samples")
            client_id += 1

        val_indices = rng.permutation(len(ds_val))[:min(500, len(ds_val))].tolist()
        test_data[domain_id] = {
            'data': ds_val.select(val_indices),
            'task': task_info,
            'domain': domain_id,
        }

    print(f"\nTotal: {total_clients} clients, {num_domains} domains, "
          f"{clients_per_domain} clients/domain, {samples_per_client} samples/client")

    return client_data, client_domains, test_data, total_clients


def tokenize_data(client_data, tokenizer, max_length=128):
    tokenized = {}
    for cid, info in client_data.items():
        task = info['task']
        data = info['data']
        texts = []
        for item in data:
            if task['text_key2']:
                text = item[task['text_key']] + ' [SEP] ' + item[task['text_key2']]
            else:
                text = item[task['text_key']]
            texts.append(text)
        labels = [item['label'] for item in data]
        encoded = tokenizer(texts, padding='max_length', truncation=True,
                            max_length=max_length, return_tensors='pt')
        tokenized[cid] = {
            'input_ids': encoded['input_ids'],
            'attention_mask': encoded['attention_mask'],
            'labels': torch.tensor(labels, dtype=torch.long),
            'domain': info['domain'],
            'task_name': task['name'],
            'num_labels': task['num_labels'],
        }
    return tokenized


# ============================================================
# Import model classes from your main file
# ============================================================
# We import what we can and define minimal versions for anything missing

from real_data_validate import (
    LoRALayer, MoELoRALayer, MoEClassifier, SingleLoRAClassifier,
    evaluate_model, train_one_round, expert_wise_aggregate_real,
    naive_fedavg_real, get_client_expert_usage,
)


# ============================================================
# FedProx training
# ============================================================

def train_fedprox(model, data, lr, epochs, device, global_params, mu=0.01,
                  batch_size=32, is_moe=False, lambda_lb=0.0):
    """FedProx: task loss + proximal term."""
    model.train()
    model.to(device)
    input_ids = data['input_ids'].to(device)
    attn_mask = data['attention_mask'].to(device)
    labels = data['labels'].to(device)
    num_labels = data['num_labels']

    params = model.get_trainable_params()
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler('cuda', enabled=(device == 'cuda'))
    use_amp = (device == 'cuda')
    n = input_ids.size(0)

    for epoch in range(epochs):
        perm = torch.randperm(n, device=device)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            idx = perm[start:end]
            optimizer.zero_grad()
            with torch.amp.autocast('cuda', enabled=use_amp):
                logits = model(input_ids[idx], attn_mask[idx], num_labels=num_labels)
                loss = criterion(logits, labels[idx])

                # Proximal term — computed in fp32 to avoid precision issues
            loss_prox = torch.tensor(0.0, device=device)
            for (_, lp), (_, gp) in zip(model.named_parameters(), global_params):
                if lp.requires_grad:
                    loss_prox += ((lp.float() - gp.float().to(device)) ** 2).sum()
            loss = loss + (mu / 2.0) * loss_prox

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optimizer)
            scaler.update()


# ============================================================
# Main experiment
# ============================================================

def run_method(name, model_factory, train_fn, aggregate_fn,
               tokenized_data, client_test_data, num_clients, args, device):
    """Generic runner for any federated method."""
    print(f"\n{'=' * 60}")
    print(f">>> {name}")
    print(f"{'=' * 60}")

    model = model_factory()
    results = []
    t0 = time.time()
    extra_state = {}  # For FedProx global params etc.

    for t in range(args.num_rounds):
        # Save global params for FedProx
        if 'fedprox' in name.lower():
            extra_state['global_params'] = [
                (n, p.detach().clone()) for n, p in model.named_parameters()
            ]

        client_models = []
        for k in range(num_clients):
            local = copy.deepcopy(model)
            train_fn(local, tokenized_data[k], extra_state)
            client_models.append(local)

        aggregate_fn(model, client_models, tokenized_data, device)

        # Evaluate
        accs = {}
        for k in range(num_clients):
            accs[k] = evaluate_model(model, client_test_data[k], device,
                                     is_moe=isinstance(model, MoEClassifier))

        global_acc = np.mean(list(accs.values()))
        worst = min(accs.values())

        # Per-domain accuracy
        domain_accs = {}
        for k, acc in accs.items():
            d = tokenized_data[k]['domain']
            if d not in domain_accs:
                domain_accs[d] = []
            domain_accs[d].append(acc)
        domain_avg = {d: np.mean(v) for d, v in domain_accs.items()}

        results.append({'global': global_acc, 'worst': worst,
                        'per_client': accs, 'per_domain': domain_avg})

        if t % 5 == 0 or t == args.num_rounds - 1:
            domain_str = ' | '.join(f'd{d}:{v:.3f}' for d, v in sorted(domain_avg.items()))
            print(f"  R{t:3d} | Avg: {global_acc:.4f} | Worst: {worst:.4f} | {domain_str}")

        del client_models
        torch.cuda.empty_cache()

    elapsed = time.time() - t0
    best = max(r['global'] for r in results)
    final = results[-1]['global']
    worst_final = results[-1]['worst']
    print(f"  [{name}] Best: {best:.4f} | Final: {final:.4f} | Worst: {worst_final:.4f} | Time: {elapsed:.0f}s")

    return results, best, final, worst_final


def main(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    total_clients = 4 * args.clients_per_domain
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")
    print(f"Experiment: {total_clients} clients ({args.clients_per_domain}/domain), "
          f"{args.samples_per_client} samples/client, {args.num_rounds} rounds")

    # Load data
    client_data_raw, client_domains, test_data_raw, num_clients = setup_datasets_scaled(
        args.clients_per_domain, args.samples_per_client, args.seed
    )

    # Tokenize
    from transformers import RobertaTokenizer, RobertaModel
    tokenizer = RobertaTokenizer.from_pretrained('roberta-base')
    tokenized_data = tokenize_data(client_data_raw, tokenizer, args.max_length)
    tokenized_test = tokenize_data(test_data_raw, tokenizer, args.max_length)

    # Map client -> test data
    client_test_data = {}
    for cid in range(num_clients):
        domain_id = client_domains[cid]
        client_test_data[cid] = tokenized_test[domain_id]

    max_labels = max(TASKS[d]['num_labels'] for d in TASKS)
    base = RobertaModel.from_pretrained('roberta-base')

    all_results = {}

    # ==========================================
    # Method 1: Ours (Expert-wise MoE)
    # ==========================================
    def make_moe():
        return MoEClassifier(
            copy.deepcopy(base), args.num_experts, args.rank, args.top_k, max_labels
        ).to(device)

    def train_ours(model, data, state):
        train_one_round(model, data, args.lr, args.local_epochs, device,
                        is_moe=True, batch_size=args.batch_size,
                        global_prototypes=None, lambda_align=0.0,
                        lambda_lb=args.lambda_lb)

    def agg_expertwise(model, client_models, tok_data, dev):
        expert_wise_aggregate_real(
            model, client_models,
            {k: tok_data[k] for k in range(num_clients)},
            args.num_experts, dev
        )

    r, *_ = run_method("Ours (Expert-wise MoE)", make_moe, train_ours,
                       agg_expertwise, tokenized_data, client_test_data,
                       num_clients, args, device)
    all_results['ours'] = r

    # ==========================================
    # Method 2: FedAvg + MoE
    # ==========================================
    def train_moe_std(model, data, state):
        train_one_round(model, data, args.lr, args.local_epochs, device,
                        is_moe=True, batch_size=args.batch_size,
                        global_prototypes=None, lambda_align=0.0,
                        lambda_lb=args.lambda_lb)

    def agg_fedavg_moe(model, client_models, tok_data, dev):
        naive_fedavg_real(model, client_models, dev, is_moe=True)

    r, *_ = run_method("FedAvg + MoE", make_moe, train_moe_std,
                       agg_fedavg_moe, tokenized_data, client_test_data,
                       num_clients, args, device)
    all_results['fedavg_moe'] = r

    # ==========================================
    # Method 3: FedAvg + Single LoRA
    # ==========================================
    def make_single():
        return SingleLoRAClassifier(
            copy.deepcopy(base), rank=args.rank * 2, max_num_labels=max_labels
        ).to(device)

    def train_single(model, data, state):
        train_one_round(model, data, args.lr, args.local_epochs, device,
                        is_moe=False, batch_size=args.batch_size)

    def agg_fedavg_single(model, client_models, tok_data, dev):
        naive_fedavg_real(model, client_models, dev, is_moe=False)

    r, *_ = run_method("FedAvg + LoRA", make_single, train_single,
                       agg_fedavg_single, tokenized_data, client_test_data,
                       num_clients, args, device)
    all_results['fedavg_lora'] = r

    # ==========================================
    # Method 4: FedProx + LoRA
    # ==========================================
    def make_prox():
        return SingleLoRAClassifier(
            copy.deepcopy(base), rank=args.rank * 2, max_num_labels=max_labels
        ).to(device)

    def train_prox(model, data, state):
        gp = state.get('global_params', [])
        train_fedprox(model, data, args.lr, args.local_epochs, device,
                      gp, mu=args.mu, batch_size=args.batch_size)

    # FedProx needs special handling for global_params
    print(f"\n{'=' * 60}")
    print(f">>> FedProx + LoRA (mu={args.mu})")
    print(f"{'=' * 60}")

    model_prox = make_prox()
    results_prox = []
    t0 = time.time()

    for t in range(args.num_rounds):
        global_params = [(n, p.detach().clone()) for n, p in model_prox.named_parameters()]

        client_models = []
        for k in range(num_clients):
            local = copy.deepcopy(model_prox)
            train_fedprox(local, tokenized_data[k], args.lr, args.local_epochs,
                          device, global_params, mu=args.mu, batch_size=args.batch_size)
            client_models.append(local)

        naive_fedavg_real(model_prox, client_models, device, is_moe=False)

        accs = {}
        for k in range(num_clients):
            accs[k] = evaluate_model(model_prox, client_test_data[k], device, is_moe=False)

        global_acc = np.mean(list(accs.values()))
        worst = min(accs.values())

        domain_accs = {}
        for k, acc in accs.items():
            d = tokenized_data[k]['domain']
            if d not in domain_accs:
                domain_accs[d] = []
            domain_accs[d].append(acc)
        domain_avg = {d: np.mean(v) for d, v in domain_accs.items()}

        results_prox.append({'global': global_acc, 'worst': worst,
                             'per_client': accs, 'per_domain': domain_avg})

        if t % 5 == 0 or t == args.num_rounds - 1:
            domain_str = ' | '.join(f'd{d}:{v:.3f}' for d, v in sorted(domain_avg.items()))
            print(f"  R{t:3d} | Avg: {global_acc:.4f} | Worst: {worst:.4f} | {domain_str}")

        del client_models
        torch.cuda.empty_cache()

    elapsed = time.time() - t0
    best_prox = max(r['global'] for r in results_prox)
    print(f"  [FedProx] Best: {best_prox:.4f} | Final: {results_prox[-1]['global']:.4f} | "
          f"Worst: {results_prox[-1]['worst']:.4f} | Time: {elapsed:.0f}s")
    all_results['fedprox'] = results_prox

    # ==========================================
    # Summary
    # ==========================================
    print(f"\n{'=' * 60}")
    print(f"SCALING RESULTS: {num_clients} clients ({args.clients_per_domain}/domain)")
    print(f"{'=' * 60}")

    for name, key in [("Ours (Expert-wise)", "ours"),
                      ("FedAvg+MoE", "fedavg_moe"),
                      ("FedAvg+LoRA", "fedavg_lora"),
                      ("FedProx+LoRA", "fedprox")]:
        r = all_results[key]
        best = max(x['global'] for x in r)
        final = r[-1]['global']
        worst = r[-1]['worst']
        print(f"  {name:<25} Best: {best:.4f}  Final: {final:.4f}  Worst: {worst:.4f}")

    ours_best = max(x['global'] for x in all_results['ours'])
    for name, key in [("FedAvg+MoE", "fedavg_moe"),
                      ("FedAvg+LoRA", "fedavg_lora"),
                      ("FedProx+LoRA", "fedprox")]:
        other_best = max(x['global'] for x in all_results[key])
        print(f"  Ours vs {name}: {(ours_best - other_best) * 100:+.2f}%")

    # Save
    os.makedirs('results', exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    meta = {'num_clients': num_clients, 'clients_per_domain': args.clients_per_domain,
            'samples_per_client': args.samples_per_client, 'num_rounds': args.num_rounds}
    save_data = {'meta': meta, 'results': all_results}
    path = f'results/scale_{num_clients}clients_{ts}.json'
    with open(path, 'w') as f:
        json.dump(save_data, f, indent=2, default=str)
    print(f"\nSaved to {path}")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--clients_per_domain', type=int, default=4,
                   help='Number of clients per domain (total = 4 * this)')
    p.add_argument('--samples_per_client', type=int, default=300)
    p.add_argument('--num_rounds', type=int, default=40)
    p.add_argument('--local_epochs', type=int, default=3)
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--num_experts', type=int, default=4)
    p.add_argument('--rank', type=int, default=8)
    p.add_argument('--top_k', type=int, default=2)
    p.add_argument('--max_length', type=int, default=128)
    p.add_argument('--lambda_lb', type=float, default=0.01)
    p.add_argument('--mu', type=float, default=0.01)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    main(args)
