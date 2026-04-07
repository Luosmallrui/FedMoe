"""
==========================================================================
FedAM-LoRA v2: Fixed Version
==========================================================================
Key fixes from diagnosis:
  1. Router is LOCAL (not averaged on server) — each client keeps its own
  2. Load balancing loss REMOVED — let experts naturally specialize
  3. Per-client router states persist across rounds

Run:
  python fix_v2.py --num_rounds 50 --samples_per_client 500 --num_experts 4

Compare Ours-v2 vs FedAvg+MoE vs FedAvg+LoRA vs FedProx
==========================================================================
"""

import argparse, os, copy, json, time, torch, torch.nn as nn
import torch.nn.functional as F
import numpy as np
from datetime import datetime
from collections import defaultdict

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# Import base classes from your main file
from real_data_validate import (
    LoRALayer, MoELoRALayer, MoEClassifier, SingleLoRAClassifier,
    evaluate_model, naive_fedavg_real, get_client_expert_usage,
    tokenize_data,
)


# ============================================================
# Data loading (with test split)
# ============================================================

def setup_datasets(samples_per_client=500, seed=42):
    from datasets import load_dataset
    rng = np.random.RandomState(seed)
    tasks = {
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
    client_data, client_domains, test_data = {}, {}, {}
    for did, tinfo in tasks.items():
        print(f"Loading {tinfo['name']}...")
        ds_train = load_dataset(tinfo['dataset'], tinfo['config'], split='train')
        ds_val = load_dataset(tinfo['dataset'], tinfo['config'], split=tinfo['val_split'])
        indices = rng.permutation(len(ds_train))
        for i, cid in enumerate([did, did + 4]):
            start, end = i * samples_per_client, (i + 1) * samples_per_client
            subset = ds_train.select(indices[start:end].tolist())
            client_data[cid] = {'data': subset, 'task': tinfo, 'domain': did}
            client_domains[cid] = did
            print(f"  Client {cid}: {tinfo['name']}, {len(subset)} samples")
        val_idx = rng.permutation(len(ds_val))[:min(500, len(ds_val))].tolist()
        test_data[did] = {'data': ds_val.select(val_idx), 'task': tinfo, 'domain': did}
        print(f"  {tinfo['name']} val: {len(test_data[did]['data'])} samples")
    return client_data, client_domains, tasks, test_data


# ============================================================
# Fixed training: NO load balancing loss
# ============================================================

def train_local(model, data, lr, epochs, device, batch_size=32):
    """Train MoE model locally. NO lb loss — let experts specialize freely."""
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
            # NO load balancing loss — this is the key fix
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()


# ============================================================
# Fixed aggregation: experts only, router stays LOCAL
# ============================================================

def aggregate_experts_only(global_model, client_models, client_data,
                           num_experts, device):
    """
    Aggregate ONLY expert parameters (weighted by activation).
    Router and classifier stay local — NOT averaged.

    This is the core fix: router develops client-specific preferences
    that persist across rounds.
    """
    n_clients = len(client_models)

    # Get expert usage per client
    client_expert_counts = []
    for k in range(n_clients):
        counts = get_client_expert_usage(
            client_models[k], client_data[k], device, num_experts
        )
        client_expert_counts.append(counts)

    # Expert-wise aggregation (same as before)
    all_expert_keys = client_models[0].get_expert_states().keys()
    avg_expert_states = {}

    for key in all_expert_keys:
        expert_idx = int(key.split('_expert_')[-1])
        states, weights = [], []
        for k in range(n_clients):
            usage = client_expert_counts[k][expert_idx].item()
            if usage > 0:
                states.append(client_models[k].get_expert_states()[key])
                weights.append(usage)

        if not states:
            avg_expert_states[key] = global_model.get_expert_states()[key]
            continue

        total_w = sum(weights)
        avg = {}
        for pn in states[0]:
            avg[pn] = sum((w / total_w) * s[pn].to(device) for w, s in zip(weights, states))
        avg_expert_states[key] = avg

    global_model.load_expert_states(avg_expert_states)

    # CLASSIFIER: still average globally (shared task head)
    cls_states = [m.classifier.state_dict() for m in client_models]
    avg_cls = {}
    for k in cls_states[0]:
        avg_cls[k] = sum(s[k].to(device) for s in cls_states) / n_clients
    global_model.classifier.load_state_dict(avg_cls)

    # ROUTER: NOT averaged — stays with each client
    # (handled in main loop by preserving per-client router states)

    return client_expert_counts


# ============================================================
# Main
# ============================================================

def main(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")
    print(f"Config: {vars(args)}")

    # Load data
    print("\n=== Loading datasets ===")
    client_data_raw, client_domains, tasks, test_data_raw = setup_datasets(
        args.samples_per_client, args.seed
    )

    from transformers import RobertaTokenizer, RobertaModel
    tokenizer = RobertaTokenizer.from_pretrained('roberta-base')
    print("Tokenizing...")
    tokenized_data = tokenize_data(client_data_raw, tokenizer, args.max_length)
    tokenized_test = tokenize_data(test_data_raw, tokenizer, args.max_length)

    client_test_data = {}
    for cid in range(8):
        client_test_data[cid] = tokenized_test[client_domains[cid]]

    max_labels = max(t['num_labels'] for t in tasks.values())
    base = RobertaModel.from_pretrained('roberta-base')
    results = {}

    # ==========================================
    # Method 1: OURS v2 — local router + expert-wise aggregation
    # ==========================================
    print("\n" + "=" * 60)
    print(">>> [OURS v2] Local Router + Expert-wise Aggregation")
    print("=" * 60)

    global_moe = MoEClassifier(
        copy.deepcopy(base), args.num_experts, args.rank, args.top_k, max_labels
    ).to(device)

    # KEY FIX: Per-client router states that persist across rounds
    # Initialize from global model
    per_client_router_states = {}
    for k in range(8):
        per_client_router_states[k] = copy.deepcopy(global_moe.get_router_states())

    results['ours_v2'] = []
    t0 = time.time()

    # for t in range(args.num_rounds):
    #     client_models = []
    #
    #     for k in range(8):
    #         local = copy.deepcopy(global_moe)
    #
    #         # RESTORE this client's local router state (not the global averaged one)
    #         local.load_router_states(per_client_router_states[k])
    #
    #         # Train with NO lb loss
    #         train_local(local, tokenized_data[k], args.lr, args.local_epochs,
    #                     device, batch_size=args.batch_size)
    #
    #         # SAVE this client's updated router state for next round
    #         per_client_router_states[k] = copy.deepcopy(local.get_router_states())
    #
    #         client_models.append(local)
    #
    #     # Aggregate ONLY experts + classifier (NOT router)
    #     cec = aggregate_experts_only(
    #         global_moe, client_models,
    #         {k: tokenized_data[k] for k in range(8)},
    #         args.num_experts, device
    #     )
    #
    #     # Evaluate — need to load each client's local router for eval
    #     accs = {}
    #     domain_accs = defaultdict(list)
    #     for k in range(8):
    #         eval_model = copy.deepcopy(global_moe)
    #         eval_model.load_router_states(per_client_router_states[k])
    #         accs[k] = evaluate_model(eval_model, client_test_data[k], device, is_moe=True)
    #         domain_accs[client_domains[k]].append(accs[k])
    #         del eval_model
    #
    #     global_acc = np.mean(list(accs.values()))
    #     worst = min(accs.values())
    #     results['ours_v2'].append({'global': global_acc, 'worst': worst, 'per_client': accs})
    #
    #     if t % 5 == 0 or t == args.num_rounds - 1:
    #         avg_usage = torch.stack(cec).float().mean(0).numpy().round(0)
    #         domain_str = ' | '.join(f"d{d}:{np.mean(v):.3f}" for d, v in sorted(domain_accs.items()))
    #         print(f"  R{t:3d} | Avg: {global_acc:.4f} | Worst: {worst:.4f} | "
    #               f"Usage: {avg_usage}")
    #         print(f"        {domain_str}")
    #
    #     del client_models
    #     torch.cuda.empty_cache()
    #
    # elapsed = time.time() - t0
    # best = max(r['global'] for r in results['ours_v2'])
    # final = results['ours_v2'][-1]['global']
    # worst_f = results['ours_v2'][-1]['worst']
    # print(f"  [OURS v2] Best: {best:.4f} | Final: {final:.4f} | Worst: {worst_f:.4f} | Time: {elapsed:.0f}s")
    #
    # # ==========================================
    # # Method 2: FedAvg + MoE (same MoE architecture, naive avg everything)
    # # ==========================================
    # print("\n" + "=" * 60)
    # print(">>> [BASELINE] FedAvg + MoE LoRA")
    # print("=" * 60)
    #
    # global_moe2 = MoEClassifier(
    #     copy.deepcopy(base), args.num_experts, args.rank, args.top_k, max_labels
    # ).to(device)
    #
    # results['fedavg_moe'] = []
    # t0 = time.time()
    # for t in range(args.num_rounds):
    #     client_models = []
    #     for k in range(8):
    #         local = copy.deepcopy(global_moe2)
    #         train_local(local, tokenized_data[k], args.lr, args.local_epochs,
    #                     device, batch_size=args.batch_size)
    #         client_models.append(local)
    #
    #     naive_fedavg_real(global_moe2, client_models, device, is_moe=True)
    #
    #     accs = {}
    #     domain_accs = defaultdict(list)
    #     for k in range(8):
    #         accs[k] = evaluate_model(global_moe2, client_test_data[k], device, is_moe=True)
    #         domain_accs[client_domains[k]].append(accs[k])
    #
    #     global_acc = np.mean(list(accs.values()))
    #     worst = min(accs.values())
    #     results['fedavg_moe'].append({'global': global_acc, 'worst': worst, 'per_client': accs})
    #
    #     if t % 5 == 0 or t == args.num_rounds - 1:
    #         domain_str = ' | '.join(f"d{d}:{np.mean(v):.3f}" for d, v in sorted(domain_accs.items()))
    #         print(f"  R{t:3d} | Avg: {global_acc:.4f} | Worst: {worst:.4f}")
    #         print(f"        {domain_str}")
    #
    #     del client_models
    #     torch.cuda.empty_cache()
    #
    # elapsed = time.time() - t0
    # best_moe = max(r['global'] for r in results['fedavg_moe'])
    # print(
    #     f"  [FedAvg+MoE] Best: {best_moe:.4f} | Final: {results['fedavg_moe'][-1]['global']:.4f} | Time: {elapsed:.0f}s")
    #
    # # ==========================================
    # # Method 3: FedAvg + Single LoRA
    # # ==========================================
    # print("\n" + "=" * 60)
    # print(">>> [BASELINE] FedAvg + Single LoRA")
    # print("=" * 60)
    #
    # global_single = SingleLoRAClassifier(
    #     copy.deepcopy(base), rank=args.rank * 2, max_num_labels=max_labels
    # ).to(device)
    #
    # from real_data_validate import train_one_round
    #
    # results['fedavg_lora'] = []
    # t0 = time.time()
    # for t in range(args.num_rounds):
    #     client_models = []
    #     for k in range(8):
    #         local = copy.deepcopy(global_single)
    #         train_one_round(local, tokenized_data[k], args.lr, args.local_epochs,
    #                         device, is_moe=False, batch_size=args.batch_size)
    #         client_models.append(local)
    #
    #     naive_fedavg_real(global_single, client_models, device, is_moe=False)
    #
    #     accs = {}
    #     domain_accs = defaultdict(list)
    #     for k in range(8):
    #         accs[k] = evaluate_model(global_single, client_test_data[k], device, is_moe=False)
    #         domain_accs[client_domains[k]].append(accs[k])
    #
    #     global_acc = np.mean(list(accs.values()))
    #     worst = min(accs.values())
    #     results['fedavg_lora'].append({'global': global_acc, 'worst': worst, 'per_client': accs})
    #
    #     if t % 5 == 0 or t == args.num_rounds - 1:
    #         domain_str = ' | '.join(f"d{d}:{np.mean(v):.3f}" for d, v in sorted(domain_accs.items()))
    #         print(f"  R{t:3d} | Avg: {global_acc:.4f} | Worst: {worst:.4f}")
    #         print(f"        {domain_str}")
    #
    #     del client_models
    #     torch.cuda.empty_cache()
    #
    # elapsed = time.time() - t0
    # best_lora = max(r['global'] for r in results['fedavg_lora'])
    # print(
    #     f"  [FedAvg+LoRA] Best: {best_lora:.4f} | Final: {results['fedavg_lora'][-1]['global']:.4f} | Time: {elapsed:.0f}s")
    #
    # # ==========================================
    # # Method 4: FedProx + LoRA
    # # ==========================================
    # print("\n" + "=" * 60)
    # print(">>> [BASELINE] FedProx + LoRA (mu={})".format(args.mu))
    # print("=" * 60)

    from baselines_extra import train_fedprox

    global_prox = SingleLoRAClassifier(
        copy.deepcopy(base), rank=args.rank * 2, max_num_labels=max_labels
    ).to(device)

    results['fedprox'] = []
    t0 = time.time()
    for t in range(args.num_rounds):
        global_params = [(n, p.detach().clone()) for n, p in global_prox.named_parameters()]
        client_models = []
        for k in range(8):
            local = copy.deepcopy(global_prox)
            train_fedprox(local, tokenized_data[k], args.lr, args.local_epochs,
                          device, global_params, mu=args.mu, batch_size=args.batch_size)
            client_models.append(local)

        naive_fedavg_real(global_prox, client_models, device, is_moe=False)

        accs = {}
        domain_accs = defaultdict(list)
        for k in range(8):
            accs[k] = evaluate_model(global_prox, client_test_data[k], device, is_moe=False)
            domain_accs[client_domains[k]].append(accs[k])

        global_acc = np.mean(list(accs.values()))
        worst = min(accs.values())
        results['fedprox'].append({'global': global_acc, 'worst': worst, 'per_client': accs})

        if t % 5 == 0 or t == args.num_rounds - 1:
            domain_str = ' | '.join(f"d{d}:{np.mean(v):.3f}" for d, v in sorted(domain_accs.items()))
            print(f"  R{t:3d} | Avg: {global_acc:.4f} | Worst: {worst:.4f}")
            print(f"        {domain_str}")

        del client_models
        torch.cuda.empty_cache()

    elapsed = time.time() - t0
    best_prox = max(r['global'] for r in results['fedprox'])
    print(f"  [FedProx] Best: {best_prox:.4f} | Final: {results['fedprox'][-1]['global']:.4f} | Time: {elapsed:.0f}s")

    # ==========================================
    # Summary
    # ==========================================
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY (v2 fix: local router + no lb loss)")
    print("=" * 60)

    for name, key in [("Ours v2 (local router)", "ours_v2"),
                      ("FedAvg+MoE", "fedavg_moe"),
                      ("FedAvg+LoRA", "fedavg_lora"),
                      ("FedProx+LoRA", "fedprox")]:
        r = results[key]
        best = max(x['global'] for x in r)
        final = r[-1]['global']
        worst = r[-1]['worst']
        print(f"  {name:<30} Best: {best:.4f}  Final: {final:.4f}  Worst: {worst:.4f}")

    ours_best = max(x['global'] for x in results['ours_v2'])
    for name, key in [("FedAvg+MoE", "fedavg_moe"),
                      ("FedAvg+LoRA", "fedavg_lora"),
                      ("FedProx+LoRA", "fedprox")]:
        other_best = max(x['global'] for x in results[key])
        print(f"  Ours vs {name}: {(ours_best - other_best) * 100:+.2f}%")

    # Save
    os.makedirs('results', exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    path = f'results/fix_v2_{ts}.json'
    with open(path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nSaved to {path}")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--num_rounds', type=int, default=50)
    p.add_argument('--local_epochs', type=int, default=3)
    p.add_argument('--samples_per_client', type=int, default=500)
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--num_experts', type=int, default=4)
    p.add_argument('--rank', type=int, default=8)
    p.add_argument('--top_k', type=int, default=2)
    p.add_argument('--max_length', type=int, default=128)
    p.add_argument('--mu', type=float, default=0.01)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    main(args)