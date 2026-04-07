"""
==========================================================================
FedAM-LoRA v3: Local Router + Local Head + Expert Prox + EMA
==========================================================================

Fixes over v2:
  1. Local router (from v2, kept)
  2. Local classifier head (NEW — not averaged on server)
  3. Expert-level proximal regularization (NEW — prevents expert drift)
  4. EMA smooth aggregation (NEW — prevents late-stage oscillation)

Run:
  # Full v3
  python fix_v3.py --num_rounds 50 --lambda_prox 1e-4 --ema_alpha 0.3

  # Ablation: v2 + local head only (no prox, no EMA)
  python fix_v3.py --num_rounds 50 --lambda_prox 0.0 --ema_alpha 1.0

  # Ablation: v3 without EMA
  python fix_v3.py --num_rounds 50 --lambda_prox 1e-4 --ema_alpha 1.0
==========================================================================
"""

import argparse, os, copy, json, time, torch, torch.nn as nn
import torch.nn.functional as F
import numpy as np
from datetime import datetime
from collections import defaultdict

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from real_data_validate import (
    LoRALayer, MoELoRALayer, MoEClassifier, SingleLoRAClassifier,
    evaluate_model, naive_fedavg_real, get_client_expert_usage,
    tokenize_data,
)


# ============================================================
# Data loading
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
# Expert-level proximal loss (computed on LIVE parameters)
# ============================================================

def compute_expert_prox_loss(model, global_expert_snapshots, usage_weights, device):
    """
    Proximal regularization on expert parameters only.

    L_prox = sum_m w_m * ||theta_m_local - theta_m_global||^2

    usage_weights: tensor [M], normalized activation counts for this client.
    global_expert_snapshots: dict of detached tensors from server's experts.

    Uses LIVE model parameters so gradients can flow.
    """
    loss = torch.tensor(0.0, device=device)
    for i, moe in enumerate(model.moe_layers):
        for m in range(model.num_experts):
            key = f"layer_{i}_expert_{m}"
            w = usage_weights[m]
            if w < 1e-8:
                continue  # Skip unused experts
            for name, param in moe.experts[m].named_parameters():
                if param.requires_grad:
                    global_param = global_expert_snapshots[key][name]
                    loss = loss + w * ((param - global_param.to(device)) ** 2).sum()
    return loss


# ============================================================
# Training with expert prox
# ============================================================

def train_local_v3(model, data, lr, epochs, device,
                   global_expert_snapshots=None, lambda_prox=0.0,
                   usage_weights=None, batch_size=32):
    """
    Local training with optional expert-level proximal regularization.
    NO load balancing loss.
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
            loss = criterion(logits, labels[idx])

            # Expert-level proximal regularization
            if lambda_prox > 0 and global_expert_snapshots is not None:
                prox_loss = compute_expert_prox_loss(
                    model, global_expert_snapshots, usage_weights, device
                )
                loss = loss + lambda_prox * prox_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()


# ============================================================
# Aggregation: expert-wise + EMA, NO router, NO classifier
# ============================================================

def aggregate_experts_ema(global_model, client_models, client_data,
                          num_experts, device, ema_alpha=0.3):
    """
    Expert-wise aggregation with EMA smoothing.

    1. For each expert, weighted average from clients that used it
    2. Blend with previous global expert via EMA:
       theta_new = (1-alpha)*theta_old + alpha*theta_avg
    3. Do NOT touch router or classifier (they are local)
    """
    n_clients = len(client_models)

    # Get expert usage
    client_expert_counts = []
    for k in range(n_clients):
        counts = get_client_expert_usage(
            client_models[k], client_data[k], device, num_experts
        )
        client_expert_counts.append(counts)

    # Current global expert states (for EMA)
    old_expert_states = global_model.get_expert_states()

    # Expert-wise weighted average
    all_expert_keys = client_models[0].get_expert_states().keys()
    new_expert_states = {}

    for key in all_expert_keys:
        expert_idx = int(key.split('_expert_')[-1])
        states, weights = [], []
        for k in range(n_clients):
            usage = client_expert_counts[k][expert_idx].item()
            if usage > 0:
                states.append(client_models[k].get_expert_states()[key])
                weights.append(usage)

        if not states:
            new_expert_states[key] = old_expert_states[key]
            continue

        total_w = sum(weights)
        avg = {}
        for pn in states[0]:
            # Weighted average from active clients
            avg_param = sum((w / total_w) * s[pn].to(device) for w, s in zip(weights, states))

            # EMA blend with old global
            if ema_alpha < 1.0:
                old_param = old_expert_states[key][pn].to(device)
                avg_param = (1 - ema_alpha) * old_param + ema_alpha * avg_param

            avg[pn] = avg_param
        new_expert_states[key] = avg

    global_model.load_expert_states(new_expert_states)

    # Router: NOT touched (local)
    # Classifier: NOT touched (local)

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
    # OURS v3: local router + local head + expert prox + EMA
    # ==========================================
    print("\n" + "=" * 60)
    tag = "OURS v3"
    extras = []
    if args.lambda_prox > 0: extras.append(f"prox={args.lambda_prox}")
    if args.ema_alpha < 1.0: extras.append(f"ema={args.ema_alpha}")
    extra_str = " + ".join(extras) if extras else "no prox, no EMA"
    print(f">>> [{tag}] Local Router + Local Head + Expert-wise Agg ({extra_str})")
    print("=" * 60)

    global_moe = MoEClassifier(
        copy.deepcopy(base), args.num_experts, args.rank, args.top_k, max_labels
    ).to(device)

    # Per-client persistent states: router + classifier head
    per_client_router = {}
    per_client_head = {}
    for k in range(8):
        per_client_router[k] = copy.deepcopy(global_moe.get_router_states())
        per_client_head[k] = copy.deepcopy(global_moe.classifier.state_dict())

    results['ours_v3'] = []
    t0 = time.time()

    for t in range(args.num_rounds):
        client_models = []

        # Snapshot global experts for prox loss (before any local training)
        if args.lambda_prox > 0:
            global_expert_snap = {}
            for key, state in global_moe.get_expert_states().items():
                global_expert_snap[key] = {
                    pn: v.detach().clone() for pn, v in state.items()
                }
        else:
            global_expert_snap = None

        for k in range(8):
            local = copy.deepcopy(global_moe)

            # Restore LOCAL router + LOCAL head
            local.load_router_states(per_client_router[k])
            local.classifier.load_state_dict(per_client_head[k])

            # Get usage weights for prox (quick forward pass)
            if args.lambda_prox > 0:
                counts = get_client_expert_usage(
                    local, tokenized_data[k], device, args.num_experts
                )
                usage_w = counts.float()
                usage_w = usage_w / (usage_w.sum() + 1e-8)
            else:
                usage_w = None

            # Train
            train_local_v3(
                local, tokenized_data[k], args.lr, args.local_epochs, device,
                global_expert_snapshots=global_expert_snap,
                lambda_prox=args.lambda_prox,
                usage_weights=usage_w,
                batch_size=args.batch_size
            )

            # Save LOCAL states
            per_client_router[k] = copy.deepcopy(local.get_router_states())
            per_client_head[k] = copy.deepcopy(local.classifier.state_dict())

            client_models.append(local)

        # Aggregate experts only (with EMA), NO router, NO classifier
        cec = aggregate_experts_ema(
            global_moe, client_models,
            {k: tokenized_data[k] for k in range(8)},
            args.num_experts, device,
            ema_alpha=args.ema_alpha
        )

        # Evaluate with each client's own router + head
        accs = {}
        domain_accs = defaultdict(list)
        for k in range(8):
            eval_model = copy.deepcopy(global_moe)
            eval_model.load_router_states(per_client_router[k])
            eval_model.classifier.load_state_dict(per_client_head[k])
            accs[k] = evaluate_model(eval_model, client_test_data[k], device, is_moe=True)
            domain_accs[client_domains[k]].append(accs[k])
            del eval_model

        global_acc = np.mean(list(accs.values()))
        worst = min(accs.values())
        results['ours_v3'].append({'global': global_acc, 'worst': worst, 'per_client': accs})

        if t % 5 == 0 or t == args.num_rounds - 1:
            avg_usage = torch.stack(cec).float().mean(0).numpy().round(0)
            domain_str = ' | '.join(f"d{d}:{np.mean(v):.3f}" for d, v in sorted(domain_accs.items()))
            print(f"  R{t:3d} | Avg: {global_acc:.4f} | Worst: {worst:.4f} | Usage: {avg_usage}")
            print(f"        {domain_str}")

        del client_models
        torch.cuda.empty_cache()

    elapsed = time.time() - t0
    best_v3 = max(r['global'] for r in results['ours_v3'])
    final_v3 = results['ours_v3'][-1]['global']
    worst_v3 = results['ours_v3'][-1]['worst']
    avg_last5 = np.mean([r['global'] for r in results['ours_v3'][-5:]])
    print(f"  [{tag}] Best: {best_v3:.4f} | Final: {final_v3:.4f} | "
          f"Worst: {worst_v3:.4f} | AvgLast5: {avg_last5:.4f} | Time: {elapsed:.0f}s")

    # ==========================================
    # Baselines (reuse from v2 — same training, same eval)
    # ==========================================

    from real_data_validate import train_one_round

    # --- FedAvg + MoE ---
    print("\n" + "=" * 60)
    print(">>> [BASELINE] FedAvg + MoE LoRA")
    print("=" * 60)
    global_moe2 = MoEClassifier(
        copy.deepcopy(base), args.num_experts, args.rank, args.top_k, max_labels
    ).to(device)
    results['fedavg_moe'] = []
    t0 = time.time()
    for t in range(args.num_rounds):
        cms = []
        for k in range(8):
            lc = copy.deepcopy(global_moe2)
            train_local_v3(lc, tokenized_data[k], args.lr, args.local_epochs,
                           device, batch_size=args.batch_size)  # no prox for baseline
            cms.append(lc)
        naive_fedavg_real(global_moe2, cms, device, is_moe=True)
        accs = {}
        da = defaultdict(list)
        for k in range(8):
            accs[k] = evaluate_model(global_moe2, client_test_data[k], device, is_moe=True)
            da[client_domains[k]].append(accs[k])
        ga = np.mean(list(accs.values()))
        w = min(accs.values())
        results['fedavg_moe'].append({'global': ga, 'worst': w, 'per_client': accs})
        if t % 5 == 0 or t == args.num_rounds - 1:
            ds = ' | '.join(f"d{d}:{np.mean(v):.3f}" for d, v in sorted(da.items()))
            print(f"  R{t:3d} | Avg: {ga:.4f} | Worst: {w:.4f} | {ds}")
        del cms;
        torch.cuda.empty_cache()
    bm = max(r['global'] for r in results['fedavg_moe'])
    print(
        f"  [FedAvg+MoE] Best: {bm:.4f} | Final: {results['fedavg_moe'][-1]['global']:.4f} | Time: {time.time() - t0:.0f}s")

    # --- FedAvg + LoRA ---
    print("\n" + "=" * 60)
    print(">>> [BASELINE] FedAvg + Single LoRA")
    print("=" * 60)
    global_single = SingleLoRAClassifier(
        copy.deepcopy(base), rank=args.rank * 2, max_num_labels=max_labels
    ).to(device)
    results['fedavg_lora'] = []
    t0 = time.time()
    for t in range(args.num_rounds):
        cms = []
        for k in range(8):
            lc = copy.deepcopy(global_single)
            train_one_round(lc, tokenized_data[k], args.lr, args.local_epochs,
                            device, is_moe=False, batch_size=args.batch_size)
            cms.append(lc)
        naive_fedavg_real(global_single, cms, device, is_moe=False)
        accs = {}
        da = defaultdict(list)
        for k in range(8):
            accs[k] = evaluate_model(global_single, client_test_data[k], device, is_moe=False)
            da[client_domains[k]].append(accs[k])
        ga = np.mean(list(accs.values()))
        w = min(accs.values())
        results['fedavg_lora'].append({'global': ga, 'worst': w, 'per_client': accs})
        if t % 5 == 0 or t == args.num_rounds - 1:
            ds = ' | '.join(f"d{d}:{np.mean(v):.3f}" for d, v in sorted(da.items()))
            print(f"  R{t:3d} | Avg: {ga:.4f} | Worst: {w:.4f} | {ds}")
        del cms;
        torch.cuda.empty_cache()
    bl = max(r['global'] for r in results['fedavg_lora'])
    print(
        f"  [FedAvg+LoRA] Best: {bl:.4f} | Final: {results['fedavg_lora'][-1]['global']:.4f} | Time: {time.time() - t0:.0f}s")

    # --- FedProx + LoRA ---
    print("\n" + "=" * 60)
    print(f">>> [BASELINE] FedProx + LoRA (mu={args.mu})")
    print("=" * 60)
    from baselines_extra import train_fedprox
    global_prox = SingleLoRAClassifier(
        copy.deepcopy(base), rank=args.rank * 2, max_num_labels=max_labels
    ).to(device)
    results['fedprox'] = []
    t0 = time.time()
    for t in range(args.num_rounds):
        gp = [(n, p.detach().clone()) for n, p in global_prox.named_parameters()]
        cms = []
        for k in range(8):
            lc = copy.deepcopy(global_prox)
            train_fedprox(lc, tokenized_data[k], args.lr, args.local_epochs,
                          device, gp, mu=args.mu, batch_size=args.batch_size)
            cms.append(lc)
        naive_fedavg_real(global_prox, cms, device, is_moe=False)
        accs = {}
        da = defaultdict(list)
        for k in range(8):
            accs[k] = evaluate_model(global_prox, client_test_data[k], device, is_moe=False)
            da[client_domains[k]].append(accs[k])
        ga = np.mean(list(accs.values()))
        w = min(accs.values())
        results['fedprox'].append({'global': ga, 'worst': w, 'per_client': accs})
        if t % 5 == 0 or t == args.num_rounds - 1:
            ds = ' | '.join(f"d{d}:{np.mean(v):.3f}" for d, v in sorted(da.items()))
            print(f"  R{t:3d} | Avg: {ga:.4f} | Worst: {w:.4f} | {ds}")
        del cms;
        torch.cuda.empty_cache()
    bp = max(r['global'] for r in results['fedprox'])
    print(f"  [FedProx] Best: {bp:.4f} | Final: {results['fedprox'][-1]['global']:.4f} | Time: {time.time() - t0:.0f}s")

    # ==========================================
    # Summary
    # ==========================================
    print("\n" + "=" * 60)
    print(f"RESULTS SUMMARY (v3: prox={args.lambda_prox}, ema={args.ema_alpha})")
    print("=" * 60)

    for name, key in [(f"Ours v3", "ours_v3"),
                      ("FedAvg+MoE", "fedavg_moe"),
                      ("FedAvg+LoRA", "fedavg_lora"),
                      ("FedProx+LoRA", "fedprox")]:
        r = results[key]
        best = max(x['global'] for x in r)
        final = r[-1]['global']
        worst = r[-1]['worst']
        last5 = np.mean([x['global'] for x in r[-5:]])
        print(f"  {name:<30} Best: {best:.4f}  Final: {final:.4f}  Worst: {worst:.4f}  Last5: {last5:.4f}")

    ours_best = max(x['global'] for x in results['ours_v3'])
    for name, key in [("FedAvg+MoE", "fedavg_moe"),
                      ("FedAvg+LoRA", "fedavg_lora"),
                      ("FedProx+LoRA", "fedprox")]:
        other_best = max(x['global'] for x in results[key])
        print(f"  Ours vs {name}: {(ours_best - other_best) * 100:+.2f}%")

    # Save
    os.makedirs('results', exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    path = f'results/fix_v3_{ts}.json'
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
    p.add_argument('--mu', type=float, default=0.01, help='FedProx baseline mu')
    p.add_argument('--lambda_prox', type=float, default=1e-4,
                   help='Expert-level proximal coefficient')
    p.add_argument('--ema_alpha', type=float, default=0.3,
                   help='EMA coefficient for expert aggregation (1.0=no EMA)')
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    main(args)