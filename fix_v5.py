"""
fix_v5.py — Router-Consistent Expert-wise Federated MoE

==========================================================================
WHAT CHANGED FROM v4  →  v5
==========================================================================

ROOT CAUSE of v4 underperformance:
  In v4 [Ours], the router is kept LOCAL (not aggregated).
  After a few rounds each client's router diverges, so
  "expert_m for client_0" and "expert_m for client_1" route
  semantically different inputs → the activation-weighted
  aggregation weights become noisy/contradictory → expert quality degrades.

v5 FIXES:
  1. SHARED GLOBAL ROUTER (downloaded every round, never kept local).
     All clients use the same routing function, so expert_m always
     means the same thing across clients.  This is the single biggest fix.

  2. ROUTER CONSISTENCY LOSS (λ_rc):
     During local training, a KL-divergence term keeps the local router
     from drifting too far from the round-start global router.
     This prevents router collapse within a round even as it adapts.

  3. CLEAN ACTIVATION-WEIGHTED EXPERT AGG:
     Because the router is now shared/consistent, the usage counts are
     meaningful → we can safely weight expert_m's update by how much
     each client actually used it.  Dead experts fall back to global state.

  4. LOCAL HEAD (same as v4 best baselines):
     Each client keeps its own task-specific classifier head (not shared).

EXPECTED OUTCOME:
  FedAvg+LoRA+localhead scored 0.7933 best.
  With a consistent router the expert-wise aggregation should
  outperform plain FedAvg averaging, pushing "Ours" above 0.80.
==========================================================================

Usage:
  python fix_v5.py --num_rounds 50
  python fix_v5.py --num_rounds 50 --lambda_rc 0.05  # tune if needed
"""

import argparse, os, copy, json, time, torch, torch.nn as nn
import torch.nn.functional as F
import numpy as np
from datetime import datetime
from collections import defaultdict

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from real_data_validate import (
    MoEClassifier,
    SingleLoRAClassifier,
    evaluate_model,
    naive_fedavg_real,
    get_client_expert_usage,
    tokenize_data,
    train_one_round,
)
from baselines_extra import train_fedprox


# ============================================================
# Data
# ============================================================

def setup_datasets(samples_per_client=500, seed=42):
    from datasets import load_dataset
    rng = np.random.RandomState(seed)
    tasks = {
        0: {'name': 'sst2',  'dataset': 'glue', 'config': 'sst2',
            'text_key': 'sentence',   'text_key2': None,         'num_labels': 2,
            'val_split': 'validation'},
        1: {'name': 'mnli',  'dataset': 'glue', 'config': 'mnli',
            'text_key': 'premise',    'text_key2': 'hypothesis', 'num_labels': 3,
            'val_split': 'validation_matched'},
        2: {'name': 'qqp',   'dataset': 'glue', 'config': 'qqp',
            'text_key': 'question1',  'text_key2': 'question2',  'num_labels': 2,
            'val_split': 'validation'},
        3: {'name': 'qnli',  'dataset': 'glue', 'config': 'qnli',
            'text_key': 'question',   'text_key2': 'sentence',   'num_labels': 2,
            'val_split': 'validation'},
    }
    client_data, client_domains, test_data = {}, {}, {}
    for did, tinfo in tasks.items():
        print(f"Loading {tinfo['name']}...")
        ds_train = load_dataset(tinfo['dataset'], tinfo['config'], split='train')
        ds_val   = load_dataset(tinfo['dataset'], tinfo['config'], split=tinfo['val_split'])
        indices  = rng.permutation(len(ds_train))
        for i, cid in enumerate([did, did + 4]):
            start, end = i * samples_per_client, (i + 1) * samples_per_client
            subset = ds_train.select(indices[start:end].tolist())
            client_data[cid]   = {'data': subset, 'task': tinfo, 'domain': did}
            client_domains[cid] = did
            print(f"  Client {cid}: {tinfo['name']}, {len(subset)} samples")
        val_idx = rng.permutation(len(ds_val))[:min(500, len(ds_val))].tolist()
        test_data[did] = {'data': ds_val.select(val_idx), 'task': tinfo, 'domain': did}
        print(f"  {tinfo['name']} val: {len(test_data[did]['data'])} samples")
    return client_data, client_domains, tasks, test_data


def load_backbone(backbone_name: str):
    from transformers import RobertaTokenizer, RobertaModel
    if backbone_name not in {"roberta-base", "roberta-large"}:
        raise ValueError(f"Unsupported backbone: {backbone_name}")
    tokenizer = RobertaTokenizer.from_pretrained(backbone_name)
    model     = RobertaModel.from_pretrained(backbone_name)
    return tokenizer, model


# ============================================================
# Training
# ============================================================

def train_local_rc(model, data, lr, epochs, device, batch_size=32,
                   global_router_states=None, lambda_rc=0.02):
    """
    Train MoE model locally with Router Consistency regularisation.

    lambda_rc: KL weight that keeps local router close to global router.
               Prevents semantic drift within a round while still allowing
               the router to adapt to local data distribution.
    """
    model.train()
    model.to(device)

    input_ids = data['input_ids'].to(device)
    attn_mask  = data['attention_mask'].to(device)
    labels     = data['labels'].to(device)
    num_labels = data['num_labels']

    params    = model.get_trainable_params()
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    scaler    = torch.amp.GradScaler('cuda', enabled=(device == 'cuda'))
    use_amp   = (device == 'cuda')
    n = input_ids.size(0)

    # Build a reference snapshot of the global router (frozen, for KL target)
    if global_router_states is not None and lambda_rc > 0:
        ref_model = copy.deepcopy(model)
        ref_model.load_router_states(global_router_states)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)
    else:
        ref_model = None

    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            idx = perm[start:end]
            optimizer.zero_grad()

            with torch.amp.autocast('cuda', enabled=use_amp):
                logits = model(input_ids[idx], attn_mask[idx], num_labels=num_labels)
                loss   = criterion(logits, labels[idx])

                # --- Router Consistency loss ---
                if ref_model is not None:
                    rc_loss = torch.tensor(0.0, device=device)
                    local_router_logits_list = model.get_router_logits()

                    # Get reference router logits for the same batch
                    with torch.no_grad():
                        _ = ref_model(input_ids[idx], attn_mask[idx], num_labels=num_labels)
                    ref_logits_list = ref_model.get_router_logits()

                    n_layers = min(len(local_router_logits_list), len(ref_logits_list))
                    for local_rl, ref_rl in zip(local_router_logits_list[:n_layers],
                                                ref_logits_list[:n_layers]):
                        local_log_p = F.log_softmax(local_rl, dim=-1)
                        ref_p       = F.softmax(ref_rl.detach(), dim=-1)
                        # KL(local || ref): keeps local from drifting away from global
                        rc_loss = rc_loss + F.kl_div(local_log_p, ref_p,
                                                      reduction='batchmean')

                    if n_layers > 0:
                        rc_loss = lambda_rc * rc_loss / n_layers
                        loss = loss + rc_loss

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optimizer)
            scaler.update()


def train_fedprox_lora_only(model, data, lr, epochs, device, global_lora_params,
                             mu=0.01, batch_size=32):
    """FedProx for LoRA-only (local head variant). Same as v4."""
    model.train()
    model.to(device)
    input_ids = data['input_ids'].to(device)
    attn_mask  = data['attention_mask'].to(device)
    labels     = data['labels'].to(device)
    num_labels = data['num_labels']
    params     = model.get_trainable_params()
    optimizer  = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    criterion  = nn.CrossEntropyLoss()
    n = input_ids.size(0)
    global_lora_params = {k: v.to(device) for k, v in global_lora_params.items()}
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            idx = perm[start:end]
            optimizer.zero_grad()
            logits = model(input_ids[idx], attn_mask[idx], num_labels=num_labels)
            loss   = criterion(logits, labels[idx])
            prox   = torch.tensor(0.0, device=device)
            for name, param in model.lora_layers.named_parameters():
                full_name = f"lora_layers.{name}"
                prox = prox + torch.sum((param - global_lora_params[full_name]) ** 2)
            loss = loss + 0.5 * mu * prox
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()


# ============================================================
# Aggregation
# ============================================================

def aggregate_lora_only(global_model, client_models, device):
    """Average LoRA layers only. Do NOT touch classifier."""
    n = len(client_models)
    all_lora = [m.lora_layers.state_dict() for m in client_models]
    avg_lora = {}
    for k in all_lora[0]:
        avg_lora[k] = sum(s[k].to(device) for s in all_lora) / n
    global_model.lora_layers.load_state_dict(avg_lora)


def aggregate_moe_no_classifier(global_model, client_models, device):
    """Average MoE experts + router. Do NOT touch classifier."""
    n = len(client_models)
    all_es = [m.get_expert_states() for m in client_models]
    avg_es = {}
    for key in all_es[0]:
        avg = {}
        for pn in all_es[0][key]:
            avg[pn] = sum(s[key][pn].to(device) for s in all_es) / n
        avg_es[key] = avg
    global_model.load_expert_states(avg_es)

    all_rs = [m.get_router_states() for m in client_models]
    avg_rs = {}
    for key in all_rs[0]:
        avg = {}
        for pn in all_rs[0][key]:
            avg[pn] = sum(s[key][pn].to(device) for s in all_rs) / n
        avg_rs[key] = avg
    global_model.load_router_states(avg_rs)


def aggregate_experts_with_shared_router(global_model, client_models, client_data,
                                          num_experts, device):
    """
    v5 core aggregation:

    Because the router is shared (all clients start from the same global router),
    the usage counts are semantically consistent across clients.
    Expert m is activated by the same type of inputs on every client.

    Steps:
      1. Collect expert usage from each client model (router already aligned).
      2. For each (layer, expert), weighted-average only clients that used it.
         Unused experts fall back to current global state (no poisoning).
      3. Aggregate router: weighted average across all clients by total usage.
         (Router is the same baseline, we just smooth the round's update.)
      4. Return usage counts for logging.
    """
    n_clients = len(client_models)

    # Step 1 — usage counts
    cec = []
    for k in range(n_clients):
        counts = get_client_expert_usage(client_models[k], client_data[k], device, num_experts)
        cec.append(counts)

    # Step 2 — expert-wise weighted avg
    client_expert_states = [m.get_expert_states() for m in client_models]
    global_expert_states  = global_model.get_expert_states()
    all_keys  = client_expert_states[0].keys()
    avg_states = {}
    for key in all_keys:
        eidx = int(key.split('_expert_')[-1])
        states, weights = [], []
        for k in range(n_clients):
            usage = cec[k][eidx].item()
            if usage > 0:
                states.append(client_expert_states[k][key])
                weights.append(usage)
        if not states:
            avg_states[key] = global_expert_states[key]
            continue
        tw  = sum(weights)
        avg = {}
        for pn in states[0]:
            avg[pn] = sum((w / tw) * s[pn].to(device) for w, s in zip(weights, states))
        avg_states[key] = avg
    global_model.load_expert_states(avg_states)

    # Step 3 — router: simple weighted average (total-usage weight per client)
    client_total = torch.stack([c.sum().unsqueeze(0) for c in cec]).squeeze(1).to(device)
    client_total_w = client_total / (client_total.sum() + 1e-8)  # [n_clients]

    all_rs = [m.get_router_states() for m in client_models]
    avg_rs = {}
    for key in all_rs[0]:
        avg = {}
        for pn in all_rs[0][key]:
            stacked = torch.stack([s[key][pn].to(device) for s in all_rs])  # [n, ...]
            w_view  = client_total_w.view(-1, *([1] * (stacked.dim() - 1)))
            avg[pn] = (stacked * w_view).sum(0)
        avg_rs[key] = avg
    global_model.load_router_states(avg_rs)

    return cec


# ============================================================
# Evaluation helpers
# ============================================================

def eval_all_clients(model, client_test_data, client_domains, device,
                     is_moe=True, per_client_head=None):
    accs        = {}
    domain_accs = defaultdict(list)
    for k in range(len(client_test_data)):
        if per_client_head is not None:
            eval_m = copy.deepcopy(model)
            eval_m.classifier.load_state_dict(per_client_head[k])
            accs[k] = evaluate_model(eval_m, client_test_data[k], device, is_moe=is_moe)
            del eval_m
        else:
            accs[k] = evaluate_model(model, client_test_data[k], device, is_moe=is_moe)
        domain_accs[client_domains[k]].append(accs[k])
    return accs, domain_accs


def print_round(t, accs, domain_accs, extra=""):
    ga = np.mean(list(accs.values()))
    w  = min(accs.values())
    ds = ' | '.join(f"d{d}:{np.mean(v):.3f}" for d, v in sorted(domain_accs.items()))
    print(f"  R{t:3d} | Avg: {ga:.4f} | Worst: {w:.4f} | {ds}{extra}")
    return ga, w


# ============================================================
# Main
# ============================================================

def main(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")
    print(f"Config: {vars(args)}")

    print("\n=== Loading datasets ===")
    client_data_raw, client_domains, tasks, test_data_raw = setup_datasets(
        args.samples_per_client, args.seed)

    tokenizer, base = load_backbone(args.backbone)
    print("Tokenizing...")
    tokenized_data  = tokenize_data(client_data_raw, tokenizer, args.max_length)
    tokenized_test  = tokenize_data(test_data_raw,   tokenizer, args.max_length)
    client_test_data = {cid: tokenized_test[client_domains[cid]] for cid in range(8)}
    max_labels = max(t['num_labels'] for t in tasks.values())

    all_results = {}
    NC = 8

    # ===========================================================
    # [1] OURS v5 — shared router + local head + RC loss + expert-wise agg
    # ===========================================================
    print("\n" + "=" * 60)
    print(">>> [1] Ours v5: shared router + RC loss + local head + expert-wise agg")
    print("=" * 60)

    gm = MoEClassifier(copy.deepcopy(base), args.num_experts, args.rank,
                       args.top_k, max_labels).to(device)
    # Only the head is local; router lives on the global model
    pc_head = {k: copy.deepcopy(gm.classifier.state_dict()) for k in range(NC)}

    res = []
    t0  = time.time()
    for t in range(args.num_rounds):
        global_router_states = copy.deepcopy(gm.get_router_states())
        cms = []
        for k in range(NC):
            lc = copy.deepcopy(gm)
            lc.classifier.load_state_dict(pc_head[k])
            # Train with RC loss keeping router anchored to global
            train_local_rc(lc, tokenized_data[k], args.lr, args.local_epochs, device,
                           args.batch_size, global_router_states, args.lambda_rc)
            pc_head[k] = copy.deepcopy(lc.classifier.state_dict())
            cms.append(lc)

        # Expert-wise agg (now meaningful because router is consistent)
        cec = aggregate_experts_with_shared_router(
            gm, cms, {k: tokenized_data[k] for k in range(NC)},
            args.num_experts, device)

        accs, da = eval_all_clients(gm, client_test_data, client_domains, device,
                                    True, pc_head)
        ga, w = np.mean(list(accs.values())), min(accs.values())
        res.append({'global': ga, 'worst': w, 'per_client': accs})
        if t % 5 == 0 or t == args.num_rounds - 1:
            usage = torch.stack(cec).float().mean(0).numpy().round(0)
            print_round(t, accs, da, f" | Usage: {usage}")
        del cms
        torch.cuda.empty_cache()

    all_results['ours_v5'] = res
    best = max(r['global'] for r in res)
    print(f"  [ours_v5] Best: {best:.4f} | Final: {res[-1]['global']:.4f} | "
          f"Worst: {res[-1]['worst']:.4f} | Time: {time.time()-t0:.0f}s")

    # ===========================================================
    # [2] FedAvg+MoE + local head  (v4 baseline, reproduced for fair comparison)
    # ===========================================================
    print("\n" + "=" * 60)
    print(">>> [2] FedAvg+MoE + local head (shared router, uniform expert avg)")
    print("=" * 60)

    gm2      = MoEClassifier(copy.deepcopy(base), args.num_experts, args.rank,
                              args.top_k, max_labels).to(device)
    pc_head2 = {k: copy.deepcopy(gm2.classifier.state_dict()) for k in range(NC)}

    res2 = []
    t0   = time.time()
    for t in range(args.num_rounds):
        cms = []
        for k in range(NC):
            lc = copy.deepcopy(gm2)
            lc.classifier.load_state_dict(pc_head2[k])
            # Plain local training (no RC loss; router is returned/shared via FedAvg)
            _train_plain_moe(lc, tokenized_data[k], args.lr, args.local_epochs,
                             device, args.batch_size)
            pc_head2[k] = copy.deepcopy(lc.classifier.state_dict())
            cms.append(lc)
        aggregate_moe_no_classifier(gm2, cms, device)
        accs, da = eval_all_clients(gm2, client_test_data, client_domains, device, True, pc_head2)
        ga, w = np.mean(list(accs.values())), min(accs.values())
        res2.append({'global': ga, 'worst': w, 'per_client': accs})
        if t % 5 == 0 or t == args.num_rounds - 1:
            print_round(t, accs, da)
        del cms
        torch.cuda.empty_cache()

    all_results['fedavg_moe_localhead'] = res2
    best2 = max(r['global'] for r in res2)
    print(f"  [fedavg_moe_localhead] Best: {best2:.4f} | Final: {res2[-1]['global']:.4f} | "
          f"Worst: {res2[-1]['worst']:.4f} | Time: {time.time()-t0:.0f}s")

    # ===========================================================
    # [3] FedProx+LoRA + local head
    # ===========================================================
    print("\n" + "=" * 60)
    print(f">>> [3] FedProx+LoRA + local head (mu={args.mu})")
    print("=" * 60)

    gm3      = SingleLoRAClassifier(copy.deepcopy(base), rank=args.rank * 2,
                                    max_num_labels=max_labels).to(device)
    pc_head3 = {k: copy.deepcopy(gm3.classifier.state_dict()) for k in range(NC)}

    res3 = []
    t0   = time.time()
    for t in range(args.num_rounds):
        global_lora_params = {f"lora_layers.{n}": p.detach().clone()
                               for n, p in gm3.lora_layers.named_parameters()}
        cms = []
        for k in range(NC):
            lc = copy.deepcopy(gm3)
            lc.classifier.load_state_dict(pc_head3[k])
            train_fedprox_lora_only(lc, tokenized_data[k], args.lr, args.local_epochs,
                                    device, global_lora_params, mu=args.mu,
                                    batch_size=args.batch_size)
            pc_head3[k] = copy.deepcopy(lc.classifier.state_dict())
            cms.append(lc)
        aggregate_lora_only(gm3, cms, device)
        accs, da = eval_all_clients(gm3, client_test_data, client_domains, device, False, pc_head3)
        ga, w = np.mean(list(accs.values())), min(accs.values())
        res3.append({'global': ga, 'worst': w, 'per_client': accs})
        if t % 5 == 0 or t == args.num_rounds - 1:
            print_round(t, accs, da)
        del cms
        torch.cuda.empty_cache()

    all_results['fedprox_localhead'] = res3
    best3 = max(r['global'] for r in res3)
    print(f"  [fedprox_localhead] Best: {best3:.4f} | Final: {res3[-1]['global']:.4f} | "
          f"Worst: {res3[-1]['worst']:.4f} | Time: {time.time()-t0:.0f}s")

    # ===========================================================
    # [4] FedAvg+LoRA + local head
    # ===========================================================
    print("\n" + "=" * 60)
    print(">>> [4] FedAvg+LoRA + local head")
    print("=" * 60)

    gm4      = SingleLoRAClassifier(copy.deepcopy(base), rank=args.rank * 2,
                                    max_num_labels=max_labels).to(device)
    pc_head4 = {k: copy.deepcopy(gm4.classifier.state_dict()) for k in range(NC)}

    res4 = []
    t0   = time.time()
    for t in range(args.num_rounds):
        cms = []
        for k in range(NC):
            lc = copy.deepcopy(gm4)
            lc.classifier.load_state_dict(pc_head4[k])
            train_one_round(lc, tokenized_data[k], args.lr, args.local_epochs,
                            device, is_moe=False, batch_size=args.batch_size)
            pc_head4[k] = copy.deepcopy(lc.classifier.state_dict())
            cms.append(lc)
        aggregate_lora_only(gm4, cms, device)
        accs, da = eval_all_clients(gm4, client_test_data, client_domains, device, False, pc_head4)
        ga, w = np.mean(list(accs.values())), min(accs.values())
        res4.append({'global': ga, 'worst': w, 'per_client': accs})
        if t % 5 == 0 or t == args.num_rounds - 1:
            print_round(t, accs, da)
        del cms
        torch.cuda.empty_cache()

    all_results['fedavg_lora_localhead'] = res4
    best4 = max(r['global'] for r in res4)
    print(f"  [fedavg_lora_localhead] Best: {best4:.4f} | Final: {res4[-1]['global']:.4f} | "
          f"Worst: {res4[-1]['worst']:.4f} | Time: {time.time()-t0:.0f}s")

    # ===========================================================
    # Summary
    # ===========================================================
    print("\n" + "=" * 74)
    print("FAIR COMPARISON RESULTS  (v5)")
    print("=" * 74)

    summary = [
        ("Ours v5 (shared router+RC+local head+expertwise)", "ours_v5"),
        ("FedAvg+MoE + local head",                          "fedavg_moe_localhead"),
        ("FedProx+LoRA + local head",                        "fedprox_localhead"),
        ("FedAvg+LoRA + local head",                         "fedavg_lora_localhead"),
    ]
    print(f"  {'Method':<50} {'Best':>7} {'Final':>7} {'Worst':>7} {'Last5':>7}")
    print("  " + "-" * 78)
    for name, key in summary:
        r      = all_results[key]
        best_v = max(x['global'] for x in r)
        final  = r[-1]['global']
        worst  = r[-1]['worst']
        last5  = np.mean([x['global'] for x in r[-5:]])
        print(f"  {name:<50} {best_v:>7.4f} {final:>7.4f} {worst:>7.4f} {last5:>7.4f}")

    ours_best = max(x['global'] for x in all_results['ours_v5'])
    lora_best = max(x['global'] for x in all_results['fedavg_lora_localhead'])
    print(f"\n  Ours v5 vs FedAvg+LoRA+localhead: {(ours_best - lora_best)*100:+.2f}%")

    os.makedirs('results', exist_ok=True)
    ts   = datetime.now().strftime('%Y%m%d_%H%M%S')
    path = f"results/fair_v5_{args.backbone.replace('-','_')}_{ts}.json"
    with open(path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nSaved to {path}")


# ---- tiny helper used by method [2] above ----
def _train_plain_moe(model, data, lr, epochs, device, batch_size=32):
    """Plain local training for MoE (no RC loss) — used for FedAvg+MoE baseline."""
    model.train()
    model.to(device)
    input_ids  = data['input_ids'].to(device)
    attn_mask  = data['attention_mask'].to(device)
    labels     = data['labels'].to(device)
    num_labels = data['num_labels']
    params     = model.get_trainable_params()
    optimizer  = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    criterion  = nn.CrossEntropyLoss()
    n = input_ids.size(0)
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            idx = perm[start:end]
            optimizer.zero_grad()
            logits = model(input_ids[idx], attn_mask[idx], num_labels=num_labels)
            loss   = criterion(logits, labels[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--num_rounds',        type=int,   default=50)
    p.add_argument('--local_epochs',      type=int,   default=3)
    p.add_argument('--samples_per_client',type=int,   default=500)
    p.add_argument('--lr',                type=float, default=2e-4)
    p.add_argument('--batch_size',        type=int,   default=32)
    p.add_argument('--num_experts',       type=int,   default=4)
    p.add_argument('--rank',              type=int,   default=8)
    p.add_argument('--top_k',             type=int,   default=2)
    p.add_argument('--max_length',        type=int,   default=128)
    p.add_argument('--mu',                type=float, default=0.01)
    p.add_argument('--seed',              type=int,   default=42)
    p.add_argument('--lambda_rc',         type=float, default=0.02,
                   help='Router Consistency KL weight. 0=off, 0.01-0.05 typical.')
    p.add_argument('--backbone', type=str, default='roberta-base',
                   choices=['roberta-base', 'roberta-large'])
    args = p.parse_args()
    main(args)