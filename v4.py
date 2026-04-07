import argparse, os, copy, json, time, torch, torch.nn as nn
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
# Backbone
# ============================================================

def load_backbone(backbone_name: str):
    from transformers import RobertaTokenizer, RobertaModel
    if backbone_name not in {"roberta-base", "roberta-large"}:
        raise ValueError(f"Unsupported backbone: {backbone_name}")
    tokenizer = RobertaTokenizer.from_pretrained(backbone_name)
    model = RobertaModel.from_pretrained(backbone_name)
    return tokenizer, model


# ============================================================
# Training helpers
# ============================================================

def train_local_no_lb(model, data, lr, epochs, device, batch_size=32):
    """Train MoE model locally with NO load balancing loss."""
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
    for _ in range(epochs):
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


def train_fedprox_lora_only(model, data, lr, epochs, device, global_lora_params,
                            mu=0.01, batch_size=32):
    """
    FedProx variant for the local-head setting.
    Prox applies ONLY to LoRA layers, not the client-local classifier head.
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

    global_lora_params = {k: v.to(device) for k, v in global_lora_params.items()}

    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            idx = perm[start:end]
            optimizer.zero_grad()
            logits = model(input_ids[idx], attn_mask[idx], num_labels=num_labels)
            loss = criterion(logits, labels[idx])

            prox = torch.tensor(0.0, device=device)
            for name, param in model.lora_layers.named_parameters():
                full_name = f"lora_layers.{name}"
                prox = prox + torch.sum((param - global_lora_params[full_name]) ** 2)
            loss = loss + 0.5 * mu * prox

            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()


# ============================================================
# Aggregation variants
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


def aggregate_experts_only(global_model, client_models, client_data, num_experts, device):
    """Expert-wise aggregation weighted by activation. No router, no classifier."""
    n_clients = len(client_models)
    cec = []
    for k in range(n_clients):
        counts = get_client_expert_usage(client_models[k], client_data[k], device, num_experts)
        cec.append(counts)

    client_expert_states = [m.get_expert_states() for m in client_models]
    global_expert_states = global_model.get_expert_states()

    all_keys = client_expert_states[0].keys()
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
        tw = sum(weights)
        avg = {}
        for pn in states[0]:
            avg[pn] = sum((w / tw) * s[pn].to(device) for w, s in zip(weights, states))
        avg_states[key] = avg
    global_model.load_expert_states(avg_states)
    return cec


# ============================================================
# Generic evaluation
# ============================================================

def eval_all_clients(model, client_test_data, client_domains, device,
                     is_moe=True, per_client_head=None, per_client_router=None):
    """Evaluate with optional per-client head and router."""
    accs = {}
    domain_accs = defaultdict(list)
    for k in range(len(client_test_data)):
        if per_client_head is not None or per_client_router is not None:
            eval_m = copy.deepcopy(model)
            if per_client_router is not None:
                eval_m.load_router_states(per_client_router[k])
            if per_client_head is not None:
                eval_m.classifier.load_state_dict(per_client_head[k])
            accs[k] = evaluate_model(eval_m, client_test_data[k], device, is_moe=is_moe)
            del eval_m
        else:
            accs[k] = evaluate_model(model, client_test_data[k], device, is_moe=is_moe)
        domain_accs[client_domains[k]].append(accs[k])
    return accs, domain_accs


def print_round(t, accs, domain_accs, extra=""):
    ga = np.mean(list(accs.values()))
    w = min(accs.values())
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
        args.samples_per_client, args.seed
    )

    tokenizer, base = load_backbone(args.backbone)
    print("Tokenizing...")
    tokenized_data = tokenize_data(client_data_raw, tokenizer, args.max_length)
    tokenized_test = tokenize_data(test_data_raw, tokenizer, args.max_length)
    client_test_data = {cid: tokenized_test[client_domains[cid]] for cid in range(8)}
    max_labels = max(t['num_labels'] for t in tasks.values())

    all_results = {}
    NC = 8

    # [1] OURS
    print("\n" + "=" * 60)
    print(">>> [1] Ours: local router + local head + expert-wise agg")
    print("=" * 60)

    gm = MoEClassifier(copy.deepcopy(base), args.num_experts, args.rank, args.top_k, max_labels).to(device)
    pc_router = {k: copy.deepcopy(gm.get_router_states()) for k in range(NC)}
    pc_head = {k: copy.deepcopy(gm.classifier.state_dict()) for k in range(NC)}

    res = []
    t0 = time.time()
    for t in range(args.num_rounds):
        cms = []
        for k in range(NC):
            lc = copy.deepcopy(gm)
            lc.load_router_states(pc_router[k])
            lc.classifier.load_state_dict(pc_head[k])
            train_local_no_lb(lc, tokenized_data[k], args.lr, args.local_epochs, device, args.batch_size)
            pc_router[k] = copy.deepcopy(lc.get_router_states())
            pc_head[k] = copy.deepcopy(lc.classifier.state_dict())
            cms.append(lc)
        cec = aggregate_experts_only(gm, cms, {k: tokenized_data[k] for k in range(NC)}, args.num_experts, device)
        accs, da = eval_all_clients(gm, client_test_data, client_domains, device, True, pc_head, pc_router)
        ga, w = np.mean(list(accs.values())), min(accs.values())
        res.append({'global': ga, 'worst': w, 'per_client': accs})
        if t % 5 == 0 or t == args.num_rounds - 1:
            usage = torch.stack(cec).float().mean(0).numpy().round(0)
            print_round(t, accs, da, f" | Usage: {usage}")
        del cms
        torch.cuda.empty_cache()
    all_results['ours'] = res
    best = max(r['global'] for r in res)
    print(f"  [ours] Best: {best:.4f} | Final: {res[-1]['global']:.4f} | Worst: {res[-1]['worst']:.4f} | Time: {time.time()-t0:.0f}s")

    # [2] FedAvg+MoE + local head
    print("\n" + "=" * 60)
    print(">>> [2] FedAvg+MoE + local head (shared router, shared expert avg)")
    print("=" * 60)

    gm2 = MoEClassifier(copy.deepcopy(base), args.num_experts, args.rank, args.top_k, max_labels).to(device)
    pc_head2 = {k: copy.deepcopy(gm2.classifier.state_dict()) for k in range(NC)}

    res2 = []
    t0 = time.time()
    for t in range(args.num_rounds):
        cms = []
        for k in range(NC):
            lc = copy.deepcopy(gm2)
            lc.classifier.load_state_dict(pc_head2[k])
            train_local_no_lb(lc, tokenized_data[k], args.lr, args.local_epochs, device, args.batch_size)
            pc_head2[k] = copy.deepcopy(lc.classifier.state_dict())
            cms.append(lc)
        aggregate_moe_no_classifier(gm2, cms, device)
        accs, da = eval_all_clients(gm2, client_test_data, client_domains, device, True, pc_head2, None)
        ga, w = np.mean(list(accs.values())), min(accs.values())
        res2.append({'global': ga, 'worst': w, 'per_client': accs})
        if t % 5 == 0 or t == args.num_rounds - 1:
            print_round(t, accs, da)
        del cms
        torch.cuda.empty_cache()
    all_results['fedavg_moe_localhead'] = res2
    best2 = max(r['global'] for r in res2)
    print(f"  [fedavg_moe_localhead] Best: {best2:.4f} | Final: {res2[-1]['global']:.4f} | Worst: {res2[-1]['worst']:.4f} | Time: {time.time()-t0:.0f}s")

    # [3] FedAvg+MoE + shared head
    print("\n" + "=" * 60)
    print(">>> [3] FedAvg+MoE + shared head")
    print("=" * 60)

    gm3 = MoEClassifier(copy.deepcopy(base), args.num_experts, args.rank, args.top_k, max_labels).to(device)
    res3 = []
    t0 = time.time()
    for t in range(args.num_rounds):
        cms = []
        for k in range(NC):
            lc = copy.deepcopy(gm3)
            train_local_no_lb(lc, tokenized_data[k], args.lr, args.local_epochs, device, args.batch_size)
            cms.append(lc)
        naive_fedavg_real(gm3, cms, device, is_moe=True)
        accs, da = eval_all_clients(gm3, client_test_data, client_domains, device, True)
        ga, w = np.mean(list(accs.values())), min(accs.values())
        res3.append({'global': ga, 'worst': w, 'per_client': accs})
        if t % 5 == 0 or t == args.num_rounds - 1:
            print_round(t, accs, da)
        del cms
        torch.cuda.empty_cache()
    all_results['fedavg_moe_sharedhead'] = res3
    best3 = max(r['global'] for r in res3)
    print(f"  [fedavg_moe_sharedhead] Best: {best3:.4f} | Final: {res3[-1]['global']:.4f} | Worst: {res3[-1]['worst']:.4f} | Time: {time.time()-t0:.0f}s")

    # [4] FedProx+LoRA + local head
    print("\n" + "=" * 60)
    print(f">>> [4] FedProx+LoRA + local head (mu={args.mu})")
    print("=" * 60)

    gm4 = SingleLoRAClassifier(copy.deepcopy(base), rank=args.rank * 2, max_num_labels=max_labels).to(device)
    pc_head4 = {k: copy.deepcopy(gm4.classifier.state_dict()) for k in range(NC)}

    res4 = []
    t0 = time.time()
    for t in range(args.num_rounds):
        global_lora_params = {f"lora_layers.{n}": p.detach().clone() for n, p in gm4.lora_layers.named_parameters()}
        cms = []
        for k in range(NC):
            lc = copy.deepcopy(gm4)
            lc.classifier.load_state_dict(pc_head4[k])
            train_fedprox_lora_only(lc, tokenized_data[k], args.lr, args.local_epochs,
                                    device, global_lora_params, mu=args.mu, batch_size=args.batch_size)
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
    all_results['fedprox_localhead'] = res4
    best4 = max(r['global'] for r in res4)
    print(f"  [fedprox_localhead] Best: {best4:.4f} | Final: {res4[-1]['global']:.4f} | Worst: {res4[-1]['worst']:.4f} | Time: {time.time()-t0:.0f}s")

    # [5] FedProx+LoRA + shared head
    print("\n" + "=" * 60)
    print(f">>> [5] FedProx+LoRA + shared head (mu={args.mu})")
    print("=" * 60)

    gm5 = SingleLoRAClassifier(copy.deepcopy(base), rank=args.rank * 2, max_num_labels=max_labels).to(device)
    res5 = []
    t0 = time.time()
    for t in range(args.num_rounds):
        gp = [(n, p.detach().clone()) for n, p in gm5.named_parameters()]
        cms = []
        for k in range(NC):
            lc = copy.deepcopy(gm5)
            train_fedprox(lc, tokenized_data[k], args.lr, args.local_epochs,
                          device, gp, mu=args.mu, batch_size=args.batch_size)
            cms.append(lc)
        naive_fedavg_real(gm5, cms, device, is_moe=False)
        accs, da = eval_all_clients(gm5, client_test_data, client_domains, device, False)
        ga, w = np.mean(list(accs.values())), min(accs.values())
        res5.append({'global': ga, 'worst': w, 'per_client': accs})
        if t % 5 == 0 or t == args.num_rounds - 1:
            print_round(t, accs, da)
        del cms
        torch.cuda.empty_cache()
    all_results['fedprox_sharedhead'] = res5
    best5 = max(r['global'] for r in res5)
    print(f"  [fedprox_sharedhead] Best: {best5:.4f} | Final: {res5[-1]['global']:.4f} | Worst: {res5[-1]['worst']:.4f} | Time: {time.time()-t0:.0f}s")

    # [6] FedAvg+LoRA + local head
    print("\n" + "=" * 60)
    print(">>> [6] FedAvg+LoRA + local head")
    print("=" * 60)

    gm6 = SingleLoRAClassifier(copy.deepcopy(base), rank=args.rank * 2, max_num_labels=max_labels).to(device)
    pc_head6 = {k: copy.deepcopy(gm6.classifier.state_dict()) for k in range(NC)}

    res6 = []
    t0 = time.time()
    for t in range(args.num_rounds):
        cms = []
        for k in range(NC):
            lc = copy.deepcopy(gm6)
            lc.classifier.load_state_dict(pc_head6[k])
            train_one_round(lc, tokenized_data[k], args.lr, args.local_epochs,
                            device, is_moe=False, batch_size=args.batch_size)
            pc_head6[k] = copy.deepcopy(lc.classifier.state_dict())
            cms.append(lc)
        aggregate_lora_only(gm6, cms, device)
        accs, da = eval_all_clients(gm6, client_test_data, client_domains, device, False, pc_head6)
        ga, w = np.mean(list(accs.values())), min(accs.values())
        res6.append({'global': ga, 'worst': w, 'per_client': accs})
        if t % 5 == 0 or t == args.num_rounds - 1:
            print_round(t, accs, da)
        del cms
        torch.cuda.empty_cache()
    all_results['fedavg_lora_localhead'] = res6
    best6 = max(r['global'] for r in res6)
    print(f"  [fedavg_lora_localhead] Best: {best6:.4f} | Final: {res6[-1]['global']:.4f} | Worst: {res6[-1]['worst']:.4f} | Time: {time.time()-t0:.0f}s")

    # [7] FedAvg+LoRA + shared head
    print("\n" + "=" * 60)
    print(">>> [7] FedAvg+LoRA + shared head")
    print("=" * 60)

    gm7 = SingleLoRAClassifier(copy.deepcopy(base), rank=args.rank * 2, max_num_labels=max_labels).to(device)
    res7 = []
    t0 = time.time()
    for t in range(args.num_rounds):
        cms = []
        for k in range(NC):
            lc = copy.deepcopy(gm7)
            train_one_round(lc, tokenized_data[k], args.lr, args.local_epochs,
                            device, is_moe=False, batch_size=args.batch_size)
            cms.append(lc)
        naive_fedavg_real(gm7, cms, device, is_moe=False)
        accs, da = eval_all_clients(gm7, client_test_data, client_domains, device, False)
        ga, w = np.mean(list(accs.values())), min(accs.values())
        res7.append({'global': ga, 'worst': w, 'per_client': accs})
        if t % 5 == 0 or t == args.num_rounds - 1:
            print_round(t, accs, da)
        del cms
        torch.cuda.empty_cache()
    all_results['fedavg_lora_sharedhead'] = res7
    best7 = max(r['global'] for r in res7)
    print(f"  [fedavg_lora_sharedhead] Best: {best7:.4f} | Final: {res7[-1]['global']:.4f} | Worst: {res7[-1]['worst']:.4f} | Time: {time.time()-t0:.0f}s")

    # Summary
    print("\n" + "=" * 74)
    print("FAIR COMPARISON RESULTS")
    print("=" * 74)
    summary = [
        ("Ours (local router+head+expertwise)", "ours"),
        ("FedAvg+MoE + local head", "fedavg_moe_localhead"),
        ("FedAvg+MoE + shared head", "fedavg_moe_sharedhead"),
        ("FedProx+LoRA + local head", "fedprox_localhead"),
        ("FedProx+LoRA + shared head", "fedprox_sharedhead"),
        ("FedAvg+LoRA + local head", "fedavg_lora_localhead"),
        ("FedAvg+LoRA + shared head", "fedavg_lora_sharedhead"),
    ]

    print(f"  {'Method':<40} {'Best':>7} {'Final':>7} {'Worst':>7} {'Last5':>7}")
    print("  " + "-" * 70)
    for name, key in summary:
        r = all_results[key]
        best = max(x['global'] for x in r)
        final = r[-1]['global']
        worst = r[-1]['worst']
        last5 = np.mean([x['global'] for x in r[-5:]])
        print(f"  {name:<40} {best:>7.4f} {final:>7.4f} {worst:>7.4f} {last5:>7.4f}")

    print("\n  --- Ablation: local head effect ---")
    for base_name, sh_key, lh_key in [
        ("FedAvg+MoE", "fedavg_moe_sharedhead", "fedavg_moe_localhead"),
        ("FedProx+LoRA", "fedprox_sharedhead", "fedprox_localhead"),
        ("FedAvg+LoRA", "fedavg_lora_sharedhead", "fedavg_lora_localhead"),
    ]:
        sh_best = max(x['global'] for x in all_results[sh_key])
        lh_best = max(x['global'] for x in all_results[lh_key])
        print(f"  {base_name}: shared {sh_best:.4f} -> local {lh_best:.4f} ({(lh_best - sh_best) * 100:+.2f}%)")

    print("\n  --- Key comparison (all with local head) ---")
    ours_best = max(x['global'] for x in all_results['ours'])
    for name, key in [
        ("FedAvg+MoE+localhead", "fedavg_moe_localhead"),
        ("FedProx+LoRA+localhead", "fedprox_localhead"),
        ("FedAvg+LoRA+localhead", "fedavg_lora_localhead"),
    ]:
        other = max(x['global'] for x in all_results[key])
        print(f"  Ours vs {name}: {(ours_best - other) * 100:+.2f}%")

    os.makedirs('results', exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    path = f'results/fair_v4_{args.backbone.replace('-', '_')}_{ts}.json'
    with open(path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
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
    p.add_argument('--backbone', type=str, default='roberta-base', choices=['roberta-base', 'roberta-large'])
    args = p.parse_args()
    main(args)

