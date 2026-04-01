"""
==========================================================================
REAL DATA VALIDATION — Skip Synthetic, Go Straight to Real NLU
==========================================================================

WHY SYNTHETIC FAILED:
- Local-only ≈ 100%, so federation has zero value → can't test aggregation
- Router can't learn meaningful routing from low-dimensional synthetic vectors
- LoRA weight interference is negligible in small models

WHY REAL DATA WILL BE DIFFERENT:
- Single client has LIMITED data → federation actually helps
- LLM hidden states carry rich semantic signal → Router CAN differentiate
- LoRA adaptations for different NLP tasks genuinely conflict in weight space

SETUP (requires ~16GB GPU):
  pip install transformers datasets peft accelerate torch

DESIGN:
  Base model: RoBERTa-base (125M params) — much faster than LLaMA but
  still shows real LoRA weight interference

  Non-IID partition: 4 GLUE tasks distributed across 8 clients
    - Domain 0 (sentiment): SST-2 → Clients 0, 4
    - Domain 1 (NLI):       MNLI  → Clients 1, 5
    - Domain 2 (paraphrase): QQP  → Clients 2, 6
    - Domain 3 (NLI-small): QNLI  → Clients 3, 7

  Each client gets only 500 samples (realistic for FL)

  This creates REAL weight interference: LoRA adapted for sentiment
  analysis conflicts with LoRA adapted for NLI when averaged.

RUN:
  python real_data_validate.py --num_rounds 20 --samples_per_client 500

EXPECTED TIME: ~2-4 hours on single A100/3090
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
from collections import defaultdict


def setup_datasets(samples_per_client=500, seed=42):
    """
    Load 4 GLUE tasks and partition across 8 clients.
    Each domain has 2 clients with the same task but different data splits.
    Also loads validation data for proper evaluation (not train acc!).
    """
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

    client_data = {}
    client_domains = {}
    test_data = {}  # Per-domain validation data for evaluation

    for domain_id, task_info in tasks.items():
        print(f"Loading {task_info['name']}...")
        ds_train = load_dataset(task_info['dataset'], task_info['config'], split='train')
        ds_val = load_dataset(task_info['dataset'], task_info['config'],
                              split=task_info['val_split'])

        # Shuffle train and split into 2 clients
        indices = rng.permutation(len(ds_train))

        for i, client_id in enumerate([domain_id, domain_id + 4]):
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
            print(f"  Client {client_id}: {task_info['name']}, {len(subset)} train samples")

        # Validation data: take up to 500 samples per domain for eval
        val_indices = rng.permutation(len(ds_val))[:min(500, len(ds_val))].tolist()
        test_data[domain_id] = {
            'data': ds_val.select(val_indices),
            'task': task_info,
            'domain': domain_id,
        }
        print(f"  {task_info['name']} val: {len(test_data[domain_id]['data'])} samples")

    return client_data, client_domains, tasks, test_data


def tokenize_data(client_data, tokenizer, max_length=128):
    """Tokenize all client data."""
    tokenized = {}

    for client_id, info in client_data.items():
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

        encoded = tokenizer(
            texts, padding='max_length', truncation=True,
            max_length=max_length, return_tensors='pt'
        )

        tokenized[client_id] = {
            'input_ids': encoded['input_ids'],
            'attention_mask': encoded['attention_mask'],
            'labels': torch.tensor(labels, dtype=torch.long),
            'domain': info['domain'],
            'task_name': task['name'],
            'num_labels': task['num_labels'],
        }

    return tokenized


# ============================================================
# Model: RoBERTa + MoE LoRA
# ============================================================

class LoRALayer(nn.Module):
    """Single LoRA adapter for a linear layer."""

    def __init__(self, in_features, out_features, rank=8):
        super().__init__()
        self.A = nn.Linear(in_features, rank, bias=False)
        self.B = nn.Linear(rank, out_features, bias=False)
        nn.init.kaiming_uniform_(self.A.weight)
        nn.init.zeros_(self.B.weight)
        self.scale = 8.0 / rank  # alpha / rank

    def forward(self, x):
        return self.B(self.A(x)) * self.scale


class MoELoRALayer(nn.Module):
    """Replace a single attention projection with MoE of LoRA experts."""

    def __init__(self, original_linear, num_experts=4, rank=8, top_k=2):
        super().__init__()
        self.original = original_linear
        self.original.requires_grad_(False)

        in_f = original_linear.in_features
        out_f = original_linear.out_features
        self.num_experts = num_experts
        self.top_k = top_k

        self.experts = nn.ModuleList([
            LoRALayer(in_f, out_f, rank) for _ in range(num_experts)
        ])
        self.router = nn.Sequential(
            nn.Linear(in_f, 32),
            nn.ReLU(),
            nn.Linear(32, num_experts),
        )

    def forward(self, x):
        base_out = self.original(x)

        # Pool over sequence for routing decision
        if x.dim() == 3:
            route_input = x.mean(dim=1)  # [B, D]
        else:
            route_input = x

        logits = self.router(route_input)  # [B, M]
        if self.training:
            logits = logits + torch.randn_like(logits) * 0.1

        # Store for later collection (don't return — RoBERTa expects a tensor)
        self._last_router_logits = logits

        probs = torch.softmax(logits, dim=-1)
        topk_vals, topk_idx = torch.topk(probs, self.top_k, dim=-1)
        topk_w = topk_vals / (topk_vals.sum(-1, keepdim=True) + 1e-8)

        # Store routing decisions for expert usage tracking
        self._last_topk_idx = topk_idx.detach()

        # Compute expert outputs
        moe_out = torch.zeros_like(base_out)
        for ki in range(self.top_k):
            for m in range(self.num_experts):
                mask = (topk_idx[:, ki] == m)
                if mask.any():
                    expert_out = self.experts[m](x[mask])
                    w = topk_w[mask, ki]
                    if x.dim() == 3:
                        w = w.unsqueeze(-1).unsqueeze(-1)
                    else:
                        w = w.unsqueeze(-1)
                    moe_out[mask] += w * expert_out

        # Return ONLY the tensor — RoBERTa attention expects a plain tensor
        return base_out + moe_out


class MoEClassifier(nn.Module):
    """Wrapper: frozen RoBERTa + MoE LoRA on query/value projections + task head."""

    def __init__(self, base_model, num_experts=4, rank=8, top_k=2, max_num_labels=3):
        super().__init__()
        self.base = base_model
        self.base.requires_grad_(False)

        self.num_experts = num_experts
        self.moe_layers = nn.ModuleList()

        # Inject MoE LoRA into attention layers (query and value)
        for layer in self.base.encoder.layer:
            q_moe = MoELoRALayer(layer.attention.self.query, num_experts, rank, top_k)
            v_moe = MoELoRALayer(layer.attention.self.value, num_experts, rank, top_k)
            layer.attention.self.query = q_moe
            layer.attention.self.value = v_moe
            self.moe_layers.extend([q_moe, v_moe])

        hidden_size = base_model.config.hidden_size
        self.classifier = nn.Linear(hidden_size, max_num_labels)

    def forward(self, input_ids, attention_mask, num_labels=None):
        outputs = self.base(input_ids=input_ids, attention_mask=attention_mask)
        pooled = outputs.last_hidden_state[:, 0]  # CLS token
        logits = self.classifier(pooled)

        if num_labels is not None and num_labels < logits.size(-1):
            logits = logits[:, :num_labels]

        return logits

    def get_router_logits(self):
        """Collect router logits stored during the last forward pass."""
        all_logits = []
        for moe_layer in self.moe_layers:
            if hasattr(moe_layer, '_last_router_logits'):
                all_logits.append(moe_layer._last_router_logits)
        return all_logits

    def get_expert_usage(self):
        """Get per-expert activation counts from the last forward pass."""
        counts = torch.zeros(self.num_experts)
        for moe_layer in self.moe_layers:
            if hasattr(moe_layer, '_last_topk_idx'):
                for m in range(self.num_experts):
                    counts[m] += (moe_layer._last_topk_idx == m).sum().item()
        return counts

    def get_trainable_params(self):
        """Return only the trainable parameters (MoE experts + router + classifier)."""
        params = []
        for moe in self.moe_layers:
            params.extend(moe.experts.parameters())
            params.extend(moe.router.parameters())
        params.extend(self.classifier.parameters())
        return params

    def get_expert_states(self):
        """Extract expert states for aggregation."""
        states = {}
        for i, moe in enumerate(self.moe_layers):
            for m in range(self.num_experts):
                key = f"layer_{i}_expert_{m}"
                states[key] = copy.deepcopy(moe.experts[m].state_dict())
        return states

    def get_router_states(self):
        states = {}
        for i, moe in enumerate(self.moe_layers):
            key = f"layer_{i}_router"
            states[key] = copy.deepcopy(moe.router.state_dict())
        return states

    def load_expert_states(self, states):
        for i, moe in enumerate(self.moe_layers):
            for m in range(self.num_experts):
                key = f"layer_{i}_expert_{m}"
                if key in states:
                    moe.experts[m].load_state_dict(states[key])

    def load_router_states(self, states):
        for i, moe in enumerate(self.moe_layers):
            key = f"layer_{i}_router"
            if key in states:
                moe.router.load_state_dict(states[key])

    def get_cls_hidden(self, input_ids, attention_mask):
        """Get CLS hidden state from base model (for prototype computation)."""
        with torch.no_grad():
            outputs = self.base(input_ids=input_ids, attention_mask=attention_mask)
            return outputs.last_hidden_state[:, 0]  # [B, hidden_size]

    def compute_expert_prototypes(self, input_ids, attention_mask, device):
        """
        Compute per-expert semantic prototypes from CLS hidden states.

        After a forward pass, each sample has been routed to Top-K experts.
        The prototype for expert m = mean CLS hidden state of all samples
        that were routed to expert m.

        Returns:
            prototypes: [num_experts, hidden_size]
            counts: [num_experts] — how many samples were routed to each expert
        """
        self.eval()
        use_amp = (device == 'cuda')
        with torch.no_grad(), torch.amp.autocast('cuda', enabled=use_amp):
            # Forward to populate routing decisions
            _ = self(input_ids, attention_mask)
            cls_h = self.base(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]

            hidden_size = cls_h.size(-1)
            prototypes = torch.zeros(self.num_experts, hidden_size, device=device)
            counts = torch.zeros(self.num_experts, device=device)

            # Aggregate routing decisions across all MoE layers
            for moe_layer in self.moe_layers:
                if hasattr(moe_layer, '_last_topk_idx'):
                    topk_idx = moe_layer._last_topk_idx  # [B, top_k]
                    for m in range(self.num_experts):
                        mask = (topk_idx == m).any(dim=-1)  # [B]
                        if mask.any():
                            prototypes[m] += cls_h[mask].sum(dim=0)
                            counts[m] += mask.sum()

            # Normalize to mean
            for m in range(self.num_experts):
                if counts[m] > 0:
                    prototypes[m] /= counts[m]

        self.train()
        return prototypes.float(), counts


# ============================================================
# Single LoRA baseline (no MoE)
# ============================================================

class SingleLoRAClassifier(nn.Module):
    """Frozen RoBERTa + single LoRA on query/value + task head."""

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
            self.lora_layers.extend([q_lora, v_lora])

            # Store original linears and wrap forward
            layer.attention.self._orig_query = layer.attention.self.query
            layer.attention.self._orig_value = layer.attention.self.value
            layer.attention.self._q_lora = q_lora
            layer.attention.self._v_lora = v_lora

        hidden_size = base_model.config.hidden_size
        self.classifier = nn.Linear(hidden_size, max_num_labels)

        # Monkey-patch the attention forward to include LoRA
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
                    # Expose these for compatibility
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
        params = list(self.lora_layers.parameters()) + list(self.classifier.parameters())
        return params


# ============================================================
# FedLEASE baseline (NeurIPS 2025)
# ============================================================
# Phase 1: Each client trains a single LoRA for a few epochs (probe)
# Phase 2: Server clusters clients by cosine similarity of LoRA B matrices
# Phase 3: Build MoE model where each expert is initialized from cluster avg
# Phase 4: Each client only trains its assigned expert; within-cluster aggregation
# ============================================================

class FedLEASEMoELayer(nn.Module):
    """MoE LoRA layer for FedLEASE: each client trains only its assigned expert."""

    def __init__(self, original_linear, num_experts, rank=8, top_k=2):
        super().__init__()
        self.original = original_linear
        self.original.requires_grad_(False)

        in_f = original_linear.in_features
        out_f = original_linear.out_features
        self.num_experts = num_experts
        self.top_k = top_k

        self.experts = nn.ModuleList([
            LoRALayer(in_f, out_f, rank) for _ in range(num_experts)
        ])
        # Each client gets its own router for its assigned expert
        # Router maps to (2*M - 1) outputs: assigned expert + all others
        self.router = nn.Linear(in_f, num_experts, bias=False)

        self.assigned_expert = 0  # Will be set by register_expert

    def register_expert(self, cluster_id):
        """Set which expert this client trains. Freeze all others."""
        self.assigned_expert = cluster_id
        for i, expert in enumerate(self.experts):
            for p in expert.parameters():
                p.requires_grad = (i == cluster_id)

    def forward(self, x):
        base_out = self.original(x)

        if x.dim() == 3:
            route_input = x.mean(dim=1)
        else:
            route_input = x

        logits = self.router(route_input)
        probs = torch.softmax(logits, dim=-1)
        topk_vals, topk_idx = torch.topk(probs, min(self.top_k, self.num_experts), dim=-1)
        topk_w = topk_vals / (topk_vals.sum(-1, keepdim=True) + 1e-8)

        moe_out = torch.zeros_like(base_out)
        for ki in range(topk_idx.size(-1)):
            for m in range(self.num_experts):
                mask = (topk_idx[:, ki] == m)
                if mask.any():
                    expert_out = self.experts[m](x[mask])
                    w = topk_w[mask, ki]
                    if x.dim() == 3:
                        w = w.unsqueeze(-1).unsqueeze(-1)
                    else:
                        w = w.unsqueeze(-1)
                    moe_out[mask] += w * expert_out

        return base_out + moe_out


class FedLEASEClassifier(nn.Module):
    """FedLEASE: frozen RoBERTa + cluster-assigned MoE LoRA experts."""

    def __init__(self, base_model, num_experts, rank=8, top_k=2, max_num_labels=3):
        super().__init__()
        self.base = base_model
        self.base.requires_grad_(False)
        self.num_experts = num_experts
        self.moe_layers = nn.ModuleList()

        for layer in self.base.encoder.layer:
            q_moe = FedLEASEMoELayer(layer.attention.self.query, num_experts, rank, top_k)
            v_moe = FedLEASEMoELayer(layer.attention.self.value, num_experts, rank, top_k)
            layer.attention.self.query = q_moe
            layer.attention.self.value = v_moe
            self.moe_layers.extend([q_moe, v_moe])

        hidden_size = base_model.config.hidden_size
        self.classifier = nn.Linear(hidden_size, max_num_labels)

    def register_expert(self, cluster_id):
        for moe in self.moe_layers:
            moe.register_expert(cluster_id)

    def forward(self, input_ids, attention_mask, num_labels=None):
        outputs = self.base(input_ids=input_ids, attention_mask=attention_mask)
        pooled = outputs.last_hidden_state[:, 0]
        logits = self.classifier(pooled)
        if num_labels is not None and num_labels < logits.size(-1):
            logits = logits[:, :num_labels]
        return logits

    def get_trainable_params(self):
        params = []
        for moe in self.moe_layers:
            params.extend(moe.experts.parameters())  # Only assigned expert is unfrozen
            params.extend([moe.router.weight])
        params.extend(self.classifier.parameters())
        return [p for p in params if p.requires_grad]

    def get_cluster_expert_states(self, cluster_id):
        """Extract only the assigned expert's state for upload."""
        states = {}
        for i, moe in enumerate(self.moe_layers):
            key = f"layer_{i}_expert_{cluster_id}"
            states[key] = copy.deepcopy(moe.experts[cluster_id].state_dict())
        return states

    def get_router_states(self):
        states = {}
        for i, moe in enumerate(self.moe_layers):
            states[f"layer_{i}_router"] = {'weight': moe.router.weight.data.clone()}
        return states

    def load_expert_states_for_cluster(self, cluster_id, states):
        for i, moe in enumerate(self.moe_layers):
            key = f"layer_{i}_expert_{cluster_id}"
            if key in states:
                moe.experts[cluster_id].load_state_dict(states[key])

    def load_all_expert_states(self, all_states):
        """Load expert states for ALL clusters."""
        for key, state in all_states.items():
            parts = key.split('_expert_')
            layer_idx = int(parts[0].split('_')[1])
            expert_idx = int(parts[1])
            self.moe_layers[layer_idx].experts[expert_idx].load_state_dict(state)

    def load_router_states(self, states):
        for i, moe in enumerate(self.moe_layers):
            key = f"layer_{i}_router"
            if key in states:
                moe.router.weight.data.copy_(states[key]['weight'])


def fedlease_probe_phase(base_model, tokenized_data, num_clients, lr, epochs,
                         device, rank, max_labels, batch_size):
    """
    FedLEASE Phase 1: Each client trains a single LoRA independently.
    Returns per-client LoRA B matrices for clustering.
    """
    print("  [Probe] Training single LoRA per client...")
    client_B_params = []

    for k in range(num_clients):
        probe_model = SingleLoRAClassifier(
            copy.deepcopy(base_model), rank=rank, max_num_labels=max_labels
        ).to(device)

        train_one_round(probe_model, tokenized_data[k], lr, epochs, device,
                        is_moe=False, batch_size=batch_size)

        # Extract LoRA B weight matrices (flattened)
        B_flat = []
        for i, lora_layer in enumerate(probe_model.lora_layers):
            B_flat.append(lora_layer.B.weight.data.detach().cpu().view(-1))
        client_B_params.append(B_flat)

        del probe_model
        torch.cuda.empty_cache()

    return client_B_params


def fedlease_cluster_clients(client_B_params, max_experts=8):
    """
    FedLEASE Phase 2: Cluster clients by cosine similarity of LoRA B matrices.
    Uses silhouette score to find optimal number of clusters.
    """
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import silhouette_score

    n = len(client_B_params)
    num_layers = len(client_B_params[0])

    # Build distance matrix
    dist_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            dist = 0.0
            for l in range(num_layers):
                Bi = client_B_params[i][l]
                Bj = client_B_params[j][l]
                cos_sim = torch.dot(Bi, Bj) / (torch.norm(Bi) * torch.norm(Bj) + 1e-8)
                dist += (1 - cos_sim.item())
            dist_matrix[i, j] = dist / num_layers

    # Find optimal k via silhouette
    best_score = -2.0
    best_k = 2
    best_labels = np.zeros(n, dtype=int)

    for k in range(2, min(n, max_experts + 1)):
        clustering = AgglomerativeClustering(
            n_clusters=k, metric='precomputed', linkage='average'
        )
        labels = clustering.fit_predict(dist_matrix)
        score = silhouette_score(dist_matrix, labels, metric='precomputed')
        print(f"    K={k}, Silhouette={score:.4f}")
        if score > best_score:
            best_score = score
            best_k = k
            best_labels = labels

    print(f"  [Cluster] Optimal K={best_k} (score={best_score:.4f})")

    # Print cluster assignments
    for c in range(best_k):
        members = [i for i, l in enumerate(best_labels) if l == c]
        print(f"    Cluster {c}: clients {members}")

    return best_labels.tolist(), best_k


def fedlease_within_cluster_aggregate(global_model, client_models, client_clusters,
                                      num_experts, tokenized_data, device):
    """
    FedLEASE aggregation: for each cluster, average only that cluster's
    assigned expert across clients in the cluster.
    """
    for cluster_id in range(num_experts):
        members = [k for k, c in enumerate(client_clusters) if c == cluster_id]
        if not members:
            continue

        # Weighted average by dataset size (all same here, so uniform)
        states_list = [client_models[k].get_cluster_expert_states(cluster_id) for k in members]
        avg_states = {}
        for key in states_list[0]:
            avg = {}
            for pn in states_list[0][key]:
                avg[pn] = sum(s[key][pn].to(device) for s in states_list) / len(states_list)
            avg_states[key] = avg

        global_model.load_expert_states_for_cluster(cluster_id, avg_states)

    # Router: average within each cluster
    for cluster_id in range(num_experts):
        members = [k for k, c in enumerate(client_clusters) if c == cluster_id]
        if not members:
            continue
        router_states_list = [client_models[k].get_router_states() for k in members]
        avg_router = {}
        for key in router_states_list[0]:
            avg = {}
            for pn in router_states_list[0][key]:
                avg[pn] = sum(s[key][pn].to(device) for s in router_states_list) / len(router_states_list)
            avg_router[key] = avg
        global_model.load_router_states(avg_router)

    # Classifier: average across ALL clients
    n = len(client_models)
    cls_states = [m.classifier.state_dict() for m in client_models]
    avg_cls = {}
    for key in cls_states[0]:
        avg_cls[key] = sum(s[key].to(device) for s in cls_states) / n
    global_model.classifier.load_state_dict(avg_cls)


def train_one_round_fedlease(model, data, lr, epochs, device, batch_size=32):
    """Train FedLEASE model — only the assigned expert is unfrozen."""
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
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optimizer)
            scaler.update()


def evaluate_fedlease(model, data, device):
    model.eval()
    model.to(device)
    input_ids = data['input_ids'].to(device)
    attn_mask = data['attention_mask'].to(device)
    labels = data['labels'].to(device)
    num_labels = data['num_labels']
    use_amp = (device == 'cuda')
    with torch.no_grad(), torch.amp.autocast('cuda', enabled=use_amp):
        logits = model(input_ids, attn_mask, num_labels=num_labels)
        pred = logits.argmax(-1)
        acc = (pred == labels).float().mean().item()
    return acc


def train_one_round(model, data, lr, epochs, device, is_moe=True, batch_size=32,
                    global_prototypes=None, lambda_align=0.1, lambda_lb=0.05):
    """
    Train on client's local data for several epochs.

    For MoE models, adds:
    - Prototype alignment loss: keeps expert semantics consistent with global prototypes
    - Load balancing loss: prevents router collapse
    """
    model.train()
    model.to(device)

    input_ids = data['input_ids'].to(device)
    attn_mask = data['attention_mask'].to(device)
    labels = data['labels'].to(device)
    num_labels = data['num_labels']

    if is_moe:
        params = model.get_trainable_params()
    else:
        params = model.get_trainable_params()

    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler('cuda', enabled=(device == 'cuda'))
    use_amp = (device == 'cuda')

    n = input_ids.size(0)
    num_experts = model.num_experts if is_moe else 0

    for epoch in range(epochs):
        perm = torch.randperm(n, device=device)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            idx = perm[start:end]

            optimizer.zero_grad()

            with torch.amp.autocast('cuda', enabled=use_amp):
                logits = model(input_ids[idx], attn_mask[idx], num_labels=num_labels)
                loss = criterion(logits, labels[idx])

                if is_moe:
                    # --- Load balancing loss ---
                    # Collect router logits from all MoE layers
                    router_logits_list = model.get_router_logits()
                    loss_lb = torch.tensor(0.0, device=device)
                    for rl in router_logits_list:
                        probs = torch.softmax(rl, dim=-1)  # [B, M]
                        # Fraction of tokens assigned to each expert
                        expert_idx = probs.argmax(dim=-1)
                        f = torch.zeros(num_experts, device=device)
                        for m in range(num_experts):
                            f[m] = (expert_idx == m).float().mean()
                        P = probs.mean(dim=0)
                        loss_lb = loss_lb + num_experts * (f * P).sum()
                        # Entropy bonus
                        avg_p = probs.mean(dim=0)
                        entropy = -(avg_p * torch.log(avg_p + 1e-8)).sum()
                        max_ent = np.log(num_experts)
                        loss_lb = loss_lb + (max_ent - entropy) / max_ent

                    loss_lb = lambda_lb * loss_lb / max(len(router_logits_list), 1)
                    loss = loss + loss_lb

                    # --- Prototype alignment loss ---
                    if global_prototypes is not None and lambda_align > 0:
                        # Compute local prototypes from current batch CLS hidden states
                        with torch.no_grad():
                            cls_h = model.base(
                                input_ids=input_ids[idx],
                                attention_mask=attn_mask[idx]
                            ).last_hidden_state[:, 0]  # [B, hidden]

                        hidden_size = cls_h.size(-1)
                        local_protos = torch.zeros(num_experts, hidden_size, device=device)
                        counts = torch.zeros(num_experts, device=device)

                        for moe_layer in model.moe_layers:
                            if hasattr(moe_layer, '_last_topk_idx'):
                                topk_idx = moe_layer._last_topk_idx  # [B, top_k]
                                for m in range(num_experts):
                                    mask = (topk_idx == m).any(dim=-1)
                                    if mask.any():
                                        local_protos[m] += cls_h[mask].sum(dim=0)
                                        counts[m] += mask.sum()

                        for m in range(num_experts):
                            if counts[m] > 0:
                                local_protos[m] /= counts[m]

                        # Cosine distance weighted by usage
                        gp = global_prototypes.to(device)
                        local_n = F.normalize(local_protos, dim=-1)
                        global_n = F.normalize(gp, dim=-1)
                        w = counts / (counts.sum() + 1e-8)
                        loss_align = lambda_align * (
                                w * (1 - (local_n * global_n).sum(dim=-1))
                        ).sum()
                        loss = loss + loss_align

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optimizer)
            scaler.update()


def evaluate_model(model, data, device, is_moe=True):
    model.eval()
    model.to(device)

    input_ids = data['input_ids'].to(device)
    attn_mask = data['attention_mask'].to(device)
    labels = data['labels'].to(device)
    num_labels = data['num_labels']

    use_amp = (device == 'cuda')
    with torch.no_grad(), torch.amp.autocast('cuda', enabled=use_amp):
        logits = model(input_ids, attn_mask, num_labels=num_labels)
        pred = logits.argmax(-1)
        acc = (pred == labels).float().mean().item()

    return acc


# ============================================================
# Aggregation
# ============================================================

def get_client_expert_usage(model, data, device, num_experts):
    """Run a forward pass to get expert activation counts for this client."""
    model.eval()
    model.to(device)
    use_amp = (device == 'cuda')
    with torch.no_grad(), torch.amp.autocast('cuda', enabled=use_amp):
        input_ids = data['input_ids'].to(device)
        attn_mask = data['attention_mask'].to(device)
        _ = model(input_ids, attn_mask, num_labels=data['num_labels'])
        counts = model.get_expert_usage()
    return counts


def expert_wise_aggregate_real(global_model, client_models, client_data,
                               num_experts, device):
    """
    Expert-wise aggregation using ACTUAL routing activation counts.

    For each expert m across each MoE layer:
      - Compute how much each client activated expert m
      - Only aggregate expert m's parameters from clients that used it
      - Weight by activation count

    This is the CORE difference from FedAvg: experts that were specialized
    for medical data only get averaged with other medical clients' updates.
    """
    n_clients = len(client_models)

    # Step 1: Get expert usage per client
    client_expert_counts = []
    for k in range(n_clients):
        counts = get_client_expert_usage(
            client_models[k], client_data[k], device, num_experts
        )
        client_expert_counts.append(counts)

    # Step 2: Expert-wise aggregation
    # For each (layer, expert) pair, collect states weighted by usage
    all_expert_keys = client_models[0].get_expert_states().keys()

    avg_expert_states = {}
    for key in all_expert_keys:
        # key looks like "layer_0_expert_2"
        # Extract expert index
        expert_idx = int(key.split('_expert_')[-1])

        # Collect states from clients that used this expert
        states = []
        weights = []
        for k in range(n_clients):
            usage = client_expert_counts[k][expert_idx].item()
            if usage > 0:  # Only include clients that activated this expert
                states.append(client_models[k].get_expert_states()[key])
                weights.append(usage)

        if not states:
            # No client used this expert — keep global state
            avg_expert_states[key] = global_model.get_expert_states()[key]
            continue

        total_w = sum(weights)
        avg = {}
        for param_name in states[0]:
            avg[param_name] = sum(
                (w / total_w) * s[param_name].to(device)
                for w, s in zip(weights, states)
            )
        avg_expert_states[key] = avg

    global_model.load_expert_states(avg_expert_states)

    # Step 3: Router — expert-aware aggregation
    # The router is Sequential(Linear(in_f,32), ReLU, Linear(32, num_experts)).
    # The last layer's output dim corresponds to experts, so its rows should be
    # aggregated per-expert using the same usage weights as expert parameters.
    # The first layer is a shared feature extractor — use usage-weighted average.
    all_router_states = [m.get_router_states() for m in client_models]

    # Precompute per-client total usage as overall weight for shared layers
    client_total_usage = torch.tensor(
        [c.sum().item() for c in client_expert_counts], device=device
    )
    client_total_usage = client_total_usage / (client_total_usage.sum() + 1e-8)

    avg_router = {}
    for key in all_router_states[0]:
        avg = {}
        for param_name in all_router_states[0][key]:
            param_stack = torch.stack(
                [s[key][param_name].to(device) for s in all_router_states]
            )  # [n_clients, ...]

            # Last Linear layer: "2.weight" shape [num_experts, 32],
            #                     "2.bias"   shape [num_experts]
            # Aggregate each expert's row using only clients that activated it
            if param_name.startswith('2.'):
                out_dim = param_stack.shape[1]  # num_experts
                agg = torch.zeros_like(param_stack[0])
                for m in range(out_dim):
                    ws = []
                    idxs = []
                    for k in range(n_clients):
                        usage = client_expert_counts[k][m].item()
                        if usage > 0:
                            ws.append(usage)
                            idxs.append(k)
                    if not idxs:
                        # No client used this expert — keep global
                        agg[m] = global_model.get_router_states()[key][param_name][m].to(device)
                    else:
                        total_w = sum(ws)
                        agg[m] = sum(
                            (w / total_w) * param_stack[k][m]
                            for w, k in zip(ws, idxs)
                        )
                avg[param_name] = agg
            else:
                # First Linear layer (shared feature extractor):
                # weight by each client's total expert activation
                avg[param_name] = (
                        client_total_usage.view(-1, *([1] * (param_stack.dim() - 1)))
                        * param_stack
                ).sum(dim=0)

        avg_router[key] = avg
    global_model.load_router_states(avg_router)

    # Step 4: Classifier — average across all
    cls_states = [m.classifier.state_dict() for m in client_models]
    avg_cls = {}
    for k in cls_states[0]:
        avg_cls[k] = sum(s[k].to(device) for s in cls_states) / n_clients
    global_model.classifier.load_state_dict(avg_cls)

    return client_expert_counts


def naive_fedavg_real(global_model, client_models, device, is_moe=True):
    """Standard FedAvg: average all trainable parameters."""
    n = len(client_models)

    if is_moe:
        # Average all expert states together
        all_es = [m.get_expert_states() for m in client_models]
        avg_es = {}
        for key in all_es[0]:
            avg = {}
            for pn in all_es[0][key]:
                avg[pn] = sum(s[key][pn].to(device) for s in all_es) / n
            avg_es[key] = avg
        global_model.load_expert_states(avg_es)

        # Router
        all_rs = [m.get_router_states() for m in client_models]
        avg_rs = {}
        for key in all_rs[0]:
            avg = {}
            for pn in all_rs[0][key]:
                avg[pn] = sum(s[key][pn].to(device) for s in all_rs) / n
            avg_rs[key] = avg
        global_model.load_router_states(avg_rs)

        # Classifier
        cls_states = [m.classifier.state_dict() for m in client_models]
        avg_cls = {}
        for k in cls_states[0]:
            avg_cls[k] = sum(s[k].to(device) for s in cls_states) / n
        global_model.classifier.load_state_dict(avg_cls)
    else:
        # For single LoRA: average lora_layers + classifier
        all_lora = [m.lora_layers.state_dict() for m in client_models]
        avg_lora = {}
        for k in all_lora[0]:
            avg_lora[k] = sum(s[k].to(device) for s in all_lora) / n
        global_model.lora_layers.load_state_dict(avg_lora)

        cls_states = [m.classifier.state_dict() for m in client_models]
        avg_cls = {}
        for k in cls_states[0]:
            avg_cls[k] = sum(s[k].to(device) for s in cls_states) / n
        global_model.classifier.load_state_dict(avg_cls)


# ============================================================
# Main
# ============================================================

def main(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    print(f"Config: {vars(args)}")

    # 1. Load data (now returns test_data too)
    print("\n=== Loading datasets ===")
    client_data_raw, client_domains, tasks, test_data_raw = setup_datasets(
        args.samples_per_client, args.seed
    )

    # 2. Setup tokenizer and model
    print("\n=== Loading RoBERTa ===")
    from transformers import RobertaTokenizer, RobertaModel

    tokenizer = RobertaTokenizer.from_pretrained('roberta-base')

    print("Tokenizing data...")
    tokenized_data = tokenize_data(client_data_raw, tokenizer, args.max_length)

    # Tokenize test/validation data (per domain)
    tokenized_test = tokenize_data(test_data_raw, tokenizer, args.max_length)

    # Map client_id -> test data (clients sharing a domain share the same test set)
    # client 0,4 -> domain 0 (sst2); client 1,5 -> domain 1 (mnli); etc.
    client_test_data = {}
    for client_id in range(8):
        domain_id = client_domains[client_id]
        client_test_data[client_id] = tokenized_test[domain_id]

    parts = []
    for d in tokenized_test:
        n = tokenized_test[d]["labels"].size(0)
        parts.append(f"domain {d}: {n} samples")
    print(f"  Test data: {', '.join(parts)}")
    # Max labels across all tasks
    max_labels = max(t['num_labels'] for t in tasks.values())

    # 3. Run experiments
    results = {}

    # === Method 1: Expert-wise MoE ===
    print("\n" + "=" * 60)
    print(">>> [OURS] Expert-wise MoE LoRA")
    print("=" * 60)

    base = RobertaModel.from_pretrained('roberta-base')
    global_moe = MoEClassifier(
        copy.deepcopy(base), args.num_experts, args.rank, args.top_k, max_labels
    ).to(device)

    results['ours'] = []
    global_prototypes = None  # Will be initialized after first round

    for t in range(args.num_rounds):
        client_models = []
        client_local_protos = []
        client_proto_counts = []

        for k in range(8):
            local = copy.deepcopy(global_moe)
            train_one_round(local, tokenized_data[k], args.lr, args.local_epochs,
                            device, is_moe=True, batch_size=args.batch_size,
                            global_prototypes=global_prototypes if (t > 0 and args.lambda_align > 0) else None,
                            lambda_align=args.lambda_align, lambda_lb=args.lambda_lb)
            client_models.append(local)

            # Compute this client's local prototypes after training
            if args.lambda_align > 0:
                lp, lc = local.compute_expert_prototypes(
                    tokenized_data[k]['input_ids'].to(device),
                    tokenized_data[k]['attention_mask'].to(device),
                    device
                )
                client_local_protos.append(lp.cpu())
                client_proto_counts.append(lc.cpu())

        cec = expert_wise_aggregate_real(global_moe, client_models,
                                         {k: tokenized_data[k] for k in range(8)},
                                         args.num_experts, device)

        # Update global prototypes (only if alignment is enabled)
        if args.lambda_align > 0 and client_local_protos:
            hidden_size = client_local_protos[0].size(-1)
            new_protos = torch.zeros(args.num_experts, hidden_size)
            for m in range(args.num_experts):
                ws = [client_proto_counts[k][m].item() for k in range(len(client_local_protos))]
                ps = [client_local_protos[k][m] for k in range(len(client_local_protos))]
                valid = [(w, p) for w, p in zip(ws, ps) if w > 0]
                if valid:
                    tw = sum(w for w, _ in valid)
                    new_protos[m] = sum((w / tw) * p for w, p in valid)

            if global_prototypes is None:
                global_prototypes = new_protos
            else:
                global_prototypes = 0.7 * global_prototypes + 0.3 * new_protos

        # Evaluate on all clients
        accs = {}
        for k in range(8):
            accs[k] = evaluate_model(global_moe, client_test_data[k], device, is_moe=True)

        global_acc = np.mean(list(accs.values()))
        worst = min(accs.values())
        results['ours'].append({'global': global_acc, 'per_client': accs})

        if t % 5 == 0 or t == args.num_rounds - 1:
            avg_usage = torch.stack(cec).mean(0).numpy().round(0)
            print(f"  R{t:3d} | Global: {global_acc:.4f} | Worst: {worst:.4f} | "
                  f"Avg expert usage: {avg_usage}")

        # Free memory
        del client_models
        torch.cuda.empty_cache()

    # === Method 2: FedAvg + MoE ===
    print("\n" + "=" * 60)
    print(">>> [BASELINE] FedAvg + MoE LoRA")
    print("=" * 60)

    global_moe2 = MoEClassifier(
        copy.deepcopy(base), args.num_experts, args.rank, args.top_k, max_labels
    ).to(device)

    results['fedavg_moe'] = []
    for t in range(args.num_rounds):
        client_models = []
        for k in range(8):
            local = copy.deepcopy(global_moe2)
            train_one_round(local, tokenized_data[k], args.lr, args.local_epochs,
                            device, is_moe=True, batch_size=args.batch_size,
                            global_prototypes=None, lambda_align=0.0,
                            lambda_lb=args.lambda_lb)
            client_models.append(local)

        naive_fedavg_real(global_moe2, client_models, device, is_moe=True)

        accs = {}
        for k in range(8):
            accs[k] = evaluate_model(global_moe2, client_test_data[k], device, is_moe=True)

        global_acc = np.mean(list(accs.values()))
        worst = min(accs.values())
        results['fedavg_moe'].append({'global': global_acc, 'per_client': accs})

        if t % 5 == 0 or t == args.num_rounds - 1:
            print(f"  R{t:3d} | Global: {global_acc:.4f} | Worst: {worst:.4f}")

        del client_models
        torch.cuda.empty_cache()

    # === Method 3: FedLEASE (NeurIPS 2025) ===
    print("\n" + "=" * 60)
    print(">>> [BASELINE] FedLEASE (static clustering + within-cluster agg)")
    print("=" * 60)

    # Phase 1: Probe — each client trains single LoRA
    client_B_params = fedlease_probe_phase(
        base, tokenized_data, 8, args.lr, args.local_epochs,
        device, args.rank, max_labels, args.batch_size
    )

    # Phase 2: Cluster clients by LoRA B similarity
    client_clusters, num_clusters = fedlease_cluster_clients(client_B_params)

    # Phase 3: Build FedLEASE MoE model
    global_lease = FedLEASEClassifier(
        copy.deepcopy(base), num_clusters, args.rank, args.top_k, max_labels
    ).to(device)

    print(f"  Client cluster assignments: {client_clusters}")
    print(f"  Number of experts: {num_clusters}")

    results['fedlease'] = []
    for t in range(args.num_rounds):
        client_models = []
        for k in range(8):
            local = copy.deepcopy(global_lease)
            local.register_expert(client_clusters[k])
            train_one_round_fedlease(
                local, tokenized_data[k], args.lr, args.local_epochs,
                device, batch_size=args.batch_size
            )
            client_models.append(local)

        fedlease_within_cluster_aggregate(
            global_lease, client_models, client_clusters, num_clusters,
            tokenized_data, device
        )

        accs = {}
        for k in range(8):
            eval_model = copy.deepcopy(global_lease)
            eval_model.register_expert(client_clusters[k])
            accs[k] = evaluate_fedlease(eval_model, client_test_data[k], device)
            del eval_model

        global_acc = np.mean(list(accs.values()))
        worst = min(accs.values())
        results['fedlease'].append({'global': global_acc, 'per_client': accs})

        if t % 5 == 0 or t == args.num_rounds - 1:
            print(f"  R{t:3d} | Global: {global_acc:.4f} | Worst: {worst:.4f}")

        del client_models
        torch.cuda.empty_cache()

    # === Method 4: FedAvg + Single LoRA ===
    print("\n" + "=" * 60)
    print(">>> [BASELINE] FedAvg + Single LoRA")
    print("=" * 60)

    global_single = SingleLoRAClassifier(
        copy.deepcopy(base), rank=args.rank * 2, max_num_labels=max_labels
    ).to(device)

    results['fedavg_lora'] = []
    for t in range(args.num_rounds):
        client_models = []
        for k in range(8):
            local = copy.deepcopy(global_single)
            train_one_round(local, tokenized_data[k], args.lr, args.local_epochs,
                            device, is_moe=False, batch_size=args.batch_size)
            client_models.append(local)

        naive_fedavg_real(global_single, client_models, device, is_moe=False)

        accs = {}
        for k in range(8):
            accs[k] = evaluate_model(global_single, client_test_data[k], device, is_moe=False)

        global_acc = np.mean(list(accs.values()))
        worst = min(accs.values())
        results['fedavg_lora'].append({'global': global_acc, 'per_client': accs})

        if t % 5 == 0 or t == args.num_rounds - 1:
            print(f"  R{t:3d} | Global: {global_acc:.4f} | Worst: {worst:.4f}")

        del client_models
        torch.cuda.empty_cache()

    # === Summary ===
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)

    for name, key in [("Expert-wise (Ours)", "ours"),
                      ("FedLEASE", "fedlease"),
                      ("FedAvg + MoE", "fedavg_moe"),
                      ("FedAvg + Single LoRA", "fedavg_lora")]:
        best = max(r['global'] for r in results[key])
        final = results[key][-1]['global']
        worst_final = min(results[key][-1]['per_client'].values())
        print(f"  {name:<30} Best: {best:.4f}  Final: {final:.4f}  Worst: {worst_final:.4f}")

    ours_best = max(r['global'] for r in results['ours'])
    favg_best = max(r['global'] for r in results['fedavg_moe'])
    lora_best = max(r['global'] for r in results['fedavg_lora'])
    lease_best = max(r['global'] for r in results['fedlease'])
    print(f"\n  Ours vs FedLEASE:    {(ours_best - lease_best) * 100:+.2f}%")
    print(f"  Ours vs FedAvg+MoE:  {(ours_best - favg_best) * 100:+.2f}%")
    print(f"  Ours vs FedAvg+LoRA: {(ours_best - lora_best) * 100:+.2f}%")

    # Save
    os.makedirs('results', exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    path = f'results/real_data_{ts}.json'
    with open(path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nSaved to {path}")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--num_rounds', type=int, default=20)
    p.add_argument('--local_epochs', type=int, default=3)
    p.add_argument('--samples_per_client', type=int, default=500)
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--num_experts', type=int, default=4)
    p.add_argument('--rank', type=int, default=8)
    p.add_argument('--top_k', type=int, default=2)
    p.add_argument('--max_length', type=int, default=128)
    p.add_argument('--lambda_align', type=float, default=0.1)
    p.add_argument('--lambda_lb', type=float, default=0.05)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    main(args)
