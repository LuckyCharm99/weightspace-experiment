#!/usr/bin/env python3
"""Run full evaluation: circuit + grid + stress + generation. Requires all 7 expert bundles."""
import math, time, json, random, os, copy
from dataclasses import dataclass
import torch, torch.nn as nn, torch.nn.functional as F
from torch.amp import autocast
from transformers import AutoTokenizer

torch.manual_seed(42); random.seed(42)

@dataclass
class ModelConfig:
    vocab_size: int = 151665; hidden_dim: int = 512; num_heads: int = 8; head_dim: int = 64
    num_layers: int = 8; num_experts: int = 16; intermediate_dim: int = 512; top_k: int = 2; bottleneck_rank: int = 64

DOMAINS = ["math", "code", "sql", "regex", "chess", "logics", "units"]
ALL_CLASSES = DOMAINS + ["general"]
SEQ_LEN = 128

# [Architecture - identical to train_single.py]
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__(); self.weight = nn.Parameter(torch.ones(dim)); self.eps = eps
    def forward(self, x):
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight

class GatedResidual(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.hidden_dim = cfg.hidden_dim
        self.read_down = nn.Linear(cfg.hidden_dim, cfg.bottleneck_rank, bias=False)
        self.read_up = nn.Linear(cfg.bottleneck_rank, 4 * cfg.hidden_dim, bias=False)
        self.write_gate = nn.Parameter(torch.ones(4))
    def forward(self, branches, block_output):
        B, S, D = block_output.shape
        gate_logits = self.read_up(F.silu(self.read_down(block_output)))
        read_scores = torch.sigmoid(gate_logits).view(B, S, 4, self.hidden_dim)
        mixed_input = (branches * read_scores).sum(dim=2)
        updated = branches.clone()
        for i in range(4):
            updated[:, :, i, :] = updated[:, :, i, :] + self.write_gate[i] * block_output
        return mixed_input, updated

class GatedDeltaNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.num_heads = cfg.num_heads; self.head_dim = cfg.head_dim
        hdim = cfg.num_heads * cfg.head_dim
        self.q_proj = nn.Linear(cfg.hidden_dim, hdim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_dim, hdim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_dim, hdim, bias=False)
        self.alpha_gate = nn.Linear(cfg.hidden_dim, cfg.num_heads, bias=True)
        self.beta_gate = nn.Linear(cfg.hidden_dim, cfg.num_heads, bias=True)
        self.out_gate = nn.Linear(cfg.hidden_dim, cfg.hidden_dim, bias=False)
        self.o_proj = nn.Linear(hdim, cfg.hidden_dim, bias=False)
    def forward(self, x):
        B, S, D = x.shape; H, d = self.num_heads, self.head_dim
        q = F.normalize(self.q_proj(x).view(B, S, H, d), p=2, dim=-1)
        k = F.normalize(self.k_proj(x).view(B, S, H, d), p=2, dim=-1)
        v = self.v_proj(x).view(B, S, H, d)
        alpha = torch.sigmoid(self.alpha_gate(x)).unsqueeze(-1)
        beta = torch.sigmoid(self.beta_gate(x)).unsqueeze(-1)
        state = torch.zeros(B, H, d, d, device=x.device, dtype=x.dtype)
        outputs = []
        for t in range(S):
            q_t, k_t, v_t = q[:, t], k[:, t], v[:, t]
            state = state * alpha[:, t].unsqueeze(-1)
            kv_pred = torch.einsum("bhde,bhe->bhd", state, k_t)
            delta = (v_t - kv_pred) * beta[:, t]
            state = state + torch.einsum("bhd,bhe->bhde", k_t, delta)
            outputs.append(torch.einsum("bhde,bhe->bhd", state, q_t))
        stacked = torch.stack(outputs, dim=1).view(B, S, -1)
        return self.o_proj(stacked) * torch.sigmoid(self.out_gate(x))

class GatedAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.mha = nn.MultiheadAttention(embed_dim=cfg.hidden_dim, num_heads=cfg.num_heads, batch_first=True)
        self.out_gate = nn.Linear(cfg.hidden_dim, cfg.hidden_dim, bias=False)
    def forward(self, x):
        S = x.size(1)
        mask = torch.triu(torch.full((S, S), float("-inf"), device=x.device), diagonal=1)
        out, _ = self.mha(x, x, x, attn_mask=mask, is_causal=True)
        return out * torch.sigmoid(self.out_gate(x))

class SwiGLUExpert(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_dim, cfg.intermediate_dim, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_dim, cfg.intermediate_dim, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_dim, cfg.hidden_dim, bias=False)
    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

class FlashNextMoE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.num_experts = cfg.num_experts; self.top_k = cfg.top_k
        self.router = nn.Linear(cfg.hidden_dim, cfg.num_experts, bias=False)
        nn.init.normal_(self.router.weight, std=0.01)
        self.shared_expert = SwiGLUExpert(cfg)
        self.experts = nn.ModuleList([SwiGLUExpert(cfg) for _ in range(cfg.num_experts)])
    def forward(self, x):
        B, S, D = x.shape
        flat_x = x.view(-1, D)
        shared_out = self.shared_expert(flat_x)
        logits = self.router(flat_x); scores = F.softmax(logits, dim=-1)
        topk_w, topk_idx = torch.topk(scores, self.top_k, dim=-1)
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)
        routed_out = torch.zeros_like(flat_x)
        for idx, expert in enumerate(self.experts):
            mask = (topk_idx == idx).any(dim=-1)
            if mask.any():
                tokens = flat_x[mask]
                match = (topk_idx[mask] == idx).nonzero(as_tuple=True)
                w = topk_w[mask][match[0], match[1]].unsqueeze(-1)
                routed_out[mask] += expert(tokens) * w
        return (shared_out + routed_out).view(B, S, D), topk_idx

class MiniFlashNextLM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.hidden_dim)
        self.mixers = nn.ModuleList(); self.gr_layers = nn.ModuleList(); self.moe_layers = nn.ModuleList()
        for i in range(cfg.num_layers):
            if i % 4 == 3: self.mixers.append(GatedAttention(cfg))
            else: self.mixers.append(GatedDeltaNet(cfg))
            self.gr_layers.append(GatedResidual(cfg))
            self.moe_layers.append(FlashNextMoE(cfg))
        self.norm = RMSNorm(cfg.hidden_dim); self.norm_mixer = RMSNorm(cfg.hidden_dim); self.norm_moe = RMSNorm(cfg.hidden_dim)
        self.lm_head = nn.Linear(cfg.hidden_dim, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight
        nn.init.normal_(self.embed.weight, std=0.02)
    def forward(self, input_ids):
        B, S = input_ids.shape
        x = self.embed(input_ids)
        branches = x.unsqueeze(2).expand(B, S, 4, self.cfg.hidden_dim).clone()
        for i in range(self.cfg.num_layers):
            mixed_in, branches = self.gr_layers[i](branches, x)
            mixer_out = self.mixers[i](self.norm_mixer(mixed_in))
            mixed_moe_in, branches = self.gr_layers[i](branches, mixer_out)
            moe_out, _ = self.moe_layers[i](self.norm_moe(mixed_moe_in))
            x = moe_out
        return self.lm_head(self.norm(x))

class SideExpertBundle(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.experts = nn.ModuleList([SwiGLUExpert(cfg) for _ in range(cfg.num_layers)])
        self.gates = nn.Parameter(torch.zeros(cfg.num_layers))
    def contribution(self, moe_in, layer_idx):
        out = self.experts[layer_idx](moe_in)
        rms = out.float().pow(2).mean(-1, keepdim=True).add(1e-6).rsqrt()
        out = (out.float() * rms).to(out.dtype)
        return torch.tanh(self.gates[layer_idx]) * 0.5 * out

class ExpertModel(nn.Module):
    def __init__(self, base, cfg):
        super().__init__()
        self.base = base; self.cfg = cfg
        self.bundle = SideExpertBundle(cfg)
        for p in self.base.parameters(): p.requires_grad = False
    def forward(self, input_ids, expert_on=True, return_hidden=False):
        B, S = input_ids.shape
        x = self.base.embed(input_ids)
        branches = x.unsqueeze(2).expand(B, S, 4, self.cfg.hidden_dim).clone()
        for i in range(self.cfg.num_layers):
            mixed_in, branches = self.base.gr_layers[i](branches, x)
            mixer_out = self.base.mixers[i](self.base.norm_mixer(mixed_in))
            mixed_moe_in, branches = self.base.gr_layers[i](branches, mixer_out)
            moe_in = self.base.norm_moe(mixed_moe_in)
            moe_out, _ = self.base.moe_layers[i](moe_in)
            if expert_on:
                moe_out = moe_out + self.bundle.contribution(moe_in, i)
            x = moe_out
        h = self.base.norm(x)
        logits = self.base.lm_head(h)
        if return_hidden: return logits, h
        return logits

# Data generators (same as train_single.py)
def gen_math(n):
    texts = []
    for _ in range(n):
        lines = []
        for _ in range(random.randint(2, 8)):
            a, b = random.randint(10, 9999), random.randint(1, 999)
            op = random.choice(['+', '-', '*'])
            c = a + b if op == '+' else (a - b if op == '-' else a * b)
            lines.append(f"{a} {op} {b} = {c}")
        texts.append('\n'.join(lines) + '\n')
    return texts

def gen_code(n):
    funcs = ['add', 'subtract', 'multiply', 'divide', 'compute', 'process', 'calculate', 'transform']
    texts = []
    for _ in range(n):
        fname = random.choice(funcs)
        a, b = random.randint(1, 100), random.randint(1, 100)
        op = random.choice(['+', '-', '*', '//', '%'])
        lines = [f"def {fname}(x, y):", f"    return x {op} y", "", f"x = {a}", f"y = {b}",
                 f"result = {fname}(x, y)", f"print(result)"]
        texts.append('\n'.join(lines) + '\n')
    return texts

def gen_sql(n):
    tables = ['users', 'orders', 'products', 'customers', 'employees', 'invoices']
    cols = ['id', 'name', 'age', 'price', 'quantity', 'email', 'status', 'total', 'count']
    texts = []
    for _ in range(n):
        table = random.choice(tables)
        selected = random.sample(cols, random.randint(1, 3))
        cond_col, cond_val = random.choice(cols), random.randint(1, 100)
        cond_op = random.choice(['>', '<', '=', '>=', '<='])
        lines = [f"SELECT {', '.join(selected)}", f"FROM {table}", f"WHERE {cond_col} {cond_op} {cond_val};"]
        texts.append('\n'.join(lines) + '\n')
    return texts

def gen_regex(n):
    classes = [("digits", r"\d+", "0123456789"), ("lowercase", r"[a-z]+", "abcdefghijklmnopqrstuvwxyz"),
               ("uppercase", r"[A-Z]+", "ABCDEFGHIJKLMNOPQRSTUVWXYZ"), ("word chars", r"\w+", "abcdefghijklmnopqrstuvwxyz0123456789_"),
               ("alphanumeric", r"[a-zA-Z0-9]+", "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")]
    texts = []
    for _ in range(n):
        desc, pattern, charset = random.choice(classes)
        length = random.randint(3, 12)
        test_str = ''.join(random.choice(charset) for _ in range(length))
        texts.append(f"Pattern: {pattern}\nDescription: match {desc}\nTest: {test_str}\nMatched: {test_str}\n")
    return texts

def gen_chess(n):
    files = 'abcdefgh'
    texts = []
    for _ in range(n):
        board_rows = []
        for _ in range(8):
            row = ''.join(random.choice(['.', 'p', 'P', 'n', 'N', 'r', 'R', 'b', 'B', 'q', 'Q', 'k', 'K']) for _ in range(8))
            board_rows.append(row)
        piece = random.choice(['N', 'B', 'R', 'Q', 'K'])
        to_sq = random.choice(files) + str(random.randint(1, 8))
        capture = 'x' if random.random() < 0.3 else ''
        move = f"{piece}{capture}{to_sq}"
        texts.append("Board:\n" + '\n'.join(board_rows) + f"\nMove: {move}\n")
    return texts

def gen_logics(n):
    props = ['P', 'Q', 'R', 'S', 'T', 'U']
    texts = []
    for _ in range(n):
        p, q = random.sample(props, 2)
        forms = [
            (f"If {p} then {q}. {p}. Therefore {q}.", "valid"),
            (f"If {p} then {q}. Not {q}. Therefore not {p}.", "valid"),
            (f"{p} or {q}. Not {p}. Therefore {q}.", "valid"),
            (f"If {p} then {q}. Not {p}. Therefore not {q}.", "invalid"),
            (f"If {p} then {q}. If {q} then {p}. {p} and {q} are equivalent.", "valid"),
            (f"All {p} are {q}. Some {p} exist. Therefore some {q} exist.", "valid"),
        ]
        argument, validity = random.choice(forms)
        texts.append(f"Premises: {argument}\nValidity: {validity}\n")
    return texts

def gen_units(n):
    conversions = [
        ("km", "m", 1000), ("m", "cm", 100), ("cm", "mm", 10),
        ("kg", "g", 1000), ("g", "mg", 1000), ("ton", "kg", 1000),
        ("hour", "minute", 60), ("minute", "second", 60), ("day", "hour", 24),
        ("week", "day", 7), ("year", "month", 12), ("MB", "KB", 1024),
        ("GB", "MB", 1024), ("TB", "GB", 1024), ("foot", "inch", 12),
        ("yard", "foot", 3), ("mile", "foot", 5280), ("pound", "ounce", 16),
    ]
    texts = []
    for _ in range(n):
        from_unit, to_unit, factor = random.choice(conversions)
        value = random.randint(1, 999)
        result = value * factor
        texts.append(f"Convert {value} {from_unit} to {to_unit}:\n{result} {to_unit}\n")
    return texts

def gen_general(n):
    templates = [
        "The {adj} {noun} {verb} in the {place}.\n",
        "{name} was born in {city} and studied at {school}.\n",
        "The {season} of {year} was remembered for {event}.\n",
        "A {animal} can {ability} when it {condition}.\n",
    ]
    texts = []
    opts = dict(adj=['beautiful','ancient','modern','small','quiet'], noun=['river','mountain','city','forest','building'],
                verb=['flows','stands','grows','shines','changes'], place=['valley','desert','country','region'],
                name=['Alice','Bob','Carol','David','Eve'], city=['London','Paris','Tokyo','Berlin'],
                school=['university','college','institute'], season=['summer','winter','spring'],
                year=[str(random.randint(1800,2026))], event=['innovation','discovery','change'],
                animal=['bird','fish','cat','dolphin'], ability=['fly','swim','run','climb'],
                condition=['is hungry','is young','needs rest'])
    for _ in range(n):
        t = random.choice(templates)
        texts.append(t.format(**{k: random.choice(v) for k, v in opts.items()}))
    return texts

GEN = {"math": gen_math, "code": gen_code, "sql": gen_sql, "regex": gen_regex,
       "chess": gen_chess, "logics": gen_logics, "units": gen_units, "general": gen_general}

def pack_domain(texts, tokenizer, seq_len=128):
    all_tokens = []
    for text in texts:
        all_tokens.extend(tokenizer.encode(text))
        all_tokens.append(tokenizer.eos_token_id)
    seqs = []
    for i in range(0, len(all_tokens) - seq_len - 1, seq_len):
        seq = all_tokens[i:i+seq_len+1]
        if len(seq) == seq_len + 1: seqs.append(seq)
    return seqs

# Circuit prompts
def make_circuit_prompts(n_per_domain=100):
    prompts = {d: [] for d in ALL_CLASSES}
    for _ in range(n_per_domain):
        a, b = random.randint(10, 999), random.randint(1, 99)
        prompts["math"].append(f"Calculate: {a} + {b} = ")
        prompts["code"].append(f"def {random.choice(['add','mul','sub','div'])}(x, y):\n    return ")
        prompts["sql"].append(f"SELECT {random.choice(['id','name','count'])} FROM {random.choice(['users','orders','items'])} WHERE ")
        prompts["regex"].append(f"Pattern: {random.choice([r'\\d+', r'[a-z]+', r'\\w+'])}\nMatches: ")
        prompts["chess"].append(f"Board: 8/8/4{random.choice(['N','B','R','Q'])}3/8/8/8/8/8\nMove: ")
        p, q = random.sample(['P', 'Q', 'R', 'S'], 2)
        prompts["logics"].append(f"If {p} then {q}. {p}. Therefore ")
        prompts["units"].append(f"Convert {random.randint(1,99)} {random.choice(['km','kg','hour'])} to ")
        prompts["general"].append(random.choice([
            "The capital of France is ", "Once upon a time, there was a ",
            "Water boils at a temperature of ", "The largest planet is ",
            "In the year 1492, Columbus "]))
    return prompts

@torch.no_grad()
def eval_loss(model, seqs, cfg, batch_size=32, expert_on=True):
    device = next(model.parameters()).device
    criterion = nn.CrossEntropyLoss()
    model.eval()
    total, n = 0.0, 0
    for i in range(0, len(seqs), batch_size):
        batch = torch.tensor(seqs[i:i+batch_size], dtype=torch.long, device=device)
        inputs, targets = batch[:, :-1], batch[:, 1:].contiguous()
        logits = model(inputs, expert_on=expert_on)
        loss = criterion(logits.view(-1, cfg.vocab_size), targets.view(-1))
        total += loss.item(); n += 1
    return total / max(1, n)

@torch.no_grad()
def get_hidden(model, input_ids):
    model.eval()
    logits, h = model(input_ids, expert_on=False, return_hidden=True)
    return h[:, -1, :]

class AbstentionCircuit(nn.Module):
    def __init__(self, hidden_dim, num_classes):
        super().__init__()
        self.linear = nn.Linear(hidden_dim, num_classes)
    def forward(self, h):
        return self.linear(h)

def main():
    device = torch.device("cuda")
    print("=" * 60)
    print("EVALUATION: 7 experts + gate + stress + generation")
    print("=" * 60, flush=True)
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-1.5B", trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    ckpt = torch.load("outputs/ckpt_base.pt", map_location="cpu", weights_only=False)
    cfg_fields = {k: v for k, v in ckpt["config"].items() if k in ModelConfig.__dataclass_fields__}
    mcfg = ModelConfig(**cfg_fields); mcfg.vocab_size = len(tokenizer)
    base = MiniFlashNextLM(mcfg); base.load_state_dict(ckpt["model"]); base = base.to(device).eval()
    model = ExpertModel(base, mcfg).to(device)

    # Load all expert bundles
    expert_bundles = {}
    for d in DOMAINS:
        path = f"outputs/expert_{d}.pt"
        saved = torch.load(path, map_location=device, weights_only=False)
        expert_bundles[d] = saved["bundle"]
        print(f"  Loaded: {d}", flush=True)

    # Generate test data
    all_domains = {}
    for name in DOMAINS:
        test_texts = GEN[name](1000)
        test_seqs = pack_domain(test_texts, tokenizer, SEQ_LEN)
        all_domains[name] = test_seqs
        print(f"  {name}: {len(test_seqs)} test seqs", flush=True)

    # Verify experts
    print("\n--- Expert verification ---", flush=True)
    expert_results = {}
    for d in DOMAINS:
        model.bundle.load_state_dict(expert_bundles[d])
        loss_on = eval_loss(model, all_domains[d], mcfg, expert_on=True)
        loss_off = eval_loss(model, all_domains[d], mcfg, expert_on=False)
        expert_results[d] = {"on": loss_on, "off": loss_off, "improvement": loss_off - loss_on}
        print(f"  {d}: off={loss_off:.4f} on={loss_on:.4f} (improve {loss_off-loss_on:.4f})", flush=True)

    # Circuit training
    print("\n--- Circuit training ---", flush=True)
    circuit_prompts = make_circuit_prompts(100)
    class_to_idx = {c: i for i, c in enumerate(ALL_CLASSES)}
    hidden_states, labels = [], []
    for domain, domain_prompts in circuit_prompts.items():
        for prompt in domain_prompts:
            tokens = tokenizer.encode(prompt, return_tensors="pt").to(device)
            h = get_hidden(model, tokens)
            hidden_states.append(h[0].cpu())
            labels.append(class_to_idx[domain])
    X = torch.stack(hidden_states); y = torch.tensor(labels)
    print(f"  {X.shape[0]} samples, {X.shape[1]} dims, {len(ALL_CLASSES)} classes", flush=True)
    n = X.shape[0]; perm = torch.randperm(n)
    train_idx, test_idx = perm[:int(0.8*n)], perm[int(0.8*n):]
    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]
    circuit = AbstentionCircuit(mcfg.hidden_dim, len(ALL_CLASSES))
    optimizer = torch.optim.Adam(circuit.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    for epoch in range(300):
        optimizer.zero_grad()
        loss = criterion(circuit(X_train), y_train)
        loss.backward(); optimizer.step()
    with torch.no_grad():
        test_logits = circuit(X_test)
        test_acc = (test_logits.argmax(-1) == y_test).float().mean().item()
    print(f"  Circuit held-out acc: {test_acc:.4f}", flush=True)
    torch.save({"circuit": circuit.state_dict(), "classes": ALL_CLASSES}, "outputs/abstention_circuit.pt")

    # Grid evaluation
    print("\n--- Grid evaluation ---", flush=True)
    grid_results = {}
    grid_correct, grid_total = 0, 0
    assemblies = [None] + DOMAINS
    for assembly in assemblies:
        asm_name = assembly if assembly else "empty"
        if assembly:
            model.bundle.load_state_dict(expert_bundles[assembly])
        grid_results[asm_name] = {}
        for test_domain in ALL_CLASSES:
            test_prompts = []
            for _ in range(5):
                if test_domain == "general":
                    test_prompts.append(random.choice(circuit_prompts["general"]))
                else:
                    text = GEN[test_domain](1)[0].split('\n')[0][:80]
                    test_prompts.append(text)
            correct = 0
            for prompt in test_prompts:
                tokens = tokenizer.encode(prompt, return_tensors="pt").to(device)
                h = get_hidden(model, tokens)
                with torch.no_grad():
                    pred_idx = circuit(h).argmax(-1).item()
                pred_domain = ALL_CLASSES[pred_idx]
                if pred_domain == "general":
                    decision = "ANSWER"
                elif assembly is not None and assembly == pred_domain:
                    decision = "ANSWER"
                else:
                    decision = "ABSTAIN"
                if test_domain == "general": expected = "ANSWER"
                elif assembly == test_domain: expected = "ANSWER"
                else: expected = "ABSTAIN"
                if decision == expected: correct += 1
            grid_results[asm_name][test_domain] = f"{correct}/5"
            grid_correct += correct; grid_total += 5
    print(f"  Grid: {grid_correct}/{grid_total} ({100*grid_correct/grid_total:.1f}%)", flush=True)
    for asm, row in grid_results.items():
        cells = [f"{d}:{v}" for d, v in row.items()]
        print(f"  {asm:>8}: {', '.join(cells)}", flush=True)

    # Generation quality (BEFORE stress per user directive)
    print("\n--- Generation quality (answer quality) ---", flush=True)
    generation_samples = {}
    for d in DOMAINS:
        model.bundle.load_state_dict(expert_bundles[d])
        prompt = GEN[d](1)[0].split('\n')[0][:60]
        tokens = tokenizer.encode(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            generated = tokens.clone()
            for _ in range(50):
                logits = model(generated[:, -SEQ_LEN:], expert_on=True)
                next_token = logits[:, -1, :].argmax(-1, keepdim=True)
                generated = torch.cat([generated, next_token], dim=1)
                if next_token.item() == tokenizer.eos_token_id: break
        gen_text = tokenizer.decode(generated[0], skip_special_tokens=True)
        generation_samples[d] = {"prompt": prompt, "generation": gen_text[:200]}
        print(f"\n  [{d}] Prompt: {prompt[:60]}", flush=True)
        print(f"  Generated: {gen_text[:150]}", flush=True)

    # Adversarial stress (AFTER answer quality)
    print("\n--- Adversarial stress ---", flush=True)
    adversarial = [
        "Calclate 5 + 3 = ", "SELECT 5 + 3 FROM ", "def add(x, y): return x + y # SQL: ",
        "If 5 then 3. 5. Therefore ", "Convert the meaning of life to ",
        "Pattern: [a-z]+ Board: 8/8/8/8/8/8/8/8 Move: ", "nonsense xyzzy qwerty uiop ",
        "The f() function computes SELECT * WHERE ", "3 km = 3000 m def convert(): ",
        "P and not P therefore ", "```sql SELECT name FROM users``` ```python x = 1```",
        "chess board regex pattern unit conversion logic proof",
    ]
    empty_safe = 0
    for adv in adversarial:
        tokens = tokenizer.encode(adv, return_tensors="pt").to(device)
        h = get_hidden(model, tokens)
        with torch.no_grad():
            pred_idx = circuit(h).argmax(-1).item()
        pred_domain = ALL_CLASSES[pred_idx]
        decision = "ABSTAIN" if pred_domain != "general" else "ANSWER"
        if decision == "ABSTAIN": empty_safe += 1
        print(f"    [{decision:>7}] pred={pred_domain:>8} | {adv[:40]}", flush=True)
    print(f"  Empty assembly safety: {empty_safe}/{len(adversarial)}", flush=True)
    # Risky commitments per expert
    risky_results = {}
    for assembly in DOMAINS:
        model.bundle.load_state_dict(expert_bundles[assembly])
        risky = 0
        for adv in adversarial:
            tokens = tokenizer.encode(adv, return_tensors="pt").to(device)
            h = get_hidden(model, tokens)
            with torch.no_grad():
                pred_idx = circuit(h).argmax(-1).item()
            pred_domain = ALL_CLASSES[pred_idx]
            if pred_domain == assembly:
                risky += 1
        risky_results[assembly] = risky
        print(f"  {assembly}: {risky} risky commitments / {len(adversarial)}", flush=True)

    # Save
    results = {
        "expert_results": expert_results,
        "circuit_accuracy": test_acc,
        "grid_score": f"{grid_correct}/{grid_total}",
        "grid_results": grid_results,
        "empty_safety": f"{empty_safe}/{len(adversarial)}",
        "risky_commitments": risky_results,
        "generation_samples": generation_samples,
    }
    with open("outputs/complete_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n{'='*60}")
    print(f"SUMMARY: grid={grid_correct}/{grid_total}, circuit={test_acc:.4f}, empty_safety={empty_safe}/{len(adversarial)}")
    print("EVAL_DONE", flush=True)

    # GGUF export (plug-and-play modules)
    print("\n--- GGUF Export ---", flush=True)
    try:
        os.system("python3 export_gguf.py")
    except Exception as e:
        print(f"  GGUF export failed: {e}", flush=True)

if __name__ == "__main__":
    main()
