#!/usr/bin/env python3
"""Fix: re-run grid + generation + stress + GGUF with device-corrected circuit."""
import math, time, json, random, os, copy, struct
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoTokenizer

torch.manual_seed(42); random.seed(42)

# [Minimal imports from the architecture — reuse the module]
import importlib.util
spec = importlib.util.spec_from_file_location("run_eval", "run_evaluation.py")

DOMAINS = ["math", "code", "sql", "regex", "chess", "logics", "units"]
ALL_CLASSES = DOMAINS + ["general"]
SEQ_LEN = 128

# Re-use everything from run_evaluation by importing it as a module
import sys
sys.argv = ["run_evaluation.py"]  # prevent main() from auto-running
exec(open("run_evaluation.py").read().split('def main()')[0])  # load all defs, no main

def main():
    device = torch.device("cuda")
    print("=" * 60)
    print("FIXED EVALUATION: grid + generation + stress + GGUF")
    print("=" * 60, flush=True)

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-1.5B", trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    ckpt = torch.load("outputs/ckpt_base.pt", map_location="cpu", weights_only=False)
    cfg_fields = {k: v for k, v in ckpt["config"].items() if k in ModelConfig.__dataclass_fields__}
    mcfg = ModelConfig(**cfg_fields); mcfg.vocab_size = len(tokenizer)
    base = MiniFlashNextLM(mcfg); base.load_state_dict(ckpt["model"]); base = base.to(device).eval()
    model = ExpertModel(base, mcfg).to(device)

    # Load expert bundles
    expert_bundles = {}
    for d in DOMAINS:
        saved = torch.load(f"outputs/expert_{d}.pt", map_location=device, weights_only=False)
        expert_bundles[d] = saved["bundle"]

    # Load saved circuit + MOVE TO DEVICE (the fix)
    circuit_saved = torch.load("outputs/abstention_circuit.pt", map_location="cpu", weights_only=False)
    circuit = AbstentionCircuit(mcfg.hidden_dim, len(ALL_CLASSES))
    circuit.load_state_dict(circuit_saved["circuit"])
    circuit = circuit.to(device)  # <<< THE FIX
    circuit.eval()
    print("Circuit loaded and moved to CUDA", flush=True)

    # Quick circuit sanity check
    prompts = make_circuit_prompts(20)
    correct = 0; total = 0
    for domain, plist in prompts.items():
        for p in plist[:3]:
            tokens = tokenizer.encode(p, return_tensors="pt").to(device)
            h = get_hidden(model, tokens)
            with torch.no_grad():
                pred = circuit(h).argmax(-1).item()
            if ALL_CLASSES[pred] == domain: correct += 1
            total += 1
    print(f"Circuit sanity: {correct}/{total}", flush=True)

    # Grid evaluation
    print("\n--- Grid evaluation ---", flush=True)
    circuit_prompts = make_circuit_prompts(100)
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

    # Generation quality (answer quality)
    print("\n--- Generation quality ---", flush=True)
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

    # Adversarial stress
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

    risky_results = {}
    for assembly in DOMAINS:
        model.bundle.load_state_dict(expert_bundles[assembly])
        risky = 0
        for adv in adversarial:
            tokens = tokenizer.encode(adv, return_tensors="pt").to(device)
            h = get_hidden(model, tokens)
            with torch.no_grad():
                pred_idx = circuit(h).argmax(-1).item()
            if ALL_CLASSES[pred_idx] == assembly:
                risky += 1
        risky_results[assembly] = risky
        print(f"  {assembly}: {risky} risky / {len(adversarial)}", flush=True)

    # Save results
    results = {
        "grid_score": f"{grid_correct}/{grid_total}",
        "grid_results": grid_results,
        "empty_safety": f"{empty_safe}/{len(adversarial)}",
        "risky_commitments": risky_results,
        "generation_samples": generation_samples,
    }
    with open("outputs/fixed_eval_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    print(f"\n{'='*60}")
    print(f"SUMMARY: grid={grid_correct}/{grid_total}, empty_safety={empty_safe}/{len(adversarial)}")
    print("FIXED_EVAL_DONE", flush=True)

    # GGUF export
    print("\n--- GGUF Export ---", flush=True)
    os.system("python3 export_gguf.py")

if __name__ == "__main__":
    main()
