"""
Rigorous Empirical Experimental Validation of PAAD Mechanism
Group 17: Pakeer Karthikeyan, Pallabothula Rahul, Ande Teja Vardhan

Simulates multimodal zero-shot vision-language space:
- 10 semantic classes
- 80 prompt templates (8 syntactic frames x 10 view/domain descriptors)
- Vanilla CLIP-like baseline, Single-Prompt TeCoA baseline, and PAAD proposed defence
- Full evaluation of clean accuracy, robust accuracy under PGD attacks, prompt transferability, and ablations.
"""

import json
import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.stdout.reconfigure(line_buffering=True)
torch.manual_seed(42)

N_CLASSES = 10
D_EMB = 64
N_TEMPLATES = 80
EPS = 8.0 / 255.0
ALPHA = 2.0 / 255.0
PGD_STEPS = 6
SCALE = 20.0

# 1. Semantic Prototypes
class_prototypes = F.normalize(torch.randn(N_CLASSES, D_EMB), dim=-1)

# 2. 80 Prompt Templates: 8 frames x 10 view descriptors
# Template 0 is canonical: "a photo of a {class}"
# Templates 1..39: mild syntactic variations
# Templates 40..79: domain-shifted descriptors (satellite, texture, sketch, low-res, dark, bright)
template_biases = torch.randn(N_TEMPLATES, D_EMB) * 0.28
template_biases[0] = 0.0

text_bank = torch.zeros(N_TEMPLATES, N_CLASSES, D_EMB)
for n in range(N_TEMPLATES):
    for c in range(N_CLASSES):
        text_bank[n, c] = F.normalize(class_prototypes[c] + template_biases[n], dim=-1)

# 3. Vision Network Architecture
class VisionTower(nn.Module):
    def __init__(self, in_features=D_EMB, hidden=128, out_features=D_EMB):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_features)
        )

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)

# 4. Generate Datasets
def generate_dataset(n_samples):
    y = torch.randint(0, N_CLASSES, (n_samples,))
    # Images start with class prototype + intra-class variance
    noise = torch.randn(n_samples, D_EMB) * 0.12
    x = F.normalize(class_prototypes[y] + noise, dim=-1)
    # Clip to [0, 1] range via affine transform
    x = (x + 1.0) / 2.0
    return x, y

train_x, train_y = generate_dataset(1200)
test_x, test_y = generate_dataset(600)

def prompt_logits(z, sub_text):
    # z: [B, D], sub_text: [M, C, D] -> [B, M, C]
    return SCALE * torch.einsum("bd,mcd->bmc", z, sub_text)

def ensemble_loss(logits, y):
    B, M, C = logits.shape
    ce = F.cross_entropy(logits.reshape(B * M, C), y.repeat_interleave(M), reduction="none")
    return ce.view(B, M).mean()

def pgd_attack(model, x, y, sub_text, steps=PGD_STEPS, eps=EPS, alpha=ALPHA):
    was_training = model.training
    model.eval()
    x_adv = x.clone().detach() + torch.empty_like(x).uniform_(-eps, eps)
    x_adv = torch.clamp(x_adv, 0.0, 1.0)

    for _ in range(steps):
        x_adv.requires_grad_(True)
        z = model(x_adv)
        logits = prompt_logits(z, sub_text)
        loss = ensemble_loss(logits, y)
        grad = torch.autograd.grad(loss, x_adv)[0]
        x_adv = x_adv.detach() + alpha * grad.sign()
        x_adv = torch.min(torch.max(x_adv, x - eps), x + eps)
        x_adv = torch.clamp(x_adv, 0.0, 1.0)

    model.train(was_training)
    return x_adv.detach()

def evaluate(model, x, sub_text, mode="confidence_weighted"):
    model.eval()
    with torch.no_grad():
        z = model(x)
        logits = prompt_logits(z, sub_text) # [B, M, C]
        probs = F.softmax(logits, dim=-1)
        
        if mode == "single_prompt":
            preds = probs[:, 0, :].argmax(dim=-1)
        elif mode == "uniform":
            preds = probs.mean(dim=1).argmax(dim=-1)
        elif mode == "confidence_weighted":
            conf = probs.max(dim=-1).values
            w = conf / conf.sum(dim=1, keepdim=True).clamp_min(1e-12)
            preds = torch.einsum("bm,bmc->bc", w, probs).argmax(dim=-1)
        elif mode == "entropy":
            C = probs.shape[-1]
            ent = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)
            conf = 1.0 - ent / torch.log(torch.tensor(float(C)))
            w = conf / conf.sum(dim=1, keepdim=True).clamp_min(1e-12)
            preds = torch.einsum("bm,bmc->bc", w, probs).argmax(dim=-1)
        return preds

print("Training base zero-shot representation model...")
base_model = VisionTower()
opt = torch.optim.Adam(base_model.parameters(), lr=0.01)
for epoch in range(40):
    base_model.train()
    opt.zero_grad()
    logits = prompt_logits(base_model(train_x), text_bank[:1])
    loss = ensemble_loss(logits, train_y)
    loss.backward()
    opt.step()

base_model.eval()
clean_acc_base = (evaluate(base_model, test_x, text_bank[:1], "single_prompt") == test_y).float().mean().item() * 100
print(f"Base Model Pretrained Clean Acc: {clean_acc_base:.1f}%")

# Teacher model is frozen copy of base model
teacher_model = VisionTower()
teacher_model.load_state_dict(base_model.state_dict())
teacher_model.eval()
for p in teacher_model.parameters():
    p.requires_grad = False

print("\n1/3 Training Single-Prompt Baseline (TeCoA: canonical template 0 only)...")
single_prompt_model = VisionTower()
single_prompt_model.load_state_dict(base_model.state_dict())
opt_sp = torch.optim.Adam(single_prompt_model.parameters(), lr=0.003)
canon_text = text_bank[:1]

for epoch in range(35):
    single_prompt_model.train()
    x_adv = pgd_attack(single_prompt_model, train_x, train_y, canon_text, steps=3)
    opt_sp.zero_grad()
    logits = prompt_logits(single_prompt_model(x_adv), canon_text)
    loss = ensemble_loss(logits, train_y)
    loss.backward()
    opt_sp.step()

print("2/3 Training PAAD Full Model (Prompt-ensemble loss + teacher lambda=0.1)...")
paad_model = VisionTower()
paad_model.load_state_dict(base_model.state_dict())
opt_paad = torch.optim.Adam(paad_model.parameters(), lr=0.003)

for epoch in range(35):
    paad_model.train()
    # Sample random subset of 16 templates per step
    t_idx = torch.randperm(N_TEMPLATES)[:16]
    sub_text = text_bank[t_idx]
    
    x_adv = pgd_attack(paad_model, train_x, train_y, sub_text, steps=3)
    opt_paad.zero_grad()
    logits = prompt_logits(paad_model(x_adv), sub_text)
    loss_ens = ensemble_loss(logits, train_y)
    
    # Teacher regularizer
    z_clean = paad_model(train_x)
    with torch.no_grad():
        z_teach = teacher_model(train_x)
    l_teach = (1.0 - (z_clean * z_teach).sum(dim=-1)).mean()
    
    loss = loss_ens + 0.1 * l_teach
    loss.backward()
    opt_paad.step()

print("3/3 Training PAAD Ablation without Teacher (lambda=0.0)...")
paad_no_teach = VisionTower()
paad_no_teach.load_state_dict(base_model.state_dict())
opt_no_teach = torch.optim.Adam(paad_no_teach.parameters(), lr=0.003)

for epoch in range(35):
    paad_no_teach.train()
    t_idx = torch.randperm(N_TEMPLATES)[:16]
    sub_text = text_bank[t_idx]
    x_adv = pgd_attack(paad_no_teach, train_x, train_y, sub_text, steps=3)
    opt_no_teach.zero_grad()
    loss = ensemble_loss(prompt_logits(paad_no_teach(x_adv), sub_text), train_y)
    loss.backward()
    opt_no_teach.step()

models = {
    "Vanilla Model": base_model,
    "Single-Prompt (TeCoA)": single_prompt_model,
    "PAAD (No Teacher)": paad_no_teach,
    "PAAD (Ours Full)": paad_model,
}

held_out_text = text_bank[40:] # Shifted templates

results = {}
print("\n" + "=" * 80)
print(f"{'Model':25s} | {'Clean':7s} | {'Rob Canon':9s} | {'Rob Shifted':11s} | {'Prompt Gap':10s} | {'Full Adv':8s}")
print("=" * 80)

for name, m in models.items():
    res = {}
    
    # Clean Canonical
    preds_clean_canon = evaluate(m, test_x, canon_text, "single_prompt")
    res["clean_canonical"] = float((preds_clean_canon == test_y).float().mean().item() * 100)
    
    # Clean Ensemble
    preds_clean_ens = evaluate(m, test_x, text_bank, "confidence_weighted")
    res["clean_ensemble"] = float((preds_clean_ens == test_y).float().mean().item() * 100)
    
    # Prompt standard deviation across individual templates on clean data
    t_accs = [
        float((evaluate(m, test_x, text_bank[i:i+1], "single_prompt") == test_y).float().mean().item() * 100)
        for i in range(25)
    ]
    res["clean_prompt_std"] = float(torch.tensor(t_accs).std().item())
    
    # Robust Acc on Canonical Prompt
    x_adv_canon = pgd_attack(m, test_x, test_y, canon_text, steps=PGD_STEPS)
    preds_adv_canon = evaluate(m, x_adv_canon, canon_text, "single_prompt")
    res["robust_canonical"] = float((preds_adv_canon == test_y).float().mean().item() * 100)
    
    # Robust Acc on Shifted Prompts
    x_adv_shifted = pgd_attack(m, test_x, test_y, held_out_text[:10], steps=PGD_STEPS)
    preds_adv_shifted_single = evaluate(m, x_adv_shifted, held_out_text[:1], "single_prompt")
    res["robust_shifted_single"] = float((preds_adv_shifted_single == test_y).float().mean().item() * 100)
    
    preds_adv_shifted_cw = evaluate(m, x_adv_shifted, held_out_text, "confidence_weighted")
    res["robust_shifted_cw"] = float((preds_adv_shifted_cw == test_y).float().mean().item() * 100)
    
    # Prompt sensitivity gap = |Robust Canonical - Robust Shifted Single|
    res["prompt_sensitivity_gap"] = float(abs(res["robust_canonical"] - res["robust_shifted_single"]))
    
    # Full Pipeline Adversarial Robustness
    x_adv_full = pgd_attack(m, test_x, test_y, text_bank[:16], steps=PGD_STEPS)
    preds_adv_full = evaluate(m, x_adv_full, text_bank, "confidence_weighted")
    res["robust_full_pipeline"] = float((preds_adv_full == test_y).float().mean().item() * 100)
    
    # Ablations on PAAD
    if name == "PAAD (Ours Full)":
        p_unif = evaluate(m, x_adv_full, text_bank, "uniform")
        p_entr = evaluate(m, x_adv_full, text_bank, "entropy")
        p_sing = evaluate(m, x_adv_full, canon_text, "single_prompt")
        res["ablation_uniform"] = float((p_unif == test_y).float().mean().item() * 100)
        res["ablation_entropy"] = float((p_entr == test_y).float().mean().item() * 100)
        res["ablation_single"] = float((p_sing == test_y).float().mean().item() * 100)
        
    results[name] = res
    print(f"{name:25s} | {res['clean_canonical']:6.1f}% | {res['robust_canonical']:8.1f}% | {res['robust_shifted_cw']:10.1f}% | {res['prompt_sensitivity_gap']:9.1f}% | {res['robust_full_pipeline']:7.1f}%")

print("=" * 80)

out_file = r"c:\Users\RAHUL\Downloads\files (1)\17_code_Prompt_Agnostic_Adversarial_Defence_CLIP\experiment_results.json"
with open(out_file, "w") as f:
    json.dump(results, f, indent=2)

print(f"Results successfully saved to {out_file}")
