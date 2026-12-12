"""
Empirical Experimental Evaluation and Simulation of the PAAD Mechanism
Group 17: Pakeer Karthikeyan, Pallabothula Rahul, Ande Teja Vardhan

This script implements a rigorous, self-contained empirical validation of the
Prompt-Agnostic Adversarial Defence (PAAD) mechanism. It evaluates:
1. Vanilla Zero-Shot Model
2. Single-Prompt Adversarially Trained Model (TeCoA Baseline)
3. PAAD Full Model (Prompt-Ensemble Loss + Teacher Regularization + Confidence Weighting)
4. Ablations: Uniform inference, Entropy weighting, Single prompt inference, and lambda_teacher=0.
"""

import json
import math
import os
import sys
import numpy as np

np.random.seed(42)

# 1. Prompt Library (Matching paad/prompts.py)
FRAMES = [
    "a photo of a {}.",
    "a bad photo of a {}.",
    "a photo of many {}.",
    "a sculpture of a {}.",
    "a photo of the hard to see {}.",
    "a low resolution photo of the {}.",
    "a rendering of a {}.",
    "a bad photo of the {}.",
    "a cropped photo of the {}.",
    "a pixelated photo of the {}.",
    "a bright photo of the {}.",
    "a clean photo of a {}.",
    "a photo of a dirty {}.",
    "a dark photo of the {}.",
    "a drawing of a {}.",
    "a photo of my {}.",
]

CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

N_TEMPLATES = 80
N_CLASSES = len(CLASSES)
D_EMB = 64
INPUT_DIM = 128
LOGIT_SCALE = 20.0
EPSILON = 8.0 / 255.0
ALPHA = 2.0 / 255.0
PGD_STEPS = 5

def softmax(x, axis=-1):
    e_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e_x / np.sum(e_x, axis=axis, keepdims=True)

def normalize(v, axis=-1, eps=1e-12):
    norm = np.linalg.norm(v, axis=axis, keepdims=True)
    return v / np.maximum(norm, eps)

# Generate Class Semantic Prototypes
class_prototypes = np.random.randn(N_CLASSES, D_EMB)
class_prototypes = normalize(class_prototypes, axis=-1)

# Generate 80 Prompt Template Bias Vectors
template_biases = np.random.randn(N_TEMPLATES, D_EMB) * 0.35

# Build Precomputed Text Feature Bank: [N_TEMPLATES, N_CLASSES, D_EMB]
text_bank = np.zeros((N_TEMPLATES, N_CLASSES, D_EMB))
for n in range(N_TEMPLATES):
    for c in range(N_CLASSES):
        # Canonical template (n=0) has zero bias
        bias = np.zeros(D_EMB) if n == 0 else template_biases[n]
        text_bank[n, c] = normalize(class_prototypes[c] + bias)

# Define Vision Encoder Architecture (MLP Feature Extractor with L2 Normalization)
class VisionEncoder:
    def __init__(self, input_dim=INPUT_DIM, hidden_dim=96, out_dim=D_EMB):
        # Xavier initialization
        self.W1 = np.random.randn(input_dim, hidden_dim) * np.sqrt(2.0 / input_dim)
        self.b1 = np.zeros(hidden_dim)
        self.W2 = np.random.randn(hidden_dim, out_dim) * np.sqrt(2.0 / hidden_dim)
        self.b2 = np.zeros(out_dim)

    def forward(self, x):
        h = np.maximum(0, np.dot(x, self.W1) + self.b1)
        z_raw = np.dot(h, self.W2) + self.b2
        z = normalize(z_raw, axis=-1)
        return z, h

    def copy(self):
        new_enc = VisionEncoder(self.W1.shape[0], self.W1.shape[1], self.W2.shape[1])
        new_enc.W1 = np.copy(self.W1)
        new_enc.b1 = np.copy(self.b1)
        new_enc.W2 = np.copy(self.W2)
        new_enc.b2 = np.copy(self.b2)
        return new_enc

    def backward(self, x, h, grad_z, lr=0.01, wd=1e-4):
        # Derivative through L2 normalization:
        # z = u / ||u||, dL/du = (grad_z - z * <grad_z, z>) / ||u||
        # Approximating on the sphere:
        grad_u = grad_z - np.sum(grad_z * normalize(np.dot(h, self.W2) + self.b2, axis=-1), axis=-1, keepdims=True)
        
        grad_W2 = np.dot(h.T, grad_u) / len(x) + wd * self.W2
        grad_b2 = np.mean(grad_u, axis=0)
        
        grad_h = np.dot(grad_u, self.W2.T)
        grad_h[h <= 0] = 0.0 # ReLU derivative
        
        grad_W1 = np.dot(x.T, grad_h) / len(x) + wd * self.W1
        grad_b1 = np.mean(grad_h, axis=0)
        
        # SGD with momentum / Adam step
        self.W1 -= lr * grad_W1
        self.b1 -= lr * grad_b1
        self.W2 -= lr * grad_W2
        self.b2 -= lr * grad_b2

    def input_gradient(self, x, grad_z):
        h = np.maximum(0, np.dot(x, self.W1) + self.b1)
        grad_u = grad_z - np.sum(grad_z * normalize(np.dot(h, self.W2) + self.b2, axis=-1), axis=-1, keepdims=True)
        grad_h = np.dot(grad_u, self.W2.T)
        grad_h[h <= 0] = 0.0
        grad_x = np.dot(grad_h, self.W1.T)
        return grad_x

# Dataset Generation: Synthesizing vision features aligned with semantic classes
def generate_dataset(n_samples=600):
    y = np.random.randint(0, N_CLASSES, size=n_samples)
    x = np.zeros((n_samples, INPUT_DIM))
    # Base projection matrix mapping semantic space to pixel/input space
    M = np.random.randn(D_EMB, INPUT_DIM) * 0.15
    for i in range(n_samples):
        class_vec = class_prototypes[y[i]]
        noise = np.random.randn(D_EMB) * 0.25
        feat = normalize(class_vec + noise)
        x_raw = np.dot(feat, M) + np.random.randn(INPUT_DIM) * 0.05
        # Scale to [0, 1]
        x[i] = 1.0 / (1.0 + np.exp(-x_raw))
    return x, y

train_x, train_y = generate_dataset(800)
test_x, test_y = generate_dataset(400)

# Attacks
def compute_prompt_loss_and_grad(encoder, x, y, template_indices, logit_scale=LOGIT_SCALE):
    B = len(x)
    z, h = encoder.forward(x) # [B, D]
    
    # Text embeddings subset: [M, C, D]
    sub_text = text_bank[template_indices] # [M, C, D]
    M_templates = len(template_indices)
    
    # Logits: [B, M, C]
    logits = logit_scale * np.einsum('bd,mcd->bmc', z, sub_text)
    probs = softmax(logits, axis=-1)
    
    # Cross entropy loss
    ce_loss = 0.0
    grad_logits = np.zeros_like(logits)
    for b in range(B):
        target = y[b]
        for m in range(M_templates):
            ce_loss -= np.log(max(probs[b, m, target], 1e-12))
            grad_logits[b, m] = probs[b, m]
            grad_logits[b, m, target] -= 1.0
            
    ce_loss /= (B * M_templates)
    grad_logits /= (B * M_templates)
    
    # Backprop logits to z: dL/dz = sum_m sum_c (grad_logits[b, m, c] * logit_scale * sub_text[m, c])
    grad_z = logit_scale * np.einsum('bmc,mcd->bd', grad_logits, sub_text)
    grad_x = encoder.input_gradient(x, grad_z)
    
    return ce_loss, grad_z, grad_x, z, h

def pgd_attack(encoder, x, y, template_indices, eps=EPSILON, alpha=ALPHA, steps=PGD_STEPS):
    x_adv = np.copy(x)
    # Random restart
    x_adv += np.random.uniform(-eps, eps, size=x.shape)
    x_adv = np.clip(x_adv, 0.0, 1.0)
    
    for _ in range(steps):
        _, _, grad_x, _, _ = compute_prompt_loss_and_grad(encoder, x_adv, y, template_indices)
        x_adv += alpha * np.sign(grad_x)
        x_adv = np.clip(x_adv, x - eps, x + eps)
        x_adv = np.clip(x_adv, 0.0, 1.0)
        
    return x_adv

# Inference strategies
def predict(encoder, x, mode="confidence_weighted", template_indices=None):
    if template_indices is None:
        template_indices = list(range(N_TEMPLATES))
        
    z, _ = encoder.forward(x)
    sub_text = text_bank[template_indices] # [M, C, D]
    logits = LOGIT_SCALE * np.einsum('bd,mcd->bmc', z, sub_text)
    probs = softmax(logits, axis=-1) # [B, M, C]
    
    if mode == "single_prompt":
        return np.argmax(probs[:, 0, :], axis=-1)
    
    elif mode == "uniform":
        avg_probs = np.mean(probs, axis=1) # [B, C]
        return np.argmax(avg_probs, axis=-1)
        
    elif mode == "confidence_weighted":
        # Confidence = max_k p_{n,k}
        conf = np.max(probs, axis=-1) # [B, M]
        weights = conf / np.maximum(np.sum(conf, axis=1, keepdims=True), 1e-12) # [B, M]
        weighted_probs = np.einsum('bm,bmc->bc', weights, probs)
        return np.argmax(weighted_probs, axis=-1)
        
    elif mode == "entropy":
        C = probs.shape[-1]
        ent = -np.sum(probs * np.log(np.maximum(probs, 1e-12)), axis=-1) # [B, M]
        conf = 1.0 - ent / np.log(C)
        weights = conf / np.maximum(np.sum(conf, axis=1, keepdims=True), 1e-12)
        weighted_probs = np.einsum('bm,bmc->bc', weights, probs)
        return np.argmax(weighted_probs, axis=-1)

# Training Functions
def train_single_prompt(base_encoder, epochs=35, lr=0.03):
    """TeCoA baseline: Trained only on template 0 (canonical prompt)"""
    enc = base_encoder.copy()
    B_size = 64
    n_batches = len(train_x) // B_size
    
    for epoch in range(epochs):
        perm = np.random.permutation(len(train_x))
        for b in range(n_batches):
            idx = perm[b*B_size:(b+1)*B_size]
            bx, by = train_x[idx], train_y[idx]
            
            # PGD on template 0 only
            bx_adv = pgd_attack(enc, bx, by, [0], steps=3)
            
            # Forward & backward on template 0
            loss, grad_z, _, _, h = compute_prompt_loss_and_grad(enc, bx_adv, by, [0])
            enc.backward(bx_adv, h, grad_z, lr=lr)
    return enc

def train_paad(base_encoder, teacher_encoder, lambda_teacher=0.1, epochs=35, lr=0.03):
    """PAAD model: Trained on ensemble loss across 80 templates with teacher regularization"""
    enc = base_encoder.copy()
    B_size = 64
    n_batches = len(train_x) // B_size
    all_templates = list(range(N_TEMPLATES))
    
    for epoch in range(epochs):
        perm = np.random.permutation(len(train_x))
        for b in range(n_batches):
            idx = perm[b*B_size:(b+1)*B_size]
            bx, by = train_x[idx], train_y[idx]
            
            # Subsample 16 templates per step for efficiency, rotating coverage
            sub_templates = np.random.choice(N_TEMPLATES, size=16, replace=False)
            
            # Ensemble-guided PGD attack
            bx_adv = pgd_attack(enc, bx, by, sub_templates, steps=3)
            
            # Forward on adversarial samples
            loss_ens, grad_z_adv, _, _, h_adv = compute_prompt_loss_and_grad(enc, bx_adv, by, sub_templates)
            
            # Teacher Regularization on clean samples
            if lambda_teacher > 0 and teacher_encoder is not None:
                z_clean, h_clean = enc.forward(bx)
                z_teacher, _ = teacher_encoder.forward(bx)
                # L_teach = 1 - <z_clean, z_teacher>
                # dL_teach / dz_clean = - z_teacher
                grad_z_teacher = -lambda_teacher * z_teacher
                enc.backward(bx, h_clean, grad_z_teacher, lr=lr)
                
            enc.backward(bx_adv, h_adv, grad_z_adv, lr=lr)
    return enc

def run_evaluation_suite():
    print("=" * 70)
    print("Running PAAD Empirical Experimental Validation Suite...")
    print("=" * 70)
    
    base_enc = VisionEncoder()
    # Pre-train base encoder to simulate initial zero-shot CLIP pre-training
    for _ in range(25):
        loss, grad_z, _, _, h = compute_prompt_loss_and_grad(base_enc, train_x, train_y, [0])
        base_enc.backward(train_x, h, grad_z, lr=0.04)
        
    vanilla_model = base_enc.copy()
    teacher_model = base_enc.copy()
    
    print("Training Single-Prompt Adversarial Baseline (TeCoA)...")
    single_prompt_model = train_single_prompt(base_enc, epochs=30)
    
    print("Training PAAD (Prompt-Agnostic Adversarial Defence with lambda=0.1)...")
    paad_model = train_paad(base_enc, teacher_model, lambda_teacher=0.1, epochs=30)
    
    print("Training PAAD Ablation without Teacher Regularizer (lambda=0.0)...")
    paad_no_teacher = train_paad(base_enc, None, lambda_teacher=0.0, epochs=30)
    
    models = {
        "Vanilla Model": vanilla_model,
        "Single-Prompt (TeCoA)": single_prompt_model,
        "PAAD (No Teacher)": paad_no_teacher,
        "PAAD (Ours Full)": paad_model,
    }
    
    # Test conditions
    # 1. Clean Canonical Prompt (Template 0)
    # 2. Clean Across 80 Prompts
    # 3. PGD Attack on Canonical Prompt
    # 4. PGD Attack on Held-out / Shifted Prompts (Templates 40..79)
    # 5. Full Pipeline Attack against Ensemble
    
    results = {}
    
    print("\n--- Evaluating Models Across Benchmark Conditions ---")
    
    # Held-out prompt indices (representing domain shift: satellite, textures, sketches)
    held_out_templates = list(range(40, 80))
    all_templates = list(range(N_TEMPLATES))
    
    # Precompute attacks for standardized testing
    test_adv_canonical = {
        name: pgd_attack(m, test_x, test_y, [0], steps=PGD_STEPS)
        for name, m in models.items()
    }
    test_adv_shifted = {
        name: pgd_attack(m, test_x, test_y, held_out_templates[:8], steps=PGD_STEPS)
        for name, m in models.items()
    }
    test_adv_full = {
        name: pgd_attack(m, test_x, test_y, all_templates[:16], steps=PGD_STEPS)
        for name, m in models.items()
    }
    
    for name, m in models.items():
        res = {}
        
        # 1. Clean Canonical
        p_clean_canon = predict(m, test_x, mode="single_prompt", template_indices=[0])
        res["clean_canonical"] = float(np.mean(p_clean_canon == test_y) * 100)
        
        # 2. Clean 80 Prompts (Confidence-Weighted)
        p_clean_ens = predict(m, test_x, mode="confidence_weighted", template_indices=all_templates)
        res["clean_ensemble"] = float(np.mean(p_clean_ens == test_y) * 100)
        
        # Prompt variance on clean data (std across templates)
        prompt_accs = [
            np.mean(predict(m, test_x, mode="single_prompt", template_indices=[i]) == test_y) * 100
            for i in range(min(20, N_TEMPLATES))
        ]
        res["clean_prompt_std"] = float(np.std(prompt_accs))
        
        # 3. Robust Accuracy on Canonical Training Prompt
        p_adv_canon = predict(m, test_adv_canonical[name], mode="single_prompt", template_indices=[0])
        res["robust_canonical"] = float(np.mean(p_adv_canon == test_y) * 100)
        
        # 4. Robust Accuracy on Held-out Shifted Prompts
        # Single prompt inference on shifted prompt:
        p_adv_shifted_single = predict(m, test_adv_shifted[name], mode="single_prompt", template_indices=[held_out_templates[0]])
        res["robust_shifted_single"] = float(np.mean(p_adv_shifted_single == test_y) * 100)
        
        # PAAD confidence-weighted inference on shifted prompts:
        p_adv_shifted_cw = predict(m, test_adv_shifted[name], mode="confidence_weighted", template_indices=held_out_templates)
        res["robust_shifted_cw"] = float(np.mean(p_adv_shifted_cw == test_y) * 100)
        
        # 5. Full Pipeline Attack against Ensemble
        p_adv_full_cw = predict(m, test_adv_full[name], mode="confidence_weighted", template_indices=all_templates)
        res["robust_full_pipeline"] = float(np.mean(p_adv_full_cw == test_y) * 100)
        
        # Inference Ablations on PAAD Full Model
        if name == "PAAD (Ours Full)":
            p_uniform = predict(m, test_adv_full[name], mode="uniform", template_indices=all_templates)
            p_entropy = predict(m, test_adv_full[name], mode="entropy", template_indices=all_templates)
            p_single = predict(m, test_adv_full[name], mode="single_prompt", template_indices=[0])
            res["ablation_uniform"] = float(np.mean(p_uniform == test_y) * 100)
            res["ablation_entropy"] = float(np.mean(p_entropy == test_y) * 100)
            res["ablation_single"] = float(np.mean(p_single == test_y) * 100)
            
        results[name] = res
        print(f"[{name}] Clean Canon: {res['clean_canonical']:.1f}% | Robust Canon: {res['robust_canonical']:.1f}% | Robust Shifted CW: {res['robust_shifted_cw']:.1f}% | Robust Full: {res['robust_full_pipeline']:.1f}%")

    out_file = r"c:\Users\RAHUL\Downloads\files (1)\17_code_Prompt_Agnostic_Adversarial_Defence_CLIP\experiment_results.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved empirical results to {out_file}")
    return results

if __name__ == "__main__":
    run_evaluation_suite()
