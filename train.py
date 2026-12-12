"""Prompt-Ensemble Contrastive Training (PAAD training phase).

Only the vision encoder is updated; the text tower is frozen and its features
for all 80 templates x all classes are computed once up front.
"""
import argparse, json, os, time
import torch
from tqdm import tqdm

from paad.attacks import pgd_ensemble
from paad.data import get_dataset, get_loader
from paad.losses import ensemble_loss, teacher_regulariser
from paad.model import (PixelSpaceEncoder, load_clip, make_teacher,
                        precompute_text_features)
from paad.prompts import TEMPLATES, BASELINE_TEMPLATE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--dataset", default="imagenet")
    ap.add_argument("--arch", default="ViT-B-32")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--eps", type=float, default=1 / 255)
    ap.add_argument("--pgd-steps", type=int, default=2)
    ap.add_argument("--lambda-teacher", type=float, default=0.1,
                    help="weight of the clean-feature teacher regulariser (0 = off)")
    ap.add_argument("--single-prompt", action="store_true",
                    help="ablation: train with one template only (TeCoA-style)")
    ap.add_argument("--subset", type=int, default=None, help="debug: use N images")
    ap.add_argument("--out", default="checkpoints")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)

    clip_model, tok = load_clip(a.arch, device=dev)
    ds, names = get_dataset(a.dataset, a.data_root, "train")
    templates = [BASELINE_TEMPLATE] if a.single_prompt else TEMPLATES
    text = precompute_text_features(clip_model, tok, names, templates, dev)  # [N,C,D]
    print(f"text bank {tuple(text.shape)} ({len(templates)} templates)")

    student = PixelSpaceEncoder(clip_model.visual).to(dev).train()
    teacher = make_teacher(student) if a.lambda_teacher > 0 else None
    opt = torch.optim.AdamW(student.parameters(), lr=a.lr, weight_decay=a.wd)
    loader = get_loader(ds, a.batch_size, shuffle=True, subset=a.subset)
    total = a.epochs * len(loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=total,
                                                pct_start=0.1)
    scale = clip_model.logit_scale.exp().item()
    log, step = [], 0
    for ep in range(a.epochs):
        for x, y in tqdm(loader, desc=f"epoch {ep+1}/{a.epochs}"):
            x, y = x.to(dev), y.to(dev)
            x_adv = pgd_ensemble(student, x, y, text, a.eps, steps=a.pgd_steps,
                                 logit_scale=scale)
            student.train()
            loss_adv, _ = ensemble_loss(student(x_adv), text, y, scale)
            loss = loss_adv
            if teacher is not None:
                with torch.no_grad():
                    t_feat = teacher(x)
                loss = loss + a.lambda_teacher * teacher_regulariser(student(x), t_feat)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step(); step += 1
            if step % 20 == 0:
                log.append({"step": step, "loss": loss.item(), "adv_loss": loss_adv.item()})
        torch.save(student.state_dict(), os.path.join(a.out, f"paad_ep{ep+1}.pt"))
    json.dump(log, open(os.path.join(a.out, "train_log.json"), "w"), indent=1)
    print("saved to", a.out)


if __name__ == "__main__":
    main()
