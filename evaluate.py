"""Clean + robust accuracy on zero-shot datasets (PGD and AutoAttack)."""
import argparse, json, os
import torch
from tqdm import tqdm

from paad.attacks import pgd_ensemble
from paad.data import ZERO_SHOT, get_dataset, get_loader
from paad.inference import PAADClassifier
from paad.model import (PixelSpaceEncoder, load_clip, precompute_text_features)
from paad.prompts import TEMPLATES, BASELINE_TEMPLATE


def pgd_on_classifier(clf, x, y, eps, steps, alpha=None):
    """White-box PGD against the *whole* defended classifier (ensemble included)."""
    alpha = alpha or 2.5 * eps / steps
    xa = (x + torch.empty_like(x).uniform_(-eps, eps)).clamp(0, 1)
    for _ in range(steps):
        xa.requires_grad_(True)
        loss = torch.nn.functional.cross_entropy(clf(xa), y)
        g, = torch.autograd.grad(loss, xa)
        xa = xa.detach() + alpha * g.sign()
        xa = torch.min(torch.max(xa, x - eps), x + eps).clamp(0, 1)
    return xa.detach()


def run_autoattack(clf, x, y, eps, version):
    from autoattack import AutoAttack  # pip install git+https://github.com/fra31/auto-attack
    adv = AutoAttack(clf, norm="Linf", eps=eps, version=version, verbose=False)
    return adv.run_standard_evaluation(x, y, bs=x.shape[0])


@torch.no_grad()
def _acc(clf, x, y):
    return (clf(x).argmax(1) == y).float().sum().item()


def evaluate_dataset(clf_fn, name, args, dev):
    ds, names = get_dataset(name, args.data_root, "test")
    clf = clf_fn(names).to(dev).eval()
    loader = get_loader(ds, args.batch_size, subset=args.subset)
    n = clean = rob = 0
    for x, y in tqdm(loader, desc=name):
        x, y = x.to(dev), y.to(dev)
        n += len(y); clean += _acc(clf, x, y)
        if args.attack == "pgd":
            xa = pgd_on_classifier(clf, x, y, args.eps, args.pgd_steps)
        else:
            xa = run_autoattack(clf, x, y, args.eps, args.aa_version)
        rob += _acc(clf, xa, y)
    return {"clean": 100 * clean / n, "robust": 100 * rob / n, "n": n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=None, help="PAAD vision-encoder .pt (None = vanilla CLIP)")
    ap.add_argument("--arch", default="ViT-B-32")
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--datasets", nargs="+", default=ZERO_SHOT)
    ap.add_argument("--inference", choices=["single", "uniform", "confidence"], default="confidence")
    ap.add_argument("--eval-template", default=None, help="template for --inference single")
    ap.add_argument("--attack", choices=["pgd", "autoattack"], default="pgd")
    ap.add_argument("--aa-version", default="standard", help="standard | rand | custom")
    ap.add_argument("--eps", type=float, default=1 / 255)
    ap.add_argument("--pgd-steps", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--subset", type=int, default=None)
    ap.add_argument("--out", default="results.json")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    clip_model, tok = load_clip(args.arch, device=dev)
    enc = PixelSpaceEncoder(clip_model.visual).to(dev)
    if args.checkpoint:
        enc.load_state_dict(torch.load(args.checkpoint, map_location=dev))
    enc.eval()
    scale = clip_model.logit_scale.exp().item()

    if args.inference == "single":
        templates, mode = [args.eval_template or BASELINE_TEMPLATE], "uniform"
    else:
        templates, mode = TEMPLATES, ("uniform" if args.inference == "uniform" else "maxprob")

    def clf_fn(names):
        tf = precompute_text_features(clip_model, tok, names, templates, dev)
        return PAADClassifier(enc, tf, scale, mode=mode)

    res = {d: evaluate_dataset(clf_fn, d, args, dev) for d in args.datasets}
    res["_average"] = {k: sum(v[k] for v in res.values()) / len(res) for k in ("clean", "robust")}
    json.dump(res, open(args.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
