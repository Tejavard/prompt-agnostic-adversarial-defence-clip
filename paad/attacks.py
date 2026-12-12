"""L-infinity PGD in [0,1] pixel space, guided by the prompt-ensemble loss."""
import torch
from .losses import ensemble_loss


def pgd_ensemble(encoder, x, y, text_feats, eps=1/255, alpha=None, steps=2,
                 logit_scale=100.0, random_start=True):
    """Craft adversarial images that maximise the ensemble loss.

    The attack is guided by the *same* multi-prompt loss used for training, so
    the examples are hard for every template at once rather than for one.
    """
    alpha = alpha if alpha is not None else 2.5 * eps / steps   # common PGD step rule
    was_training = encoder.training
    encoder.eval()
    x_adv = x.clone().detach()
    if random_start:
        x_adv = (x_adv + torch.empty_like(x).uniform_(-eps, eps)).clamp(0, 1)
    for _ in range(steps):
        x_adv.requires_grad_(True)
        loss, _ = ensemble_loss(encoder(x_adv), text_feats, y, logit_scale)
        grad, = torch.autograd.grad(loss, x_adv)
        x_adv = x_adv.detach() + alpha * grad.sign()
        x_adv = torch.min(torch.max(x_adv, x - eps), x + eps).clamp(0, 1)
    encoder.train(was_training)
    return x_adv.detach()
