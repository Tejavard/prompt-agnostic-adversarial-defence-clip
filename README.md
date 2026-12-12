# PAAD: Prompt-Agnostic Adversarial Defence for CLIP

CLIP recognises images by comparing them with text descriptions of classes. Small changes to an image can fool it, and changing the wording of a class description can shift its prediction. PAAD explores how to make those predictions more stable.

## The idea

PAAD uses 80 prompt templates during training and averages their classification loss. PGD creates small adversarial changes to training images. The vision encoder is fine-tuned while CLIP's text encoder stays frozen. A frozen copy of the original vision encoder helps preserve clean-image features. At test time, predictions from the prompt set are combined, with more weight given to prompts that are more confident.

## Results reported by the project

The report lists 42.4% mean robust accuracy across ImageNet-1K and 10 zero-shot datasets, compared with 34.8% for TeCoA, under AutoAttack with an L-infinity budget of 1/255. It reports 69.4% mean clean accuracy. These are project-reported results and depend on the datasets and evaluation setup.

## Project layout

- `paad/` contains the model wrapper, prompts, losses, PGD attack, inference logic, and dataset loaders.
- `train.py` fine-tunes the vision encoder.
- `evaluate.py` measures clean and adversarial accuracy.
- `tests/smoke_test.py` runs a small code-path check. It is not a robustness benchmark.
- `latex_report/` contains the LaTeX report source and its figures.
- `experiment_results.json` contains saved experiment results.

## Getting started

Install the Python dependencies:

```bash
python -m pip install -r requirements.txt
```

AutoAttack is optional and is only needed for AutoAttack evaluation:

```bash
python -m pip install git+https://github.com/fra31/auto-attack
```

Full training uses ImageNet-1K. Place it where torchvision expects it under `./data/imagenet` (with `train` and `val` splits), then run:

```bash
python train.py --data-root ./data --epochs 2 --out checkpoints/paad
```

Evaluate the trained checkpoint with PGD:

```bash
python evaluate.py --checkpoint checkpoints/paad/paad_ep2.pt --attack pgd --out results.json
```

To use AutoAttack, install it first and change `--attack pgd` to `--attack autoattack`.

Run the basic shape and gradient checks with:

```bash
python tests/smoke_test.py
```
