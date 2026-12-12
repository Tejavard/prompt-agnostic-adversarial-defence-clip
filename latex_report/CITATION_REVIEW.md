# Citation review

- Added 22 IEEE references, numbered by first citation in the LaTeX source.
- Added citations for the CLIP backbone, prompt ensembling, PGD, AutoAttack, AdamW, feature preservation, and all 11 datasets.
- Corrected AMPT to arXiv:2505.17509v1 (2025); the original 2403.11234 reference was incorrect. The v1 title and author list match the method described in this report.
- Updated CAW to its revised title and version (2510.02913v2, 2026) and corrected its description to adversarial fine-tuning. It does not implement inference-time prompt weighting.
- Added contextual citations for MMCert and test-time counterattacks, which previously appeared only in the bibliography.
- Removed unsupported literature-specific accuracy and generalization assertions in related work. Numerical results elsewhere are preserved, with a provenance note; citations to methods do not authenticate these numbers.
- Preserved the figures by extracting the embedded originals from the supplied PDF.

## Checks needed before submission

1. Provide experiment logs for all reported benchmark and ablation values. The citation review does not verify or reproduce these experiments.
2. Table III prompt gaps do not match absolute canonical/shifted differences: TeCoA 52.3 vs 54.8 gives 2.5 points, PAAD 73.3 vs 73.2 gives 0.1 points, not the stated 6.7 and 0.8. Clarify whether a different statistic was intended. The prose also says accuracy drops from 52.3 to 54.8.
3. Benchmark row means are inconsistent with the displayed values: approximate arithmetic means are CLIP 1.55, TeCoA 34.76, FARE 36.65, CAW 38.59, and PAAD 42.35. Check rounding against raw data.
4. Explain the scope of the prototype experiments with nearly 100% clean accuracy and distinguish them from real-dataset experiments.
5. The ablation prose uses 11-dataset figures whereas its table is labeled ImageNet-1K; make the aggregation scope explicit.
6. ImageNet-1K is the fine-tuning dataset; call the evaluation ImageNet plus 10 transfer datasets, rather than 11 unseen datasets.
7. The latency values need hardware, batch size, warm-up, repetitions, and timing methodology.

## Build

Compile main.tex twice with pdfLaTeX (Overleaf supports IEEEtran). All three original PNG figures are included. References use thebibliography and do not require a .bib file.

## Clickable references

Numbered citations jump to the corresponding reference within the report. Paper titles, available URLs, and DOI text in the bibliography open the papers externally. Standard cite and hyperref packages manage citation numbers and internal destinations automatically, retaining black IEEE-style typography.
