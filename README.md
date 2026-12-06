# Chimera-PhysChem (Version 1.0)

**Dual-Alphabet ZStandard Compression Dictionaries Fused with Multi-Scale Physicochemical SVD for Sub-Millisecond CPU Protein Function Classification Under Strict Zero-Family-Overlap Evaluation**

- **Author:** Andrés Sebastián Pirolo (Independent Researcher, Buenos Aires, Argentina)
- **ORCID:** [0009-0004-3899-1222](https://orcid.org/0009-0004-3899-1222)
- **Concept DOI:** [10.5281/zenodo.18039170](https://doi.org/10.5281/zenodo.18039170)
- **Contact:** lctrnc1@gmail.com
- **Software License:** PolyForm Noncommercial License 1.0.0 (`LICENSE`) + Defensive Prior Art Notice

## Contents
- `Pirolo2026_Chimera_PhysChem_Protein_Classification_v1.pdf` — Complete standalone v1.0 manuscript (11 pages).
- `chimera_physchem.py` — Standalone, scikit-learn-compatible Python reference implementation of `ChimeraPhysChemClassifier` (Algorithm 1).
- `notebooks/Chimera_PhysChem_HomologyFree_Audit_Colab.ipynb` — End-to-end Google Colab CPU verification notebook (8,870 reviewed Swiss-Prot proteins, 8-model ablation + shuffled-label control).
- `data/chimera_physchem_results_v1.csv` — Verified 8-model CPU ablation table.
- `data/chimera_physchem_5fold_cv_v1.csv` — Verified 5-fold family-grouped CV (`FamilyOverlap = 0`) with 95% CIs.
- `data/chimera_physchem_perclass_fold5_v1.csv` — Per-class Precision/Recall/F1 breakdown on Fold 5 (`N = 1,774`).
- `latex/` — Full LaTeX source and figures (`fig0_chimera_architecture.jpg`, `fig1_chimera_ablation.pdf`, `fig2_pareto_latency_gain.pdf`).
- `LICENSE` — PolyForm Noncommercial License 1.0.0 and Statement of Prior Art.

## Key Verified Results (8,870 Reviewed Swiss-Prot Proteins, 5 Classes, Pure CPU)
- **Regime 1 (Random Split, FO=595):** Acc `74.07%`, Macro-F1 `0.7435`, MCC `+0.6803` (`1.02 ms/protein`)
- **Regime 2 (Zero-Family-Overlap, FO=0):** Acc `46.74%`, Macro-F1 `0.4839`, MCC `+0.3908` (`0.71 ms/protein`)
- **5-Fold Family-Grouped CV (FO=0):** Mean Acc `44.33%`, Macro-F1 `0.4325` (95% CI: `0.3648–0.5001`), MCC `+0.3177` (95% CI: `0.1963–0.4391`)
- **Per-Class Zero-Family-Overlap F1 (Fold 5, N=1,774):** Defense `0.70`, Structural `0.70`, Enzyme `0.45`, Receptor `0.40`, Transport `0.26`
