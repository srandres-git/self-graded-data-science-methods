# Module II · Unsupervised learning to explore, describe and visualize data

Finding structure without a response variable: a few dimensions that summarize many variables (principal components, and nonlinear maps such as t-SNE and UMAP), and groups of similar observations (clustering, coming next). The notebooks of this module are in **R**: run `python -m selfgrade setup-r` once first (see the [main README](../../README.md)), and m01/08 if R is new to you.

> These are the **blank originals**. Work on your own copies in `workspace/` (run `python -m selfgrade update`).

| # | Notebook | You'll learn to | Time |
|---|---|---|---|
| 01 | [Principal components from scratch](01_principal-components-from-scratch.ipynb) | Test whether a correlation matrix is worth compressing (det, Bartlett, KMO), derive PCA as an eigenvalue problem, compute eigenvalues, scores and loadings by hand, choose covariance vs correlation, and measure what q components keep | ≈ 2 h |
| 02 | [PCA in practice](02_pca-in-practice.ipynb) | Choose how many components, run PCA with prcomp(), a tidymodels recipe and FactoMineR and reconcile them, draw biplots, and relate the components to the diagnosis, unusual patients and bootstrap uncertainty | ≈ 2 h |
| 03 | [Neighbor embeddings from scratch](03_neighbor-embeddings-from-scratch.ipynb) | Build t-SNE by hand (neighbor probabilities, perplexity, KL divergence, the Student-t map, its gradient), run your own t-SNE, and say exactly what UMAP changes | ≈ 2 h |
| 04 | [Neighbor embeddings in practice](04_neighbor-embeddings-in-practice.ipynb) | Run PCA, t-SNE and UMAP through one interface, score maps by the neighbors and distances they keep, avoid the classic misreadings, map new patients with step_umap, and decide when a nonlinear map pays off | ≈ 2 h |

**Data:** Breast Cancer Wisconsin (Diagnostic) ([doi](https://doi.org/10.24432/C5DW2B)) and Optical Recognition of Handwritten Digits ([doi](https://doi.org/10.24432/C50P49)), both from the UCI Machine Learning Repository (CC BY 4.0), downloaded automatically by `load_wdbc()` and `load_digits()`.
**Based on:** Module II of the diploma *Métodos Estadísticos y Matemáticos para la Ciencia de Datos* (UNAM, 2026). Each notebook's header lists the course materials it draws on.
