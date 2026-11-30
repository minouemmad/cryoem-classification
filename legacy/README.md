# Legacy

Earlier approaches kept for reference; not part of the current pipeline (see the top-level README):
reconstruction-guided latent trees (`recon_tree.py`, `dataset/run_pipeline.sh`, leaf chains), latent-space and decoder diagnostics,
focused cryoDRGN, PC1 trajectories, and prior / deformation variants of the trainer (`train_vae_gmmprior.py`, `train_vae_diffprior.py`,
`train_rae_fprior.py`, `train_rae_deform.py`). Paths inside these scripts point at the old `scripts/cryodrgn/` layout.

`window_methods/` (from the 2026-11-23 layout): P7-window / PC1-end-ladder volume finding, the first residual-axis split, map scoring
against the J2923 classes (own-state score, size plateau, off-line rule) and the lanes that ran them. Superseded by pipeline/4_residual - 6_classes.

`abinitio_refine/` (to 2026-11-26): every class exported as a STAR without poses and refined by ab initio -> NU (`submit.sh`, `cs_chain.py`, the
feeder), spread over several cryoSPARC instances (`remote/`), with `auto_select.sh` driving K selection; `compare/` aligned every map into the
older deck frame and `deck/` built that deck.  Replaced by `pipeline/7_refine/maps` (one consensus NU per dataset; own-pose NU / consensus-pose
reconstruction per class).  Paths inside assume the old locations (`pipeline/7_refine/`, `pipeline/8_compare/`, `tools/deck/`).
