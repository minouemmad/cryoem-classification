# cryoem-classification

Label-free conformational classification of hCFTR cryo-EM particles.

The core is **RPC (residual-PCA clustering)**: a probabilistic PCA fitted directly to the whitened residuals between each particle image and the projection of a reference map, at fixed consensus poses. A starting axis orders the particles, a conditioned search adds further coordinates, classes are cut in that coordinate space, and every class is refined in cryoSPARC to a final map.

- **Measured on maps, not particle scores.** Decisions are made on back-projected half maps of the real images, so they can be checked between independent halves.
- **One residual model, several starting axes.** The variants differ only in how the first coordinate is read off the residual model (table below).
- **Reference classes for evaluation only.** cryoSPARC heterogeneous-refinement classes are refined by the same route and compared at the end. They never feed a fit, a mask or a choice.

## Pipeline

| Stage | Folder | What it does |
|---|---|---|
| 0 | `pipeline/0_consensus` | consensus NU poses → 128 px stack, `poses.pkl`, `ctf.pkl`, STAR |
| 1 | `pipeline/1_envelope` | protein envelope and TMD1 / NBD1 / TMD2 / NBD2 regions from a fitted model (6MSM, 5UAK or the lab model) |
| 2 | `pipeline/2_train` | *optional:* cryoDRGN RAE / VAE / AE trainers, only for the `latent` and volume-PC starts |
| 3 | `pipeline/3_scores` | starting axis (`start.py`, one per variant) |
| 4 | `pipeline/4_residual` | residual model (`residual_ppca.py`), sharpening of the start (`sharpen.py`), optional per-domain / per-subset fits |
| 5 | `pipeline/5_search` | fully conditioned search for further coordinates |
| 6 | `pipeline/6_classes` | classes on the cell maps for K = 1..10, K scan, K rules across variants and seeds (`krules.py`), seed reproducibility, variant gate, optional soft windows |
| 7 | `pipeline/7_refine` | label sets → STARs (`stars.py`) → final class maps (`maps/`) |
| 8 | `pipeline/8_compare` | evaluation only: map-vs-map correlations (`cc_all.py`), variant scores against heteroref and seeds (`score_variants.py`), domain occupancy, selection-bias checks (`bias/`) |
| 9 | `pipeline/9_volumes` | how many structurally distinct volumes a variant finds: grow K, keep new structure, merge duplicates |
| 10 | `pipeline/10_physics` | physical plausibility of the state count: free-energy basins and domain poses against thermal motion |

`pipeline/run_model.sh` runs stages 3–6 for one run (`pipe_worker.sh` queues runs). `tools/deck` builds the slide decks; `diagnostics/` holds evaluation-only checks; `legacy/` holds earlier approaches.

### Residual model (`4_residual/residual_ppca.py`)

The particles are split into equal-count cells $c(i)$ along the current coordinates, and $m_c$ is the back-projected map of cell $c$. A $K$-direction PPCA is fitted by EM to the whitened residuals in the 50–7 Å band:

$$y_i = a_i c_i P_i\Big(m_{c(i)}+\sum_{k=1}^{K} z_{ik}u_k\Big)+\varepsilon$$

Here $P_i$ is the projection at the fixed pose, $c_i$ the CTF and $a_i$ a per-particle scale. The eigen-volumes $u_k$ are confined to the protein envelope (or to one domain), and the M-step is one $K\times K$ normal equation per Fourier voxel. Directions learned on one half of the particles score the other half. With random cells (`start.py rand`) every cell map is the consensus, giving the unconditioned coordinates $z^{(0)}$ that all network-free starts use.

After the start, `sharpen.py` refines the axis against the images: it regresses each cell's position on the line between the two end maps, cross-fitted between halves. `5_search/search.py` then adds coordinates one round at a time, each the most half-map-reproducible direction left after conditioning on the earlier ones (permutation null, stop at p > 0.05). `6_classes/classes.py` groups 300 cells by weighted k-means **on their maps**, for K = 1..10.

### Variants (starting axis, `MP_START`)

| `MP_START` | Name | Main coordinate from $z^{(0)}$ |
|---|---|---|
| `free` | RPC | linear PCA, PC1 (3DVA-like) |
| `vq` | RPC-codebook | k-means codebook of 300 cells → back-projected cell maps → map PCA; particle score = mean over its 8 nearest cells |
| `diffmap` | RPC-diffusion map | spectral embedding of a k-NN graph (30 k subsample), extended by distance-weighted k-NN regression |
| `mlp` | RPC-MLP | denoising autoencoder 8→128→128→**1**→128→128→8; the bottleneck is a principal curve |
| `ica` | RPC-ICA | FastICA; the most bimodal independent component (Sarle's coefficient) |
| `gmm` | RPC-mixture | Dirichlet-process Gaussian mixture; posterior log-odds between the two heaviest components |
| `umap` | RPC-UMAP | 1-D UMAP of a 50 k subsample, extended by k-NN regression |
| `randdir` | control | a random direction in $z^{(0)}$; tests whether the choice of start matters |
| `latent` | cryoDRGN latent | PCA of a trained cryoDRGN encoder latent (needs stage 2) |
| unset | cryoDRGN volume-PC | PCA of 2,000 decoded medoid maps (needs stage 2) |

All variants share stages 4–7 unchanged. Options available to any variant:
- per-domain residual fits (`4_residual/domains`);
- fits inside a particle subset (`MCR_SUBSET`);
- variable-size soft windows along any coordinate (`6_classes/windows`);
- fixed-pose particle reassignment (`MP_REASSIGN=1`).

## Reproducibility

- **Half maps everywhere.** Residual-model folds are compared by principal angles. Search rounds use cross-products of independent half maps. A K passes the scan (`kselect.py`) only if every class map reproduces between halves ($cc\ge0.9$), every class's own component reproduces ($\ge0.5$), and the smallest class holds ≥ 4 % of the particles.
- **Seed replicates.** `MP_SEED=1` repeats a run with new random cells, k-means, subsamples and network initialisation (`start_<m>_s1`). `repro.py` matches classes and search rounds between seeds. `variant_gate.py` applies criteria fixed before the runs: a variant must reproduce across seeds, keep ≥ 2 rounds, differ from RPC, and beat the `randdir` control on more datasets.
- **Distinct volumes (`9_volumes`).** Three label-free definitions, none with a user threshold:
  1. **Seed-reproducible:** a new map's residual structure, after a non-negative fit by the volumes already found, must pass a 3D Laplacian-of-Gaussian blob test against its own half-map noise (phase-randomized null, family-wise 5 %). It must also reappear in the independent seed-1 run.
  2. **Effect size:** the same blob test, plus residual signal at least the noise of one class map.
  3. **Continuum:** equal-population bins along the main coordinate (`ktraj.py`), refined as an ordered series.

  `kpop.py` adds a dip test for separate particle populations.
- **Physics check (`10_physics`).**
  - `fes.py` counts free-energy basins, $G=-\ln p$, along the leading coordinates. The bandwidth is chosen by held-out likelihood, and each barrier must survive a particle bootstrap.
  - `domfit.py` fits TMD1, TMD2, NBD1 and NBD2 as rigid bodies into every class map and its half maps. It counts two maps as one state when their domain poses differ by less than the thermal fluctuation of an anisotropic network model plus fit noise.
- **Selection bias (`8_compare/bias`).**
  - `hold`: classes scored on half the Fourier pixels and reconstructed from the other half.
  - `nullseed`: a homogeneous simulation with the real poses, CTFs and noise, sorted the same way.

  Both should be run alongside any comparison of class maps.
- **Fixed seeds** in every random step. Every stage skips work whose output exists, so a rerun reproduces and extends the same files.

## Variant choice and K (2026-12-01)

Datasets: WT + ATP (`J4001`), WT + T2a nanobody (`J4624`), F508del/E1371W + ATP (`J2708`), E1371Q + ATP (`J399`). Every class map is an own-pose NU refinement; heteroref classes are refined by the same route and used only here.

**Scores** (`8_compare/score_variants.py`; cc = correlation of (map − consensus) difference maps at 8 Å inside the envelope):
- **Volume** $V=\tfrac12(V_{cov}+V_{prec})$, with $V_{cov}=\sum_h f_h\max_c cc(c,h)$ (every heteroref state found) and $V_{prec}=\sum_c q_c\max_h cc(c,h)$ (every class heteroref-like).
- **Size** $S=\sum_h\min(p_h,f_h)$: each class is assigned to its most similar heteroref map and $p_h$ sums the sizes assigned to $h$. Sizes are compared on the heteroref partition, so K = 2 and K = 8 are compared fairly.
- **Reproducibility** $R$: ARI of particle labels between `start_<m>` and the independent seed `start_<m>_s1`.

| Start | V (K 2–8) | S (K 2–8) | R (K 2–8) | V · S · R at chosen K |
|---|---|---|---|---|
| **ICA** | 0.74 | 0.73 | **0.44** | **0.76 · 0.78 · 0.57** |
| PCA (RPC) | 0.74 | 0.73 | 0.43 | 0.75 · 0.73 · 0.57 |
| codebook | 0.74 | 0.75 | 0.38 | 0.76 · 0.76 · 0.49 |
| mixture | 0.75 | 0.73 | 0.35 | 0.77 · 0.77 · 0.46 |
| diffusion map | 0.74 | 0.73 | 0.35 | 0.77 · 0.79 · 0.44 |
| UMAP | 0.73 | 0.77 | 0.32 | 0.76 · 0.79 · 0.40 |
| MLP | 0.74 | 0.70 | 0.27 | 0.76 · 0.77 · 0.31 |

Volume similarity ties across variants (spread 0.02 against a seed-to-seed noise of ±0.03), so reproducibility decides. **ICA** is the most reproducible and has the best combined score at the chosen K, so it is the default start.

**K** (`6_classes/krules.py`, no heteroref input). Rules were judged by agreement between seeds and by the maps they give:

| Rule | K (WT / T2a / F508del / E1371Q) | same K on seed 1 |
|---|---|---|
| **elbow of the half-map within-class variance** | **3 / 3 / 3 / 4** | **4/4** (26 of 28 variant × dataset runs) |
| weakest class's own component halves | 3 / 3 / 3 / 5 | 2/4 |
| classes reproduced across seeds | 5 / 5 / 5 / 5 | – |
| thermally distinct domain fits (`domfit.py`) | 4 / 2 / 3 / 1 | – |
| distinct-volume growth (`9_volumes`) | no stop up to 12 | – |
| half-map cross-validation | 10 / 10 / 10 / 10 | – |

The within-class variance is measured from cross products of independent half maps, so noise does not lower it. The elbow is the K farthest below the straight line between K = 1 and K = 10. Growth and cross-validation never stop because every dataset has a single free-energy basin; the particles form a continuum and K is a resolution choice. The elbow is the rule that stops, reproduces across seeds and gives the best size agreement.

| Dataset | K | R | S | heteroref matched (cc) | not recovered |
|---|---|---|---|---|---|
| WT + ATP | 3 | 0.66 | 0.84 | P6 0.96, P8 0.97, P7 0.52 | Alt |
| WT + T2a nanobody | 3 | 0.56 | 0.77 | C06 0.85, C08 0.92, C09 0.86 | C07, C10 |
| F508del/E1371W + ATP | 3 | 0.64 | 0.76 | C06 0.95, C07 0.93, C08 0.65 | C09 (V-shaped) |
| E1371Q + ATP | 4 | 0.42 | 0.76 | SC 0.81, AEPD 0.72 | SEPD, V-shaped; two classes match nothing (0.13, 0.35) |

## Getting final maps

```bash
source config/env.sh                    # site paths (WORK, SETS_DIR, MAPS), cryoSPARC project / lane / GPU, ChimeraX
# 0-1  once per dataset (add a row to config/datasets.tsv first)
python pipeline/0_consensus/prepare.py NAME && pipeline/0_consensus/consensus.sh NAME GPU
pipeline/1_envelope/envelope.sh GPU DS STACK POSES CTF
# 3-6  one run per variant; seed replicate with MP_SEED=1 (network-free variants reuse the free-stage residual fit)
pipeline/run_model.sh GPU DS start_free - - MP_START=free
pipeline/run_model.sh GPU DS start_ica  - - MP_START=ica,MP_REUSE_START=DS/start_free
pipeline/run_model.sh GPU DS start_ica_s1 - - MP_START=ica,MP_REUSE_START=DS/start_free,MP_SEED=1
python pipeline/6_classes/kselect.py DS start_ica;  python pipeline/6_classes/repro.py DS start_ica start_ica_s
# 7    final maps: one consensus NU, then every class of every variant at K = 2-8
pipeline/7_refine/maps/variants.sh DS _full STACK.mrcs BOX own        # own | recon | both
pipeline/7_refine/maps/render.sh DS _full
# 9-10 distinct volumes and the physics check
pipeline/9_volumes/run.sh DS 12;  pipeline/10_physics/run.sh DS
# 8    evaluation: scores of every variant, K rules, talk deck
python pipeline/8_compare/cc_all.py DS;  python pipeline/8_compare/score_variants.py;  python pipeline/6_classes/krules.py DS ...
python tools/deck/build_deck_present.py DATA OUT.pptx;  python tools/deck/readme_figs.py DATA reference/figures
```

**Refinement route (`7_refine/maps`).**
1. All particles on the largest readable stack get **one consensus NU refinement**, with defocus and global CTF refined (`refine.sh`, `chain.py`).
2. Each class is imported as a STAR and intersected with the consensus particles, so it inherits the consensus poses.
3. Each class is then refined in one of two ways:
   - **`own`** (default for final maps): NU refinement started from the consensus NU map. Each class re-optimizes its own poses locally, with the CTF fixed and the parameters copied from `CS_NU_TEMPLATE`.
   - **`recon`**: homogeneous reconstruction at the consensus poses, with no pose search. All maps share one alignment, which is useful for comparing maps.

`collect.py` writes `$MAPS/<DS><TAG>/cs/collect.json` with every map and half-map path, the GSFSC resolution, particle counts and NBD1 / TMD density. `9_volumes/run.sh` refines the merged classes of each definition by the same route (`<m>_def<d>final`).

Heterogeneous-refinement classes for comparison go through the same route (`stars.py DS hetero`, then `refine.sh … "hetero LABELS"`). They are used only by `8_compare` and the decks.

## Layout and setup

```
config/      env.sh (site paths, cryoSPARC settings), datasets.tsv (stack, poses, CTF, envelope, mask, voxel size, max rounds), heteroref.json
lib/         fastbp.py (GPU back-projection, half maps, simulation), maps.py, mapdiff.py, cryo_utils.py
pipeline/    stages 0-10 (above)
diagnostics/ evaluation-only checks (envelope / micelle, domain density, start agreement)
tools/deck/  slide decks: talk deck (build_deck_present.py, present_plots.py, 2D averages cls2d.py / avg2d.py, PDB-fit renders pdbfit_render.py),
             variants vs heteroref (build_deck_variants.py), consensus-pose maps, distinct volumes (build_deck_kgrow.py), README figures (readme_figs.py)
reference/   PDB models, envelopes, cryoSPARC job records, K-scan outputs (reference/README.md)
legacy/      earlier approaches (cryoDRGN latent trees, window methods, ab initio -> NU refinement chains); not used
```

- **Data:** large data stays on disk under `$RES` / `$WORK`; label sets go in `$SETS_DIR` and refined maps in `$MAPS`.
- **Environment:** Python runs in the `cryodrgn` conda env, which also needs scikit-learn, umap-learn and diptest.
- **External tools:** cryoSPARC steps run through `cryosparcm cli` (`cs` in `env.sh`); `cx_*` and `fit_pdb.py` run in headless ChimeraX.
- **Datasets:** `J4001_gP25_WT`, `J4624_eP37_WT_T2a`, `J2708_eP30_F508del_E1371W`, `J399_hP7_E1371Q_ATP` and `J207_hP12_IDOR4`.

## References

Methods and software this repository uses or adapts:

**Cryo-EM software**
- Punjani A, Rubinstein JL, Fleet DJ, Brubaker MA. cryoSPARC: algorithms for rapid unsupervised cryo-EM structure determination. *Nat Methods* 14, 290–296 (2017). — ab initio, heterogeneous refinement, homogeneous reconstruction.
- Punjani A, Zhang H, Fleet DJ. Non-uniform refinement: adaptive regularization improves single-particle cryo-EM reconstruction. *Nat Methods* 17, 1214–1221 (2020).
- Punjani A, Fleet DJ. 3D variability analysis: resolving continuous flexibility and discrete heterogeneity from single particle cryo-EM. *J Struct Biol* 213, 107702 (2021). — linear-subspace view adapted by the residual model and the `free` start.
- Zhong ED, Bepler T, Berger B, Davis JH. CryoDRGN: reconstruction of heterogeneous cryo-EM structures using neural networks. *Nat Methods* 18, 176–185 (2021). — trainers (stage 2), decoding, latent and volume-PC starts.
- Bepler T, Kelley K, Noble AJ, Berger B. Topaz-Denoise: general deep denoising models for cryoEM and cryoET. *Nat Commun* 11, 5208 (2020). — legacy denoising.
- Pettersen EF, Goddard TD, Huang CC, et al. UCSF ChimeraX: structure visualization for researchers, educators, and developers. *Protein Sci* 30, 70–82 (2021).
- Burnley T, Palmer CM, Winn M. Recent developments in the CCP-EM software suite. *Acta Cryst D* 73, 469–477 (2017). — mrcfile.

**Validation conventions**
- Rosenthal PB, Henderson R. Optimal determination of particle orientation, absolute hand, and contrast loss in single-particle electron cryomicroscopy. *J Mol Biol* 333, 721–745 (2003). — FSC 0.143.
- Scheres SHW, Chen S. Prevention of overfitting in cryo-EM structure determination. *Nat Methods* 9, 853–854 (2012). — independent half maps.

**Structures**
- Liu F, Zhang Z, Csanády L, Gadsby DC, Chen J. Molecular structure of the human CFTR ion channel. *Cell* 169, 85–95 (2017). — PDB 5UAK.
- Zhang Z, Liu F, Chen J. Molecular structure of the ATP-bound, phosphorylated human CFTR. *PNAS* 115, 12757–12762 (2018). — PDB 6MSM.

**Residual model and starting axes**
- Tipping ME, Bishop CM. Probabilistic principal component analysis. *J R Stat Soc B* 61, 611–622 (1999).
- Dempster AP, Laird NM, Rubin DB. Maximum likelihood from incomplete data via the EM algorithm. *J R Stat Soc B* 39, 1–38 (1977).
- Björck Å, Golub GH. Numerical methods for computing angles between linear subspaces. *Math Comput* 27, 579–594 (1973). — fold reproducibility.
- Schönemann PH. A generalized solution of the orthogonal Procrustes problem. *Psychometrika* 31, 1–10 (1966).
- Lloyd SP. Least squares quantization in PCM. *IEEE Trans Inf Theory* 28, 129–137 (1982). — k-means, codebook start.
- Coifman RR, Lafon S. Diffusion maps. *Appl Comput Harmon Anal* 21, 5–30 (2006).
- Vincent P, Larochelle H, Bengio Y, Manzagol PA. Extracting and composing robust features with denoising autoencoders. *ICML* (2008).
- Hyvärinen A. Fast and robust fixed-point algorithms for independent component analysis. *IEEE Trans Neural Netw* 10, 626–634 (1999).
- Pfister R, Schwarz KA, Janczyk M, Dale R, Freeman JB. Good things peak in pairs: a note on the bimodality coefficient. *Front Psychol* 4, 700 (2013).
- Blei DM, Jordan MI. Variational inference for Dirichlet process mixtures. *Bayesian Anal* 1, 121–143 (2006).
- McInnes L, Healy J, Melville J. UMAP: uniform manifold approximation and projection for dimension reduction. arXiv:1802.03426 (2018).

**Class matching, testing and K**
- Kuhn HW. The Hungarian method for the assignment problem. *Nav Res Logist Q* 2, 83–97 (1955).
- Hartigan JA, Hartigan PM. The dip test of unimodality. *Ann Stat* 13, 70–84 (1985).
- Lindeberg T. Feature detection with automatic scale selection. *Int J Comput Vis* 30, 79–116 (1998). — scale-normalized Laplacian of Gaussian.
- Theiler J, Eubank S, Longtin A, Galdrikian B, Farmer JD. Testing for nonlinearity in time series: the method of surrogate data. *Physica D* 58, 77–94 (1992). — phase-randomized null.
- Gumbel EJ. *Statistics of Extremes*. Columbia University Press (1958).
- Lawson CL, Hanson RJ. *Solving Least Squares Problems*. Prentice-Hall (1974). — non-negative least squares.

**Physics check**
- Efron B. Bootstrap methods: another look at the jackknife. *Ann Stat* 7, 1–26 (1979).
- Dashti A, Schwander P, Langlois R, et al. Trajectories of the ribosome as a Brownian nanomachine. *PNAS* 111, 17492–17497 (2014). — free-energy landscapes from cryo-EM occupancies.
- Edelsbrunner H, Letscher D, Zomorodian A. Topological persistence and simplification. *Discrete Comput Geom* 28, 511–533 (2002). — basin merge tree.
- Atilgan AR, Durell SR, Jernigan RL, Demirel MC, Keskin O, Bahar I. Anisotropy of fluctuation dynamics of proteins with an elastic network model. *Biophys J* 80, 505–515 (2001).

**Libraries**
- Paszke A, et al. PyTorch: an imperative style, high-performance deep learning library. *NeurIPS* (2019).
- Pedregosa F, et al. Scikit-learn: machine learning in Python. *J Mach Learn Res* 12, 2825–2830 (2011).
- Virtanen P, et al. SciPy 1.0: fundamental algorithms for scientific computing in Python. *Nat Methods* 17, 261–272 (2020).

## Label-free ICA maps at the chosen K

Top row: ICA classes (own-pose NU), ordered by their closest heteroref map. Bottom row: heterorefinement classes refined by the same route, for comparison only. Under each map: particles (share) and masked GSFSC resolution. Made by `tools/deck/readme_figs.py`.

![WT + ATP](reference/figures/ica_J4001.png)
![WT + T2a nanobody](reference/figures/ica_J4624.png)
![F508del/E1371W + ATP](reference/figures/ica_J2708.png)
![E1371Q + ATP](reference/figures/ica_J399.png)

E1371Q heteroref classes C12–C14 (< 9k particles each) are not shown.
