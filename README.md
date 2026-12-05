# Conformational classes of CFTR from cryo-EM

**TL;DR.** The CFTR chloride channel flexes between conformations, and standard cryo-EM classification needs reference structures chosen by the user. **RPC** (residual-PCA clustering) needs none: it fits a probabilistic PCA to the image residuals at fixed poses, starts from the first principal component, searches for further coordinates, and cuts classes on back-projected half maps. The number of classes is set by the user after the model has run. Below: a test on a ribosome benchmark with known states, and 8 classes on each of four CFTR datasets (230–300k particles each) next to cryoSPARC heterogeneous-refinement classes (used only for comparison).

## Test on known states: ribosome assembly

![Ribosembly: 16 true states and RPC classes](reference/figures/ribosembly_k16.png)

*[CryoBench](https://cryobench.cs.princeton.edu/) Ribosembly: 335,240 simulated particles from 16 assembly states. Under each RPC map: share of its particles from that state, and map correlation with the true volume (8 Å). Each map is contoured to the same enclosed volume as the true map above it. First seed: state 1 was not recovered, and the map under it is the leftover class (0%).*

With 16 classes, RPC assigns 92% of particles correctly (adjusted Rand index 0.90; 95% and 0.94 on a second seed). Each seed gives 15 of the 16 states their own class and misses one small state, merging it into another class (state 1 in the first seed, state 7 in the second). As elsewhere here, the number of classes is specified by the user. The images are simulated, use their exact orientations, and the states differ by whole missing parts, so this is an easier case than CFTR.

```bash
tools/ribosembly/run.sh GPU path/to/Ribosembly    # prepare, envelope, two seeds, scores, the figure above
```

## Background

CFTR is an ATP-gated ion channel whose defects cause cystic fibrosis. Its two nucleotide-binding domains (NBDs) open and close against a transmembrane core, so a cryo-EM dataset is a continuum of shapes, not a few discrete ones. Supervised classification (heterogeneous refinement) depends on starting references and on a number of classes fixed in advance. RPC needs no references, and one model run can be cut into any number of classes afterwards.

## Method

| Step | Folder | What it does |
|---|---|---|
| 1 | `pipeline/0_consensus`, `1_envelope` | Consensus refinement poses; protein envelope and domain masks from a fitted PDB model |
| 2 | `pipeline/3_scores`, `4_residual` | Residual model; PCA starting coordinate |
| 3 | `pipeline/5_search` | Search for further coordinates, conditioned on those already found |
| 4 | `pipeline/6_classes` | Classes by k-means on back-projected half maps, for a user-specified K |
| 5 | `pipeline/7_refine` | Each class refined from the consensus map (non-uniform refinement in cryoSPARC) |
| 6 | `pipeline/8_compare`, `9_volumes`, `10_physics` | Evaluation against heterogeneous refinement, distinct-volume and physical-plausibility checks |

**Residual model.** Particles are split into equal-count cells $c(i)$ along the current coordinates, and $m_c$ is the back-projected map of cell $c$. A $K$-direction probabilistic PCA (Tipping & Bishop) is fitted by EM to the whitened residuals in the 50–7 Å band:

$$y_i = a_i c_i P_i\Big(m_{c(i)}+\sum_{k=1}^{K} z_{ik}u_k\Big)+\varepsilon$$

$P_i$ is the projection at the fixed pose, $c_i$ the CTF, $a_i$ a per-particle scale and $u_k$ eigen-volumes confined to the protein envelope. Directions learned on one half of the particles score the other half.

The starting coordinate is the first principal component of the residual coefficients. The search (step 3) then adds further coordinates, each conditioned on those already found.

## Datasets and baselines

| Dataset | Particles | Consensus resolution |
|---|---|---|
| WT + ATP | 230k | 3.16 Å |
| WT + T2a nanobody | 298k | 2.86 Å |
| F508del/E1371W + ATP | 229k | 3.49 Å |
| E1371Q + ATP | 300k | 2.80 Å |

**Baseline:** cryoSPARC heterogeneous refinement, with each class refined by the same route as ours. It is never used to fit, mask or choose anything. A class map is compared with a baseline map by the correlation of their difference maps from the consensus (8 Å, inside the envelope).

## Results

<details><summary>Class maps next to the baseline maps, per dataset</summary>

![WT + ATP](reference/figures/rpc_J4001.png)
![WT + T2a nanobody](reference/figures/rpc_J4624.png)
![F508del/E1371W + ATP](reference/figures/rpc_J2708.png)
![E1371Q + ATP](reference/figures/rpc_J399.png)

Bottom row of each panel: the 8 RPC classes, ordered along the first coordinate. Top row: heterogeneous-refinement classes, each above an RPC class (one per RPC class, most similar pairs first; E1371Q classes C12–C14, under 9k particles each, are not shown).
</details>

**Limitations.**
- The particles form a continuum, so K is a resolution choice and the number of classes is not a count of states.
- Not every heterogeneous-refinement class has a close RPC counterpart.
- At K = 8, particle labels agree only weakly between two seeds (adjusted Rand index 0.22–0.32).
- Classification uses fixed consensus poses; only the final maps are refined with their own poses.

## Reproducing

```bash
source config/env.sh                    # site paths, cryoSPARC project / GPU, ChimeraX
python pipeline/0_consensus/prepare.py NAME && pipeline/0_consensus/consensus.sh NAME GPU    # once per dataset (row in config/datasets.tsv)
pipeline/1_envelope/envelope.sh GPU DS STACK POSES CTF
pipeline/run_model.sh GPU DS start_free - - MP_START=free                                    # RPC, PCA start (add MP_SEED=1 for a replicate)
METHODS=free KS=8 pipeline/7_refine/maps/variants.sh DS _full STACK.mrcs BOX own             # class maps at the chosen K
python pipeline/8_compare/cc_all.py DS; python pipeline/8_compare/trajectory.py DS           # similarity to baseline, class order
python tools/deck/readme_figs.py DECK.pptx $WORK/purify reference/figures                    # figures above
```

Data stay on disk under `$RES` / `$WORK`. Python runs in the `cryodrgn` conda env (plus scikit-learn, umap-learn, diptest); cryoSPARC steps use `cryosparcm cli` and rendering uses headless ChimeraX. Every random step is seeded and every stage skips existing output.

```
config/      site paths, dataset table, baseline class names
lib/         GPU back-projection, map utilities
pipeline/    stages 0-10
tools/deck/  talk deck and README figures
reference/   PDB models, envelopes, cryoSPARC job records, figures
diagnostics/ evaluation-only checks;  legacy/ earlier approaches (unused)
```

## Citation and acknowledgments

```bibtex
@misc{rpc_cftr,
  title  = {Conformational classes of CFTR from cryo-EM (residual-PCA clustering)},
  author = {{minouemmad}},
  year   = {2026},
  url    = {https://github.com/minouemmad/cryoem-classification}
}
```

The method builds on cryoSPARC (Punjani et al. 2017; non-uniform refinement, 2020), 3D variability analysis (Punjani & Fleet 2021), cryoDRGN (Zhong et al. 2021) and probabilistic PCA (Tipping & Bishop 1999). The fitted models are PDB 5UAK and 6MSM (Liu et al. 2017; Zhang et al. 2018). Full list below.

## References

Methods and software this repository uses or adapts:

**Cryo-EM software**
- Punjani A, Rubinstein JL, Fleet DJ, Brubaker MA. cryoSPARC: algorithms for rapid unsupervised cryo-EM structure determination. *Nat Methods* 14, 290–296 (2017). — ab initio, heterogeneous refinement, homogeneous reconstruction.
- Punjani A, Zhang H, Fleet DJ. Non-uniform refinement: adaptive regularization improves single-particle cryo-EM reconstruction. *Nat Methods* 17, 1214–1221 (2020).
- Punjani A, Fleet DJ. 3D variability analysis: resolving continuous flexibility and discrete heterogeneity from single particle cryo-EM. *J Struct Biol* 213, 107702 (2021). — linear-subspace view adapted by the residual model.
- Zhong ED, Bepler T, Berger B, Davis JH. CryoDRGN: reconstruction of heterogeneous cryo-EM structures using neural networks. *Nat Methods* 18, 176–185 (2021). — trainers (stage 2), decoding, latent coordinates.
- Bepler T, Kelley K, Noble AJ, Berger B. Topaz-Denoise: general deep denoising models for cryoEM and cryoET. *Nat Commun* 11, 5208 (2020). — legacy denoising.
- Pettersen EF, Goddard TD, Huang CC, et al. UCSF ChimeraX: structure visualization for researchers, educators, and developers. *Protein Sci* 30, 70–82 (2021).
- Burnley T, Palmer CM, Winn M. Recent developments in the CCP-EM software suite. *Acta Cryst D* 73, 469–477 (2017). — mrcfile.

**Validation conventions**
- Jeon M, Raghu R, Astore M, et al. CryoBench: diverse and challenging datasets for the heterogeneity problem in cryo-EM. *NeurIPS Datasets and Benchmarks* (2024).
- Rosenthal PB, Henderson R. Optimal determination of particle orientation, absolute hand, and contrast loss in single-particle electron cryomicroscopy. *J Mol Biol* 333, 721–745 (2003). — FSC 0.143.
- Scheres SHW, Chen S. Prevention of overfitting in cryo-EM structure determination. *Nat Methods* 9, 853–854 (2012). — independent half maps.

**Structures**
- Liu F, Zhang Z, Csanády L, Gadsby DC, Chen J. Molecular structure of the human CFTR ion channel. *Cell* 169, 85–95 (2017). — PDB 5UAK.
- Zhang Z, Liu F, Chen J. Molecular structure of the ATP-bound, phosphorylated human CFTR. *PNAS* 115, 12757–12762 (2018). — PDB 6MSM.

**Residual model and clustering**
- Tipping ME, Bishop CM. Probabilistic principal component analysis. *J R Stat Soc B* 61, 611–622 (1999).
- Dempster AP, Laird NM, Rubin DB. Maximum likelihood from incomplete data via the EM algorithm. *J R Stat Soc B* 39, 1–38 (1977).
- Björck Å, Golub GH. Numerical methods for computing angles between linear subspaces. *Math Comput* 27, 579–594 (1973). — fold reproducibility.
- Schönemann PH. A generalized solution of the orthogonal Procrustes problem. *Psychometrika* 31, 1–10 (1966).
- Lloyd SP. Least squares quantization in PCM. *IEEE Trans Inf Theory* 28, 129–137 (1982). — k-means.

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
