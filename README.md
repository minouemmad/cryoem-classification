# Conformational classes of CFTR from cryo-EM

**TL;DR.** The CFTR chloride channel flexes between conformations, and standard cryo-EM classification needs reference structures chosen by the user. **RPC** (residual-PCA clustering) needs none: it fits a probabilistic PCA to the image residuals at fixed poses, starts the clustering axis with ICA, and cuts classes on back-projected half maps, choosing the number of classes by a half-map variance elbow. On four CFTR datasets (230–300k particles each) it recovers 9 of 13 classes at map correlation ≥ 0.7 with cryoSPARC heterogeneous-refinement classes (used only for evaluation), at 2.8–4.1 Å, and it is reproducible across independent seeds (label ARI 0.42–0.66).

## Test on known states: ribosome assembly

![Ribosembly: 16 true states and RPC classes](reference/figures/ribosembly_k16.png)

*[CryoBench](https://cryobench.cs.princeton.edu/) Ribosembly: 335,240 simulated particles from 16 assembly states. Under each RPC map: share of its particles from that state, and map correlation with the true volume (8 Å). Each map is contoured to the same enclosed volume as the true map above it.*

With 16 classes, RPC assigns 96% of particles correctly (adjusted Rand index 0.96; 94% and 0.94 on a second seed). **The number 16 was given:** the class step was extended past its usual limit of 10, and the elbow rule itself picks 3. The images are simulated, use their exact orientations, and the states differ by whole missing parts, so this is an easier case than CFTR.

```bash
tools/ribosembly/run.sh GPU path/to/Ribosembly    # prepare, envelope, two seeds, scores, the figure above
```

## Background

CFTR is an ATP-gated ion channel whose defects cause cystic fibrosis. Its two nucleotide-binding domains (NBDs) open and close against a transmembrane core, so a cryo-EM dataset is a continuum of shapes, not a few discrete ones. Supervised classification (heterogeneous refinement) depends on starting references and on a user-chosen number of classes. RPC removes both choices and asks how much structure the images support by themselves.

## Method

| Step | Folder | What it does |
|---|---|---|
| 1 | `pipeline/0_consensus`, `1_envelope` | Consensus refinement poses; protein envelope and domain masks from a fitted PDB model |
| 2 | `pipeline/3_scores`, `4_residual` | Residual model; ICA starting coordinate |
| 3 | `pipeline/5_search` | Search for further coordinates, conditioned on those already found |
| 4 | `pipeline/6_classes` | Classes by k-means on back-projected half maps; choice of K |
| 5 | `pipeline/7_refine` | Each class refined from the consensus map (non-uniform refinement in cryoSPARC) |
| 6 | `pipeline/8_compare`, `9_volumes`, `10_physics` | Evaluation against heterogeneous refinement, distinct-volume and physical-plausibility checks |

**Residual model.** Particles are split into equal-count cells $c(i)$ along the current coordinates, and $m_c$ is the back-projected map of cell $c$. A $K$-direction probabilistic PCA (Tipping & Bishop) is fitted by EM to the whitened residuals in the 50–7 Å band:

$$y_i = a_i c_i P_i\Big(m_{c(i)}+\sum_{k=1}^{K} z_{ik}u_k\Big)+\varepsilon$$

$P_i$ is the projection at the fixed pose, $c_i$ the CTF, $a_i$ a per-particle scale and $u_k$ eigen-volumes confined to the protein envelope. Directions learned on one half of the particles score the other half.

**Starting coordinate.** Seven ways to read the first coordinate from the residual coefficients were compared: PCA, ICA, k-means codebook, diffusion map, MLP autoencoder, Dirichlet-process mixture and UMAP, plus a random-direction control. ICA takes the most bimodal independent component (FastICA, Sarle's coefficient). Everything downstream is shared.

**Choosing K.** The within-class variance is measured from cross products of two independent half maps, so noise does not lower it. K is the elbow of this curve, with no reference input.

## Datasets and baselines

| Dataset | Particles | Consensus resolution |
|---|---|---|
| WT + ATP | 230k | 3.16 Å |
| WT + T2a nanobody | 298k | 2.86 Å |
| F508del/E1371W + ATP | 229k | 3.49 Å |
| E1371Q + ATP | 300k | 2.80 Å |

**Baseline:** cryoSPARC heterogeneous refinement, with each class refined by the same route as ours. It is never used to fit, mask or choose anything. A class map is compared with a baseline map by the correlation of their difference maps from the consensus (8 Å, inside the envelope).

## Results

**Which starting coordinate?** Scored on the four datasets for K = 2–8 against the baseline classes and against a second seed. *Volume*: class-map similarity to the baseline. *Size*: agreement of class sizes after assigning each class to its closest baseline map, so different K are comparable. *Seed*: adjusted Rand index of particle labels between two seeds.

| Start | Volume | Size | Seed | At chosen K (V · S · seed) |
|---|---|---|---|---|
| **ICA** | 0.74 | 0.73 | **0.44** | **0.76 · 0.78 · 0.57** |
| PCA | 0.74 | 0.73 | 0.43 | 0.75 · 0.73 · 0.57 |
| codebook | 0.74 | 0.75 | 0.38 | 0.76 · 0.76 · 0.49 |
| mixture | 0.75 | 0.73 | 0.35 | 0.77 · 0.77 · 0.46 |
| diffusion map | 0.74 | 0.73 | 0.35 | 0.77 · 0.79 · 0.44 |
| UMAP | 0.73 | 0.77 | 0.32 | 0.76 · 0.79 · 0.40 |
| MLP | 0.74 | 0.70 | 0.27 | 0.76 · 0.77 · 0.31 |

Volume similarity ties (spread 0.02, seed-to-seed noise ±0.02), so reproducibility decides: **ICA is the default**.

**How many classes?** K is the elbow of the within-class half-map variance, which uses no baseline information. It gives K = 3 / 3 / 3 / 4 (WT / T2a / F508del / E1371Q), the same on a second seed for all four datasets.

**Comparison with heterogeneous refinement** at the chosen K:

| Dataset | K | Seed ARI | Matched baseline classes (map correlation) | Not recovered |
|---|---|---|---|---|
| WT + ATP | 3 | 0.66 | P6 0.96, P8 0.97, P7 0.52 | Alt |
| WT + T2a nanobody | 3 | 0.56 | C06 0.85, C08 0.92, C09 0.86 | C07, C10 |
| F508del/E1371W + ATP | 3 | 0.64 | C06 0.95, C07 0.93, C08 0.65 | C09 (V-shaped) |
| E1371Q + ATP | 4 | 0.42 | SC 0.81, AEPD 0.72 | SEPD, V-shaped; two classes match nothing |

<details><summary>Class maps next to the baseline maps, per dataset</summary>

![WT + ATP](reference/figures/ica_J4001.png)
![WT + T2a nanobody](reference/figures/ica_J4624.png)
![F508del/E1371W + ATP](reference/figures/ica_J2708.png)
![E1371Q + ATP](reference/figures/ica_J399.png)

Top row: residual-PCA clustering classes. Bottom row: heterogeneous-refinement classes (E1371Q classes C12–C14, under 9k particles each, are not shown).
</details>

**Limitations.**
- The particles form a continuum with one free-energy basin per dataset, so K is a resolution choice and the number of classes is not a count of states.
- Several baseline classes are not recovered (NBD1-less and V-shaped states, WT P7 and Alt).
- Residual-ICA (ICA instead of the eigenvector in every search round) was tested and gave no gain: the independent components of the residuals are Gaussian (bimodality 0.33), and scores matched the ICA start within noise.
- Classification uses fixed consensus poses; only the final maps are refined with their own poses.

## Reproducing

```bash
source config/env.sh                    # site paths, cryoSPARC project / GPU, ChimeraX
python pipeline/0_consensus/prepare.py NAME && pipeline/0_consensus/consensus.sh NAME GPU    # once per dataset (row in config/datasets.tsv)
pipeline/1_envelope/envelope.sh GPU DS STACK POSES CTF
pipeline/run_model.sh GPU DS start_free - - MP_START=free                                    # shared residual fit
pipeline/run_model.sh GPU DS start_ica  - - MP_START=ica,MP_REUSE_START=DS/start_free        # ICA variant (add MP_SEED=1 for a replicate)
pipeline/7_refine/maps/variants.sh DS _full STACK.mrcs BOX own                               # final class maps
python pipeline/8_compare/cc_all.py DS; python pipeline/8_compare/score_variants.py; python pipeline/6_classes/krules.py DS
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

No preprint yet. If you use this code, please cite the repository:

```bibtex
@misc{rpc_cftr,
  title  = {Conformational classes of CFTR from cryo-EM (residual-PCA clustering)},
  author = {{minouemmad}},
  year   = {2026},
  url    = {https://github.com/minouemmad/cryoem-classification}
}
```

The method builds on cryoSPARC (Punjani et al. 2017; non-uniform refinement, 2020), 3D variability analysis (Punjani & Fleet 2021), cryoDRGN (Zhong et al. 2021), probabilistic PCA (Tipping & Bishop 1999) and FastICA (Hyvärinen 1999). The fitted models are PDB 5UAK and 6MSM (Liu et al. 2017; Zhang et al. 2018). Full list below.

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
- Jeon M, Raghu R, Astore M, et al. CryoBench: diverse and challenging datasets for the heterogeneity problem in cryo-EM. *NeurIPS Datasets and Benchmarks* (2024).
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
