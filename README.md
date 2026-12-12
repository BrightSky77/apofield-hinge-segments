# Hinge-based segment boundaries for ApoField

**Why ApoField fails on large conformational changes, and fixing where it cuts the chain**

Course research proposal building on ApoField, a holo→apo structure prediction project in Prof. Ruishan Liu's lab (USC). The project is led by PhD student Jaewon Choi, and I work on it with Ganghee Lee and Ryunki Hong. The hinge-based boundary study in this proposal is my individual course project.

## Abstract

ApoField predicts the unbound (apo) structure of a protein from its bound (holo) structure in about 0.27 s per chain by moving the chain as 12 rigid segments. It matches AlphaFold 3 overall but trails it by about 0.7 Å on proteins whose shape changes a lot. I hypothesize that part of this gap comes from where ApoField cuts the chain. Its segment boundaries start as equal-length blocks and are set from one averaged vector, so they can miss the hinges where proteins actually bend. I propose placing the boundaries at hinge positions found from an elastic network model of the holo structure alone. In a preliminary test on Docking Benchmark 5.5, hinge-based cuts lowered the error 12 rigid segments leave on large changes from 1.37 Å to 1.07 Å, closing about half of the gap to the best possible cuts. The next step is to test this inside ApoField on its own PINDER data.

## Goal and specific objectives

**Goal.** Make fast holo→apo prediction accurate on proteins whose shape changes a lot, so that realistic apo structures can be produced at dataset scale. The specific problem is that ApoField moves the chain as 12 rigid segments, but nothing makes those segments end at the hinges where the protein actually bends.

**Specific objectives.**

1. **Diagnose.** Measure how much of ApoField's flex error comes from where its segments are cut (H1, on PINDER DEV).
2. **Find hinges.** Place segment boundaries at hinges found from the holo structure alone with an elastic network model, and measure how far they can go without any training (done on DB5.5 in Section 4, to be repeated on PINDER).
3. **Retrain.** Put the hinge boundaries into ApoField in three ways (V1 to V3 in Section 2) and retrain it.
4. **Evaluate.** Test whether flex error drops without hurting rigid chains (H2), using the success criteria in Section 3.

## 1. Background and prior work

### Why holo→apo prediction matters

Proteins often change shape when they bind a partner. The bound structure is called holo and the unbound one apo. Many downstream tasks need the apo shape, because that is the state a protein is in before binding.

- **Docking and binding prediction.** Real use cases start from unbound proteins. Methods tested on bound structures look far better than they are in practice, so realistic benchmarks and training sets need apo inputs.
- **Drug discovery.** Comparing bound and unbound shapes shows how a binding site opens, closes or moves. This helps find pockets where a drug can bind and design molecules that fit them.
- **Data scale.** Large datasets such as PINDER [1] are built from complexes in the PDB, and for most of them no experimental structure of the partners alone exists. The missing apo structures have to be predicted, so they are only as good as the model that predicts them.

### Existing approaches

| Line of work | Examples | Strength and limitation |
|---|---|---|
| Sequence-based structure prediction | AlphaFold 3 [2], Boltz-2, Chai-1; Saldaño et al. [3] | Accurate, but slow (minutes per chain with the MSA search). AlphaFold2 tends to predict the holo form, and its accuracy drops as conformational diversity grows |
| Fast state-conditioned prediction | Ibex [4] | Predicts antibody apo and holo states, but underestimates very large changes |
| Quasi-rigid domains | Petrone & Pande [5], SPECTRUS [6], PiSQRD [7] | Large changes are well approximated by a few quasi-rigid domains, which can be found from elastic-network fluctuations |
| Contiguous optimal partitioning | TLSMD [8] | Optimally splits a chain into contiguous segments using crystallographic B-factors |
| Single-structure hinge prediction | FlexOracle [9], StoneHinge [10], HingeMaster [11] | Predict hinge locations from one structure, but are not used inside learned structure predictors |

### ApoField

ApoField is a fast learned model that turns an existing holo structure into its apo form. It proceeds in five steps.

1. It starts from a per-residue blend of the holo and AlphaFold DB structures.
2. A Pairformer and IPA network reads the holo complex, AlphaFold DB and sequence embeddings, and produces one embedding vector per residue.
3. It assigns residues softly to K = 12 segments along the sequence.
4. It predicts one rigid motion (rotation and translation) per segment, then adds small per-residue corrections.
5. At inference it shrinks small predicted motions back toward the starting structure.

On the PINDER DEV set (global Cα Kabsch RMSD to the true apo, median, Å) it matches AlphaFold 3 overall at a fraction of the cost, but falls behind on chains that change a lot.

| Method | All (200) | Flex (71) | Rigid (44) | Time per chain |
|---|---|---|---|---|
| Copy holo | 1.60 | 3.01 | 0.76 | 0 |
| AlphaFold DB | 1.18 | 2.17 | 0.59 | lookup |
| ApoField | 1.37 | 2.72 | 0.66 | 0.27 s |
| AlphaFold 3 (+MSA) | 1.33 | 2.03 | 0.70 | 49 s + MSA |

Flex means the true holo and apo differ by more than 2 Å, and rigid means 1 Å or less.

## 2. Problem and hypothesis

### Problem

On flex chains ApoField trails AlphaFold 3 by about 0.7 Å (2.72 Å against 2.03 Å). I focus on one likely cause, which is **where ApoField cuts the chain into segments**.

Membership of residue *i* in segment *k* is a Gaussian over sequence position.

```
mu_k    = (k + 0.5) / K * L + a_k * L / K
sigma_k = (L / K) * exp(b_k)
G_ik    = softmax_k( 20 * [ log pi_k + log N(i; mu_k, sigma_k) ] )
```

Here L is the chain length, K = 12 is the number of segments, N is a Gaussian density, and a_k, b_k and π_k shift, reshape and weight segment k. The factor 20 sharpens the boundaries, so each residue belongs almost entirely to one segment and only residues near a boundary are shared.

The parameters `a`, `b` and `pi` come from **one vector, the mean of the chain's residue embeddings**, and their output layer is zero-initialised. Training therefore starts from exactly equal-length blocks, and residue-level information reaches the boundaries only through an average. ApoField is trained only with losses on the predicted coordinates against the true apo structure. The boundaries are never supervised directly, so they move only as far as those losses push them. A segment can end up spanning a hinge. ApoField blends neighbouring segments softly and adds small per-residue corrections, but these are meant for small adjustments, so a large bend in the middle of a segment is hard to express.

![Holo and apo structures, and equal-length versus hinge-based cuts](figs/fig1_concept.png)

**Gap.** Hinge and domain partitioning methods and learned holo→apo models have developed separately. I found no study that uses structure-derived boundaries as the motion units of a learned holo→apo model.

### What ANM is and why I use it

An anisotropic network model (ANM) treats a protein as an elastic network. Each residue is a bead at its Cα position, and beads closer than a cutoff distance are joined by identical springs [12, 13]. Solving for the vibrations of this network gives its normal modes. The lowest-frequency modes describe the large, collective motions the structure can make most easily, such as two domains swinging around a hinge [14].

I use ANM for four reasons.

- **It needs only the holo structure.** ApoField sees only the holo structure at prediction time, and ANM is computed from the coordinates alone.
- **Its slow modes match real conformational changes.** In many proteins a single low-frequency mode describes the observed change between open and closed forms well [15]. For protein–protein complexes from a docking benchmark, normal modes identify the mobile regions and predict how much a protein will change on binding [16].
- **It reveals rigid domains and hinges.** Regions that move together in the slow modes form quasi-rigid domains, and the boundaries between them are hinges [14]. These are the units ApoField's rigid segments should follow.
- **It is fast and widely used.** A one-parameter spring model reproduces the slow modes of detailed force fields [12], so it takes about a second per chain, and it is a standard tool in packages such as ProDy [17]. ApoField already takes ANM features as input, including per-residue fluctuations and residue–residue dynamic correlations, but they reach its segment boundaries only through the averaged vector, so the residue-level hinge positions are blurred. This is an information bottleneck in the architecture. The novelty of this proposal is to let ANM define the model's motion units rather than serve as one more input feature, so that hinge information directly decides where the chain is cut.

### Connection to the course (CSCI 596)

This proposal extends the molecular dynamics (MD) techniques covered in the class.

- **From MD to normal modes.** MD integrates Newton's equations of motion on a potential energy U(x). Near an energy minimum, U can be expanded to second order, U ≈ ½ Δxᵀ H Δx, where H is the Hessian (the matrix of second derivatives of U). Under this harmonic approximation the equations of motion can be solved exactly, and the solution is a set of independent vibrations along the eigenvectors of H (the normal modes), each with frequency √λ_k when all masses are equal. ANM is this approximation with the detailed force field replaced by identical springs between Cα atoms within a cutoff distance. This is the same cutoff-based pair interaction that the class MD program (pmd.c) handles with linked-list cells. One eigendecomposition, taking seconds, approximates the slow collective motions that a full MD simulation would need microseconds or longer to sample. Unlike classical normal mode analysis, ANM needs no energy minimization, because every spring is at rest in the given holo structure, so that structure is the energy minimum by construction.
- **Thermal amplitude of each mode.** By equipartition, the mean-square amplitude along mode k at temperature T is k_BT / λ_k. This is why I scale each mode by 1/√λ_k in the proposed approach, so that the soft modes, which move the most, count the most.

### Proposed approach

I place the segment boundaries at hinge positions found from the holo structure alone.

1. Build an ANM on the holo Cα atoms, connecting residues within 13 Å.
2. Take the 20 lowest-frequency normal modes, which describe how the protein naturally flexes. Each mode is scaled by 1/sqrt(eigenvalue) so that easier motions count more. These settings are standard choices, and Section 4 shows that the results barely change with other cutoffs and mode counts.
3. For each candidate contiguous segment, compute the part of the mode displacements that one rigid-body motion of that segment cannot explain.
4. Use dynamic programming to pick the 12 segments that move most rigidly. The boundaries between them are the predicted hinges.

```
V(u)        = (γ/2) Σ_{i<j, |r_ij⁰| < 13 Å} ( |r_ij| − |r_ij⁰| )²   ≈   ½ uᵀ H u
H w_k       = λ_k w_k ,     k = 7, …, 26
W           = [ w_7/√λ_7 , … , w_26/√λ_26 ]                          (3L × 20)
cost(s, e)  = ‖W_[s,e)‖² − ‖Q_[s,e)ᵀ W_[s,e)‖²
boundaries  = argmin over partitions into K = 12 contiguous segments of Σ_m cost(s_m, e_m)
```

Here r_ij⁰ is the holo distance between Cα atoms i and j, and u collects the small displacements of all L residues, three numbers (x, y, z) per residue, so it has 3L entries. The first six modes are skipped because they move the whole chain rigidly. W_[s,e) is the block of W for residues s to e − 1, and Q_[s,e) is an orthonormal basis of the six rigid-body motions of those residues. So cost(s, e) measures how much of the soft motion inside the segment cannot be produced by moving it as one rigid body. Cut points are placed every 5 residues and segments never cross a chain break, and dynamic programming finds the partition with the smallest total cost exactly over these cut points.

This is the same idea as TLSMD [8], with ANM fluctuations in place of B-factors.

**A second hinge source.** ApoField already uses the AlphaFold DB (AFDB) structure [18] of each chain, which often resembles the apo form. Comparing holo with AFDB shows where the chain is actually bent differently, so I also test boundaries from the same dynamic programming that picks the 12 segments best explained by one rigid motion each when going from holo to AFDB.

### Research questions and hypotheses

- **RQ1.** How much of ApoField's flex error comes from where the segments are cut?
- **RQ2.** Do hinge-based boundaries reduce it?

To answer RQ1, I split the flex error into three parts. All three use the true apo and serve only for diagnosis.

| Part | Meaning | How it is measured |
|---|---|---|
| (1) Representation limit | What 12 rigid segments cannot express even with the best cuts | Residual after fitting each segment rigidly to apo, using oracle-optimal contiguous boundaries |
| (2) Boundary error | Error added by cutting in the wrong places | Same fit with ApoField's learned boundaries, minus (1) |
| (3) Remaining prediction error | Error from the predicted segment motions themselves | ApoField's actual error, minus the fit with its learned boundaries |

**Premise.** With the best cuts, 12 rigid segments can express most of a flex change. If (1) turns out large, better boundaries cannot help.

- **H1 (the current boundaries are wrong).** ApoField's learned boundaries stay close to equal-length blocks, often span hinges, and the boundary error (2) is a substantial part of its flex error.
- **H2 (hinge boundaries fix them).** ApoField with holo-ANM boundaries has lower flex error than the current model, and its rigid error is no worse.

### How I will test them

- **Data.** The 71 flex chains of PINDER DEV for evaluation, and flex chains of PINDER train for training. Cα only, with apo structures and predictions Kabsch-aligned to holo.
- **Diagnosis (H1).** Compare ApoField's learned boundaries with equal-length blocks and with ANM hinges, then compute parts (1) to (3).
- **Training-free comparison (H2).** Compute the 12-segment upper bound under five boundary sets, namely equal-length, ApoField's learned, ANM, holo–AFDB and oracle boundaries.
- **Retraining (H2).** Put the ANM boundaries into ApoField in three ways and compare with the current model. As an extra baseline, I also train ApoField with 24 equal-length segments, to check whether simply adding segments gives the same gain.

| Variant | Change | Question |
|---|---|---|
| V1 init | Initialise μ_k and σ_k from the ANM segments instead of equal blocks, then train | Does a better starting point help? |
| V2 fixed | Fix G to the ANM boundaries | Can boundary learning be removed? |
| V3 per-residue | Add a per-residue boundary head, supervised by oracle boundaries from train, with ANM boundaries as an input feature | Can learning beat ANM? |

All other settings stay as in the current model.

## 3. Expected results

| Measurement | What I expect | What it would mean |
|---|---|---|
| ApoField's learned boundaries | Close to equal-length blocks, with many segments spanning ANM hinges | H1 holds. The boundaries barely move from their initial state |
| Representation limit (1) | Well below ApoField's 2.72 Å flex error | 12 rigid segments are enough if cut in the right places |
| Boundary error (2) | A substantial share of the flex error, on the order of the 0.6 Å gap between equal-length and best cuts seen in Section 4 | Fixing the boundaries is worth doing |
| Training-free comparison | ANM boundaries lie between ApoField's boundaries and the oracle, closing about half of the gap | Holo alone carries much of the boundary information |
| Retrained ApoField (V1 to V3) | Lower flex error than the current model, with rigid error within +0.05 Å | H2 holds |

**How large a gain to expect.** In the preliminary test on flex chains, perfect boundaries would remove up to about 0.6 Å (equal-length 1.37 Å against best possible 0.77 Å), and ANM boundaries recover about half of that, about 0.3 Å (1.37 Å to 1.07 Å). Better boundaries can only remove boundary error, so I expect the gain in ApoField's flex error to be at most about 0.3 Å, and likely smaller, since part of the error comes from predicting the segment motions.

**Success criteria.** A variant succeeds if its flex error is lower than the current ApoField's (the upper end of the 95% CI of the paired difference below zero) and its rigid error rises by no more than 0.05 Å.

**Which variant I expect to work best.**

- **V1 (ANM initialisation)** is my main expectation. It starts from good boundaries but can still adjust them where ANM is wrong.
- **V2 (fixed ANM boundaries)** should help where ANM is right, but it cannot recover on chains where ANM picks the wrong hinge, about a quarter of flex chains in the preliminary test.
- **V3 (per-residue boundary head)** could beat ANM in principle, but ApoField's training data is already a bottleneck in the lab's runs, so I expect it to gain less than V1 unless more data is added.
- **24 equal-length segments** should lower the upper bound, but the model must then predict twice as many motions, so I expect it to help less than V1 at the same training budget.

If (1) turns out large, the 12-segment representation itself is the limit, and the next step is more segments or a different representation. If (3) dominates, better boundaries alone cannot close the gap to AlphaFold 3, and the next step is to improve how the segment motions are predicted.

### Broader impacts

- **More realistic docking data.** If apo structures can be predicted accurately in under a second per chain, datasets such as PINDER can provide unbound inputs for many more complexes. Docking methods can then be trained and tested on the case they actually face in practice. ApoField is already much faster than AlphaFold 3 (Section 1 table), but this speed only pays off if it is also accurate on flexible proteins, which is the gap this proposal targets.
- **Drug discovery.** Better apo models of flexible proteins show how binding sites open, close and move, which helps find pockets where a drug can bind and design molecules that fit them.
- **Physics inside learned models.** The approach is a direct way to build a physics-based model (an elastic network) into the structure of a deep learning model, as its motion units rather than only as an input feature. The same idea could apply to other models that move proteins as rigid pieces.

## 4. Preliminary experiment

To check whether this direction is worth pursuing, I ran the training-free comparison on Docking Benchmark 5.5 (DB5.5) [19, 20]. Like PINDER, it is built from experimental protein–protein complexes in the PDB, with both bound and unbound structures for each partner, so the task matches ApoField's. ApoField itself is not involved.

For each chain I cut the holo structure into 12 rigid, sequence-contiguous pieces in three ways, moved each piece to best match the true apo, and measured the remaining Cα RMSD. I used the same flex, mid and rigid groups as the ApoField evaluation.

- **Data.** All DB5.5 complexes with an unbound structure, from the [antibody–antigen benchmark](https://github.com/piercelab/antibody_benchmark) and [BM5-clean](https://github.com/haddocking/BM5-clean). After matching residues between bound and unbound files, removing very short or very long chains (50 to 900 residues for the antibody set, 30 to 1,000 for the other complexes) and dropping 3 chains whose elastic network splits into disconnected pieces, 497 chains remain.
- **Boundaries.** Equal-length cuts, hinge-based cuts from the holo ANM, and the best possible cuts chosen with the true apo. Equal-length cuts are where ApoField's boundaries start before training. Its trained boundaries may have moved away from them, which the diagnosis (H1) will check.

![Preliminary results on Docking Benchmark 5.5](figs/fig2_preliminary.png)

| Group | Chains | Holo as is | Equal-length | Hinge-based (ANM) | Best possible | ANM better than equal |
|---|---|---|---|---|---|---|
| Flex (> 2 Å) | 107 | 2.98 Å | 1.37 Å | **1.07 Å** | 0.77 Å | 82 of 107 |
| Mid (1–2 Å) | 175 | 1.27 Å | 0.79 Å | **0.68 Å** | 0.56 Å | 133 of 175 |
| Rigid (≤ 1 Å) | 215 | 0.64 Å | 0.42 Å | **0.39 Å** | 0.34 Å | 157 of 215 |

### Findings

- **The premise holds.** With the best cuts, 12 segments bring flex chains from 2.98 Å down to 0.77 Å.
- **Cut positions matter.** With the same 12 segments, equal-length cuts leave 1.37 Å on flex chains, nearly twice the best possible error.
- **Holo alone recovers about half of the gain.** ANM hinges beat equal-length cuts on 82 of 107 flex chains (Wilcoxon p = 2e-11) and close a median 49% of the gap between equal-length and best cuts. The larger the change, the larger the benefit.
- **No harm on rigid chains.** ANM cuts are worse than equal-length cuts by more than 0.1 Å on only 2 of 215 rigid chains.
- **Robust to settings.** On flex chains the advantage holds for other segment counts and ANM settings.

| Setting (flex chains) | Equal-length | Hinge-based (ANM) |
|---|---|---|
| K = 6 | 1.81 Å | 1.39 Å |
| K = 12 (default) | 1.37 Å | 1.07 Å |
| K = 24 | 0.92 Å | 0.82 Å |
| Cutoff 10 Å / 16 Å | 1.35 / 1.37 Å | 1.06 / 1.08 Å |
| 10 / 40 modes | 1.37 / 1.37 Å | 1.07 / 1.07 Å |

**Why not simply use more segments?** Equal-length cuts with 24 segments (0.92 Å) beat ANM cuts with 12 (1.07 Å). But at the same number of segments ANM always wins (0.82 Å against 0.92 Å at K = 24), so better boundaries help regardless of K. More segments also mean more motions to predict (144 numbers instead of 72 for 24 segments), and in a learned model this can add prediction error that the upper bound does not show. That is why the retraining plan includes a 24-segment baseline.

### Hinges from AlphaFold DB

I repeated the comparison with boundaries from holo versus AFDB, on the non-antibody DB5.5 chains whose AFDB models cover the structure (pLDDT ≥ 70 on at least 30 residues, 293 chains). Antibodies are left out because AFDB has almost no antibody models.

| Group | Chains | Equal-length | ANM | Holo–AFDB | Best possible |
|---|---|---|---|---|---|
| Flex (> 2 Å) | 59 | 1.27 Å | 1.11 Å | 1.07 Å | 0.76 Å |
| Mid (1–2 Å) | 96 | 0.81 Å | 0.69 Å | 0.69 Å | 0.57 Å |
| Rigid (≤ 1 Å) | 138 | 0.40 Å | 0.38 Å | 0.36 Å | 0.31 Å |

**Reading the table.** The AFDB column has slightly lower medians, but on flex chains, the case this proposal targets, the two methods are effectively tied.

- **The flex difference is tiny and not significant.** The medians differ by only 0.04 Å. Chain by chain, AFDB wins on 28 and ANM on 26 of the 54 flex chains where they differ (Wilcoxon p = 0.95).
- **The ranking flips with the summary.** Measured as the share of the gap between equal-length and best cuts that each method closes, ANM closes 46% and AFDB 41% on flex chains.
- **AFDB's clear edge is on rigid chains only.** There it is significantly better (p = 2e-5), but by just 0.02 Å, and rigid chains are not the problem ApoField has.
- **AFDB is not always available.** It needs a confident AlphaFold model. Twenty-six chains had too little coverage, and antibodies, where ANM helped most, have almost no AFDB models. ANM needs only the holo structure.

**What this means for ANM.** Holo–AFDB comparison uses an extra, data-driven structure that often resembles the apo form, yet it does not beat ANM on flex chains. This supports ANM as a sound default for finding hinges from the holo structure alone. Both methods beat equal-length cuts (AFDB on 40 and ANM on 38 of 59 flex chains).

**They are complementary.** Each method wins by more than 0.1 Å on 17 to 18 flex chains, so combining them looks promising. For example, using AFDB boundaries when the AFDB model differs from holo by at least 1 Å and ANM otherwise gives 1.00 Å on flex chains. This rule was chosen after seeing the data, so it is a hypothesis to test on PINDER, not a result.

### Limitations

**ApoField's code and data are not public yet.** ApoField is an ongoing research project in the lab, so its model, training pipeline and PINDER-based data splits cannot be shared at this stage. For this reason I tested the idea on a public benchmark instead of ApoField's own data.

**This is an upper-bound test, not an ApoField result.** In this experiment the pieces are moved to their best positions using the true apo, so the numbers show how far each way of cutting could go in principle. They do not show how ApoField itself would perform with hinge-based boundaries. The test also uses hard cuts with no per-residue corrections, while ApoField blends segments softly and adds small corrections, so it can absorb part of the boundary error.

**The data differ from ApoField's.** DB5.5 and ApoField's PINDER subset both come from experimental protein–protein complexes in the PDB, but they are separate datasets, so the size of the gain may differ on ApoField's data. The gain is also larger for antibodies, whose large changes are mostly hinge bending, than for other proteins, where local loop motion is more common (gap closed 70% on 31 antibody flex chains against 46% on 76 others).

**An alternative explanation.** The flex error might also come from how ApoField learns to move regions far from the binding site, rather than from where it cuts the chain. The diagnosis can separate the two. If the boundary error (2) is small but the remaining error (3) is concentrated in residues far from the binding site, the cause is more likely in how motions are learned than in the cut positions.

**What remains to be done.** The hypotheses still have to be tested on ApoField's own PINDER data, following the plan in Section 2.

The code for this experiment is in `scripts/` (`bm5_hinge.py` and `ab_hinge_robust.py`, which share `hinge_core.py`, and `afdb_hinge.py` for the AFDB comparison).

## 5. Conclusion

ApoField is fast enough to make apo structures available at dataset scale, but it loses accuracy on proteins that change shape a lot (flex chains, holo–apo Cα RMSD above 2 Å). This proposal points to one concrete and testable cause, the placement of its rigid segment boundaries, and suggests placing them at hinges found with an elastic network model of the holo structure. Hinges from AlphaFold DB models performed comparably on flex chains but are not always available, so the holo-only model is the default. In an upper-bound test on Docking Benchmark 5.5, hinge-based boundaries lowered the error 12 rigid segments leave on flex chains from 1.37 Å to 1.07 Å, closing about half of the gap to the best possible cuts. Whether this carries over to ApoField itself is the question the proposed experiments on PINDER will answer.

## References

1. PINDER: The Protein Interaction Dataset and Evaluation Resource. [pinder-org.github.io/pinder](https://pinder-org.github.io/pinder/)
2. Abramson et al. Accurate structure prediction of biomolecular interactions with AlphaFold 3. *Nature* (2024). [Link](https://www.nature.com/articles/s41586-024-07487-w)
3. Saldaño et al. Impact of protein conformational diversity on AlphaFold predictions. *Bioinformatics* 38, 2742–2748 (2022). [doi:10.1093/bioinformatics/btac202](https://doi.org/10.1093/bioinformatics/btac202)
4. Dreyer et al. Conformation-aware structure prediction of antigen-recognizing immune proteins (Ibex). *arXiv* (2025). [arXiv:2507.09054](https://arxiv.org/abs/2507.09054)
5. Petrone, Pande. Can conformational change be described by only a few normal modes? *Biophysical Journal* (2006). [PMC1367309](https://pmc.ncbi.nlm.nih.gov/articles/PMC1367309)
6. Ponzoni, Polles, Carnevale, Micheletti. SPECTRUS: a dimensionality reduction approach for identifying dynamical domains in protein complexes. *Structure* (2015). [Link](https://iris.sissa.it/handle/20.500.11767/17197)
7. Aleksiev et al. PiSQRD: a web server for decomposing proteins into quasi-rigid dynamical domains. *Bioinformatics* (2009). [Link](https://people.sissa.it/~michelet/publications/abstracts/64.html)
8. Painter, Merritt. TLSMD web server for the generation of multi-group TLS models. *Journal of Applied Crystallography* 39, 109–111 (2006). [doi:10.1107/S0021889805038987](https://doi.org/10.1107/S0021889805038987)
9. Flores, Gerstein. FlexOracle: predicting flexible hinges by identification of stable domains. *BMC Bioinformatics* (2007). [doi:10.1186/1471-2105-8-215](https://doi.org/10.1186/1471-2105-8-215)
10. Keating, Flores, Gerstein, Kuhn. StoneHinge: hinge prediction by network analysis of individual protein structures. *Protein Science* 18, 359–371 (2009). [PMC2708048](https://pmc.ncbi.nlm.nih.gov/articles/PMC2708048)
11. Flores et al. HingeMaster: normal mode hinge prediction approach and integration of complementary predictors. *Proteins* (2008). [PDF](https://kuhnlab.natsci.msu.edu/publication_papers/pdf/Flores_et_al.Proteins08.pdf)
12. Tirion. Large amplitude elastic motions in proteins from a single-parameter, atomic analysis. *Physical Review Letters* 77, 1905–1908 (1996). [doi:10.1103/PhysRevLett.77.1905](https://doi.org/10.1103/PhysRevLett.77.1905)
13. Atilgan, Durell, Jernigan, Demirel, Keskin, Bahar. Anisotropy of fluctuation dynamics of proteins with an elastic network model. *Biophysical Journal* 80, 505–515 (2001). [doi:10.1016/S0006-3495(01)76033-X](https://doi.org/10.1016/S0006-3495%2801%2976033-X)
14. Hinsen. Analysis of domain motions by approximate normal mode calculations. *Proteins* 33, 417–429 (1998). [Link](https://hal.archives-ouvertes.fr/hal-02159766)
15. Tama, Sanejouand. Conformational change of proteins arising from normal mode calculations. *Protein Engineering* 14, 1–6 (2001).
16. Dobbins, Lesk, Sternberg. Insights into protein flexibility: the relationship between normal modes and conformational change upon protein–protein docking. *PNAS* (2008). [PMC2475499](https://pmc.ncbi.nlm.nih.gov/articles/PMC2475499)
17. Bakan, Meireles, Bahar. ProDy: protein dynamics inferred from theory and experiments. *Bioinformatics* 27, 1575–1577 (2011). [doi:10.1093/bioinformatics/btr168](https://doi.org/10.1093/bioinformatics/btr168)
18. Varadi et al. AlphaFold Protein Structure Database: massively expanding the structural coverage of protein-sequence space with high-accuracy models. *Nucleic Acids Research* (2022). [doi:10.1093/nar/gkab1061](https://doi.org/10.1093/nar/gkab1061)
19. Vreven et al. Updates to the integrated protein–protein interaction benchmarks: Docking benchmark version 5 and affinity benchmark version 2. *Journal of Molecular Biology* (2015). [doi:10.1016/j.jmb.2015.07.016](https://doi.org/10.1016/j.jmb.2015.07.016)
20. Guest et al. An expanded benchmark for antibody–antigen docking and affinity prediction reveals insights into antibody recognition determinants. *Structure* 29, 606–621 (2021). [doi:10.1016/j.str.2021.01.005](https://doi.org/10.1016/j.str.2021.01.005)

