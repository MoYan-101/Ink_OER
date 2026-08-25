# Feature-construction registry

This document maps literature evidence to the nine logical inputs of the
active `PRESTO_policy_v2_complete` probability engine. It is a documentation
view of the frozen implementation; it does not replace the active contracts or
immutable result artifacts.

Machine-readable registry:
[`feature_construction_registry.yaml`](feature_construction_registry.yaml).

Model diagram:
[`figures/presto_feature_construction_model.svg`](figures/presto_feature_construction_model.svg).

![Feature construction and hierarchical probability engine](figures/presto_feature_construction_model.svg)

## Four distinct feature layers

The word *feature* is used at four different levels and should not be treated
as interchangeable:

1. **Source evidence fields**: values reported in a paper or reconstructed
   from reported quantities.
2. **Curated source columns**: standardized columns in the fixed 97-record
   table.
3. **Logical inputs and engineered representations**: paper-level descriptors
   and their fold-local numeric or categorical representations.
4. **Branch inputs**: the Gower distance or derived scalar actually consumed by
   a fitted estimator.

Across the complete probability engine, 11 curated model-source columns form
nine logical inputs. No single branch receives all nine. Each branch nominally
constructs seven context features plus one branch-specific formulation
feature. The High-slope PRESTO estimator then receives only one scalar derived
from its eight-feature Gower space.

Provenance columns (for example, the selected-loading source), unused candidate
descriptors, and sensitivity-only fields are deliberately excluded from the
11-column count. They remain auditable but are not inputs to the active
probability engine.

## Logical-input registry

| Logical input | Curated model source | Fold-local representation | Gower block | Branch use | Interpretation boundary |
|---|---|---|---|---|---|
| Catalyst family | `catalyst_active_material_type` | Ir and IrO2 → `IrO2_plus_Ir`; RuO2 → `RuO2`; categorical missing/rare handling | `context` | Both | Adjustment descriptor, not one material batch |
| Catalyst loading | `catalyst_loading_mg_cm2_selected` | `log10(loading / 1 mg cm^-2)`; median imputation; range scaling | `context` | Both | Treated as electrode/measurement context |
| Electrolyte molarity | `electrolyte_molarity_M` | `log10(molarity / 1 M)`; median imputation; range scaling | `context` | Both | Separate from electrolyte regime |
| Rotation rate | `rpm` | `ln(1 + rpm)`; median imputation; range scaling | `context` | Both | Zero rpm is retained |
| Scan rate | `scan_rate_mV_s` | `log10(scan rate / 1 mV s^-1)`; median imputation; range scaling | `context` | Both | Measurement-context descriptor |
| iR compensation | `ir_correction_status` | Categorical missing/rare handling | `context` | Both | Unreported resistance is not reconstructed |
| Electrolyte regime | `electrolyte_scope` | Alkaline/acidic/neutral categorical handling | `context` | Both | Rare levels may be fold-locally pooled |
| Composite solvent-property coordinate | Surface tension, density, best-available dielectric | Propertywise median imputation → z-standardization → PCA1; sign anchored to a positive dielectric loading; range scaling | `solvent_polarity` | High gate only | Fold-specific composite, not directly measured polarity |
| Ionomer-solution-to-solvent volume ratio | `ionomer_to_solvent_ratio` | `ln(1 + V_ionomer-stock-solution / V_non-ionomer-solvents)`; median imputation; range scaling | `ionomer_to_solvent_ratio` | Low/Intermediate conditional only | Not ionomer dry mass, coverage, or chemistry |

The selected catalyst loading uses the following upstream priority:
literature-reported loading, recomputation from catalyst mass, deposited volume,
total ink volume and electrode area, then the workbook-derived value. Four of
97 records remain missing and are imputed inside the corresponding training
fold.

The three property-proxy columns are numerically complete for all 97 records.
The best-available dielectric value is source-backed for 66 records and
estimated for 31 records; the estimate flag is retained for audit but is not a
final model input.

The ionomer ratio is explicitly

\[
r_{\mathrm{ionomer/solvent}} =
\frac{V_{\mathrm{ionomer\ stock\ solution}}/m_{\mathrm{cat}}}
{\sum V_{\mathrm{non\text{-}ionomer\ solvents}}/m_{\mathrm{cat}}}
=\frac{V_{\mathrm{ionomer\ stock\ solution}}}
{\sum V_{\mathrm{non\text{-}ionomer\ solvents}}}.
\]

The first ratio is the implemented construction; the second is algebraically
equivalent when numerator and denominator share the same catalyst-mass basis.
It does not correct for different ionomer stock concentrations and therefore
must not be described as ionomer solid content.

Examples of fields **not consumed by the active engine** include catalyst ink
concentration, solvent-fraction balances, the viscosity proxy, conductive-agent
presence, catalyst support, ionomer stock concentration, electrolyte identity,
dispersion method, and sonication time. Some were retained for provenance,
development panels, or sensitivity work; “not active” does not mean “never
examined.”

## Shared fold-local preprocessing

Every builder is fitted only on the corresponding training records:

- invalid values before a positive logarithm become missing;
- negative values before a nonnegative `ln(1+x)` transform become missing,
  while zero remains valid;
- numeric missing values use the training-fold median;
- categorical missing values use `__MISSING__`;
- category levels occurring fewer than three times in the training fold use
  `__RARE__`;
- constant engineered columns are removed within the training fold;
- numeric Gower contributions are divided by their training-fold range and
  capped at one;
- categorical Gower contributions are zero for a match and one for a mismatch;
- features are averaged within a block, and nonempty blocks are equally
  weighted.

Consequently, in each active branch the single formulation block receives a
Gower weight of 0.5 and the seven-feature context block jointly receives 0.5.
Within the context block, retained features are equally weighted. This is an
architectural choice, not a learned physical importance.

## High-slope probability branch

The `context_plus_polarity` panel contains seven engineered context features
and one fold-local composite solvent-property coordinate. These features do
not enter PRESTO as eight coefficients. They first define a mixed-type Gower
space:

1. calculate pairwise Gower distances using the context and property blocks;
2. for each record, average the five smallest eligible training distances;
3. when constructing training novelty, exclude records in the same connected
   group;
4. pass the resulting single `gower_novelty` scalar to the PRESTO-inspired
   fused continuation-ratio estimator;
5. retain its unconditional High-slope probability, \(p_H\).

Thus the scientifically accurate arrow is:

```text
composite solvent-property coordinate
    + seven context descriptors
    -> block-balanced Gower novelty
    -> PRESTO-inspired High-slope gate
    -> p_H
```

## Conditional Low-versus-Intermediate branch

The `context_plus_ionomer_ratio` panel contains the same seven context
descriptors and the transformed ionomer-solution-to-solvent volume ratio. A
direct soft-label Gower smoother is fitted at six neighborhood sizes:
`k = 9, 15, 21, 25, 31, 40`. Each smoother outputs a complete three-class
probability vector; the six vectors are averaged with equal weights. Exact
matches and neighbors tied at the kth-distance boundary are all retained.

The final hybrid uses only the direct-Gower Low/Intermediate allocation after
normalizing away its High probability:

\[
(c_L,c_I)=
\frac{(p_L^{G},p_I^{G})}{p_L^{G}+p_I^{G}}.
\]

Thus the scientifically accurate arrow is:

```text
ionomer-solution-to-solvent volume ratio
    + seven context descriptors
    -> multiscale direct-Gower smoother
    -> P(Low | non-High), P(Intermediate | non-High)
```

The direct-Gower estimator is therefore not trained as a binary conditional
classifier. Conditionalization occurs only when its averaged three-class
output is combined with the PRESTO High probability.

## Probability combination and policy boundary

The branch outputs are combined as

\[
p_H=p_H^{\mathrm{PRESTO}},\qquad
p_L=(1-p_H)c_L,\qquad
p_I=(1-p_H)c_I.
\]

Policy-v2 introduces no new feature type and leaves the inherited three-class
probabilities unchanged. For each outer split, however, it reconstructs the
same fold-local `context_plus_polarity` novelty representation and refits a
separate policy-only PRESTO High score using the inner-selected penalty. The
High alert compares that policy score with an inner-OOF-selected threshold;
non-alert records use the inherited conditional Low/Intermediate allocation.
The policy score is therefore not the inherited \(p_H\) and has no probability-
model role.

## Reporting boundaries

- Refer to the property feature as a **composite solvent-property coordinate**,
  not a directly measured solvent polarity.
- Refer to the ionomer feature as an **ionomer-solution-to-solvent volume
  ratio**, not ionomer content.
- Do not say that one model directly analyzes all nine inputs; the complete
  pipeline has nine logical inputs, while each branch uses eight.
- Do not assign PRESTO coefficients to the eight High-branch descriptors;
  PRESTO directly receives the single Gower-novelty coordinate.
- Feature permutation and ALE quantify dependence of the frozen predictive
  pipeline. They do not identify a controlled formulation effect.

## Implementation trace

- Feature definitions and fold-local construction:
  `Ink_Tafel_Study/src/ink_tafel_study/feature_association_features.py`.
- Gower distance and block averaging:
  `Ink_Tafel_Study/src/ink_tafel_study/models.py`.
- Five-neighbor novelty and High probability:
  `Ink_Tafel_Study/src/ink_tafel_study/posterior_cardinal_contiguous_threeclass_presto_gate.py`.
- Multiscale conditional branch:
  `Ink_Tafel_Study/src/ink_tafel_study/posterior_cardinal_contiguous_threeclass_direct_gower.py`.
- Frozen direct-Gower method contract:
  `Ink_Tafel_Study/config/contracts/posterior_cardinal_contiguous_threeclass_direct_gower_v1.yaml`.
- Frozen method roles and development boundary:
  `Ink_Tafel_Study/config/contracts/posterior_cardinal_contiguous_threeclass_presto_gate_v1.yaml`
  and
  `Ink_Tafel_Study/config/contracts/posterior_cardinal_contiguous_threeclass_presto_policy_v2.yaml`.
