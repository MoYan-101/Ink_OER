# Solvent-mixture property registry policy

> Current-paper note (2026-08-15): the probability engine uses the
> best-available solvent-property coordinate with source/estimate status
> retained in the registry. Earlier release-gate language below documents the
> development history of the property panel and does not override
> `../../WORKFLOW.md` or the active configuration.

The property panel is an alternative representation of solvent composition,
not an additional panel layered on top of composition fractions.

Every accepted value must carry:

- property name and SI unit;
- mixture components and composition basis (mole, mass, or volume fraction);
- component fractions and normalization rule;
- measurement temperature and pressure where available;
- original article DOI/URL and the ThermoML object/source URL;
- experimental method, reported uncertainty, and access date;
- interpolation endpoints, weights, source series, interval width, and rule;
- original-file SHA256 or an explicit `hash_pending` status;
- evidence tier `A_direct`, `B_same_source_interpolation`,
  `C_secondary_reconstruction`, `D_model_estimate`, or `X_held`.

`A_direct` means an exact target-composition/target-temperature value requiring
no composition or temperature interpolation. It may be an original
experimental table row or an official evaluated reference value such as the
IAPWS pure-water density; `measurement_status` and `experimental_method` must
distinguish those origins. `A_direct` does not mean that an evaluated reference
equation is a newly observed experiment. `B_same_source_interpolation` is
reserved for interpolation between adjacent points of one source series.

Interpolation is allowed only between adjacent points from one source series
and one property definition. Temperature interpolation also requires two
same-series bracketing temperatures. Extrapolation in temperature or
composition is forbidden. The only registered cross-source exception is the
IAPWS pure-water dielectric anchor below the first Petong/Uosaki composition;
such values remain `C_secondary_reconstruction`, never same-source B.

For IPA/water surface tension, the target mole fractions near 0.5561 and
0.8087 are retained as source-backed proxies but flagged
`medium_wide_composition_bracket`. The evaluation stage must automatically run
a paired exclusion sensitivity: the core-property model and a
`context_plus_ink_amounts` reference are both refit
on the same records after removing every recipe mapped to those compositions.
This `context_plus_ink_amounts` reference prevents the property contrast from
also introducing catalyst concentration, Nafion/solvent ratio, or
conductive-agent terms. The exclusion is never performed after looking at
target values or model errors.

Canonical recipes are expressed as dosed solvent volume fractions. Registered
pure-component densities and molar masses convert them to a source series'
mass or mole coordinate using `m_i = phi_i rho_i` and
`n_i = phi_i rho_i / M_i`. Mixture volume contraction is not introduced into
the pre-mix mole count. Numeric equality across composition bases is never
treated as equality of mixtures.

The resulting predictors are named `solvent_mixture_property_proxy_*`. They are
not measurements of the catalyst/Nafion/particle ink and must not be described
as such in reports.

The official source catalogue is `config/property_sources.csv`; measurement,
source-file, and conversion registries are
`config/property_measurement_series.csv`,
`config/property_source_files.csv`, and
`config/property_component_constants.csv`. The local
`Data/ink_properties.xlsx` workbook is retained only as a candidate comparison
table and cannot populate authoritative values without an article-level
provenance match.

IPA/water dielectric values are a separate `D_model_estimate` layer. The
Bruggeman volume-fraction model is primary; linear and Looyenga rules define a
model-form sensitivity range. Values are retained in the audit table, but the
estimated feature panel is eligible only when MAPE is at most 5% and every
point error at most 10% against the registered 0--40 mass% secondary check.
Both pure-component parameters are hash-frozen in the component registry at
298.15 K: IAPWS water `epsilon(0)=78.375` is A-tier evaluated-reference data,
and the Wang 2023 `epsilon(0)=19.387` isopropanol value is a C-tier secondary
compilation. The latter can parameterize a D-tier mixture estimate but cannot
serve as independent IPA/water mixture evidence. The frozen check currently
gives 5.69% MAPE, so the estimated panel remains excluded.

Traceability and local-file reproducibility are reported separately. A DOI,
table locator, and registered reference crosswalk may retain a value in the
auditable traceable layer, but an eligible measurement whose primary file has
no local SHA256 blocks the strict four-property ML panel. In the current
version, five Petong and five Uosaki endpoint rows remain `hash_pending`; they
support 58 record-level dielectric values. They are never silently counted as
fully hash-frozen evidence.

The user-curated source note is frozen both as the original `数据.docx` hash and
as `config/property_source_note.csv`.  Value-level reconstruction lives in
`config/property_value_source_map.csv`.  These files establish that the legacy
numbers were collected from identified sources; they do not erase composition,
temperature, or original-reference uncertainty.

Legacy values are classified independently along three axes:

- source match: `exact_nist_row`, `multiple_exact_nist_rows`,
  `pure_source_candidate`, `no_exact_raw_anchor`, or `missing`;
- temperature eligibility: `exact_target`, `within_0.05K`,
  `off_target_unbracketed`, `source_temperature_not_bound`, or `missing`;
- model use: eligible source row, held for temperature, held for a missing raw
  anchor, held for pure-source binding, or missing.

This distinction is deliberate: “provenance reconstruction pending” is not a
claim that the formulation record or numerical property value is wrong.  It is
also not permission to relabel a 293.15 K or 303.15 K measurement as a 298.15 K
measurement.

The known ID35 issue is a 1000-fold total-volume typo in legacy `Sheet1`; its
normalized 50/50 solvent composition remains recoverable from the canonical
workbook.  ID49 is omitted from legacy `Sheet1` but remains present in `Sheet2`
and in the canonical formulation registry.  Neither issue invalidates the
canonical recipe.
