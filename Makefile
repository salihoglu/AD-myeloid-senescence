PYTHON ?= python3
ATLAS_TIER ?= frozen
ATLAS_SUBTYPE_COLUMN ?=
export PYTHONPATH := src
export MPLCONFIGDIR := $(CURDIR)/.mpl-cache

.PHONY: setup setup-array-dependencies setup-hdf5 setup-regression setup-python check download download-seaad download-multiregion download-independent download-extended-fast download-extended bulk expanded new snrna donor-pseudobulk stability seaad-catalog seaad multiome edger-multiregion edger-spatial edger-geo39 multiregion-multiome pathology state spatial geo geo39 regulatory independent-evidence run-multiregion run-independent run-extended run-extended-python extended-fast extended-full protein specificity brain160936 brain254205 hypothesis annotation source-figures prepare-edger edger-paired setup-r validate-donor validate-donor-strict run all validate validate-independent test package crossfit conditional reconcile transfer genewise external-robustness model-diagnostics robustness-figures robustness-report validate-robustness validate-robustness-strict run-robustness run-robustness-alias marker-evidence cohort-audit marker-figures marker-report validate-marker validate-marker-strict run-marker-evidence
.PHONY: disjoint subtypes candidates disjoint-figures disjoint-report validate-scientific validate-scientific-strict run-core-alias run-core atlas-metadata atlas-download atlas-inspect atlas-analysis atlas-diagnosis-refresh run-atlas package-source
.PHONY: sensitivity sensitivity-filter sensitivity-interpretation validate-strict clean-zip
.PHONY: full-pipeline core-pipeline external-atlas-analysis atlas-refresh scientific-report unit-tests release-zip atlas-publication atlas-figures validate-core-strict
setup: setup-array-dependencies setup-hdf5 setup-regression setup-python
setup-array-dependencies:
	$(PYTHON) -m pip install --disable-pip-version-check "rdata==1.1.0" "xarray==2026.9.0"
setup-hdf5:
	$(PYTHON) -m pip install --disable-pip-version-check "h5py==3.15.1"
setup-regression:
	$(PYTHON) -m pip install --disable-pip-version-check "statsmodels==0.15.0"
setup-python:
	$(PYTHON) -m pip install --disable-pip-version-check -r requirements.txt
setup-r:
	Rscript scripts/install_bioconductor.R
check:
	$(PYTHON) scripts/preflight.py
download:
	$(PYTHON) scripts/download_data.py
download-seaad:
	$(PYTHON) scripts/download_seaad.py
download-multiregion:
	$(PYTHON) scripts/download_multiregion.py
download-independent:
	$(PYTHON) scripts/download_independent_cohorts.py
download-extended-fast:
	$(PYTHON) scripts/download_extended_cohorts.py --tier fast
download-extended:
	$(PYTHON) scripts/download_extended_cohorts.py --tier full
bulk:
	$(PYTHON) scripts/download_data.py --verify-only
	$(PYTHON) -m geroscience.analysis
expanded:
	$(PYTHON) scripts/download_data.py --verify-only
	$(PYTHON) -m geroscience.expanded
new:
	$(PYTHON) scripts/download_data.py --verify-only
	$(PYTHON) -m geroscience.new_cohorts
snrna:
	$(PYTHON) scripts/download_data.py --verify-only
	$(PYTHON) -m geroscience.snrna
donor-pseudobulk:
	$(PYTHON) scripts/download_seaad.py --verify-only
	$(PYTHON) -m geroscience.donor_pseudobulk
	$(PYTHON) -m geroscience.donor_robustness
	$(PYTHON) -m geroscience.donor_influence
stability:
	$(PYTHON) -m geroscience.donor_influence
seaad-catalog:
	$(PYTHON) scripts/download_seaad.py --verify-only
	$(PYTHON) -m geroscience.seaad_catalog
seaad:
	$(PYTHON) scripts/download_multiregion.py --verify-only
	$(PYTHON) -m geroscience.seaad_multiregion
multiome:
	$(PYTHON) scripts/download_multiregion.py --verify-only
	$(PYTHON) -m geroscience.multiome
edger-multiregion:
	Rscript scripts/edger_multiregion.R
edger-spatial:
	Rscript scripts/edger_spatial.R
edger-geo39:
	Rscript scripts/edger_geo39.R
multiregion-multiome: seaad multiome
run-multiregion: multiregion-multiome
pathology:
	$(PYTHON) scripts/download_independent_cohorts.py --verify-only
	$(PYTHON) -m geroscience.pathology_associations
state:
	$(PYTHON) scripts/download_multiregion.py --verify-only --source seaad
	$(PYTHON) -m geroscience.microglia_state
spatial:
	$(PYTHON) scripts/download_independent_cohorts.py --verify-only
	$(PYTHON) -m geroscience.spatial_context
geo:
	$(PYTHON) scripts/download_independent_cohorts.py --verify-only
	$(PYTHON) -m geroscience.geo_validation
geo39:
	$(PYTHON) scripts/download_independent_cohorts.py --verify-only
	$(PYTHON) -m geroscience.geo39_validation
	$(PYTHON) -m geroscience.geo39_sensitivity
regulatory:
	$(PYTHON) scripts/download_independent_cohorts.py --verify-only
	$(PYTHON) -m geroscience.regulatory_networks
independent-evidence: pathology state spatial geo geo39 regulatory
run-independent: independent-evidence
protein:
	$(PYTHON) -m geroscience.protein_evidence
hypothesis:
	$(PYTHON) -m geroscience.hypothesis_synthesis
annotation:
	$(PYTHON) -m geroscience.geo39_specificity
specificity:
	$(PYTHON) -m geroscience.perturbation_specificity
brain160936:
	$(PYTHON) -m geroscience.gse160936_regional
brain254205:
	$(PYTHON) -m geroscience.gse254205_brain
source-figures:
	$(PYTHON) -m geroscience.source_figures
extended-fast: download-extended-fast protein hypothesis annotation specificity
extended-full: download-extended brain160936 brain254205
prepare-edger:
	$(PYTHON) scripts/prepare_pseudobulk_edger.py
edger-paired: prepare-edger
	Rscript scripts/edger_donor_paired.R
run-extended-python: extended-fast extended-full source-figures validate-donor
run-extended: run-extended-python
	$(PYTHON) scripts/download_multiregion.py --source seaad
	$(MAKE) state
	$(MAKE) edger-paired
	$(MAKE) validate-donor-strict
crossfit:
	$(PYTHON) -m geroscience.state_crossfit
conditional:
	$(PYTHON) -m geroscience.conditional_inference
reconcile:
	$(PYTHON) -m geroscience.multimodal_reconciliation
transfer:
	$(PYTHON) -m geroscience.state_transfer
genewise:
	$(PYTHON) -m geroscience.genewise_concordance
external-robustness:
	$(PYTHON) -m geroscience.external_robustness
model-diagnostics:
	$(PYTHON) -m geroscience.model_diagnostics
robustness-figures:
	$(PYTHON) -m geroscience.robustness_figures
robustness-report:
	$(PYTHON) -m geroscience.robustness_report
validate-robustness:
	$(PYTHON) scripts/validate_crossfit.py
validate-robustness-strict:
	$(PYTHON) scripts/validate_crossfit.py --strict
	$(MAKE) robustness-report

run-robustness:
	$(MAKE) check
	$(MAKE) setup-r
	$(MAKE) download
	$(MAKE) download-seaad
	$(MAKE) download-multiregion
	$(MAKE) download-independent
	$(MAKE) download-extended
	$(MAKE) bulk expanded new snrna donor-pseudobulk seaad-catalog multiregion-multiome independent-evidence
	$(MAKE) edger-paired
	$(MAKE) protein hypothesis annotation specificity
	$(MAKE) brain160936 brain254205
	$(MAKE) crossfit conditional reconcile transfer
	$(MAKE) genewise external-robustness model-diagnostics
	$(MAKE) source-figures robustness-figures robustness-report
	$(MAKE) validate-robustness-strict

run-robustness-alias: run-robustness

marker-evidence:
	$(PYTHON) -m geroscience.marker_evidence
cohort-audit:
	$(PYTHON) -m geroscience.cohort_provenance
marker-figures:
	$(PYTHON) -m geroscience.manuscript_figures
marker-report:
	$(PYTHON) -m geroscience.manuscript_report
validate-marker:
	$(PYTHON) scripts/validate_marker.py
validate-marker-strict:
	$(PYTHON) scripts/validate_marker.py --strict

run-marker-evidence:
	$(MAKE) run-robustness
	$(MAKE) marker-evidence cohort-audit marker-figures marker-report
	$(MAKE) validate-marker-strict

disjoint:
	$(PYTHON) -m geroscience.disjoint_programs
sensitivity-filter:
	$(PYTHON) -m geroscience.senmayo_filter_sensitivity
sensitivity-interpretation:
	$(PYTHON) -m geroscience.senmayo_interpretation
sensitivity: sensitivity-filter sensitivity-interpretation
subtypes:
	$(PYTHON) -m geroscience.subtype_specificity
candidates:
	$(PYTHON) -m geroscience.candidate_cohorts
disjoint-figures:
	$(PYTHON) -m geroscience.disjoint_figures
disjoint-report:
	$(PYTHON) -m geroscience.scientific_status
validate-scientific:
	$(PYTHON) scripts/validate_scientific.py
validate-scientific-strict:
	$(PYTHON) scripts/validate_scientific.py --strict
validate-core-strict:
	$(PYTHON) scripts/validate_scientific.py --strict --core-only

run-core:
	$(MAKE) run-marker-evidence
	$(MAKE) disjoint sensitivity subtypes candidates disjoint-figures disjoint-report
	$(MAKE) validate-core-strict

atlas-metadata:
	$(PYTHON) scripts/download_external_atlas.py --tier $(ATLAS_TIER)
atlas-download:
	$(PYTHON) scripts/download_external_atlas.py --tier $(ATLAS_TIER) --download
atlas-inspect:
	$(PYTHON) -m geroscience.atlas_reference --tier $(ATLAS_TIER) --inspect-only
atlas-analysis:
	$(PYTHON) -m geroscience.atlas_reference --tier $(ATLAS_TIER) --subtype-column "$(ATLAS_SUBTYPE_COLUMN)"
atlas-diagnosis-refresh:
	$(PYTHON) -m geroscience.atlas_reference --tier $(ATLAS_TIER) --diagnosis-only
atlas-publication:
	$(PYTHON) -m geroscience.atlas_publication --tier $(ATLAS_TIER)
atlas-figures:
	$(PYTHON) -m geroscience.atlas_figures --tier $(ATLAS_TIER)
run-atlas: run-core
	$(MAKE) atlas-download
	$(MAKE) atlas-inspect
	$(MAKE) atlas-analysis
	$(MAKE) disjoint-report
	$(MAKE) atlas-publication atlas-figures
	$(MAKE) validate-scientific-strict

run-core-alias: run-core
run: run-core-alias
all: run
validate-strict: validate-scientific-strict
core-pipeline: run-core
full-pipeline: run-atlas
external-atlas-analysis: atlas-download atlas-inspect atlas-analysis disjoint-report atlas-publication atlas-figures validate-scientific-strict
atlas-refresh: atlas-diagnosis-refresh disjoint-report atlas-publication atlas-figures validate-scientific-strict
scientific-report: disjoint-report
unit-tests: test
release-zip: clean-zip
clean-zip:
	$(PYTHON) scripts/package_clean.py
validate-independent:
	$(PYTHON) scripts/download_independent_cohorts.py --verify-only
	$(PYTHON) scripts/validate_independent.py
validate-donor:
	$(PYTHON) scripts/validate_donor.py
validate-donor-strict:
	$(PYTHON) scripts/validate_donor.py --require-edger
validate:
	$(PYTHON) scripts/download_data.py --verify-only
	$(PYTHON) scripts/download_seaad.py --verify-only
	$(PYTHON) -m unittest discover -s tests -v
	$(PYTHON) scripts/validate_results.py
	$(PYTHON) scripts/validate_multiregion.py
	$(PYTHON) scripts/validate_independent.py
test:
	$(PYTHON) -m unittest discover -s tests -v
package: clean-zip
