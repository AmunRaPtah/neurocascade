# P36 label hunt: orthostatic hypotension (OH) and EPS, 2026-11-22

Files: records.json (one label per inn x liability), searched_empty.json (searched, no record in any tier).

## Method
- Candidates: compounds in /root/datalake/lake.duckdb with a measured Ki/Kd/IC50/EC50 (ChEMBL core.activity, human; plus PDSP neuro.pdsp_ki_database, human) at DRD2 (EPS) or ADRA1A/B/D (OH), name-collapsed to INN (salt words stripped), with no existing label for that liability in data/v3/dataset.json (trial-AE) or P35 SIDER train labels (labels_train.json, label 0/1). 138 INNs; all run through check_inn.py; 45 BLOCKED and skipped entirely (never searched); 93 OK.
- Hierarchy per prereg P36, first tier with a record sets the label:
  1. SIDER 4.1 (datalake clinical.sider_frequencies / sider_side_effects, same 291,632 frequency rows as the frozen release). P35 PT map and rule via sider_labels.label_drug / LIABILITY_PTS (positive iff placebo-adjusted frequency_upper >= 1%, raw if no placebo row; negative iff SIDER record, no qualifying PT). Drug-to-SIDER matching reuses sider_labels.match_stereo with PubChem name/CID/connectivity/parent/synonym fetches (each URL fetched once).
  2. Trial-AE: v3 rule (liability_rules.json terms, both arms >= 25, RD >= 5pp and >= 2x placebo). Yielded 0 records for these drugs (consistent with them being unlabelled in dataset.json).
  3. FAERS core.faers_signal: positive iff a mapped PT (verbatim P35 map, case-insensitive) has PRR >= 2 and a >= 3; negative iff ingredient present with no qualifying mapped PT.
- Records carry exact data rows (SIDER tab rows or faers_signal / trial fields), not paraphrase. SIDER positives also carry flags positive_only_placebo_uncontrolled / positive_only_at_boundary.

## Counts (new labels)
| liability | new pos | new neg | by tier (pos/neg) | excluded (no record) |
|---|---|---|---|---|
| eps | 25 | 39 | SIDER 6/12, FAERS 19/27, trial 0 | 9 |
| orthostatic_hypotension | 8 | 49 | SIDER 2/14, FAERS 6/35, trial 0 | 4 |

## P36 floor (>= 8 pos and >= 8 neg among train-eligible)
- OH: dataset.json 3 pos / 39 neg -> up to 11 pos / 88 neg. The 8-positive floor is reachable only if >= 5 of the 8 new positives also pass the other universe conditions (Cmax, Ki at receptor).
- EPS: 13 / 23 already clears the floor; would become up to 38 / 62.
- These are upper bounds: Cmax availability was NOT checked (universe condition c), and the baseline is the dataset.json count, not the full P36.2 hierarchy build (P35 SIDER train labels for other drugs may already add to it).

## Caveats
- OH new positives: cariprazine, clozapine, lumateperone, rilmenidine, sulpiride, benztropine (FAERS), doxazosin, citalopram (SIDER; citalopram only via a placebo-uncontrolled row with upper bound 1).
- 3 of 6 EPS SIDER positives are placebo-uncontrolled and 2 sit at the 1% boundary (flagged in records). Tremor is in the P35 EPS PT map, so non-antipsychotics (armodafinil, carbamazepine, formoterol, prucalopride, mianserin) turn positive by tremor; cinnarizine, metopimazine, piribedil, serotonin via FAERS Tremor likewise. This is the prereg map, not a looser rule.
- "Postural dizziness" is in the P35 map but FAERS uses "DIZZINESS POSTURAL"; matched verbatim only, so FAERS OH positives may be undercounted.
- FAERS labels are disproportionality signals (prereg disclosed weakness). Several candidates are not drugs (serotonin, tyramine, DMT) and should be dropped by the Cmax condition.
- Not frozen in the pipeline; datalake SIDER copy used instead of re-downloading.
