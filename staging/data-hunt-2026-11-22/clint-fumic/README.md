# CLint / fu_mic hunt, 2026-11-22

Scope: 130 train drugs (split.json), run through check_inn.py as whitespace tokens (multiword INNs split into fragments, so counts are token counts).
- 21 tokens BLOCKED and skipped (listed in searched_empty.json). 113 tokens OK; several fragments (ethyl, oxide, loflazepate, pomaglumetad, methionil, clorazepate) are not real drugs.
- Drugs already in hlm_clint_cns.json (PMID 39724218) were not re-sourced.
- NEW records: 8 rows / 7 drugs (records.json): chlordiazepoxide, lorazepam, thioridazine (AstraZeneca CHEMBL3301361), benperidol, pimozide (PMC3155282 Table 1), mardepodect, vortioxetine (conflicting, low confidence), basimglurant (censored <10).
- NEW measured fu_mic: 0. No source reachable gave fu_mic for any in-scope drug.
- Searched-empty drugs: 105 (searched_empty.json), plus source-level failures.

Caveats
- Microsomal protein conc is null in every record (not stated in accessible text); unbound-correction status unverified (presumed apparent).
- AZ, mardepodect, vortioxetine, basimglurant values are ChEMBL rows only (papers paywalled).
- Obach 1999, Austin 2002, Hallifax-Houston 2006, Riley 2005, Xenobiotica 2022 all HTTP 403 / paywalled; nothing cited from memory.
- PMID 39724218 ESM PDF has only Table S-I (no CLint/fu_mic).
- Scratch (not in repo): /tmp/work. Nothing in src/, data/, pipeline/, scripts/ was edited.
