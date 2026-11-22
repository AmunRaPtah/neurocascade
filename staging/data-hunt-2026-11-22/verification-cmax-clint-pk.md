# Verification: cmax, clint-fumic, pk-fentanyl-haloperidol (2026-11-22)

Independent re-fetch of every record (DailyMed, Europe PMC/PMC efetch, PubMed eutils, ChEMBL API). check_inn.py: all 46 INNs OK; no BLOCKED drug among records. 'fentanyl' is BLOCKED but no record in the pk folder concerns fentanyl (folder name only).

## Counts
- clint-fumic: VERIFIED-WITH-CAVEAT = 8
- cmax: VERIFIED = 6
- cmax: VERIFIED-WITH-CAVEAT = 33
- cmax: WRONG = 2
- pk-fentanyl-haloperidol: UNVERIFIABLE = 2
- pk-fentanyl-haloperidol: VERIFIED-WITH-CAVEAT = 4

No fabricated numbers or mismatched PMIDs found. All quotes located in sources.

## WRONG
- cmax[3] cannabidiol: REGIMEN DISCREPANCY: record says 5 mg/kg BID x14 d; source (PMC12741916) says 2.5 mg/kg BID x3 d then 5 mg/kg BID x11 d. Value 428.1 (NM column, Table 1, N=15) correct; units ng/mL inferred (table unitless). Epidiolex quote verified. Original verifier note: Quote verbatim in PMC12741916 Table 1 (ste
- cmax[37] trofinetide: LOCATION DISCREPANCY (minor): row is in Table 3, record cites Table 4. Value 150 (31.9) ug/mL whole blood, single 12 g, N=38 verbatim. Original verifier note: PMC9188616 verbatim row 'Whole blood Cmax, ug/mL 150 (31.9) 118 (23.1) 149 (32.7)', treatment A morning fasted, N=38, single 12 g oral soluti

## Notable caveats
- vortioxetine (clint-fumic[6]): ChEMBL units conflict 1000x with a sister-paper row (uL/min/ug); 'typo' explanation unverified.
- clint-fumic: protein conc/unbound correction unstated; treat as apparent CLint, no fu_mic.
- pk[4], pk[5] are empty-gap entries: UNVERIFIABLE (absence claims).
- Several cmax records are metabolite (oxcarbazepine MHD, chloral hydrate TCE, cariprazine total), dose-normalised (clemastine), median (desvenlafaxine), or non-standard dose.

Per-record detail: verification-cmax-clint-pk.json
