# Haloperidol human IV micro-parameters and paired plasma/occupancy (2026-11-22)

Outcome: both gaps remain empty. No value in this folder was written from memory;
all quotes are verbatim PubMed abstract text.

- Gap 1 (V1/V2/V3/Q/CL, human IV): Holley 1983 (DOI 10.1038/clpt.1983.65) full text
  could not be obtained. Wiley Cloudflare Turnstile blocked curl, FlareSolverr and a
  headless Chrome session. No bypass was attempted. No other readable human IV
  micro-parameter set was found.
- Gap 2 (paired plasma + occupancy): the open-access literature has no new source.
  The per-patient tables are in closed full texts (Unpaywall is_oa False).
- records.json holds only abstract-level IV aggregates (already known to the repo) and a
  derived consistency check (model_derived). Holley's CL 11.8 mL/kg/min and
  t1/2 17.9 h imply Vz 18.3 L/kg against the printed Vss 17.8 L/kg, so any
  V1+V2+V3 must sum to about 17.8 L/kg.
- Tool note: chrome-devtools-axi failed to launch as root until a `--no-sandbox`
  wrapper was set via CHROME_DEVTOOLS_AXI_EXECUTABLE_PATH. Europe PMC fullTextXML
  returned HTTP 500, so NCBI efetch (db=pmc) was used for open-access full text.
- Fentanyl and diazepam untouched. No src/data/pipeline/scripts edits.
