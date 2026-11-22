# Cmax data hunt, 2026-11-22

Goal: source human therapeutic Cmax for drugs lacking one (P36 Cmax blocker).

Candidates: union of data/v3/dataset.json drugs (125) and v2 human_cmax.json
`searched_and_empty` drugs (136), minus drugs already holding a Cmax value = 178.
The full P36 PDSP universe is not built yet (P36.2), so this is a proxy.

Counts
- candidates: 178
- blocked, skipped without lookup (check_inn.py): 50 (blocked_skipped.json, names only)
- screened OK and searched: 128 (42 v3 drugs first, then 86 v2-empty drugs)
- sourced: 37 drugs, 41 records (records.json)
- searched and empty: 91 (searched_empty.json)

Method: six parallel Sonnet subagents, each on a shard; sources fetched this
session (DailyMed/openFDA labels, PubMed/PMC/Europe PMC). Every record has a
verbatim quote that was substring-checked against the saved source text by the
agent, and the quote/value match was re-checked at merge. Nothing under src/,
data/, pipeline/, scripts/ or the cache was touched. Per-shard raw files are in shards/.

Caveats (read before use; values are NOT a built human_cmax.json)
- Many records have dose_basis_confirmed=false (see field/notes per record).
- Not parent drug / not plasma-total: cariprazine (drug+2 metabolites), oxcarbazepine
  (MHD), chloral hydrate (trichloroethanol), trofinetide (whole blood).
- Non-usual dose/route: atropine 2.1 mg, ketamine 0.5 mg/kg IM, dexmedetomidine 40 mcg
  SL, paliperidone 12 mg, miconazole vaginal, bupivacaine infiltration, prilocaine
  with ropivacaine, terazosin 1 mg, carbamoylcholine eye drops ("up to").
- Weak: ropinirole (single 6 h sample), clemastine (dose-normalised ng/mL/mg),
  apomorphine (n=2), glycopyrronium (triple combination), raloxifene (healthy males, single dose).
- fu recorded only where a fetched quote exists (few records).
- Independent review (P33.6 procedure) still required before use.
