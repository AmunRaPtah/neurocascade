# Verification of staged OH / EPS labels (2026-11-22)

Independent re-derivation of all 121 records in labels-oh-eps/records.json (not edited). Sources: SIDER copy in lake.duckdb, core.faers_signal (plus live openFDA concordance), prereg P36 / P35 rules. check_inn.py: all 84 INNs OK, 0 BLOCKED.

## Verdict counts

- VERIFIED: 59
- VERIFIED-WITH-CAVEAT: 50
- WRONG: 1
- INELIGIBLE: 11

## Verified (+caveat) labels added

- EPS: 23 positives, 34 negatives
- OH: 8 positives, 44 negatives
- Floor of 8 pos / 8 neg is a held-out common-set requirement. These records are non-BLOCKED (train-side) drugs, so they do not directly raise the held-out count; the staging README conflates the two.

## WRONG

- alizapride EPS (staged 0, correct 1): staging matched ingredient by exact name and missed 'ALIZAPRIDE HYDROCHLORIDE' rows (DYSTONIA a=9 PRR 61; TREMOR a=6 PRR 3.1). openFDA agrees.

## INELIGIBLE

- ibogaine eps (staged 0)
- mephedrone eps (staged 0)
- mephedrone orthostatic_hypotension (staged 0)
- midomafetamine eps (staged 1)
- midomafetamine orthostatic_hypotension (staged 0)
- norfluoxetine eps (staged 0)
- norfluoxetine orthostatic_hypotension (staged 0)
- psilocin eps (staged 0)
- psilocin orthostatic_hypotension (staged 0)
- quercetin orthostatic_hypotension (staged 0)
- serotonin eps (staged 1)

Reasons: serotonin endogenous; psilocin, MDMA, mephedrone, ibogaine research or illicit; quercetin supplement; norfluoxetine metabolite.

## Rule-mismatch findings (report only)

- Tremor-only EPS positives are prereg-compliant (Tremor is in the P35 EPS map) but weak; flagged as caveats.
- FAERS spells the PT 'DIZZINESS POSTURAL', so the verbatim map term 'Postural dizziness' never matches; only blonanserin OH flips (a=3, PRR 22.8).
- Staging used exact-name ingredient matching in FAERS and ignored salt-form rows (cause of the alizapride error).
- tamsulosin EPS: label 0 right but tier is SIDER, not FAERS.
- SIDER negatives where mapped PTs appear in all_se without a frequency row (perphenazine, thiothixene, reserpine, domperidone, isoproterenol, pimozide OH, phenoxybenzamine) follow the literal rule but are clinically doubtful.
- openFDA live data disagrees with 13 of 87 FAERS labels (source-unstable); core.faers_signal is the designated source, so only caveated.

## Per record

| inn | liability | staged | verdict |
|---|---|---|---|
| alizapride | eps | 0 | WRONG |
| amiodarone | eps | 1 | VERIFIED-WITH-CAVEAT |
| apraclonidine | orthostatic_hypotension | 0 | VERIFIED |
| armodafinil | eps | 1 | VERIFIED-WITH-CAVEAT |
| astemizole | eps | 0 | VERIFIED-WITH-CAVEAT |
| astemizole | orthostatic_hypotension | 0 | VERIFIED |
| benperidol | eps | 1 | VERIFIED |
| benztropine | orthostatic_hypotension | 1 | VERIFIED |
| blonanserin | eps | 1 | VERIFIED |
| blonanserin | orthostatic_hypotension | 0 | VERIFIED-WITH-CAVEAT |
| bromopride | eps | 0 | VERIFIED-WITH-CAVEAT |
| bromperidol | eps | 1 | VERIFIED-WITH-CAVEAT |
| bromperidol | orthostatic_hypotension | 0 | VERIFIED |
| cannabidiol | eps | 0 | VERIFIED |
| carbamazepine | eps | 1 | VERIFIED-WITH-CAVEAT |
| cariprazine | orthostatic_hypotension | 1 | VERIFIED |
| cefixime | eps | 0 | VERIFIED-WITH-CAVEAT |
| chlorprothixene | eps | 1 | VERIFIED |
| chlorprothixene | orthostatic_hypotension | 0 | VERIFIED-WITH-CAVEAT |
| cinnarizine | eps | 1 | VERIFIED-WITH-CAVEAT |
| cinnarizine | orthostatic_hypotension | 0 | VERIFIED-WITH-CAVEAT |
| cisapride | eps | 0 | VERIFIED |
| cisapride | orthostatic_hypotension | 0 | VERIFIED |
| citalopram | orthostatic_hypotension | 1 | VERIFIED-WITH-CAVEAT |
| clothiapine | eps | 1 | VERIFIED |
| clozapine | eps | 1 | VERIFIED |
| clozapine | orthostatic_hypotension | 1 | VERIFIED |
| cyamemazine | eps | 1 | VERIFIED |
| cyclizine | orthostatic_hypotension | 0 | VERIFIED-WITH-CAVEAT |
| dapiprazole | orthostatic_hypotension | 0 | VERIFIED |
| dexfenfluramine | orthostatic_hypotension | 0 | VERIFIED |
| dihydroergocristine | eps | 0 | VERIFIED |
| dihydroergocristine | orthostatic_hypotension | 0 | VERIFIED |
| disulfiram | eps | 0 | VERIFIED-WITH-CAVEAT |
| domperidone | eps | 0 | VERIFIED-WITH-CAVEAT |
| domperidone | orthostatic_hypotension | 0 | VERIFIED |
| dordaviprone | eps | 0 | VERIFIED |
| doxazosin | orthostatic_hypotension | 1 | VERIFIED |
| ebastine | eps | 0 | VERIFIED |
| ebastine | orthostatic_hypotension | 0 | VERIFIED |
| fenoldopam | eps | 0 | VERIFIED |
| fenoldopam | orthostatic_hypotension | 0 | VERIFIED |
| fexofenadine | eps | 0 | VERIFIED |
| flibanserin | eps | 0 | VERIFIED |
| flunarizine | eps | 1 | VERIFIED |
| flunarizine | orthostatic_hypotension | 0 | VERIFIED |
| fluspirilene | eps | 0 | VERIFIED |
| formoterol | eps | 1 | VERIFIED-WITH-CAVEAT |
| gentian violet | eps | 0 | VERIFIED-WITH-CAVEAT |
| gentian violet | orthostatic_hypotension | 0 | VERIFIED-WITH-CAVEAT |
| ibogaine | eps | 0 | INELIGIBLE |
| ifenprodil | eps | 0 | VERIFIED-WITH-CAVEAT |
| ifenprodil | orthostatic_hypotension | 0 | VERIFIED |
| indoramin | orthostatic_hypotension | 0 | VERIFIED |
| iptacopan | orthostatic_hypotension | 0 | VERIFIED |
| isoproterenol | eps | 0 | VERIFIED-WITH-CAVEAT |
| isoproterenol | orthostatic_hypotension | 0 | VERIFIED-WITH-CAVEAT |
| ketanserin | eps | 0 | VERIFIED |
| ketanserin | orthostatic_hypotension | 0 | VERIFIED |
| lumateperone | orthostatic_hypotension | 1 | VERIFIED |
| mavorixafor | eps | 0 | VERIFIED |
| melperone | eps | 1 | VERIFIED-WITH-CAVEAT |
| melperone | orthostatic_hypotension | 0 | VERIFIED |
| mephedrone | eps | 0 | INELIGIBLE |
| mephedrone | orthostatic_hypotension | 0 | INELIGIBLE |
| methoxamine | orthostatic_hypotension | 0 | VERIFIED |
| metopimazine | eps | 1 | VERIFIED-WITH-CAVEAT |
| mianserin | eps | 1 | VERIFIED-WITH-CAVEAT |
| mianserin | orthostatic_hypotension | 0 | VERIFIED |
| miconazole | eps | 0 | VERIFIED-WITH-CAVEAT |
| miconazole | orthostatic_hypotension | 0 | VERIFIED-WITH-CAVEAT |
| midomafetamine | eps | 1 | INELIGIBLE |
| midomafetamine | orthostatic_hypotension | 0 | INELIGIBLE |
| naphazoline | orthostatic_hypotension | 0 | VERIFIED |
| norepinephrine | eps | 0 | VERIFIED-WITH-CAVEAT |
| norepinephrine | orthostatic_hypotension | 0 | VERIFIED-WITH-CAVEAT |
| norfluoxetine | eps | 0 | INELIGIBLE |
| norfluoxetine | orthostatic_hypotension | 0 | INELIGIBLE |
| perphenazine | eps | 0 | VERIFIED-WITH-CAVEAT |
| perphenazine | orthostatic_hypotension | 0 | VERIFIED-WITH-CAVEAT |
| phenoxybenzamine | orthostatic_hypotension | 0 | VERIFIED-WITH-CAVEAT |
| phenylpropanolamine | orthostatic_hypotension | 0 | VERIFIED |
| pimozide | eps | 1 | VERIFIED |
| pimozide | orthostatic_hypotension | 0 | VERIFIED-WITH-CAVEAT |
| piribedil | eps | 1 | VERIFIED-WITH-CAVEAT |
| piribedil | orthostatic_hypotension | 0 | VERIFIED-WITH-CAVEAT |
| pizotyline | eps | 0 | VERIFIED-WITH-CAVEAT |
| pizotyline | orthostatic_hypotension | 0 | VERIFIED-WITH-CAVEAT |
| prucalopride | eps | 1 | VERIFIED-WITH-CAVEAT |
| psilocin | eps | 0 | INELIGIBLE |
| psilocin | orthostatic_hypotension | 0 | INELIGIBLE |
| pyrovalerone | eps | 0 | VERIFIED-WITH-CAVEAT |
| pyrovalerone | orthostatic_hypotension | 0 | VERIFIED-WITH-CAVEAT |
| quercetin | orthostatic_hypotension | 0 | INELIGIBLE |
| quinacrine | orthostatic_hypotension | 0 | VERIFIED |
| racepinephrine | eps | 0 | VERIFIED-WITH-CAVEAT |
| racepinephrine | orthostatic_hypotension | 0 | VERIFIED-WITH-CAVEAT |
| reserpine | eps | 0 | VERIFIED-WITH-CAVEAT |
| rilmenidine | orthostatic_hypotension | 1 | VERIFIED |
| sarpogrelate | orthostatic_hypotension | 0 | VERIFIED |
| serotonin | eps | 1 | INELIGIBLE |
| sulpiride | eps | 1 | VERIFIED |
| sulpiride | orthostatic_hypotension | 1 | VERIFIED |
| tamsulosin | eps | 0 | VERIFIED-WITH-CAVEAT |
| tandospirone | eps | 1 | VERIFIED-WITH-CAVEAT |
| tasimelteon | eps | 0 | VERIFIED |
| tasimelteon | orthostatic_hypotension | 0 | VERIFIED |
| tegaserod | eps | 0 | VERIFIED |
| tegaserod | orthostatic_hypotension | 0 | VERIFIED |
| terfenadine | eps | 0 | VERIFIED |
| terfenadine | orthostatic_hypotension | 0 | VERIFIED |
| tetrahydropalmatine | eps | 0 | VERIFIED-WITH-CAVEAT |
| thiethylperazine | eps | 0 | VERIFIED-WITH-CAVEAT |
| thiethylperazine | orthostatic_hypotension | 0 | VERIFIED |
| thiothixene | eps | 0 | VERIFIED-WITH-CAVEAT |
| thiothixene | orthostatic_hypotension | 0 | VERIFIED-WITH-CAVEAT |
| tiapride | eps | 1 | VERIFIED-WITH-CAVEAT |
| yohimbine | eps | 0 | VERIFIED-WITH-CAVEAT |
| yohimbine | orthostatic_hypotension | 0 | VERIFIED |
| zotepine | eps | 1 | VERIFIED |
| zotepine | orthostatic_hypotension | 0 | VERIFIED |

Details per record are in verification-labels.json.
