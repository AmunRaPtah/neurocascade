#!/usr/bin/env python3
"""Build an expanded CNS-liability dataset from the datalake.
Labels: placebo-subtracted trial AEs (core.trial_ae_placebo_contrast), same FDA
binary rule as v2 (risk diff >=5pp AND drug >=2x placebo), mapped to the 5
liabilities via liability_rules.json term lists.
Features: pKi per receptor from ChEMBL activities (core.activity) UNION PDSP.
No held-out peeking: this only assembles (drug, features, labels); splitting and
scoring happen later under the existing sciguard/go_verdict discipline.
"""
import json, math, re, sys
from pathlib import Path
import duckdb

REPO = Path("/root/projects/neurocascade")
LAKE = "/root/datalake/lake.duckdb"
rules = json.load(open(REPO/"src/neurocascade/benchmark/v2/liability_rules.json"))

# receptor gene map per liability (feature side)
GENES = {
 "eps": ["DRD2"],
 "sedation": ["HRH1"],
 "weight_gain": ["HRH1","HTR2C"],
 "anticholinergic": ["CHRM1","CHRM2","CHRM3","CHRM4","CHRM5"],
 "orthostatic_hypotension": ["ADRA1A","ADRA1B","ADRA1D"],
}
ALL_GENES = sorted({g for v in GENES.values() for g in v})

def norm(t):
    t = t.lower().strip()
    t = re.sub(r"\(.*?\)","",t)          # drop parentheticals
    t = re.sub(r"[*†‡§:]","",t)
    t = re.sub(r"\s+"," ",t).strip()
    return t

# build term -> liability map
term2liab = {}
for liab, spec in rules["liabilities"].items():
    for term in spec.get("terms",[]):
        term2liab.setdefault(norm(term),set()).add(liab)

con = duckdb.connect(LAKE, read_only=True)

# ---- LABELS ----
rows = con.execute("""
  select t.compound_id cid, t.nct_id, lower(t.term) term,
         t.act_affected, t.act_at_risk, t.pl_affected, t.pl_at_risk
  from core.trial_ae_placebo_contrast t
  where t.compound_id is not null and t.act_at_risk is not null and t.pl_at_risk is not null
    and t.act_at_risk>0 and t.pl_at_risk>0
""").fetchall()

# per-trial representative row = matched term with the LARGEST rate_diff
# (strongest evidence in that trial, not the most-reported symptom)
from collections import defaultdict
MIN_ARM=25           # per-arm at-risk floor for a trial to count
trial_best=defaultdict(dict)   # (cid,liab) -> nct -> (act_rate,pl_rate,diff,ar,pr)
sum_rep={}                     # (cid,liab,nct) -> (aa,ar,pa,pr) rep by max affected (old method)
for cid,nct,term,aa,ar,pa,pr in rows:
    liabs=term2liab.get(norm(term))
    if not liabs: continue
    aa=aa or 0; pa=pa or 0
    for liab in liabs:
        # best-evidence: need both arms adequately powered
        if ar>=MIN_ARM and pr>=MIN_ARM:
            diff=aa/ar - pa/pr
            cur=trial_best[(cid,liab)].get(nct)
            if cur is None or diff>cur[2]:
                trial_best[(cid,liab)][nct]=(aa/ar,pa/pr,diff,ar,pr)
        # summed (old) method rep = max affected
        k=(cid,liab,nct)
        if k not in sum_rep or aa>sum_rep[k][0]:
            sum_rep[k]=(aa,ar,pa,pr)

MIN_RISK=20
def rule(ar_rate,pr_rate):  # FDA binary rule
    return 1 if (ar_rate-pr_rate>=0.05 and ar_rate>=2*pr_rate) else 0

# BEST-EVIDENCE labels: positive if ANY adequately-powered placebo trial shows it
labels=defaultdict(dict)
labels_summed=defaultdict(dict)
for (cid,liab),trials in trial_best.items():
    if not trials: continue
    pos=any(rule(t[0],t[1])==1 for t in trials.values())
    labels[cid][liab]=1 if pos else 0
# summed method for comparison
pool=defaultdict(lambda:[0,0,0,0])
for (cid,liab,nct),(aa,ar,pa,pr) in sum_rep.items():
    p=pool[(cid,liab)]; p[0]+=aa;p[1]+=ar;p[2]+=pa;p[3]+=pr
for (cid,liab),(A,Ar,P,Pr) in pool.items():
    if Ar<MIN_RISK or Pr<MIN_RISK: continue
    labels_summed[cid][liab]=rule(A/Ar,P/Pr)

# ---- FEATURES: pKi per gene, ChEMBL activity UNION PDSP ----
# ChEMBL: activity.compound_id is inchikey; bridge via core.compound
chembl = con.execute(f"""
  select cc.compound_id cid, tg.gene_symbol gene, min(a.value_nm) ki
  from core.activity a
  join core.target tg on tg.target_id=a.target_id
  join core.compound cc on cc.inchikey=a.compound_id
  where tg.gene_symbol in ({','.join("'%s'"%g for g in ALL_GENES)})
    and a.value_nm is not null and a.value_nm>0
    and a.activity_type in ('Ki','Kd','IC50','EC50')
    and (a.organism is null or a.organism='Homo sapiens')
  group by 1,2
""").fetchall()
# PDSP: match by name -> compound_id via core.compound.name
RECMAP={'DRD2':['D2','D2L','D2S'],'HRH1':['H1'],'HTR2C':['5-HT2C','5HT2C','5-HT2C-INI'],
        'CHRM1':['M1'],'CHRM2':['M2'],'CHRM3':['M3'],'CHRM4':['M4'],'CHRM5':['M5'],
        'ADRA1A':['alpha1A','Alpha-1A'],'ADRA1B':['alpha1B','Alpha-1B'],'ADRA1D':['Alpha1D','alpha1D'],
        'ALPHA1':['alpha1','alpha-1']}
pdsp_rows = con.execute("""
  select cc.compound_id cid, lower(p.receptor_name) rec, min(p.ki_nm) ki
  from neuro.pdsp_ki_database p
  join core.compound cc on lower(cc.name)=lower(p.ligand_name)
  where p.ki_nm is not null and p.ki_nm>0 and (p.species is null or lower(p.species) like '%human%' or p.species='')
  group by 1,2
""").fetchall()

feat=defaultdict(dict)  # cid -> gene -> min ki_nm
for cid,gene,ki in chembl:
    if cid in feat and gene in feat[cid]: feat[cid][gene]=min(feat[cid][gene],ki)
    else: feat[cid][gene]=ki
# pdsp receptor name -> gene
rec2gene={}
for g,names in RECMAP.items():
    for n in names: rec2gene[n.lower()]=g
for cid,rec,ki in pdsp_rows:
    g=rec2gene.get(rec)
    if not g or g=='ALPHA1': 
        if g=='ALPHA1': g='ADRA1A'  # fold generic alpha1 into A
        else: continue
    if g in feat[cid]: feat[cid][g]=min(feat[cid][g],ki)
    else: feat[cid][g]=ki

def pki(ki_nm): return round(9-math.log10(ki_nm),3)  # ki_nm -> pKi (M)

# ---- ASSEMBLE ----
drugs=[]
for cid,lab in labels.items():
    fcid=feat.get(cid,{})
    if not fcid: continue  # need >=1 binding feature
    nm=con.execute("select name from core.compound where compound_id=?",[cid]).fetchone()
    drugs.append({
        "compound_id":cid,
        "name":(nm[0] if nm else None),
        "pki":{g:pki(k) for g,k in fcid.items()},
        "labels":lab, "labels_summed":labels_summed.get(cid,{}),
    })

out=REPO/"data/v3/dataset.json"
json.dump({"n_drugs":len(drugs),"genes":ALL_GENES,"liabilities":list(GENES),
           "min_risk":MIN_RISK,"drugs":drugs}, open(out,"w"), indent=1)

# ---- REPORT ----
print(f"drugs with >=1 label and >=1 binding feature: {len(drugs)}")
print("\nper-liability counts (drugs with that label AND the liability's receptor features):")
print(f"{'liability':<26}{'pos':>5}{'neg':>5}{'tot':>6}{'w/recept':>10}")
for liab,genes in GENES.items():
    pos=neg=wr=0
    for d in drugs:
        if liab not in d["labels"]: continue
        has=any(g in d["pki"] for g in genes)
        if d["labels"][liab]==1: pos+=1
        else: neg+=1
        if has: wr+=1
    print(f"{liab:<26}{pos:>5}{neg:>5}{pos+neg:>6}{wr:>10}")
print(f"\nwrote {out}")
