# A refusal-first framework for honest mechanistic prediction, demonstrated on a pharmacokinetic to striatal D2 receptor occupancy model

## Abstract

**Background.** Mechanistic and machine-learning prediction tools in pharmacology tend to return a number for every input, hide the provenance of that number, and are evaluated on data entangled with what they were built on. The result is a systematic overstatement of what a model knows.

**Objective.** We present a prediction framework in which honesty is a structural property of the software rather than a disclaimer attached to it. The contribution is a method of deployment and evaluation, not a new predictor.

**Methods.** The framework has three parts. First, provenance-gated selective refusal: the interface refuses any compound whose required layers are not present, names each missing layer, and tags every emitted value with its validation status. Second, a validation ledger used as an epistemic instrument: held-out comparisons are pre-registered, negative and falsified results are retained by rule, and a train-on-test leak that was found is surfaced and withdrawn in the public record. Third, split-conformal uncertainty bands on mechanistic outputs, reported at nominal coverage even when the bands are too wide to be useful. We demonstrate the framework on a narrow, real model: oral dose to steady-state striatal dopamine D2 receptor occupancy, validated for haloperidol and olanzapine only.

**Results.** The validated chain reaches a held-out mean absolute error of 0.0351 occupancy units for haloperidol. The framework also retains and reports its failures: a systematic free-basis over-prediction, a falsified occupancy-threshold hypothesis for clozapine, and a withdrawn logistic model whose first result was an artifact of a collapsed fit. A binding-corrected clearance arm reaches a geometric mean fold error of 1.911 on a leave-one-drug-out train split, beating both a standard well-stirred IVIVE baseline (2.855) and the train-mean baseline (2.817). Conformal bands cover at nominal rates but are wide: a clearance prediction is honest only to a factor of 7.55 at 80 percent and cannot be bounded at 95 percent until at least 19 calibration drugs exist.

**Conclusion.** A prediction system can be judged by what it refuses, what it records when it fails, and how wide it admits its uncertainty to be, and these can be built in by construction.

**Keywords:** selective prediction; abstention; conformal prediction; reproducibility; trustworthy machine learning; pharmacokinetics; receptor occupancy; model provenance

## 1. Introduction

Most quantitative prediction tools in pharmacology share three habits that inflate apparent competence. They return a value for every input, including inputs for which the model has no supporting data. They present that value without the provenance that would let a reader judge it: which measurement it rests on, in which species, under which regimen, and whether that measurement was ever used to fit the model. And they are evaluated in ways that entangle the test with the training, so that reported accuracy describes memorization rather than generalization.

Each habit is individually understandable and collectively corrosive. A tool that always answers is easier to use than one that sometimes refuses. A bare number is easier to display than a number wrapped in its caveats. An in-sample metric is easier to produce than a held-out one. The cumulative effect is that the published accuracy of a predictor is often an upper bound that the predictor does not meet in deployment, and the user has no way to tell from the interface where that gap is.

This paper argues that the remedy is structural rather than advisory. A disclaimer in a manuscript does not travel with the number into the spreadsheet where a decision is made. A property enforced by the software does. We describe a framework in which refusal, provenance, retained failure, and admitted uncertainty are enforced by construction, and we demonstrate it on a working model narrow enough that every claim in this paper can be traced to a single row of a public validation ledger.

The demonstration model, neurocascade, predicts steady-state striatal dopamine D2 receptor occupancy from an oral antipsychotic dose. We stress at the outset that the model is the testbed, not the contribution. It is validated end to end for two drugs. The framework around it is what we claim is transferable, and the point of pairing it with a deliberately narrow model is to show the machinery operating where its boundaries are visible and checkable rather than hidden behind a broad surface no reviewer can audit.

## 2. Scope and non-scope

We state the boundary of the validated system plainly and early, because the obvious objection to a cascade model is that it claims a causal path from molecule to behavior, and that objection would be correct for the full cascade and wrong for what is validated here.

**What is validated.** The validated path is oral dose to steady-state striatal D2 receptor occupancy, for haloperidol and olanzapine only. Haloperidol reaches a held-out mean absolute error of 0.0351 occupancy units (Section 4.1). Olanzapine clears every layer of the chain and passes a pre-registered dose-window test (Section 4.2). No other drug carries all the layers the chain requires, and the interface refuses every other drug by name.

**What is not validated, and is not claimed.** No behavioral readout and no circuit-level prediction is validated anywhere in this work. The model's architecture includes layers for circuit dynamics, inter-circuit coupling, and a behavioral readout, and every parameter in those layers is illustrative: the only circuit parameter that was ever fitted was fitted on rat data and was retired when the model pivoted to human prediction. No test anywhere in the project compares a predicted behavior to a measured one. The relationship from receptor occupancy to clinical outcome is, where tested, falsified as a sole determinant rather than confirmed: at matched D2 occupancy near 87 percent, haloperidol and risperidone carry different extrapyramidal risk, so occupancy alone does not determine the outcome (Section 4.4).

**Why the model stops at occupancy.** The chain stops before behavior because the downstream layers lack the data to close them honestly. Effect-site kinetics have no fitted human value. The occupancy-to-effect transducer is an identity that is honest only for a silent antagonist and is refused for partial agonists by construction. The circuit and network layers are scaffolding. Presenting any of these as a prediction would be the exact overclaiming the framework exists to prevent, so they are gated off and the interface says so.

The reader should therefore read this paper as a software and methodology contribution whose worked example happens to be a narrow pharmacokinetic model, not as a claim about predicting drug effects on behavior.

## 3. The framework

### 3.1 Provenance-gated selective refusal

The first component is an interface that refuses rather than guesses. Every prediction requires a specific set of layers to be present for the requested compound: a species- and route-appropriate pharmacokinetic record, a brain-partition record where the receptor sits behind the blood-brain barrier, an in-vivo potency constant on a defined basis, and so on. When a layer is missing, the interface does not substitute a default, borrow another drug's value, or interpolate. It refuses the compound and names the missing layer.

This is enforced in code, not documented as a convention. The public prediction entry point exposes the validated chain for exactly the two drugs that clear every layer and refuses every other drug before any computation runs, naming all missing layers (active-metabolite handling, pharmacokinetics, occupancy data, exposure). Refusal is reported as a first-class outcome: unsupported is not the same as a default guess, and the two are never collapsed. A missing pharmacokinetic route, a missing brain partition, a missing efficacy classification, or an unmodelled target is a reported limitation carried in the prediction's provenance object, never a silently substituted number.

Every value that is emitted carries tags: the basis of its underlying constant, whether the supporting measurement was same-drug and same-regimen, the species, and an explicit validation status. Where a non-human input is translated into a human prediction, the translation is admitted as a tagged translated input and recorded in the provenance, so that a reader can see that a rat number crossed a species boundary and under what stated assumption it was allowed to.

The compound-package path makes the same discipline machine-checkable. Quantities with no scored predictor, such as target-engagement dose, occupancy-time, half-life, and oral exposure, come back marked pending with the reason, not as numbers. A package missing a core input raises an error that names the missing input rather than producing a partial answer. Every output of the compound path is labelled with its current validation status, and an audit routine checks both that every number links to its source and that every prediction row carries that status label.

### 3.2 The validation ledger as a method

The second component is a validation ledger, kept as the authoritative measure of progress in place of a task count. The distinction matters: a task backlog measures code written, while the ledger measures claims that survived contact with a number nobody in the project chose. The project's backlog reached completion while the model could predict exactly one measured human quantity, which is precisely the gap the ledger exists to expose.

The ledger operates under fixed rules. A row is added only when a prediction has been compared to a measured value that was not used to fit it. Every row names its held-out error, the split that produced it, and the source of the measurement. A failed comparison earns a row: a negative result is a result, and deleting it is the one operation the project does not perform. Searches that find no usable data earn a row in a separate table, so that absence is recorded rather than quietly skipped. Where a comparison could not be fully blind, because the measured value was already present in the repository before the prediction ran, the row says so explicitly rather than claiming a blindness it does not have.

Three consequences of these rules are visible in the case study and are the honest core of the method. First, pre-registration: the metrics, denominators, tie-breaks, and pass criteria for the receptor-occupancy tests were committed to a document before any result existed, together with an advance commitment to report a negative result. Second, retained negatives: the free-basis over-prediction, the ziprasidone miss, and the clozapine falsification are all recorded as rows and are reported here as findings rather than suppressed. Third, surfaced leaks: a logistic effect-prediction model whose first committed result was a perfect-looking set of scores was found to be a collapsed fit driven by label leakage through a fold intercept, and that result was withdrawn in the public record and replaced with the corrected, and far weaker, numbers (Section 4.5).

### 3.3 Conformal uncertainty on mechanistic outputs

The third component attaches split-conformal prediction bands to every quantitative output the system returns, using the finite-sample rank construction of Lei et al. (2018). For clearance and volume of distribution the nonconformity score is the absolute log-ratio of predicted to observed, giving a multiplicative band. For categorical effect probabilities the construction yields a conformal label set. The bands are calibrated on out-of-sample training residuals, frozen to a file, and attached to predictions automatically.

The design commitment is that the bands are reported honestly even when they are wide enough to be uninformative, because in this setting the width is itself the signal. A band that spans a factor of twenty-four is not a failure to be hidden; it is a true statement that the available calibration data cannot support a tighter honest claim. The framework treats the width as a finding about data supply rather than a flaw to be narrowed by assumption.

## 4. Case study and results

All numbers in this section are quoted from the project validation ledger, and each paragraph names the ledger row it draws from. Every held-out score was regenerated under a pre-registered, sealed protocol against a frozen truth snapshot, with the pre-registration sealed before scoring and verified to precede its results; the regenerated values and their protocols are cited inline.

### 4.1 The validated occupancy chain and its calibration (ledger rows V1 to V4)

The core validated claim is the mapping from plasma haloperidol concentration to striatal D2 occupancy, modelled as a hyperbola with a fitted EC50 of 1.8849 nM. On a patient-disjoint leave-one-study-out split (split B), the held-out mean absolute error is 0.0351 occupancy units, measured against the Nyberg (positron emission tomography) and Regenthal (single-photon emission computed tomography) depot series (row V1). This is the single number the rest of the chain is judged against, and it is the error that several recorded caveats are compared to.

The calibration carries standing caveats that the ledger states and the paper repeats rather than smooths over. The four points the EC50 is fitted on come from two studies of eight patients each, measured at two time points, so they are not four independent observations. All four fitted points carry no recorded tracer and no recorded region, so the "striatal" label on the project's central constant is inherited from context rather than printed by either source. The EC50 is fitted on depot intramuscular steady state and then driven as an oral input, which is the largest unrepaired mismatch in the chain (standing caveats on V1 to V4).

Two extensions of V1 are retained negatives. Converting to a free-plasma basis with an unbound fraction of 0.09 and testing against the Videbaek intravenous free-plasma subjects (n equals 4, split C) gives a mean absolute error of 0.0620 with a one-signed bias of plus 0.0601: the model systematically over-predicts on the free basis (row V2). Substituting externally published EC50 values, from Kapur 1997 (1.3569 nM) and Fitzgerald 2000 (1.0642 nM), gives a mean absolute error of 0.0939 with all eight errors positive, an unresolved disagreement with the literature (row V3).

The whole chain from oral dose to steady-state striatal occupancy was checked for haloperidol against Kapur 1996 at 2 mg per day, reported range 0.53 to 0.74. The single-dose peak of 0.5253 misses the low end by 0.0047, and the regimen-matched steady-state mean of 0.5635 is contained in the reported range (row V4). This comparison is labelled weak and not blind, because the 2 mg point was published and present in the repository before the test ran.

### 4.2 Refusal in action and the dose-window test (ledger row V8)

The refusal behavior is demonstrated by a pre-registered dose-window test over eight antipsychotics. For each drug the chain predicts the once-daily oral dose window giving steady-state mean striatal occupancy between 0.65 and 0.78, and the predicted window is scored against the FDA label adult oral dose range, which was transcribed only after the predicted table was committed. The result is two passes out of two scored out of eight. Haloperidol predicts a window of 2.89 to 5.56 mg against a label range of 1.0 to 15.0 (log-error plus 0.0149), and olanzapine predicts 5.77 to 16.4 mg against 10.0 to 20.0 (log-error minus 0.1625). The remaining six drugs are refused and left unscored: four for missing pharmacokinetics (paliperidone, quetiapine, ziprasidone, clozapine) and two for an unresolved active-metabolite layer (risperidone, aripiprazole) (row V8).

This is the figure that makes refusal concrete (Figure F2): the honest output of the system on an eight-drug panel is two scored predictions and six explicit refusals, each annotated with the layer that is missing. The row also records that the passing test has little discriminating power, because dose scales with EC50 in this chain, so the two passes show that the untuned chain lands at clinically used doses, not that the underlying constant is finely resolved.

### 4.3 Single-drug occupancy comparisons, including retained negatives (ledger rows V9 to V11)

Three further drugs were driven at the occupancy layer alone, using plasma concentrations rather than the dose chain, under the same pre-registered leave-one-drug-out threshold.

Aripiprazole, using Kim 2012's plasma EC50 of 11.1 ng per mL with nothing fitted on aripiprazole, reaches a mean absolute error of 0.0244 against Ito 2012, over six region-observations in three independent dose groups (row V9). This passes the pre-registered threshold but is not drivable end to end, because aripiprazole has no accepted oral pharmacokinetic record in the chain.

Ziprasidone is a retained negative. Using Suzuki 2013's EC50 of 204 nM against a single Bench 1993 subject, the model predicts 0.346 against an observed 0.77, an error of minus 0.424 on a single anecdotal point. The miss implies an effective EC50 near 13 ng per mL, about 6.3-fold below Suzuki's value and at the low end of the published spread (row V10).

Clozapine is the central falsification (row V11). Using Gründer 2006's putamen EC50 of 950 ng per mL, the chain predicts that 65 percent striatal occupancy requires 1764 ng per mL, which is 2.94-fold above the top of the therapeutic reference range of 350 to 600 ng per mL from the AGNP consensus guidelines (Hiemke et al. 2018), corroborated by Potkin et al. (1994) and VanderZwaag et al. (1996). Across the clinically effective range the model predicts only 27 to 39 percent striatal occupancy. The pre-registered outcome mapping classifies this as outcome A, anomaly reproduced: the untuned chain works, and the hypothesis that occupancy threshold is the sole mediator of clozapine's effect is falsified. This is reported as a success of the method, because the method's job was to produce a clean, pre-registered, falsifiable comparison, and it did.

### 4.4 The occupancy-to-outcome relationship is falsified as a sole determinant (ledger row V12)

A regression test asked whether a serotonin-2A to D2 occupancy ratio explains extrapyramidal risk that D2 occupancy alone leaves unexplained, across seven drugs with both a dose-to-occupancy formula (Lako et al. 2013) and an extrapyramidal odds ratio (Siafis et al. 2023), with doses taken at the published ED95 (Leucht et al. 2020). Adding the ratio moves the coefficient of determination from 0.314 to 0.636 with a negative ratio coefficient of minus 0.396, the hypothesized direction, but the nested F-test gives F(1,4) equals 3.54 at p equals 0.133, not significant at the 0.05 level. Power to detect even a large effect is 0.20, and roughly thirteen drugs would be needed for adequate power against the eight that have a usable formula. The result is reported as indeterminate per the pre-registered rule, neither validated nor falsified, rather than reading the favorable trend as a finding (row V12). It is included here because it is the clearest demonstration that the framework reports an underpowered result as underpowered.

### 4.5 A withdrawn train-on-test leak (ledger row V18)

The effect-prediction experiment produced the project's documented leak. An L2-regularized logistic model mapping a human binding-panel exposure index to binary clinical-effect labels first reported an area under the receiver operating characteristic curve of 0.000 for every effect. That table was withdrawn. The zeros came from applying the L2 penalty to raw occupancy indices spanning several orders of magnitude, which shrank every coefficient toward zero and left a fold-intercept-only model whose intercept tracked the omitted drug's label, a collapsed fit rather than a genuine inversion; the in-sample area under the curve was 0.755. The standardized refit, on a train-only leave-one-drug-out split, gives areas under the curve at or below chance for every well-populated effect: extrapyramidal 0.565, sedation 0.500, weight gain 0.497, sexual dysfunction 0.542 (row V18). The result is reported as negative and inconclusive with no headline claim, and the held-out point estimates are explicitly described as noise-sized because no external baseline on the same held-out drugs yet exists. This row, with its withdrawn table and its retained correction, is the ledger excerpt that makes the leak-surfacing method concrete (Table T1).

### 4.6 Mechanistic clearance with a binding correction (ledger row V17)

Human clearance was predicted from a preclinical package by textbook methods: well-stirred-liver in-vitro to in-vivo extrapolation with single-species allometry as a fallback, and the Oie-Tozer relation for volume of distribution, with no fitted regressions. The physiological constants are cited to verified sources (Rowland et al. 1973; Obach 1999; Barter et al. 2007; Davies and Morris 1993; Boxenbaum 1982; Oie and Tozer 1979).

The uncorrected clearance arm, on a no-fit leave-one-drug-out train split, reaches a geometric mean fold error of 2.855 with 7 of 15 within 2-fold and 9 of 15 within 3-fold, against a train-mean baseline of 2.751 on the same fifteen drugs: that is, mechanistic but not better than predicting the mean. The residual error was a systematic under-prediction of lipophilic bases, the signature of an omitted microsomal binding correction.

Adding that correction changed the result. A sourced microsomal unbound fraction, computed by the Hallifax and Houston (2006) quadratic refining Austin et al. (2002), at a declared standard incubation protein concentration (Słoczyńska et al. 2019), together with measured blood-to-plasma ratios where a primary source reports one (haloperidol 0.79, Cheng et al. 1987; clozapine 0.88, Flanagan et al. 2003; risperidone 0.67, Mannens et al. 1994), gives a binding-corrected train leave-one-drug-out geometric mean fold error of 1.911 with 11 of 15 within 2-fold and 12 of 15 within 3-fold, against a train-mean baseline of 2.817 on the same drugs. The corrected arm beats the mean, where the uncorrected arm did not. The per-drug improvement on lipophilic bases is large: haloperidol moves from 18.36-fold to 5.32-fold error, desipramine from 8.71 to 5.95, chlorpromazine from 7.55 to 1.85 (row V17). The corrected arm also beats two published off-the-shelf methods on the same leave-one-drug-out split, not the train-mean floor alone: the standard well-stirred IVIVE without the microsomal-binding correction scores 2.855 on all fifteen drugs (the conventional textbook method, which the corrected arm's 1.911 beats), and on the five of those fifteen that carry rat in-vivo clearance, single-species rat allometry at the fixed exponent 0.75 scores 3.577 against the corrected arm's 1.974 on the same five. Only five drugs carry the rat datum, so the allometric comparison is reported on that subset with its sample size rather than extrapolated (`results/external-baselines-train-cl.md`).

The held-out score for the binding-corrected arm was regenerated on a host-side frozen-truth checkout under a pre-registered, sealed protocol (`docs/prereg/F1-binding-corrected-heldout.md`, sealed before scoring; scored 2026-12-16). Over the five held-out drugs that carry both a sourced physicochemical record and a measured human clearance (alprazolam, diazepam, imipramine, nomifensine, venlafaxine), the binding-corrected geometric mean fold error is 3.033, against 3.420 for the uncorrected arm on the same drugs (1 of 5 within 2-fold, train-bias-corrected 2.733) and a train-mean baseline of 4.983. A sixth held-out drug, fluphenazine, has the physicochemical inputs but no measured truth and stays unscored. The correction's held-out effect is directional and small: it narrows the lipophilic bases' under-prediction (imipramine from 11.9- to 6.8-fold) but worsens the one over-predicted non-base, rests on five drugs of which three are bases, and is reported as directional evidence rather than a confirmatory result.

### 4.7 Conformal bands, honest and wide (ledger row V20)

Split-conformal bands were attached to every human prediction. On a leave-one-drug-out jackknife, coverage is at nominal rates: every banded quantity covers between 80 and 83 percent at the 80 percent level and between 95 and 97 percent at the 95 percent level. The bands are the finding. For the in-vitro to in-vivo clearance predictor (n equals 15), the 80 percent band is a multiplicative factor of 7.55 and the 95 percent band is unbounded, because 15 calibration scores cannot support the rank needed for a finite 95 percent band: at least 19 calibration drugs are required before a 95 percent clearance band can be bounded at all. The train-mean clearance fallback needs a factor of 5.89 at 80 percent and 23.85 at 95 percent, and the volume-of-distribution fallback a factor of 7.48 and 12.32 (row V20). For categorical effects, the 95 percent label sets are almost always both labels, meaning the model is not confident enough to exclude either, consistent with the near-chance effect performance in Section 4.5.

These widths are reported as the honest output of the system. A clearance prediction from this model is trustworthy only to within a factor of about 7.6 at 80 percent confidence on present data (Figure F4). Held-out coverage of the frozen bands was scored under a pre-registered, sealed protocol (`docs/prereg/V20-heldout-conformal-coverage.md`, sealed before scoring; scored 2026-12-17), each quantity evaluated on the same partition its band was calibrated on, with both partitions verified internally disjoint so no scored drug enters its own calibration set. The clearance in-vitro to in-vivo band covers 4 of 5 held-out drugs at 80 percent and 5 of 5 at 95 percent, the latter trivially because that band is unbounded as noted above; the train-mean clearance band covers 18 of 24 and 22 of 24, and the train-mean volume-of-distribution band 16 of 26 and 22 of 26, the last under-covering at the 80 percent level (0.615) and recorded as the weakest quantity out of sample; the categorical effect label sets track their nominal levels (for example extrapyramidal symptoms 13 of 14 and 14 of 14, seizure 14 of 14 and 14 of 14). Held-out coverage therefore holds at or near nominal for every quantity except the volume-of-distribution train-mean band (`results/V20-heldout-conformal-coverage-results.md`).

### 4.8 End-to-end product behavior on held-out drugs (ledger rows V22 and V22d)

Run end to end from a preclinical package only, the compound-prediction product predicts one compound-specific quantity for held-out drugs, clearance, at roughly 5-fold error: the held-out in-vitro to in-vivo clearance arm reaches a geometric mean fold error of 5.41 over three drugs (alprazolam 2.96-fold, diazepam 4.51-fold, imipramine 11.9-fold), against a train value of 3.09, with the 95 percent band unbounded (row V22d). The product's effect answers are uninformative, returning both labels, without a projected human exposure, and it returns no dose and no occupancy because those predictors are empty. On the training split the product refuses 101 of 130 drugs, mostly for no clearance data of any kind (row V22). The full held-out scoring of the product path was regenerated under a pre-registered, sealed protocol (`docs/prereg/V22-heldout-product-path-cl.md`, sealed before scoring; scored 2026-12-17). Run end to end from the preclinical package only, the product scores held-out clearance via the in-vitro to in-vivo arm at a geometric mean fold error of 3.420 over five out-of-sample drugs: the three drugs above join nomifensine and venlafaxine, which now carry measured truth, and the geometric mean fold error falls from 5.41 to 3.420 across the five. The frozen 80 percent band covers 4 of 5 and the 95 percent band covers 5 of 5 (trivially, the band being unbounded). This value equals the frozen uncorrected clearance arm on the same five drugs, confirming the product reproduces its component and adds no new fit. Two further held-out drugs fall back to the train-mean point and are both v2-train members, so they are flagged in-sample and excluded from this figure; 41 of the 55 held-out drugs are refused for a missing core input, and dose and occupancy return no number by construction, so clearance is the only product-path held-out quantity that exists (`results/V22-heldout-product-path-cl-results.md`).

### 4.9 Figures and tables

- **Figure F1.** Architecture of the gated pipeline: input to provenance check to refuse or emit-with-tags, showing the four causal cascade layers (pharmacokinetics, brain partition/exposure, receptor binding, receptor occupancy) and the provenance gate at each layer, with the downstream circuit and behavioural layers gated off. (`figures/F1-architecture.pdf`, `.png`)
- **Figure F2.** Refusal in action on the eight-drug panel of row V8: two scored (haloperidol, olanzapine) and six refused, each annotated with the missing layer. (`figures/F2-refusal-panel.pdf`, `.png`)
- **Figure F3.** The validated segment: oral dose to striatal D2 occupancy for haloperidol and olanzapine, shown alongside the recorded failures (clozapine threshold falsified, free-basis over-prediction). (`figures/F3-validated-segment.pdf`, `.png`)
- **Figure F4.** Conformal clearance bands at 80 and 95 percent with the coverage-at-nominal table and the explicit statement that the 95 percent band is unbounded below 19 calibration drugs. (`figures/F4-conformal-bands.pdf`, `.png`)
- **Table T1.** Ledger excerpt including row V11 (a falsified hypothesis) and row V18 (the withdrawn train-on-test leak with its correction). (`figures/T1-ledger-excerpt.md`, rendered `figures/T1-ledger-excerpt.pdf`, `.png`)

All five display items are generated by `scripts/make_paper_figures.py`; every plotted value traces to the cited validation-ledger row or results file, and a per-figure source trace accompanies the generator.

## 5. Discussion

The framework's value is not that it makes the demonstration model accurate. On most of its surface the model is weak, and the framework's job is to make that weakness legible rather than to remove it. Four limitations are intrinsic and are reported as findings rather than apologized for.

First, the conformal bands are wide, and for the 95 percent clearance band they are unbounded on present data. This is a true statement about data supply: a finite-sample rank band cannot be closed at 95 percent with fifteen calibration points, and the system reports the unbounded band rather than narrowing it by an assumption. The remedy is more calibration drugs, not a tighter method.

Second, the validated sample is small. The occupancy chain is validated end to end for two drugs, the binding-corrected clearance arm on fifteen train drugs by leave-one-drug-out, and several single-drug occupancy comparisons rest on one to six observations. We state the sample size at every claim and do not extrapolate past it.

Third, the circularity between fitting and testing is acknowledged rather than concealed. Several comparisons are labelled not blind because the measured value was in the repository before the prediction ran, including the haloperidol whole-chain check and the olanzapine dose window in part. The ledger rule that forces this disclosure is the same rule that caught the withdrawn leak.

Fourth, the external baseline for the one baseline-beating claim is itself thin. The binding-corrected clearance arm now beats published methods and not only the internal train-mean floor: on the fifteen train drugs its geometric mean fold error of 1.911 beats both the standard well-stirred IVIVE without the microsomal-binding correction (2.855) and the train-mean floor (2.817), and on the five of those fifteen that carry rat in-vivo clearance it beats single-species allometry (1.974 against 3.577). But the all-fifteen comparator is an ablation of our own well-stirred model rather than a third-party implementation, and the only fully independent method, single-species allometry, is scorable on five drugs alone. We report the comparison at that sample size rather than claim a broad external validation.

The anticipated objection is that this is a narrow pharmacokinetic model with a wrapper. We accept the description and reframe it: the wrapper is the contribution, the model is the testbed, and the narrowness is deliberate because it lets every claim be audited against a single ledger row. A second objection is that retaining negative results can be a way to dress up weak performance. The reply is in the record itself: the method pre-registers its framing, and the withdrawn-leak row is evidence that the method catches real errors in its own favor rather than only cataloguing honest failures. A third objection is that bands this wide are useless. We agree they are uninformative for decision-making at 95 percent, and we report that fact ourselves as a finding about how much calibration data trustworthy mechanistic uncertainty actually requires.

A fifth limitation concerns the held-out evaluation itself. Every held-out score in Section 4 was regenerated under a pre-registration sealed before scoring, against bands and models frozen earlier and independently, with the seal verified to precede each result. But the held-out truth values are published in plaintext in the public repository, so the held-out set is no longer blind to any party that retrains on it; the evaluations here are valid because the models were frozen first, not because the answers remain secret. This is disclosed rather than hidden, and a fully blind re-test would require drugs introduced after the present freeze.

## 6. Availability and reproducibility

The model, the prediction interface, the validation ledger, and the conformal calibration are implemented in the neurocascade codebase. The validation ledger is the authoritative record of every held-out comparison and every searched-and-empty result, and every claim in Section 4 cites a specific ledger row. The pre-registration documents for the receptor-occupancy tests were committed before any result existed. Physiological and physicochemical constants are cited to verified sources with persistent identifiers, listed in the references.

Every held-out score reported here is reproducible from the public repository: the held-out truth is stored as a frozen snapshot, each held-out evaluation is driven by a pre-registration committed and sealed before the score existed, and the seal time is verified to precede the result by the project's sciguard tool. Because the frozen truth is published, a reader can regenerate every held-out number end to end; the same disclosure means the held-out set is no longer blind to a party that retrains on it, as noted in the limitations. A companion audit of every quantitative claim and its source is provided in the file NUMBERS-AUDIT.md alongside this manuscript.

## References

Austin RP, Barton P, Cockroft SL, et al. The influence of nonspecific microsomal binding on apparent intrinsic clearance, and its prediction from physicochemical properties. Drug Metab Dispos. 2002;30(12). PMID: 12433825.

Barter ZE, Bayliss MK, Beaune PH, et al. Scaling factors for the extrapolation of in vivo metabolic drug clearance from in vitro data: reaching a consensus on values of human microsomal protein and hepatocellularity per gram of liver. Curr Drug Metab. 2007;8(1). PMID: 17266522.

Bowen WD, Moses EL, Tolentino PJ, et al. Metabolites of haloperidol display preferential activity at sigma receptors compared to dopamine D-2 receptors. Eur J Pharmacol. 1990;177(3). PMID: 2155804.

Boxenbaum H. Interspecies scaling, allometry, physiological time, and the ground plan of pharmacokinetics. J Pharmacokinet Biopharm. 1982;10(2). PMID: 7120049.

Cheng YF, Paalzow LK, Bondesson U, et al. Pharmacokinetics of haloperidol in psychotic patients. Psychopharmacology (Berl). 1987;91(4). PMID: 3108922.

Davies B, Morris T. Physiological parameters in laboratory animals and humans. Pharm Res. 1993;10(7). PMID: 8378254.

de Greef R, Maloney A, Olsson-Gisleskog P, et al. Dopamine D2 occupancy as a biomarker for antipsychotics: quantifying the relationship with efficacy and extrapyramidal symptoms. AAPS J. 2011;13(1). PMID: 21184291.

Flanagan RJ, Yusufi B, Barnes TR. Comparability of whole-blood and plasma clozapine and norclozapine concentrations. Br J Clin Pharmacol. 2003;56(1). PMID: 12848787.

Fridén M, Winiwarter S, Jerndal G, et al. Structure-brain exposure relationships in rat and human using a novel data set of unbound drug concentrations in brain interstitial and cerebrospinal fluids. J Med Chem. 2009;52(20). PMID: 19764786.

Hallifax D, Houston JB. Binding of drugs to hepatic microsomes: comment and assessment of current prediction methodology with recommendation for improvement. Drug Metab Dispos. 2006;34(4). PMID: 16552024.

Hart XM, Schmitz CN, Gründer G. Molecular Imaging of Dopamine Partial Agonists in Humans: Implications for Clinical Practice. Front Psychiatry. 2022;13. PMCID: PMC9020768.

Hiemke C, Bergemann N, Clement HW, et al. Consensus Guidelines for Therapeutic Drug Monitoring in Neuropsychopharmacology: Update 2017. Pharmacopsychiatry. 2018;51(1-02). PMID: 28910830.

Ito H, Takano H, Arakawa R, et al. Effects of dopamine D2 receptor partial agonist antipsychotic aripiprazole on dopamine synthesis in human brain measured by PET with L-[beta-11C]DOPA. PLoS One. 2012;7(9). PMCID: PMC3460902.

Lako IM, van den Heuvel ER, Knegtering H, et al. Estimating dopamine D2 receptor occupancy for doses of 8 antipsychotics: a meta-analysis. J Clin Psychopharmacol. 2013;33(5). PMID: 23948784.

Lei J, G'Sell M, Rinaldo A, Tibshirani RJ, Wasserman L. Distribution-free predictive inference for regression. J Am Stat Assoc. 2018;113(523):1094-1111.

Leucht S, Crippa A, Siafis S, et al. Dose-Response Meta-Analysis of Antipsychotic Drugs for Acute Schizophrenia. Am J Psychiatry. 2020;177(4). PMID: 31838873.

Mannens G, Meuldermans W, Snoeck E, et al. Plasma protein binding of risperidone and its distribution in blood. Psychopharmacology (Berl). 1994;114(4). PMID: 7531854.

Mamo D, Kapur S, Keshavan M, et al. D2 receptor occupancy of olanzapine pamoate depot using positron emission tomography: an open-label study in patients with schizophrenia. Neuropsychopharmacology. 2008;33(2). PMID: 17443131.

Obach RS. Prediction of human clearance of twenty-nine drugs from hepatic microsomal intrinsic clearance data: an examination of in vitro half-life approach and nonspecific binding to microsomes. Drug Metab Dispos. 1999;27(11). PMID: 10534321.

Obach RS, Lombardo F, Waters NJ. Trend analysis of a database of intravenous pharmacokinetic parameters in humans for 670 drug compounds. Drug Metab Dispos. 2008;36(7). PMID: 18426954.

Oie S, Tozer TN. Effect of altered plasma protein binding on apparent volume of distribution. J Pharm Sci. 1979;68(9). PMID: 501558.

Pilla Reddy V, Kozielska M, Johnson M, et al. Population pharmacokinetic-pharmacodynamic modeling of haloperidol in patients with schizophrenia using positive and negative syndrome rating scale. J Clin Psychopharmacol. 2013;33(6). PMID: 24113674.

Potkin SG, Bera R, Gulasekaram B, et al. Plasma clozapine concentrations predict clinical response in treatment-resistant schizophrenia. J Clin Psychiatry. 1994;55 Suppl B. PMID: 7961557.

Remington G, Mamo D, Labelle A, et al. A PET study evaluating dopamine D2 receptor occupancy for long-acting injectable risperidone. Am J Psychiatry. 2006;163(3). PMID: 16513859.

Ring BJ, Chien JY, Adkison KK, et al. PhRMA CPCDC initiative on predictive models of human pharmacokinetics, part 3: comparative assessement of prediction methods of human clearance. J Pharm Sci. 2011;100(10). PMID: 21541938.

Rowland M, Benet LZ, Graham GG. Clearance concepts in pharmacokinetics. J Pharmacokinet Biopharm. 1973;1(2). PMID: 4764426.

Siafis S, Wu H, Wang D, et al. Antipsychotic dose, dopamine D2 receptor occupancy and extrapyramidal side-effects: a systematic review and dose-response meta-analysis. Mol Psychiatry. 2023;28(8). PMID: 37537284.

Słoczyńska K, Gunia-Krzyżak A, Koczurkiewicz P, et al. Metabolic stability and its role in the discovery of new chemical entities. Acta Pharm. 2019;69(3). PMID: 31259741.

Spangemacher M, Schmitz CN, Cumming P, et al. The sense and nonsense of antipsychotic combinations: a model for dopamine D2/3 receptor occupancy. Transl Psychiatry. 2025;15. PMCID: PMC12488982.

Suzuki T, Graff-Guerrero A, Uchida H, et al. Dopamine D2/3 occupancy of ziprasidone across a day: a within-subject PET study. Psychopharmacology (Berl). 2013;228(1). PMID: 23417515.

Tauscher-Wisniewski S, Kapur S, Tauscher J, et al. Quetiapine: an effective antipsychotic in first-episode schizophrenia despite only transiently high dopamine-2 receptor blockade. J Clin Psychiatry. 2002;63(11). PMID: 12444812.

Uematsu T, Matsuno H, Sato H, et al. Steady-state pharmacokinetics of haloperidol and reduced haloperidol in schizophrenic patients. J Pharm Sci. 1992;81(10). PMID: 1432610.

VanderZwaag C, McGee M, McEvoy JP, et al. Response of patients with treatment-refractory schizophrenia to clozapine within three serum level ranges. Am J Psychiatry. 1996;153(12). PMID: 8942454.

Varma MV, Obach RS, Rotter C, et al. Physicochemical space for optimum oral bioavailability: contribution of human intestinal absorption and first-pass elimination. J Med Chem. 2010;53(3). PMID: 20070106.
