# Proposed Manuscript Insertions for Bearer Theory (FourD E10 evidence)

*Ready-to-paste blocks drawn from the gated FourD E10/E10b/E10c results
(FourD repo, tegmark_bridge/RESULTS.md sections 5.33-5.37, external audit
adoption of 2026-12-05). Continues the insertion queue (A-D CCA forager,
E-G Wittgenstein, H-J L5-DEV). Symbols follow the manuscript. No em-dashes.*

---

## Insertion K. Design-law correspondence, first positive cross-program evidence

*Placement: extend the design-law prediction section with the FourD
result. Wording is the audit-adopted scope: PARTIALLY CONFIRMED,
direction positive.*

> The design-law paper predicted that once structural escape is foreclosed,
> a system's continued organization should become dependent on records the
> system itself acquired about its particular constitution, and that such
> records should be non-transferable. A gated computational test (FourD
> E10c) has now produced the expected pattern in the predicted direction,
> partially confirming it. Heterogeneous bodies (fixed random half of
> components inverted) foreclose structural escape by construction. An
> adaptive component acquires a body-specific record by counterfactual
> probe. Transplanting the acquired record back into its own body restores
> organization at mean M = 0.847; substituting a record acquired from a
> different body collapses it to M = 0.047, an approximately 18-fold
> separation decided purely by record-body match. Three of three body
> instances pass the same-body restoration and wrong-body failure gates.
> The full pre-registered developmental-identity criterion is a near miss
> (7 of 9 per-body gate checks; the adaptive trajectory score falls short
> on two bodies by 0.04 to 0.06), so the correspondence is recorded as
> partially confirmed, direction positive, not confirmed.

---

## Insertion L. The identity carrier is a record-modulo-gauge class

*Placement: bearer-identity section, as a structural qualification.*

> A mechanistic finding from the same experiment qualifies what kind of
> thing the bearer record is. The learner converged not only to the
> literal body configuration c = s but also, on two of three bodies, to
> its global inversion c = -s, which organized the system equally well.
> This was not a flaw in the learner: the test substrate is centrally
> symmetric, and in four dimensions the inversion map is itself a
> rotation, so the inverted record assembles the reflected form and any
> orientation-blind measure of form (a magnitude, like a Fourier
> amplitude spectrum) cannot separate the two. On a centrally symmetric
> substrate the bearer record therefore determines the body only up to a
> global sign: the carrier is a record-modulo-gauge equivalence class.
> The distinction is instrument-relative rather than arbitrary: a
> direction-sensitive measure (the rank-3 chiral contraction, a phase
> readout) separates the gauge mates on any substrate chosen so that the
> reflected form is distinguishable. UPDATE (E11, FourD §5.41): the
> chiral-substrate test was run and the gauge SURVIVED — with a
> direction-sensitive instrument available (gamma ≈ ±0.9 cleanly
> separating the mates), the inverted record still organized the
> system just as well, because the success measure (cloud
> concentration, a magnitude) is reflection-invariant for ANY
> substrate. The correct qualification is therefore stronger:
> identity-modulo-gauge is a property of the PAYOFF functional, not of
> substrate symmetry. A bearer theory's identity claims are
> gauge-relative exactly to the extent its own success criterion is
> orientation-blind; forcing literal body knowledge requires an
> orientation-defined fitness. RESOLVED (E12, FourD §5.42): the
> orientation-defined fitness was run — with fitness = M·max(γ,0) the
> same learner now converges to the LITERAL body (accuracy
> 0.945–0.969 on 3/3 bodies; the inverted gauge mate scores zero
> fitness), while competence levels are unchanged. Literal body
> knowledge is learnable; the gauge is confirmed as a payoff property
> and its escape is demonstrated. A bearer theory should therefore
> state identity-preservation claims modulo the symmetry group of the
> substrate and the orientation-sensitivity of the measuring practice.

---

## Insertion M. Incorporation scope: enacted experience vs counterfactual probe

*Placement: methods or discussion, as an explicit scope distinction for
incorporation claims.*

> The FourD adaptation used simulator-assisted counterfactual probes: the
> system evaluated candidate record edits by rehearsing alternative
> trajectories rather than by living their outcomes. Results of this kind
> support the phrase counterfactual-probe incorporation, not enacted
> experience incorporation. For bearer-theoretic purposes the two are not
> interchangeable: enacted incorporation additionally requires that the
> unchosen alternatives foreclose (the agent cannot silently retain a
> discarded record) and that the record's payoff be scored by the agent's
> own viability rather than by an external order parameter. Reporting the
> distinction protects the incorporation concept from deflating into mere
> model fitting."

**RESOLVED (D1, FourD RESULTS §5.45, 2026-12-05):** an enacted-incorporation
instance now exists and passes both stated requirements. FourD D1 grew the
bearer record from the system's own per-agent self-perception (side reads of
its own cloud) plus eligibility traces and a consolidation threshold — no
counterfactual probes, no privileged access. Unchosen alternatives foreclose
by construction: committed record flips are permanent (gauge-mirror record
scores fitness exactly 0; frozen record holds fit 0.82–0.85 for 2000 further
steps without adaptation pressure), and the commit decision is scored by the
agent's own orientation signal, not an external order parameter. Result:
literal body knowledge, accuracy 1.00/0.98/1.00 under 15% perceptual noise,
3/3 bodies. The consolidation threshold was shown load-bearing for
permanence, not acquisition (threshold-off churn: 33,198 vs 293 record flips
post-convergence).

---

## Insertion N. Relational identity demonstrated: acquired competence individuates the bearer, and the substrate stores it in weighted-degree placement

*Placement: the identity section, as the positive counterpart to the
record-modulo-gauge row (Insertion L); cite FourD RESULTS sections 5.60
and 5.61. No em-dashes.*

> "A bearer can be individuated by what it has become able to do. In a
> developmental substrate-learner system, a competence acquired on one
> body carries measurable relational identity: the trained policy
> performs significantly better re-expressed onto the body that
> produced it than the same policy trained to the same criterion on a
> different body re-expressed onto the first, and this advantage is not
> reducible to either party alone. The counterpart question, where in
> the substrate the competence-bearing information is stored, resolves
> at the level of placement rather than configuration: freezing the
> learned policy and scrambling only the per-node weighted-degree
> placement of the developed substrate (edge identities permuted,
> adjacency and the global weight multiset held exactly) collapses the
> competence, while degree-preserving rewiring of the same substrate
> leaves it intact. Stored developmental information thus rides the
> coarse placement of weight across nodes; neither edge identity, nor
> the pooled weight values, nor the Laplacian spectrum is its carrier.
> Scope conditions to carry with the claim: five gated substrate-learner
> pairs in a single graph-native task class, pre-registered gate and
> margins; the earlier interface route (sign- and spectrum-mediated
> readout) remains bearer-inert, so relational identity here is
> task-mediated, not interface-mediated."

**EVIDENCE (FourD D10b, RESULTS section 5.60, pre-registration e4e3c7d,
scored 764e2f6):** pre-task oracle gate certifies, before any learner
training, that the developmental lesion flipped the optimal action
(advantage >= 0.08) on each admitted pair; three epsilon-greedy
learners per body; frozen evaluation. Own-body vs crossed-body
competence: 0.4203 vs 0.3089, margin 0.1114 over locked threshold 0.08,
every gated pair strictly positive; policy-distance control separates
cross-body from same-body independent-learner baselines on all pairs;
x99 replication identical.

**EVIDENCE (FourD D10c, RESULTS section 5.61, pre-registration e595d05,
scored 63de836):** zero re-development discriminator on the archived
D10b substrates and frozen policies. Degree-preserving swap: competency
survives, mean ratio 0.9827. Edge-exact weight scramble (adjacency and
weight multiset held exact, placement scrambled): mean ratio 0.1158,
collapse on 5/5 pairs. Null-rewire floor live at 0.7091. Spectral
distance mis-ranks the damage; spectra are poor summaries of
task-relevant substrate state.

*Note for the author: this is the first computational instance of the
relational-identity row in the paper's identity matrix; the D-series
interface nulls (sections 5.56-5.57) must be cited alongside so the
positive is not read as generic individuation by readout.*

---

## Insertion O — Persistence under turnover: PERSISTENCE_DEGREE-LOCKED (for section 4, identity-matrix persistence row)

**PROPOSED TEXT.** "The persistence row now has a computational instance:
when the developed substrate is driven through deep, exact
degree-preserving connectivity turnover (churn ≈ 1.1 complete
relocations of every support edge's weight, verified by weighted-degree
equality to 1e-9) while the bearer's policy stays frozen, learned
task competency survives at mean ratio 0.93; under the identical swap
mechanism and budget at the matched destroyer setting the competency
collapses to 0.31. Persistence is therefore not a property of the edge
list but of the degree-placement code — the same carrier D10c isolated
as the storage format. The bearer persists through changing substrate
conditions precisely insofar as the carrier's coarse placement is
preserved."

**EVIDENCE (FourD D11, RESULTS section 5.62, pre-registration 1ab49b8,
scored 1c0f714):** zero re-development on archived D10b artifacts
(five gated pairs, frozen policies). Arms: bearer developing at work
(0.9273), turnover-only (0.9428), matched-budget placement scramble
(0.305); reproduction gate 5/5; x99 byte-identical. Instrument limit
registered pre-scoring: exact degree-preserving swaps churn weights over
a stable support skeleton (support turnover saturates 0.02-0.17); the
persistence claim is scoped to that churn regime, not wholesale node
replacement.

*Note for the author: this closes the persistence gap identified for the
2.0 edition — D10b showed identity-at-an-instant under rewiring, D11
shows the same competency maintained through sustained turnover, and
both break together under placement destruction. Scope as before: five
pairs, one task class, functional competence only.*
