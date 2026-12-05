# Paper #3 — Full Outline

> **CORRECTION 2026-11-11 (audit).** The erasure metric in this document scored padding targets (`ignore_index=-100`, but pad = id 0; 15.4% of validation targets). On real tokens the sign flips: the grown-in arm's ΔNLL is **+0.037** for the canonical seed and **+0.052** [+0.032, +0.092] across the 15 replication seeds, DEPENDS_ON_RECORD in 15/15. The retrofit arm is +0.0006 (≤ 0.002 in every seed). **RECORD_IS_TAX, the "grown-in tax", "erasing improves performance", "permanently reshapes (1.80 ≫ 0.52)" and the G7 liability bridge are withdrawn.** Corrected reading: the grown-in record is load-bearing; the retrofit record is available but idle. Withdrawn text is struck through below, not deleted. Source: `AUDIT_NOV2026.md` §A, `audit_nov2026/l5_erasure_realtoken.json`.
## *The Memory Stratum: Storage as Formation Order*

*Alex Bone · Independent Researcher · outline drafted October 2026*
*Companion to: "Life Before Language" (paper #1), "The Assigned Residue" (paper #2)*

---

## Positioning

Paper #1 established the hierarchy and the Wall. Paper #2 prosecuted the Level-3 face. Paper #3 goes one stratum below both and makes a positive empirical claim about **L5 — the science stratum**: what a system stores is not a contents-list but a *formation history*, and the construction order of storage determines what the storage does to the bearer.

**Core claims, in order of strength:**
1. **Storage = formation order.** Two systems with identical record-access can differ entirely in what the records do, depending on whether the channel was grown in or retrofitted. (Measured: L5 construction-order run, Oct 2026.)
2. **The retrofit floor.** A finished system given a memory channel will close it. Bolted-on memory is behaviorally inert; the cost of retrofit is localization, not integration. (Measured: M2b gate 2.7e−4; cf. 2.6× localization floor; G3 unreformed layer-0 root.)
3. ~~**The grown-in tax.** Incorporated memory is load-bearing and costly: erasing the record *improves* immediate performance while destroying what the bearer became. (Measured: deltaNLL −0.264, CI [−0.300, −0.229], RECORD_IS_TAX.)~~
   **[Corrected 2026-11-11]** **Grown-in dependence.** Incorporated memory is load-bearing: erasing the record *costs* performance. (Measured on real tokens: ΔNLL +0.052 [+0.032, +0.092], 15 seeds, DEPENDS_ON_RECORD 15/15.)
4. **The revisit law.** Stored sediment does not decay — it acquires phase relative to a moving world, and can invert from asset to liability without any change to the bearer. (Measured: G7 — bearer logits bit-frozen, advantage oscillates with world period, lag-corrected phase model predicts realignment to 0.9%.)

**Venue:** arXiv cs.AI / cs.LG. The experiments carry this paper; the hierarchy is the frame, not the argument.

---

## §1 — Introduction: the file-cabinet fallacy

Current memory-augmented LM work treats storage as attachment: add slots, add retrieval, measure accuracy. The paper opens with the counter-result: retrofit memory channels, given 10 epochs of adaptation, are *driven closed* by the host model (gate → 2.7e−4). Memory is not a feature you add; it is a condition under which a system forms.

**Contribution statement:**
1. A construction-order experiment (M1/M2a/M2b/M3) that separates record *access* from record *incorporation*.
2. ~~The tax/floor pair: grown-in records tax the bearer (−0.26 nats); retrofitted records are inert (0 ± 1e−7). Same records, same access, opposite bearer consequences.~~
   **[Corrected 2026-11-11]** The dependence/idle pair: grown-in records are needed by the bearer (+0.05 nats); retrofitted records are available but idle (+0.0006). Same records, same access, opposite bearer consequences. Note the direction is the reverse of the C-series, where the grown-in *constraint* is the removable one (`AUDIT_NOV2026_PASS2.md` §4.1); the paper has to open with that constraint/resource distinction.
3. The revisit law as a measured dynamical fact (G7), not a metaphor.
4. An instrument lesson: bearer-level structure is invisible to state-matched probes (motion-lgi power-run null, 1536 pairs) and visible only to history-bearing probes.

## §2 — Related: memory in LMs, constitution in bearer theory

- Retrieval/slot memories (RAG, Memorizing Transformers, Titans-class): all retrofit architectures; none measures what retrofit costs the host.
- Our prior season: C2a tax, C2b crutch, C3 grown-in, retrofit floor (MODEL_INVENTORY 124M localization), constitutive self-vs-wrong gap.
- The mantra: *the bearer is not the thing changed* — the Wall's uniform signature, now tested at the storage stratum.

## §3 — The construction-order experiment (flagship)

Full report: `paper/l5_memory_construction_order_report.md`.
- Setup table (substrate, channel spec, four arms, deltaNLL design).
- Results table (M1/M2a/M2b/M3).
- ~~The three readings: retrofit floor, grown-in tax, permanent reshaping (M3-erased 1.80 ≫ M1 0.52).~~
- **[Corrected 2026-11-11]** Two readings: retrofit idleness, grown-in dependence. "Permanent reshaping (1.80 ≫ 0.52)" is withdrawn (padding artifact).
- Honest ledger: single seed, M3-worse-model confound, M2a triviality.

## §4 — The revisit law (G7 + G7-NW)

- Bit-frozen bearer (Δlogits = 0.0 at every probe day) vs oscillating yield.
- Drift sweep: period T = n_sites/drift; liability trough −0.23; recovery at multiples of T.
- Lag-corrected phase model with lag from an independent tracker probe: D* error 1.7 d (0.9%), 2.4 d (3.3%); full-curve R² 0.98/0.93.
- G7-NW: in non-wrapping worlds the advantage never goes negative — "decay" was phase aliasing.
- K2 record-wipe identity control: exact 0.0 across 518 cells — stored history ≠ historically altered bearer, demonstrated as trajectory identity, not statistical null.

## §5 — Instruments: state-matched vs history-bearing

- The motion-lgi power-run null: instantaneous friction (ξ-gap) is bearer-blind, tracks the live-slot token (1536 pairs, interaction −0.0003 CI [−0.0009,+0.0002], events 12.6% two-sided, direction-symmetric, Fisher p=1).
- **Completed follow-up (`l5_friction_flow_construction_order.md`, motion-lgi commit 6d6a7e2):** the same instrument ported to the L5 arms *does* see construction order — M3 vs M2b ξ-profile differs at L0 (tmd −0.615, p=5e-65) and L3 (tmd +0.741, p=4e-16), while M2b ≈ M1 everywhere. The 2×2 completes: flow instrument null on state-matched contrasts, decisive on history-bearing contrasts.
- The G3 occupancy invariant: C3/C1 = 0.534 ± 0.059 across 9 substrates — grown-in construction reorganizes basin geometry cross-substrate.
- ~~The L5 tax: the same construction order shows up in NLL-domain record cost.~~
- **[Corrected 2026-11-11]** L5 dependence: construction order shows up in NLL-domain record cost, with the grown-in arm the dependent one.
- **Synthesis:** state-matched instruments (per-token flow, snapshot behavior) are bearer-blind by construction; history-bearing instruments (record erasure, construction order) are where bearer structure lives. This section converts two nulls and one positive into a methodology claim.

## §6 — Placement in the hierarchy

L5 (science: storage, memory, formation) sits between L4 (records without a bearer — the Gabriel's Horn face) and the L3 face (assigned residue). The revisit law is the L5 face of the Wall: the record persists at machine precision and still nothing *matters to* the channel — its yield is world-phase-dependent, assigned from outside.

## §7 — Experiments to complete before submission

1. **Seeds:** M3/M2b at ≥3 seeds — **IN FLIGHT 2026-10-15**: seeds 2234/3234 training on CPU (~14–15 h), friction probe auto-runs per seed; see `l5_program_findings.md` §5 for protocol and success criteria.
2. **M3-erased-from-start control:** trains with channel present but record disabled, separating record-dependence from channel-training confound.
3. ~~**Friction-probe port to L5 checkpoints**~~ **DONE** — see `l5_friction_flow_construction_order.md`: prediction confirmed (M2b ≈ M1 retrofit floor in flow profile; M3 healed root, L0 anti-damping −1.48, L3 braking +0.96).
4. **Channel-capacity sweep** (rank 16/64/256) to map dependence vs incorporation depth.
5. **Wrong-vs-wrong control** (already specced in power-run notes) to close the mechanism question on the 12.6% events.

## §8 — What the stratum shows

The memory stratum is where "history-bearing" stops being a preference and becomes a measurement requirement. A system's records do not live in its present state; they live in the order in which its present state was formed. ~~The retrofit floor and the grown-in tax~~ **[Corrected 2026-11-11]** Retrofit idleness and grown-in dependence are the two faces of that fact, and the revisit law says the fact keeps operating — phase-shifting, inverting, never decaying — long after the formation is over.

---

*Data & artifacts:* `consciousness_research/l5_experiment/l5_results_cpu_m3/` (workspace), `consciousness_research/g7_recency/` (G3_G7_FINDINGS.md + figures), motion-lgi `probes/power_run/` (commit 5dc65ac, no remote).
