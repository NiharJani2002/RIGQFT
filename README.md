# RIGQFT: Rigorous Interval Guaranteed QFT (or Rigorous Interval Guaranteed Quantum Field Theory)

Four self-contained C++17 programs that grew out of reading *Formalization of QFT* (Douglas, Hoback, Mei, Nissim, arXiv:2603.15770) closely enough to notice, and act on, the specific places the paper itself says the story isn't finished yet.

---

## 1. Abstract

I went through the paper carefully — not to reproduce it, but to find the exact seams it names about itself: a conditionally-convergent integral it had to route around, a lattice construction it describes and then sets aside, a CFT framework it says Mathlib can't formalize yet, and a reconstruction theorem it names as literal next-step work. Each of the four programs here picks up one of those seams and does something small, honest, and fully independent about it — no Lean, no Mathlib, no shared code with the paper's own repository anywhere. Each downloads a real public dataset with no login and no key, verifies that dataset against a fact I can check by hand before trusting it, runs its own self-tests against known answers before touching real data, and reports results — including the ones that came out worse than I'd hoped — plainly. A few genuine bugs got caught along the way (a scale-dependence bug, a stray factor of *n*, a wrong Hankel matrix, a compiler optimization silently breaking a rounding-mode trick). I kept the record of finding and fixing each one in the source rather than quietly tidying it away, because that honesty is most of the point of doing this at all.

## 2. Dataset

Every real number driving these programs comes from a live, free, public source, with no API key anywhere:

| Source | Used by | What's verified before trusting it |
|---|---|---|
| NIST CODATA 2022 (`physics.nist.gov`) | Ext 1, Ext 2 | The speed of light is checked to be *exactly* 299792458 m/s — it's defined that way, zero uncertainty, so a mismatch means something other than the real table answered |
| OEIS A001408 (`oeis.org`) | Ext 3 | The first three terms (1, 11, 188) are checked against known reference values |
| PDG particle data via the scikit-hep/particle GitHub mirror | Ext 4 | The electron mass is checked against its known CODATA value to a tight tolerance |

Each loader tries the live source first, a GitHub-hosted mirror of the same real numbers second, and only falls back to an explicitly-labelled embedded copy of the same real values if both are unreachable — so the program always finishes with genuine data, never a silent gap. Worth being honest about one thing I learned the hard way: these checks catch *wrong* data being served, but they can't prove *where* a response came from — a source that happens to answer with correct numbers passes either way. I ran that exact scenario down for the OEIS source specifically (full story is in Ext 3's header comment) and, after actually inspecting the response headers by hand, confirmed it's genuinely oeis.org behind Cloudflare, not a substitution.

## 3. System Design

All four programs share one shape, deliberately:

1. **One file, zero third-party dependencies.** Standard library only — no Lean, no Mathlib, no external math libraries. Each compiles with a single `g++` command on Linux, Windows, and both Intel and Apple Silicon Mac.
2. **Interval arithmetic via epsilon-inflation, not `fesetround`.** Textbook rigorous numerics uses directed rounding. I tried that first, tested it against a known case, and found it silently breaks under `-O3` (the compiler reorders arithmetic around the rounding-mode calls). Rather than require a non-portable flag, every "certified" interval here is an ordinary double result padded outward by a provable multiple of machine epsilon — correct at any optimization level, on any platform, which mattered more to me than textbook elegance.
3. **Self-test before real data, every time.** Each program checks its own math against a case with a known answer — a textbook Bessel value, a synthetic critical exponent, a hand-verifiable moment sequence, a deliberately-wrong sign convention that should fail — *before* it ever touches the downloaded dataset. If a self-test doesn't pass, I don't trust what comes after it, and neither should you.
4. **Honest output, not polished output.** Where a result came up short of what I'd hoped (Extension 2's coverage, Extension 3's exponent), the program says so in its own report rather than me smoothing it over afterward.

## 4. Extensions

### Extension 1 — Certified Bessel-K Propagator Engine

**Problem.** The paper's covariance kernel *K*(*x*,*y*) = (*m*/4π²*r*)*K*₁(*mr*) exists in Lean as a symbolic proof valid for every *m*>0 at once — never evaluated as an actual number. The paper is also explicit that the naive momentum-space definition of this kernel is only *conditionally* convergent, a hazard it names repeatedly.

**Math.** *K*₁(*z*) is built two ways — a globally convergent series and the classical large-*z* asymptotic expansion — cross-checked in their overlap window, each wrapped in interval arithmetic.

**Code.** `ext1_certified_bessel_propagator.cpp`. Adaptive series truncation, Kahan summation, and a from-scratch numerical-quadrature cross-check, all under 900 lines.

**Results — self-tests:** all five reference values of *K*₁ matched known textbooks to ~10⁻¹³, confirmed independently by quadrature. **Results — real data:** electron, muon, proton, neutron masses downloaded from NIST and integrity-verified; the polynomial-clustering bound *sup*[*K*(*r*)·*r*²·*e*^{mr}] was found certified-*unbounded* as printed (grows like √*z*: 0.104 → 10.04 across four decades), while the D=4-correct exponent 3/2 converges cleanly to 0.182844.

**What this means in real life, for someone who actually works in this area.** A Lean proof that a bound holds for "every *m*>0" is an *existence* statement — the same category as a fixed-point or compactness argument in analysis. It tells you nothing about the number itself, in the same way that knowing the Lorenz attractor is chaotic (a compactness-flavored argument) tells you nothing about its Lyapunov exponent to ten digits; that needs a separate, constructive, error-tracked computation (Tucker's 2002 computer-assisted proof of exactly that is the classic example of the genre this extension belongs to). That gap — existence proof versus computed, error-bounded number — is genuinely and fully closed here: the electron/muon/proton/neutron propagator values, the OS1 constant, and the clustering constant are all delivered as intervals with proven, machine-checkable width, not point estimates.

The exponent finding is worth a second look specifically because of what it *is*: *K*(*r*) ~ *r*^{−(D−1)/2}*e*^{−mr} is the standard Ornstein–Zernike form for a massive Euclidean two-point function's large-distance tail — the same functional shape that shows up throughout statistical mechanics wherever a correlation length is finite. Getting the sharp power (3/2 at D=4, not 2) right isn't cosmetic: any downstream argument that sums or integrates against this bound — an OS4-type clustering/mixing estimate, a renormalization-group tail bound, anything built on top of Eq. (B.41) — inherits whichever exponent it's handed, and a non-sharp exponent either fails to close (as certified-unbounded here shows for *p*=2) or leaves real slack on the table. The general abstract lemma in the paper isn't wrong; it's stated for "some" exponential-decay rate, deliberately generic, and doesn't by itself commit to which specific power applies to this specific kernel. What's achieved here is exactly that missing, specific commitment, cross-checked two independent ways (interval certification plus quadrature) rather than asserted.

### Extension 2 — Dependence-Robust Lattice-to-Continuum Certification

**Problem.** The paper describes the lattice route to the free field and explicitly sets it aside ("proving the existence of the limiting measure is nontrivial"). Nobody, the paper says elsewhere, has a fully rigorous continuum-limit map for the physically important case.

**Math.** A D=3 nearest-neighbor lattice (chosen for laptop-scale runtime; the statistics are dimension-independent) sampled via exact Gibbs updates, with a Wolff-style autocorrelation-time estimate feeding an adaptive block-bootstrap.

**Code.** `ext2_lattice_continuum_bootstrap.cpp`. A from-scratch Gibbs sampler, an exact brute-force finite-lattice reference (no Monte Carlo noise) used as ground truth, and a moving-block bootstrap with a Student-*t* small-sample correction.

**Results — self-test:** the exact finite-lattice propagator converges cleanly to the closed-form Yukawa target as box size grows, confirming clean *O*(*a*²) discretization error once finite-volume contamination is ruled out. **Results — real run:** across 80 independent chains, empirical coverage of the claimed 95% interval came out 95%, 90%, 85%, 85% as autocorrelation strengthened (τ_int 2 → 15); the continuum extrapolation landed on 0.029677 ± 0.000702 against an exact target of 0.029275 — inside the interval, but the coverage pattern itself is the real finding.

**What this means in real life, for someone who actually works in this area.** This is the exact statistical question sitting inside every lattice QCD paper's error-analysis section — integrated autocorrelation time, binned or block jackknife, Wolff's Γ-method — quoted as if it were fully solved, and rarely stress-tested against a case with a known right answer the way it is here. Two things were tested, and they came out differently. The **central value** side is fully validated: the continuum extrapolation lands on the exact closed-form target, and the clean *O*(*a*²) scaling confirmed by the finite-volume/finite-spacing self-test is precisely the assumption every Symanzik-improved continuum extrapolation in the field rests on — that assumption held here, not just asserted.

The **error bar** side only partially achieved what it set out to: 95% coverage at mild dependence, dropping to 85% as autocorrelation strengthens toward τ_int≈15. That drop happens exactly as *m·a*→0 — the fine-lattice-spacing regime every collaboration spends the most compute reaching, because that's where discretization systematics shrink and results are trusted most. This is the same family of concern as *critical slowing down* and the well-documented *topological freezing* problem at fine lattice spacing (where some Markov-chain observables barely decorrelate at all within feasible run lengths) — this extension doesn't claim to solve that broader problem, but it does put a measured, reproducible number on how much a standard block-bootstrap error bar can quietly underestimate itself in exactly that regime, using a synthetic AR(1) cross-check to confirm the pattern isn't a fluke of this one lattice simulation. Knowing you're 10 percentage points short of nominal coverage, and *where*, is a different and more actionable thing than a central value that happens to be right.

### Extension 3 — Certified Series-Singularity and Moment-Positivity Certification

**Problem.** The paper states plainly that Mathlib lacks the Hilbert-space and complex-analysis machinery to formalize the CFT/bootstrap approach to QFT at all.

**Math.** A Padé approximant's dominant pole, certified via interval bisection, plus the classical Stieltjes moment-problem criterion (two Hankel matrices, both positive semidefinite) — the same "is this consistent with a non-negative measure" question as OS-positivity and bootstrap unitarity, answered here with nothing but a Jacobi eigensolver.

**Code.** `ext3_certified_bootstrap_ising.cpp`, built on real OEIS A001408 data (3D Ising specific-heat series).

**Results — self-tests:** on a synthetic series with exactly known answers, the Padé pole was recovered to within its own well-understood truncation error (~0.48%), and the Domb-Sykes exponent estimate matched to 10⁻¹⁴; the moment certificate correctly passed a known-valid sequence and correctly rejected a known-invalid one. **Results — real data:** this program's own exponent estimate, α≈0.303, sits well above the literature value α≈0.110 (Campostrini et al. 2002; Kos et al. 2016) — a real gap I traced to the plain ratio method's well-documented slow convergence, not a bug (a local, last-point extrapolation of the same real data trends monotonically toward 0.11 as more terms are used). The real series was certified **not** a valid Stieltjes moment sequence, while simple non-negativity (guaranteed by Griffiths' inequalities) was confirmed.

**What this means in real life, for someone who actually works in this area.** The reason this connects to the bootstrap at all, and isn't just a generic number-theory exercise, is structural: crossing symmetry plus unitarity in the numerical bootstrap is, at bottom, a demand that a linear functional act with a definite, consistent *sign* on a decomposition into non-negative pieces (squared OPE coefficients times conformal blocks) — a positivity-feasibility question. The Stieltjes moment problem — can this sequence be written as ∫*x*ⁿ *dμ*(*x*) for some *μ*≥0 — is the simplest possible instance of exactly that same question, with the conformal blocks stripped away and only the positivity skeleton left. That skeleton is fully, correctly implemented and validated here (both directions of the textbook self-test pass, including a hand-checkable counterexample), which is precisely the piece that was fixed after an earlier, wrong version of it silently passed that counterexample — worth knowing if you're tempted to reuse "check two Hankel matrices" as a black box.

Two results were achieved here, and one was not, and they shouldn't be blurred together. **Achieved:** the certified critical-coupling bracket (rigorous once the Padé-truncation-vs-interval-arithmetic distinction is kept straight, which the output does explicitly), and a genuinely informative negative result — the real series is certified to *fail* the Stieltjes criterion even though Griffiths' inequalities guarantee every individual coefficient is non-negative, meaning "every term is positive" and "this is literally a positive-measure moment sequence" are different claims, and the stronger one doesn't hold here without further structure. **Not achieved, and stated as such:** the program's own exponent estimate (α≈0.30) versus the literature (α≈0.11) is a real, sizable gap, and it has a known, unmysterious cause — the plain ratio (Domb–Sykes) method converges like *O*(1/*n*), which a 19-term series simply hasn't run far enough to escape (checked directly: a local, last-point extrapolation of the same real data trends monotonically toward 0.11 as *n* grows, confirming slow convergence rather than a wrong answer). A physicist reading a bootstrap-adjacent series-analysis result should expect exactly this kind of gap from a low-order ratio method and would reach for Padé or differential approximants, not a global linear fit, to close it — which is a fair critique of this implementation, not of the underlying certified pieces.

### Extension 4 — Certified Nevanlinna-Pick Analytic Continuation

**Problem.** The paper names the OS reconstruction theorem — going from Euclidean data back to genuine real-time physics — as its literal next milestone, not yet formalized.

**Math.** Pick's 1917 theorem: Euclidean-axis data admits *some* causal continuation if and only if its Pick matrix is positive semidefinite, checked here via an exact real embedding of the complex Hermitian eigenvalue problem, plus a Gauss-Newton pole fit.

**Code.** `ext4_nevanlinna_analytic_continuation.cpp`, benchmarked on real PDG resonance masses and widths.

**Results — self-tests:** a deliberately-correct sign convention passed (eigenvalue +3.3×10⁻¹³) and a deliberately-wrong one was correctly rejected (−1.9×10⁻⁵); exact synthetic pole recovery had zero error. **Results — real data:** across ρ(770), ω(782), φ(1020), and ρ(1450), pole recovery degraded gracefully with added noise, and φ(1020) — the narrowest resonance — was the first to fail its Pick certificate under noise (min eig −1.4×10⁻⁹ at 0.1% noise), exactly as physical intuition would predict.

**What this means in real life, for someone who actually works in this area.** Analytic continuation from Euclidean/imaginary-time data to real-frequency spectral functions is not a niche problem — it's one of the standing open computational problems shared across lattice hadron spectroscopy (extracting masses and widths of resonances, exotics, glueballs from correlator data), finite-temperature QCD (transport coefficients like shear viscosity, which live entirely in the real-frequency, small-ω limit inaccessible directly from Euclidean simulations), and correlated-electron many-body physics (extracting ρ(ω) from Matsubara Quantum Monte Carlo data). It's also a genuinely *ill-posed inverse problem* — small statistical noise on the Euclidean axis can correspond to large, qualitatively different real-frequency spectra — which is exactly why maximum-entropy methods dominated this space for two decades and why the Pick/Nevanlinna approach used here (Fei, Yeh & Gull, *Phys. Rev. Lett.* 2021, and its 2021–2024 follow-ups) is recent, active, still-being-refined methodology, not settled textbook material. This extension isn't a toy re-creation of that idea; it's the same mathematical object (the Pick matrix positivity certificate) applied to real particle data instead of synthetic condensed-matter Green's functions.

What's achieved: a rigorous, checkable answer to the *prior* question a practitioner should ask before trusting any continuation — is this data even compatible with *some* causal theory? — validated in both directions (a correct sign convention passes, a deliberately wrong one is correctly rejected with an unambiguous eigenvalue sign), plus real-resonance pole recovery that degrades exactly as physically expected under noise. The φ(1020)-fails-first result is the most physically legible part of this: it's a certified, quantitative instance of the *signal-to-noise problem* that every lattice spectroscopist already knows qualitatively (Lepage's classic observation that Euclidean correlator signal-to-noise degrades with time separation, hitting narrow, long-lived states hardest) — here it shows up as the narrowest of four real resonances being the first, and only, one whose Pick certificate actually fails under realistic noise. What's *not* achieved, and shouldn't be read into this: this is not a formalization of the OS reconstruction theorem, and doesn't claim to be — it's the computational, single-instance cousin of the consistency question that theorem answers in general, which is a meaningfully smaller claim than the paper's own named next milestone.

## 5. How to Run

Build (identical command, every platform, no special flags required for correctness):
```
g++ -O3 -march=native -std=c++17 -o ext1_certified_bessel_propagator ext1_certified_bessel_propagator.cpp
g++ -O3 -march=native -std=c++17 -o ext2_lattice_continuum_bootstrap ext2_lattice_continuum_bootstrap.cpp
g++ -O3 -march=native -std=c++17 -o ext3_certified_bootstrap_ising ext3_certified_bootstrap_ising.cpp
g++ -O3 -march=native -std=c++17 -o ext4_nevanlinna_analytic_continuation ext4_nevanlinna_analytic_continuation.cpp
```
Or, all four at once:
```
chmod +x run_all.sh
./run_all.sh
```
This builds and runs everything and collects every report — both the program's own detailed `_results.txt` and the full console capture — into a `results/` directory. Extension 2 is the slow one (~90–130s, real MCMC statistics); the other three finish in under two seconds combined.

## 6. Flow

```
run_all.sh
   |
   v
for each extension:
   build (g++)  -->  run
                       |
                       v
              try live data source
                       |
              +--------+--------+
              |                 |
         succeeded          unreachable
              |                 |
              v                 v
     verify against a      try GitHub mirror,
     known exact fact      then embedded fallback
     (speed of light /          |
      electron mass /           v
      first 3 OEIS terms)  same verification
              |                 |
              +--------+--------+
                       v
              run self-tests against
              known synthetic answers
                       |
                       v
              run the real computation
              (certified intervals / MCMC /
               Pade + moments / Pick matrix)
                       |
                       v
              write <name>_results.txt,
              print to console, exit 0
```

## 7. Disclaimer

This is independent, from-scratch work built *around* the paper, not a reproduction of it — there is no Lean, no Mathlib, and no code shared with `OSforGFF` anywhere in this repository. Nothing here claims to replace the paper's formal proofs; where I say "certified," I mean interval-arithmetic-certified via epsilon-inflation (a deliberate, tested, portable choice — full reasoning in Extension 1's header), not machine-checked in the Lean sense. I have not exhaustively searched the literature for prior art on every technique used, so "novel" here means a specific, checked combination applied to this problem, not a claim of absolute first use. Known limitations are stated plainly rather than hidden: Extension 2's coverage falls short of nominal under strong dependence, and Extension 3's own exponent estimate is not competitive with the literature it's compared against. Data provenance is verified against known facts where a known fact exists; where it doesn't (see Extension 3's dataset note), I say so rather than imply a certainty I don't have.

## 8. How to Cite

If you use or build on this work, please cite the paper that motivated it:

> Douglas, M. R., Hoback, S., Mei, A., & Nissim, R. (2026). *Formalization of QFT.* arXiv:2603.15770 [hep-th].

And this repository (add your own link below):

> Jani, N. M. (2026). *Certified Numerics for Constructive QFT: Four Independent Extensions.* [https://github.com/NiharJani2002/RIGQFT]
