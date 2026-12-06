# Examples

Each example below runs as written, and the output shown is what it
printed with sparq-triage 0.16.0 (examples 27 and 28: 0.17.0;
Python 3.13, NumPy 2.5.3, SciPy 1.18.1). All emitter numbers are illustrative values, not
measurements. The data are simulated with a fixed random seed, so you
get the same output. With other NumPy or SciPy versions some printed
numbers can differ a little: in example 11, whose sampler follows the
fit it starts from, in the p-value of the rejected fit of example
10 (1.1e-10 with SciPy 1.10), whose optimizer stops at a different
point, in the simulated window p-value of example 26 (0.0025 with
NumPy 1.24), whose random draws differ, and in the three-level line of
example 28 (with SciPy 1.10: default deviance 348.81, g2(0) 0.689 with
2 starts at the best).

## 1. Analyze a measured histogram

```python
import os, tempfile
import numpy as np
from sparq import (EmitterSite, HBTConfig, expected_histogram,
                   save_hbt_csv, load_hbt_csv, analyze_histogram)

# Illustrative emitter: 15 ns antibunching time, 250 ns shelving time,
# 150 kcps detected, 95 % of the light from the emitter itself.
site = EmitterSite(dict(tau1=15.0, tau2=250.0, a=0.3, rate_kcps=150.0,
                        rho=0.95, blinking=False), n_emitters=1)
print(f"true g2(0) of this site: {site.g2_0:.4f}")

# A simulated 30 s measurement on a 0.5 ns grid whose zero is shifted
# by 7 ns, as a correlator with a cable delay would record it.
grid = HBTConfig(tau_max=90.25, n_bins=361)
rng = np.random.default_rng(0)
counts = rng.poisson(expected_histogram(site, 30.0, grid))

path = os.path.join(tempfile.mkdtemp(), "my_hbt.csv")
save_hbt_csv(path, grid.bin_centers + 7.0, counts)   # header: delay_ns,counts
delay, counts = load_hbt_csv(path)

# the detectors' count rates, as read from the counters (counts/s)
res = analyze_histogram(delay, counts, T_s=30.0, singles_cps=(75e3, 75e3),
                        n_bootstrap=30, seed=1)
print(f"dip found at {res['center']:.2f} ns")
print(f"g2(0) = {res['g2_0']:.3f}, 68 % interval "
      f"[{res['g2_0_low']:.3f}, {res['g2_0_high']:.3f}]")
print("below 0.5:", res["single_emitter"],
      "| whole interval below 0.5:", res["single_emitter_confident"])
print(f"fit p-value {res['fit_p_value']:.2f}; limits that matter: "
      f"{res['bound_matters']}")
```

```
true g2(0) of this site: 0.0975
dip found at 6.90 ns
g2(0) = 0.096, 68 % interval [0.075, 0.114]
below 0.5: True | whole interval below 0.5: True
fit p-value 0.69; limits that matter: False
```

`analyze_histogram` finds the dip, re-bins the data onto the 1 ns
analysis grid centered on it, and fits the emitter model with the
instrument response included. `singles_cps` are the two detectors'
count rates as the counters show them. They fix the flat level
(the height the histogram would have if the clicks were unrelated),
and without them the fit is much less certain (see below). The
interval comes from a **bootstrap**: the counts are redrawn at random
(Poisson) `n_bootstrap` times and the whole analysis is repeated on
each copy. A real analysis should use more redraws than the 30 used
here to keep the example fast (the default is 200).
`single_emitter_confident` is True when the whole interval lies on one
side of 0.5. The **fit p-value** says whether the model describes the
data (a value near 0 means it does not; see example 10; this one is
approximate and errs on the large side), and
**limits that matter** says whether the answer depends on where the
fit's search ranges end (example 9). Your own file needs the header
`delay_ns,counts` and one row per bin. For a pulsed-laser measurement
(a comb of peaks), use `analyze_pulsed` instead (example 17).

Why the singles rates matter. With the flat level left to the fit, a
stronger, slower shoulder can trade against a lower flat level, and a
histogram of ±60 ns cannot tell the two apart. Over 15 simulated runs
of this site (in the tests), the histogram-only fit missed the true
g2(0) by up to 0.16 (and a pair's by up to 0.24); with the singles
rates every run was within 0.06, with an rms error below 0.03. Most of
the large histogram-only misses are flagged by a warning (the fit then
sits on one of its search limits, and moving the limit moves g2(0)),
but not all of them are, so pass the singles rates whenever you have
them.

## 2. The probability that a site is a single emitter

```python
import numpy as np
from sparq import EmitterSite, HBTConfig, expected_histogram, bayesian_g2

params = dict(tau1=15.0, tau2=250.0, a=0.3, rate_kcps=150.0, rho=0.95,
              blinking=False)                       # illustrative values
cfg = HBTConfig()                                   # 121 bins of 1 ns
rng = np.random.default_rng(2)
for n in (1, 2):                                    # one emitter, then two
    site = EmitterSite(dict(params), n_emitters=n)
    hist = rng.poisson(expected_histogram(site, 30.0, cfg)).astype(float)
    post = bayesian_g2(hist, cfg)       # zero-delay bin against the far bins
    lo, hi = post.credible_interval(0.95)
    print(f"{n} emitter(s): true g2(0) {site.g2_0:.3f}; window g2 in "
          f"[{lo:.3f}, {hi:.3f}] (95 %); P[g2 < 0.5] = {post.prob_below(0.5):.4f}")
```

```
1 emitter(s): true g2(0) 0.098; window g2 in [0.084, 0.185] (95 %); P[g2 < 0.5] = 1.0000
2 emitter(s): true g2(0) 0.549; window g2 in [0.442, 0.657] (95 %); P[g2 < 0.5] = 0.2149
```

`bayesian_g2` compares the counts in the zero-delay bin with the
counts in the far bins (|delay| of at least 0.65 of the window edge).
For Poisson counts this comparison has an exact closed-form answer
(a scaled beta-prime distribution), so the interval and the
probability need no simulation and no fitting. What it estimates is
the *raw* g2 averaged over the central bin, with no model of the dip
shape. When the dip is wider than the bin, as here, the bin also
covers the walls of the dip, so the value is an upper bound on the
true g2(0): a cautious number. Example 11 gives the probability for
g2(0) itself.

## 3. A model-based interval, and why the singles rate helps

```python
import warnings
import numpy as np
from sparq import EmitterSite, HBTConfig, expected_histogram, profile_likelihood_ci

site = EmitterSite(dict(tau1=15.0, tau2=250.0, a=0.3, rate_kcps=150.0,
                        rho=0.95, blinking=False), n_emitters=1)
cfg = HBTConfig()
hist = np.random.default_rng(0).poisson(
    expected_histogram(site, 60.0, cfg)).astype(float)

with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)   # see the text below
    free = profile_likelihood_ci(hist, 60.0, 150e3, cfg)
    pinned = profile_likelihood_ci(hist, 60.0, 150e3, cfg, c0_prior=(1.0, 0.01))
    wider = profile_likelihood_ci(hist, 60.0, 150e3, cfg, c0_prior=(1.0, 0.01),
                                  t2_bounds=(50.0, 8000.0))
print(f"true g2(0): {site.g2_0:.4f}")
print(f"flat level free:        [{free['lo']:.3f}, {free['hi']:.3f}]")
print(f"flat level pinned (1%): [{pinned['lo']:.3f}, {pinned['hi']:.3f}]")
print(f"on a search limit: free {free['at_bound']}, pinned {pinned['at_bound']}")
print(f"pinned, tau2 up to 8000 ns: [{wider['lo']:.3f}, {wider['hi']:.3f}]")
```

```
true g2(0): 0.0975
flat level free:        [0.064, 0.295]
flat level pinned (1%): [0.078, 0.124]
on a search limit: free [], pinned ['tau2_high']
pinned, tau2 up to 8000 ns: [0.077, 0.123]
```

`profile_likelihood_ci` gives a 95 % interval for g2(0) itself, using
the full emitter model and the exact Poisson likelihood. With the
flat level left free, the interval is wide for the reason given under
example 1. Pass the singles rate as `r_hat` (here 150e3 counts per
second, both detectors) and its relative uncertainty as
`c0_prior=(1.0, sd)`, and the interval narrows. With the flat level
pinned, the best fit puts the shelving time at the upper end of its
search range (800 ns), and the function warns about it (silenced here).
Searching up to 8000 ns moves the interval by 0.001, so here the limit
does not matter; when the interval does move, report the wider one.
Version 0.12.0 corrects this function: up to 0.11.0 it printed
[0.067, 0.182] and [0.084, 0.126] for these data (see
[Corrections](checks.md#corrections-in-earlier-versions)).

## 4. Plan the measurement before running it

```python
from sparq import site_from_numbers, required_acquisition_time

site = site_from_numbers(tau1_ns=12.0, tau2_ns=200.0, a=0.3,
                         rate_kcps=120.0, rho=0.97)        # illustrative
T, report = required_acquisition_time(site, confidence=0.95)
print(f"typical-data time: {T:.2f} s")
print(f"P[g2 < 0.5] at that time: {report['prob_below']:.4f}")
print(f"window g2 the data settle on: {report['g2_window']:.3f}")

crowded = site_from_numbers(tau1_ns=12.0, tau2_ns=200.0, a=0.3,
                            rate_kcps=120.0, rho=0.97, n_emitters=4)
try:
    required_acquisition_time(crowded)
except ValueError as err:
    print("refused:", err)
```

```
typical-data time: 1.42 s
P[g2 < 0.5] at that time: 0.9500
window g2 the data settle on: 0.087
refused: the site's window-averaged g2 is 0.739 >= the threshold 0.5: the window ratio does not change with acquisition time, so no run length certifies this site below the threshold
```

The planner applies the Bayesian verdict of example 2 to the
*average* histogram the site would give, and searches for the
shortest time at which it reaches the confidence. Real runs scatter
around that average: only 59 % of runs of that length certify this
site (example 12 shows how to plan for a chosen share of runs). The
refusal is exact, not a timeout: both the zero-delay counts and the
far counts grow in proportion to the measuring time, so their ratio
never changes, and a site whose ratio is not below the threshold can
never be certified.

## 5. Stop as soon as the data suffice

```python
import numpy as np
from sparq import EmitterSite, HBTConfig, expected_histogram, SPRTCertifier

params = dict(tau1=15.0, tau2=250.0, a=0.3, rate_kcps=150.0, rho=0.95,
              blinking=False)                       # illustrative values
one = EmitterSite(dict(params), n_emitters=1)       # "accept" hypothesis
two = EmitterSite(dict(params), n_emitters=2)       # "reject" hypothesis
cfg = HBTConfig()

cert = SPRTCertifier(one, two, cfg, alpha=0.05, beta=0.05)
t_acc, t_rej = cert.expected_times()
print(f"Wald's expected time to decide: {t_acc:.2f} s (one emitter), "
      f"{t_rej:.2f} s (two)")

rng = np.random.default_rng(1)
step = 0.05                                         # 50 ms per increment
mu = expected_histogram(one, step, cfg)             # the truth: one emitter
while cert.decision == "continue":
    cert.update(rng.poisson(mu), step)
print(f"decision: {cert.decision} after {cert.T_total:.2f} s")
```

```
Wald's expected time to decide: 0.22 s (one emitter), 0.17 s (two)
decision: accept after 0.30 s
```

"Wald's expected time" is the standard approximate formula for the
average time such a test needs (it ignores the small overshoot past
the stopping limit, so real runs take a little longer).
`SPRTCertifier` compares two fully specified possibilities (here: the
same emitter alone, or as a pair) and adds up the evidence from each
new piece of data. It stops when the evidence passes limits set by the
error rates you choose (`alpha`: wrongly accepting a pair, `beta`:
wrongly rejecting a single emitter). The emitter parameters in the two
possibilities must come from somewhere, usually a calibration fit, so
these error rates hold only approximately; the tests measure them on
simulated runs. Example 13 shows a test whose error bounds need no
emitter model at all.

## 6. Background and dead-time corrections

```python
from sparq import background_corrected_g2, signal_fraction, deadtime_corrected_rate

rho = signal_fraction(signal_rate=90e3, background_rate=10e3)
out = background_corrected_g2(0.28, rho, ci=(0.22, 0.34))   # illustrative
print(f"signal fraction {rho:.2f}")
print(f"background-corrected g2(0) = {out['g2_corrected']:.4f}, "
      f"interval ({out['ci'][0]:.4f}, {out['ci'][1]:.4f})")

print(f"true rate behind 1 Mcps measured with 45 ns dead time: "
      f"{deadtime_corrected_rate(1e6, 45.0):.0f} cps")
try:
    deadtime_corrected_rate(25e6, 45.0)
except ValueError as err:
    print("refused:", err)
```

```
signal fraction 0.90
background-corrected g2(0) = 0.1111, interval (0.0370, 0.1852)
true rate behind 1 Mcps measured with 45 ns dead time: 1047120 cps
refused: measured rate 2.5e+07 cps is at or above the saturation rate 1/tau_d = 2.22e+07 cps of the non-paralyzable model; the correction has no solution there
```

The background correction undoes `g2_meas = 1 + rho^2 (g2_true - 1)`
(Brouri, Beveratos, Poizat and Grangier, Opt. Lett. 25, 1294 (2000)),
the same relation the package's simulator uses. A corrected value
below 0 is reported as 0, and the uncorrected result is kept in
`g2_uncorrected_inverse`. The dead-time correction undoes
`r_meas = r / (1 + r tau_d)` for a detector that is blind for `tau_d`
after each click; a measured rate at or above `1/tau_d` has no
solution and is refused. That formula is exact for unrelated
(Poisson) clicks; for antibunched or bunched light the loss is
slightly different (`deadtime_throughput`, example 16). Example 20
shows how to measure rho with an interval and carry it into the
corrected value.

## 7. From raw time tags to g2

```python
import numpy as np
from sparq import (EmitterSite, HBTConfig, simulate_photon_stream, g2_measured,
                   correlate, correlate_start_stop, normalize_g2)

site = EmitterSite(dict(tau1=15.0, tau2=250.0, a=0.3, rate_kcps=150.0,
                        rho=0.95, blinking=False), n_emitters=1)
cfg = HBTConfig()
rng = np.random.default_rng(2)
t_a, t_b = simulate_photon_stream(site, 5.0, rng)   # 5 s of photon tags (ns)

hist = correlate(t_a, t_b, cfg)                     # every pair counts
out = normalize_g2(hist, len(t_a), len(t_b), 5.0, cfg)
c = cfg.n_bins // 2                                 # the zero-delay bin
print(f"{len(t_a)} + {len(t_b)} tags, {out['accidentals_per_bin']:.1f} "
      "accidental coincidences per bin")
print(f"g2 at zero delay: {out['g2'][c]:.2f} +- {out['sigma'][c]:.2f}")
print(f"g2 far out (mean of 30 edge bins): "
      f"{np.r_[out['g2'][:15], out['g2'][-15:]].mean():.3f}")
edges = np.r_[cfg.bin_centers[:15], cfg.bin_centers[-15:]]
print(f"model g2 at the same delays: "
      f"{g2_measured(edges, 15.0, 250.0, 0.3, 1, 0.95).mean():.3f}")
ss = correlate_start_stop(t_a, t_b, cfg)            # first stop per start only
print(f"pairs: all-pairs {hist.sum():.0f}, start-stop {ss.sum():.0f}")
```

```
374955 + 373926 tags, 28.0 accidental coincidences per bin
g2 at zero delay: 0.04 +- 0.04
g2 far out (mean of 30 edge bins): 1.235
model g2 at the same delays: 1.183
pairs: all-pairs 3276, start-stop 3268
```

`normalize_g2` divides the coincidences by the level two unrelated
detectors would give, `N1 N2 w / T` per bin (N1, N2 the click counts,
w the bin width, T the measuring time), and gives Poisson one-sigma
error bars. The zero-delay bin expects only about 3 counts here, so it
scatters a lot from run to run. The far bins sit above 1 because of
this emitter's shelving shoulder, as the model line shows; they are
not an error. `correlate` counts every pair of clicks (as a software
correlator does). `correlate_start_stop` copies an older kind of
timing card that records only the first stop in each start's window;
at high rates it loses pairs, so fit the `correlate` histogram. Tag
files can be read with `load_timetags_csv` (two columns: channel,
time in ns) or, for PicoQuant hardware, `load_ptu_timetags`
(example 15).

## 8. Heralded pair sources: the low-efficiency formulas

```python
from sparq import heralded_g2_limit, car_for_purity

for car in (10.0, 100.0):
    print(f"CAR {car:5.0f}: g2_h(0) {heralded_g2_limit(car):.4f} "
          f"(laser-pumped), {heralded_g2_limit(car, 'thermal'):.4f} (thermal)")
print(f"CAR for g2_h(0) = 0.01: {car_for_purity(0.01):.1f} (laser-pumped), "
      f"{car_for_purity(0.01, 'thermal'):.1f} (thermal)")
```

```
CAR    10: g2_h(0) 0.1900 (laser-pumped), 0.3800 (thermal)
CAR   100: g2_h(0) 0.0199 (laser-pumped), 0.0398 (thermal)
CAR for g2_h(0) = 0.01: 199.5 (laser-pumped), 399.5 (thermal)
```

When every detector sees only a small share of the photons, a pair
source whose pair number follows K independent thermal modes gives

    CAR = 1 + 1/K + 1/mu,      g2_h(0) = (1 + 1/K)(2 CAR - 1)/CAR^2,

with CAR the raw ratio C/A of coincidences to accidentals and mu the
mean number of pairs per window. "Laser-pumped" is the many-mode
(Poissonian) case K -> infinity, `(2 CAR - 1)/CAR^2` (H. Wang et al.,
arXiv:2404.03236); "thermal" is K = 1, `(4 CAR - 2)/CAR^2`, possible
only for CAR >= 2. `car_for_purity` inverts them, and `modes=K` covers
the cases in between. These are not lower limits: with an efficient
herald detector the true g2_h(0) is lower, and dark counts can make it
higher (example 14 computes it for your detectors).

## 9. When the answer depends on where the search stops

```python
import warnings
import numpy as np
from sparq import EmitterSite, HBTConfig, expected_histogram, analyze_histogram

# A fast emitter (quantum-dot-like, illustrative): 0.15 ns antibunching
# time, 5 ns shelving time -- far below the default search ranges.
site = EmitterSite(dict(tau1=0.15, tau2=5.0, a=0.4, rho=0.97,
                        rate_kcps=400.0, blinking=False), n_emitters=1)
cfg = HBTConfig(tau_max=10.0125, n_bins=801, sigma_irf=0.005)  # 25 ps bins
counts = np.random.default_rng(0).poisson(expected_histogram(site, 300.0, cfg))

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    res = analyze_histogram(cfg.bin_centers, counts, T_s=300.0, cfg=cfg,
                            n_bootstrap=0)
print(f"default ranges: g2(0) = {res['g2_0']:.3f}, on a limit: {res['at_bound']}")
print("warning issued:", len(caught) == 1)

res = analyze_histogram(cfg.bin_centers, counts, T_s=300.0, cfg=cfg,
                        n_bootstrap=0, t1_bounds="auto", t2_bounds="auto")
print(f"'auto' ranges:  g2(0) = {res['g2_0']:.3f} (true {site.g2_0:.4f}), "
      f"tau1 {res['fit']['tau1']:.3f} ns within {res['t1_bounds']}")
```

```
default ranges: g2(0) = 0.562, on a limit: ['tau1_low', 'tau2_low', 'a_high']
warning issued: True
'auto' ranges:  g2(0) = 0.045 (true 0.0591), tau1 0.142 ns within (0.03, 80.0)
```

The fit searches `tau1` and `tau2` within ranges (by default 0.3 to
80 ns and 50 to 800 ns, NV-center scales). This emitter is far
faster, so the default fit ends on the edges of those ranges, reports
which ones (`at_bound`), refits with them ten times wider, and, because
that changes g2(0), warns. With `"auto"` the ranges are widened until
the fit no longer sits on an edge (at most eight tenfold steps, within
1e-3 ns to 10 times the window for `tau1` and 100 times for `tau2`).
Your own ranges, set from what you know about the emitter, work too.

## 10. A dip of another shape

```python
import numpy as np
from sparq import HBTConfig, g2_model, fit_model

# A resonantly driven emitter (illustrative): Rabi frequency 3/ns,
# decay rate 1.4/ns, dephasing 0.1/ns. Its dip rings instead of
# rising smoothly, which the three-level formula cannot describe.
cfg = HBTConfig(tau_max=10.05, n_bins=201, sigma_irf=0.05)   # 0.1 ns bins
truth = dict(omega=3.0, gamma=1.4, gamma_deph=0.1, delta=0.0)
nodes, weights = cfg.bin_nodes()                  # bin-averaged model
T, rate = 120.0, 2e5                              # s, counts/s (both detectors)
flat = (rate / 2) ** 2 * cfg.bin_width * 1e-9 * T
mean = flat * (g2_model(nodes, "coherent", truth, cfg.sigma_irf, rho2=0.9)
               @ weights)                         # true g2(0) = 1 - 0.9
counts = np.random.default_rng(0).poisson(mean)

for model, fixed in (("three_level", None), ("coherent", dict(delta=0.0))):
    fit = fit_model(counts, T, rate, cfg, model, fixed=fixed,
                    c0_prior=(1.0, 0.01))
    print(f"{model:12s} g2(0) = {fit['g2_0']:.3f}, p-value {fit['p_value']:.1e}")

fit = fit_model(counts, T, rate, cfg, "coherent", fixed=dict(delta=0.0),
                c0_prior=(1.0, 0.01), level=0.95)
print(f"coherent     95 % interval for g2(0): "
      f"[{fit['g2_0_lo']:.3f}, {fit['g2_0_hi']:.3f}]")
```

```
three_level  g2(0) = 0.000, p-value 2.2e-10
coherent     g2(0) = 0.110, p-value 4.0e-01
coherent     95 % interval for g2(0): [0.075, 0.148]
```

`fit_model` fits a dip model by the exact Poisson likelihood and
reports a goodness-of-fit **p-value**: the chance that data from the
fitted model would fit at least this badly. Here the three-level
formula is rejected (p about 1e-10) and reads g2(0) as 0, while the
model of a coherently driven emitter fits, and its 95 % interval holds
the true g2(0) of 0.1. With `level`, `fit_model` gives that interval
for any of its models (new in 0.15.0): a profile-likelihood interval,
as in example 3, with every other parameter of the model fitted again
at each value of g2(0). An interval from a model that the p-value
rejects means little. The models are the three-level formula, a
`"multi_exponential"` form with several shoulders (several dark
states), and `"coherent"`, a two-level emitter driven by a laser on or
near resonance, computed from its exact master equation. `g2_model`
evaluates any of them, with the jitter blur and background. The
p-value assumes Poisson counts: fit your native bins, or bins merged
whole (`rebin_real(..., method="whole")`) at a whole multiple.

## 11. The probability for g2(0) itself

```python
import numpy as np
from sparq import EmitterSite, HBTConfig, expected_histogram, bayesian_g2_model

site = EmitterSite(dict(tau1=15.0, tau2=250.0, a=0.3, rate_kcps=150.0,
                        rho=0.95, blinking=False), n_emitters=1)
cfg = HBTConfig()
hist = np.random.default_rng(0).poisson(expected_histogram(site, 30.0, cfg))

post = bayesian_g2_model(hist, 30.0, 150e3, cfg, c0_prior=(1.0, 0.01), seed=0)
lo, hi = post.credible_interval(0.95)
print(f"true g2(0) {site.g2_0:.4f}; posterior median {post.median():.3f}, "
      f"95 % interval [{lo:.3f}, {hi:.3f}]")
print(f"P[g2(0) < 0.5] = {post.prob_below(0.5):.3f}; "
      f"R-hat {post.rhat:.3f}, effective samples {post.ess:.0f}")
```

```
true g2(0) 0.0975; posterior median 0.101, 95 % interval [0.069, 0.135]
P[g2(0) < 0.5] = 1.000; R-hat 1.017, effective samples 707
```

`bayesian_g2_model` gives the posterior of the model's g2(0) (without
detector jitter), where `bayesian_g2` (example 2) only bounds it from
above. It has no closed form, so it is sampled (an ensemble sampler);
R-hat near 1 and a few hundred effective samples or more mean the
sampling has settled. The priors are stated in `help(sparq.posterior)`:
g2(0) uniform on [0, 1], the lifetimes uniform in their logarithm
within the search ranges, the shoulder amplitude uniform up to 3, and
the flat-level scale from `c0_prior` (integrated out exactly). Without
`c0_prior` the interval is much wider, for the reason given under
example 1.

## 12. Plan for a chosen share of runs

```python
from sparq import (site_from_numbers, required_acquisition_time,
                   certification_probability, assured_acquisition_time)

site = site_from_numbers(tau1_ns=12.0, tau2_ns=200.0, a=0.3,
                         rate_kcps=120.0, rho=0.97)        # as in example 4
T_typ, _ = required_acquisition_time(site, confidence=0.95)
print(f"typical-data time {T_typ:.2f} s: a run that long certifies with "
      f"probability {certification_probability(site, T_typ):.2f}")
T, p, p_min = assured_acquisition_time(site, assurance=0.9, confidence=0.95)
print(f"time for 90 % of runs to certify: {T:.2f} s (probability {p:.3f}, "
      f"lowest after that {p_min:.3f})")
```

```
typical-data time 1.42 s: a run that long certifies with probability 0.59
time for 90 % of runs to certify: 3.16 s (probability 0.900, lowest after that 0.900)
```

`certification_probability` is the exact probability, over the
Poisson scatter of real runs, that a run of a given length certifies
the site (the verdict of example 2 reaching the confidence). It sums
over the two counts that verdict uses, with no simulation.
`assured_acquisition_time` finds the time after which that
probability stays at or above the assurance you ask for. The
probability rises with time in small steps (counts are whole numbers),
so it is scanned in 0.2 % steps to find where it stays up.

## 13. A sequential test that needs no emitter model

```python
import numpy as np
from sparq import EmitterSite, HBTConfig, expected_histogram, WindowSPRT

cfg = HBTConfig()
test = WindowSPRT(g_accept=0.25, g_reject=0.5, cfg=cfg, alpha=0.05, beta=0.05)
print("error bounds (wrong accept, wrong reject): "
      "%.4f, %.4f" % test.error_bounds)

site = EmitterSite(dict(tau1=15.0, tau2=250.0, a=0.3, rate_kcps=150.0,
                        rho=0.95, blinking=False), n_emitters=1)
rng = np.random.default_rng(1)
steps = 0
while test.decision == "continue":
    brightness = rng.uniform(0.5, 1.5)            # the rate may wander
    test.update(rng.poisson(brightness * expected_histogram(site, 0.05, cfg)))
    steps += 1
print(f"decision: {test.decision} after {steps} increments "
      f"({test.k0:.0f} central and {test.kr:.0f} reference counts)")
```

```
error bounds (wrong accept, wrong reject): 0.0526, 0.0526
decision: accept after 61 increments (3 central and 853 reference counts)
```

`WindowSPRT` uses only the counts in the zero-delay window and in the
far reference window. Given how many counts fell in the two windows
together, the share in the zero-delay window depends only on the
window-averaged g2, not on the count rate or on anything about the
emitter. So its error bounds hold for any rate (even one that changes
between increments, as here) and for every g2 in each range: at most
0.0526 for wrongly accepting any site with window g2 of 0.5 or more,
and the same for wrongly rejecting any site at 0.25 or less (Wald's
inequalities, alpha/(1 - beta) and beta/(1 - alpha)). Between 0.25
and 0.5 either answer can come out. It tests the window-averaged g2 of
example 2, an upper bound on g2(0).

## 14. Heralded sources with real detectors

```python
import numpy as np
from sparq import heralded_source, heralded_from_car, heralded_g2_limit

# Illustrative laser-pumped source: 0.05 pairs per window, 5 % signal
# and 95 % idler (herald) detection efficiency, no dark counts.
src = heralded_source(mu=0.05, modes=np.inf, eta_s=0.05, eta_i=0.95)
print(f"CAR {src['car']:.2f}: exact g2_h(0) {src['g2_h']:.4f}, "
      f"low-efficiency formula {heralded_g2_limit(src['car']):.4f}")

# back from a measured CAR, with the measured efficiencies and dark counts
for s in heralded_from_car(20.0, np.inf, eta_s=0.05, eta_i=0.05,
                           dark_s=1e-4, dark_i=1e-4):
    print(f"CAR 20 with dark counts: mu {s['mu']:.2e}, g2_h(0) "
          f"{s['g2_h']:.4f}, herald probability per window {s['p_herald']:.1e}")
```

```
CAR 20.53: exact g2_h(0) 0.0510, low-efficiency formula 0.0951
CAR 20 with dark counts: mu 8.24e-05, g2_h(0) 0.1782, herald probability per window 1.0e-04
CAR 20 with dark counts: mu 4.84e-02, g2_h(0) 0.0987, herald probability per window 2.5e-03
```

`heralded_source` computes the CAR and g2_h(0) exactly for
click/no-click detectors with given efficiencies and dark-count
probabilities per window. With an efficient herald detector a window
with two pairs heralds only once, so g2_h(0) is about half the
low-efficiency formula at the same CAR. `heralded_from_car` goes back
from a measured CAR. With dark counts the same CAR can come from two
pair rates (at very low rates the accidentals are mostly dark counts);
the measured herald probability per window says which one applies.

## 15. PicoQuant PTU files

```python
import os, tempfile
import numpy as np
from sparq import (EmitterSite, HBTConfig, simulate_photon_stream, correlate,
                   save_ptu_t2, read_ptu, load_ptu_timetags)

site = EmitterSite(dict(tau1=15.0, tau2=250.0, a=0.3, rate_kcps=150.0,
                        rho=0.95, blinking=False), n_emitters=1)
t_a, t_b = simulate_photon_stream(site, 1.0, np.random.default_rng(3))

# write the tags as a HydraHarp V2 T2 file (inputs 1 and 2), 1 ps ticks
ch = np.r_[np.ones(t_a.size, int), np.full(t_b.size, 2)]
t = np.r_[t_a, t_b]
order = np.argsort(t, kind="stable")
path = os.path.join(tempfile.mkdtemp(), "hbt.ptu")
save_ptu_t2(path, ch[order], t[order], 1e-12, "HydraHarp2T2")

info = read_ptu(path)
print(info["record_type"], info["mode"], f"{info['channel'].size} events,",
      f"resolution {info['global_resolution_s'] * 1e12:.0f} ps")
a, b = load_ptu_timetags(path, channel_a=1, channel_b=2)
same = np.array_equal(correlate(a, b, HBTConfig()), correlate(t_a, t_b, HBTConfig()))
print("histogram from the file equals the original:", same)
```

```
HydraHarp2T2 T2 150002 events, resolution 1 ps
histogram from the file equals the original: True
```

`read_ptu` reads PicoQuant's PTU time-tag files in all twelve record
formats of PicoQuant's file documentation (PicoHarp 300, HydraHarp,
TimeHarp 260, MultiHarp and PicoHarp 330, in T2 and T3 mode), and
`load_ptu_timetags` gives two sorted channels ready for `correlate`.
Channels are numbered as PicoQuant's own demo reader prints them: in
HydraHarp-type T2 files the sync input is 0 and input k is k + 1.
`save_ptu_t2` writes T2 files (used here and in the tests). No file
recorded on real hardware was available for testing; see
[How the results are checked](checks.md).

## 16. Blinking and dead time in the fast simulator

```python
import numpy as np
from sparq import EmitterSite, HBTConfig, expected_histogram, site_g2

# Illustrative blinking emitter: on for 0.3 us, off for 0.15 us on average
blinky = EmitterSite(dict(tau1=8.0, tau2=100.0, a=1.5, rate_kcps=600.0,
                          rho=0.9, blinking=True, t_on_ms=3e-4,
                          t_off_ms=1.5e-4), n_emitters=1)
print(f"g2 at 0, 10, 60 ns: " + ", ".join(
    f"{g:.3f}" for g in site_g2(blinky, np.array([0.0, 10.0, 60.0]))))

steady = EmitterSite(dict(tau1=8.0, tau2=100.0, a=1.5, rate_kcps=600.0,
                          rho=0.9, blinking=False), n_emitters=1)
cfg = HBTConfig()
far = expected_histogram(steady, 10.0, cfg)[0]
far_dt = expected_histogram(steady, 10.0, cfg, dead_time_ns=45.0)[0]
print(f"45 ns dead time lowers the flat level by {100 * (1 - far_dt / far):.2f} %")
```

```
g2 at 0, 10, 60 ns: 0.265, 2.016, 1.971
45 ns dead time lowers the flat level by 4.23 %
```

A blinking emitter is switched on and off at random; the switching
adds bunching around the dip (g2 of 2.0 at 10 ns here) but cannot
fill the dip itself (0.265 at zero delay, the value this signal share
gives without blinking). The fast simulator now computes this exactly
for exponentially distributed on and off times, the same process the
photon-by-photon simulator draws. `dead_time_ns` lowers each
detector's counted rate, and so the flat level, as a detector that is
blind for 45 ns after each click would.

## 17. Pulsed laser: fit the whole comb

```python
import numpy as np
from sparq import HBTConfig, expected_hist_pulsed, analyze_pulsed

# Illustrative pulsed measurement: 80 MHz laser (12.5 ns period),
# 2 ns emitter lifetime, true g2(0) = 0.12, 10 s at 200 kcps,
# 0.25 ns bins over +-60.5 ns (a comb of ten peaks).
cfg = HBTConfig(tau_max=60.5, n_bins=484)
mean = expected_hist_pulsed(cfg, 10.0, 2e5, g2_0=0.12, tau_e=2.0,
                            sigma_pair=0.5, center_off=1.7)
counts = np.random.default_rng(0).poisson(mean)

old = analyze_pulsed(cfg.bin_centers, counts, method="area", n_bootstrap=0)
new = analyze_pulsed(cfg.bin_centers, counts, ci=0.95)
print(f"peak areas (0.10.0 default): g2(0) = {old['g2_0']:.3f}")
print(f"comb fit (new default):      g2(0) = {new['g2_0']:.3f}, 95 % interval "
      f"[{new['g2_0_low']:.3f}, {new['g2_0_high']:.3f}]")
print(f"fitted lifetime {new['fit']['tau_e']:.2f} ns, jitter "
      f"{new['fit']['sigma_pair']:.2f} ns, fit p-value {new['fit_p_value']:.2f}")
```

```
peak areas (0.10.0 default): g2(0) = 0.000
comb fit (new default):      g2(0) = 0.115, 95 % interval [0.091, 0.138]
fitted lifetime 1.97 ns, jitter 0.52 ns, fit p-value 0.34
```

The usual pulsed analysis adds up the counts around each peak and
subtracts a background level measured between the peaks. Here the
peaks are wide enough (2 ns lifetime, 12.5 ns apart) that their tails
fill the space between them, so that "background" is mostly peak tails,
and subtracting it removes the whole zero-delay peak: the answer 0 is
wrong. `analyze_pulsed` now fits the whole comb instead
(`fit_pulsed`): every peak has the same shape (a two-sided
exponential decay blurred by the detectors' jitter), the zero-delay
peak has g2(0) times the area of the others, and a flat background may
lie under all of them. The share of each peak that falls in each bin is
computed exactly, so overlapping peaks are handled, and the counts are
fitted by their Poisson likelihood. The interval is a profile
likelihood interval (as in example 3). `method="area"` still gives the
old peak-area answer. If the emitter blinks, the peaks next to zero
delay are higher than those far away; `envelope=True` fits that, and
then needs the detectors' count rates (`T_s`, `singles_cps`) to know
the height of the far peaks, unless the record reaches them.

## 18. Afterpulsing in the fast simulator

```python
from sparq import EmitterSite, HBTConfig, expected_histogram, deadtime_throughput

site = EmitterSite(dict(tau1=15.0, tau2=250.0, a=0.3, rate_kcps=150.0,
                        rho=0.95, blinking=False), n_emitters=1)
cfg = HBTConfig()
c = cfg.n_bins // 2                                # the zero-delay bin
for p in (0.0, 0.01, 0.05):                        # afterpulse probability
    hist = expected_histogram(site, 30.0, cfg, dead_time_ns=45.0,
                              afterpulse_p=p, afterpulse_tau_ns=80.0)
    # each detector counts its clicks plus its afterpulses
    counted = deadtime_throughput(site, 75e3, 45.0) * (1 + p)
    level = counted ** 2 * cfg.bin_width * 1e-9 * 30.0
    print(f"afterpulsing {p:.2f}: zero-delay bin / accidental level "
          f"{hist[c] / level:.4f}")
```

```
afterpulsing 0.00: zero-delay bin / accidental level 0.1321
afterpulsing 0.01: zero-delay bin / accidental level 0.1523
afterpulsing 0.05: zero-delay bin / accidental level 0.2275
```

An afterpulse repeats a detector's click some time later, and that
repeated click pairs with the other detector's clicks as if it were
new light. The result fills the dip, by about twice the afterpulse
probability (0.02 for 1 %), just as background light does, and adds a
shallow copy of the dip near plus and minus the dead time.
`expected_histogram` now includes it with the same detector model as
the photon-by-photon simulator. The zero-delay bin here reads 0.132
without afterpulsing, not the site's 0.0975, because the bin and the
jitter average over the walls of the dip.

## 19. Did the source change during the run?

```python
import numpy as np
from sparq import EmitterSite, HBTConfig, expected_histogram, check_stationarity

params = dict(tau1=15.0, tau2=250.0, a=0.3, rate_kcps=150.0, rho=0.95,
              blinking=False)                       # illustrative values
one = EmitterSite(dict(params), n_emitters=1)
two = EmitterSite(dict(params), n_emitters=2)       # same brightness, two emitters
cfg = HBTConfig()
t = np.full(8, 20.0)                                # eight snapshots of 20 s
rng = np.random.default_rng(4)
steady = rng.poisson(np.outer(t, expected_histogram(one, 1.0, cfg)))
r = check_stationarity(steady, t, cfg)
print(f"steady:  p-values rate {r['rate_p']:.2f}, window {r['window_p']:.2f}, "
      f"shape {r['shape_p']:.2f}; consistent: {r['consistent']}")

# the same site, but a second emitter takes part from the fifth snapshot on
late = rng.poisson(np.outer(t[4:], expected_histogram(two, 1.0, cfg)))
r = check_stationarity(np.vstack([steady[:4], late]), t, cfg)
print(f"changed: p-values rate {r['rate_p']:.2f}, window {r['window_p']:.1e}, "
      f"shape {r['shape_p']:.1e}; consistent: {r['consistent']}")
print("window g2 of each snapshot:", " ".join(f"{g:.2f}" for g in r["g2_window"]))
```

```
steady:  p-values rate 0.31, window 0.92, shape 0.25; consistent: True
changed: p-values rate 0.03, window 9.7e-31, shape 4.5e-82; consistent: False
window g2 of each snapshot: 0.08 0.09 0.11 0.12 0.57 0.58 0.55 0.46
```

Every analysis here assumes that the source stays the same while it is
measured. Bleaching, slow blinking, a drifting focus or a second
emitter that starts to take part break that, and the sum of such
snapshots describes no single state of the site. `check_stationarity`
tests a series of snapshots (each on the grid `cfg`, centered on the
dip) before you add them up. It makes three chi-square tests that need
no emitter model: are the total counts in proportion to the snapshot
times (**rate**), is the window g2 of example 2 the same in every
snapshot (**window**), and is the whole histogram the same up to a
scale (**shape**, with neighboring bins merged until every expected
count is at least 5)? `consistent` is False when any p-value falls
below 0.01/3, so a steady source is flagged in at most about 1 % of
runs. In the second series the window g2 jumps from about 0.1 to
about 0.55 after four snapshots, and both the window and the shape
tests see it. A test whose expected counts are too small for the
chi-square law is refused (merge snapshots or measure longer). Like
`bayesian_g2`, it needs Poisson counts: native bins, or bins merged
whole.

## 20. Background correction with a measured background

```python
from sparq import background_corrected_g2, signal_fraction_from_counts

# Illustrative counter readings (both detectors together): 10 s on the
# emitter, then 0.1 s on an empty spot beside it for the background.
rho = signal_fraction_from_counts(n_on=1_200_000, t_on=10.0,
                                  n_off=900, t_off=0.1, level=0.975)
print(f"signal fraction {rho['rho']:.4f}, 97.5 % interval "
      f"[{rho['lo']:.4f}, {rho['hi']:.4f}]")

# a measured g2(0) with its 97.5 % interval (illustrative)
g2, ci = 0.21, (0.18, 0.24)
exact = background_corrected_g2(g2, rho["rho"], ci=ci)
both = background_corrected_g2(g2, rho["rho"], ci=ci,
                               rho_ci=(rho["lo"], rho["hi"]))
print(f"corrected g2(0) {both['g2_corrected']:.3f}")
print(f"interval, rho taken as exact:   [{exact['ci'][0]:.3f}, {exact['ci'][1]:.3f}]")
print(f"interval, rho uncertainty too:  [{both['ci'][0]:.3f}, {both['ci'][1]:.3f}]")
```

```
signal fraction 0.9250, 97.5 % interval [0.9192, 0.9305]
corrected g2(0) 0.077
interval, rho taken as exact:   [0.042, 0.112]
interval, rho uncertainty too:  [0.029, 0.122]
```

The signal fraction of example 6 usually comes from two counter
readings: on the emitter (signal plus background) and on an empty spot
beside it (background only). `signal_fraction_from_counts` turns them
into rho with an exact interval: given the total of the two counts,
the background count is binomial, and the Clopper-Pearson interval
(Clopper and Pearson, Biometrika 26, 404 (1934)) for that binomial
gives an interval for rho that covers it at least as often as the
level says. `background_corrected_g2(..., rho_ci=...)` then carries
both uncertainties into the corrected value: it returns the smallest
and largest corrected g2 over every pair of values in the two
intervals. When each interval has level 97.5 %, the result covers the
true g2(0) in at least 95 % of runs (the chance that either interval
misses is at most 2.5 % + 2.5 %). Here the short background reading
widens the corrected interval from 0.070 to 0.093. This assumes that
the background beside the emitter equals the background on it, and
count rates low enough that dead time does not matter (or rates
corrected with `deadtime_corrected_rate` first).

## 21. Saturation curve

```python
import numpy as np
from sparq import fit_saturation, saturation_curve

# Illustrative saturation measurement: 0.5 s of counting at each power
# (the first with the laser blocked, for the dark counts)
power = np.array([0, 50, 100, 200, 300, 450, 600, 900, 1300, 2000.0])  # uW
truth = dict(R_inf=600e3, P_sat=350.0, bg_slope=60.0, dark=300.0)
counts = np.random.default_rng(5).poisson(saturation_curve(power, **truth) * 0.5)

fit = fit_saturation(power, counts, t_s=0.5)
print(f"R_inf {fit['R_inf'] / 1e3:.1f} kcps [{fit['R_inf_lo'] / 1e3:.1f}, "
      f"{fit['R_inf_hi'] / 1e3:.1f}], P_sat {fit['P_sat']:.0f} uW "
      f"[{fit['P_sat_lo']:.0f}, {fit['P_sat_hi']:.0f}] (95 %)")
print(f"background {fit['bg_slope']:.1f} cps/uW, dark {fit['dark']:.0f} cps, "
      f"p-value {fit['p_value']:.2f}")
print(f"signal fraction at 300 uW: {fit['rho'][4]:.3f}")
```

```
R_inf 605.6 kcps [597.0, 614.3], P_sat 355 uW [348, 362] (95 %)
background 58.2 cps/uW, dark 324 cps, p-value 0.48
signal fraction at 300 uW: 0.940
```

`fit_saturation` fits the counts at each excitation power with
`R_inf P / (P + P_sat) + b P + d`: the emitter's rate, which levels off
at `R_inf` and reaches half of it at `P_sat`, plus background light that
grows in proportion to the power (`b`) and the detectors' dark counts
(`d`). This is the curve that the package's three-level rate model gives
under continuous excitation when the pump rate is proportional to the
power: `saturation_from_rates` gives `R_inf` and the pump rate at
saturation from the model's rates, and the tests check the formula
against the model's steady state. The counts are fitted by their Poisson
likelihood, and the intervals are profile-likelihood intervals, as in
example 3. `rho` is the emitter's share of the light at each power (the
signal fraction of example 6) as the fit sees it. When all powers stay
far below `P_sat`, the curve has hardly bent, and a late, high
saturation cannot be told from a straight rise: the upper ends of the
intervals are then NaN, `saturated` is False and the function warns
(the tutorial below shows this). The p-value assumes Poisson counts. A
drifting focus or laser power makes the points scatter more, and a
curve of another shape does not fit; either way the p-value comes out
small.

## 22. An exact interval and test for the window g2

```python
import numpy as np
from sparq import (EmitterSite, HBTConfig, expected_histogram, bayesian_g2,
                   window_g2_ci, count_ratio_ci)

site = EmitterSite(dict(tau1=15.0, tau2=250.0, a=0.3, rate_kcps=150.0,
                        rho=0.95, blinking=False), n_emitters=2)  # a pair
cfg = HBTConfig()
hist = np.random.default_rng(2).poisson(expected_histogram(site, 30.0, cfg))
w = window_g2_ci(hist, cfg)                       # exact, frequentist
lo, hi = bayesian_g2(hist, cfg).credible_interval(0.95)
print(f"window g2 {w['g2']:.3f}: exact 95 % interval [{w['lo']:.3f}, "
      f"{w['hi']:.3f}], Bayesian [{lo:.3f}, {hi:.3f}]")
print(f"p-value of 'window g2 >= 0.5': {w['p_value']:.2f}")

# pulsed: counts in the zero-delay peak against the sum of 8 side peaks
r = count_ratio_ci(k0=37, kr=2410, n0=1, nr=8)
print(f"peak ratio {r['g2']:.4f}, exact 95 % interval [{r['lo']:.4f}, "
      f"{r['hi']:.4f}], p-value of '>= 0.5': {r['p_value']:.1e}")
```

```
window g2 0.601: exact 95 % interval [0.492, 0.726], Bayesian [0.495, 0.722]
p-value of 'window g2 >= 0.5': 0.97
peak ratio 0.1228, exact 95 % interval [0.0863, 0.1698], p-value of '>= 0.5': 1.8e-27
```

`window_g2_ci` gives the window g2 of example 2 (the zero-delay bin
against the far bins) with a confidence interval instead of a
posterior. Given how many counts fell in the two windows together, the
count in the zero-delay window is binomial, with a share set by the
window g2 alone, whatever the count rate (the conditional method of
Przyborowski and Wilenski, Biometrika 31, 313 (1940); example 13 uses
the same fact). The Clopper-Pearson interval of that binomial (Clopper
and Pearson, Biometrika 26, 404 (1934)) then covers the window g2 at
least as often as the level says, for any count rate. `p_value` is the
exact one-sided test of "window g2 >= 0.5": a small value says that the
site is below 0.5, and calling a site single when the p-value is at
most 0.05 does so for a site at 0.5 or above in at most 5 % of runs.
With many counts, as here, the exact interval and the Bayesian one of
example 2 nearly agree. `count_ratio_ci` does the same for any two
counts, for example the zero-delay peak of a pulsed histogram against
the sum of several side peaks; that ratio includes the background under
the peaks, which raises it.

## 23. Excited-state lifetime from a TCSPC decay

```python
import numpy as np
from sparq import fit_lifetime

# Illustrative TCSPC record: the delays (ns) after the laser pulse of
# 40 000 photons from an emitter with a 2.5 ns lifetime, 0.1 ns timing
# jitter and an 80 MHz laser (12.5 ns period), plus 1000 dark counts
rng = np.random.default_rng(23)
t = 1.0 + rng.exponential(2.5, 40_000) + rng.normal(0.0, 0.1, 40_000)
dtime = np.r_[t % 12.5, rng.uniform(0.0, 12.5, 1000)]
counts, edges = np.histogram(dtime, bins=500, range=(0.0, 12.5))
delay = 0.5 * (edges[1:] + edges[:-1])          # bin centers, ns

fit = fit_lifetime(delay, counts, t_rep=12.5)
print(f"lifetime {fit['tau'][0]:.3f} ns, 95 % interval "
      f"[{fit['tau_lo'][0]:.3f}, {fit['tau_hi'][0]:.3f}]")
print(f"jitter {fit['sigma_irf']:.3f} ns, decay starts at {fit['t0']:.3f} "
      f"ns, background {fit['background']:.0f} counts/ns, "
      f"p-value {fit['p_value']:.2f}")
```

```
lifetime 2.466 ns, 95 % interval [2.420, 2.513]
jitter 0.102 ns, decay starts at 1.002 ns, background 94 counts/ns, p-value 0.89
```

With a pulsed laser, a TCSPC card (time-correlated single-photon
counting) times each photon from the laser pulse before it; in T3 mode
`read_ptu` returns these delays as `dtime`, in units of the resolution
`resolution_s`. Their histogram is the emitter's decay. `fit_lifetime`
fits it with an exponential decay blurred by Gaussian timing jitter (the
instrument response), plus a flat background. With `t_rep` the decays of
earlier pulses that have not died out by the next pulse are added. Give
it for pulsed data: a share e^(-t_rep/tau) of each decay is left at the
next pulse (12 % for a 6 ns lifetime at 80 MHz), and when that share is
negligible the fits with and without it agree (to 1e-4 for a 0.8 ns
lifetime at 80 MHz in the tests); the third tutorial shows what goes
wrong without it. The fit maximizes the Poisson likelihood of the
counts, and the interval is a profile-likelihood interval.
`n_components=2` fits two lifetimes; `sigma_irf` and `t0` may be given
when they are known. A small p-value says that the model does not
describe the decay, for example a second lifetime or an instrument
response with a slower tail than a Gaussian. `expected_decay` gives the
model's mean counts.

## 24. Lifetime with a measured instrument response

```python
import numpy as np
from sparq import fit_lifetime

# Illustrative detector response with a slow tail: a 60 ps Gaussian core,
# and a quarter of the photons delayed further (0.5 ns on average)
def response(rng, n):
    t = 1.0 + rng.normal(0.0, 0.06, n)
    tail = rng.random(n) < 0.25
    t[tail] += rng.exponential(0.5, tail.sum())
    return t

rng = np.random.default_rng(24)
edges = np.linspace(0.0, 12.5, 501)               # 25 ps bins, 80 MHz laser
delay = 0.5 * (edges[1:] + edges[:-1])
# the response, measured on scattered laser light (1e6 photons)
irf, _ = np.histogram(response(rng, 1_000_000) % 12.5, bins=edges)
# the emitter: 1e5 photons with a 1.5 ns lifetime, plus 2000 dark counts
t = response(rng, 100_000) + rng.exponential(1.5, 100_000)
counts, _ = np.histogram(np.r_[t % 12.5, rng.uniform(0.0, 12.5, 2000)],
                         bins=edges)

gauss = fit_lifetime(delay, counts, t_rep=12.5)
meas = fit_lifetime(delay, counts, t_rep=12.5, irf=irf)
for name, f in (("Gaussian response", gauss), ("measured response", meas)):
    print(f"{name}: lifetime {f['tau'][0]:.3f} ns, 95 % interval "
          f"[{f['tau_lo'][0]:.3f}, {f['tau_hi'][0]:.3f}], "
          f"p-value {f['p_value']:.2g}")
print(f"shift of the measured response {meas['t0'] * 1e3:.1f} ps")
```

```
Gaussian response: lifetime 1.634 ns, 95 % interval [1.621, 1.647], p-value 5.4e-11
measured response: lifetime 1.501 ns, 95 % interval [1.489, 1.513], p-value 0.74
shift of the measured response -1.9 ps
```

Many detectors do not respond with a clean Gaussian: a share of the
clicks comes late, in a slow tail. The Gaussian fit of example 23 then
puts that tail into the lifetime. Here it reads 1.634 ns for a true
1.5 ns, and its p-value rejects it. Give the response itself instead,
as `irf`: its counts on the same bins, recorded with the same settings
(for example on laser light scattered into the detector), with its own
background subtracted. `fit_lifetime` then fits the exponential decay
convolved with that measured response (this is often called a
reconvolution fit): its interval holds the true 1.5 ns, and its
p-value accepts the model. The response may be shifted a little against
the decay (cables, or a detector delay that depends on the
wavelength); that shift is fitted and returned as `t0`. Each bin of
the response is taken to hold its counts spread evenly over the bin,
which is exact enough when the bins are narrow compared with the
response (the error falls with the square of the bin width). The
counting noise of the response itself is not in the interval, so
record it with many more counts than the decay, as here (1e6 against
1e5). `expected_decay(..., irf=...)` gives the same model's mean
counts.

## 25. Saturation curve with a drifting focus

```python
import numpy as np
from sparq import fit_saturation, saturation_curve

# The scan of example 21, but the focus drifts: each point's rate is
# off by a random 2 % (illustrative)
power = np.array([0, 50, 100, 200, 300, 450, 600, 900, 1300, 2000.0])  # uW
truth = dict(R_inf=600e3, P_sat=350.0, bg_slope=60.0, dark=300.0)
rng = np.random.default_rng(25)
drift = 1.0 + 0.02 * rng.standard_normal(power.size)
counts = rng.poisson(saturation_curve(power, **truth) * drift * 0.5)

for od in (False, True):
    fit = fit_saturation(power, counts, t_s=0.5, overdispersion=od)
    print(f"overdispersion={od!s:5}: P_sat [{fit['P_sat_lo']:.0f}, "
          f"{fit['P_sat_hi']:.0f}] uW, R_inf [{fit['R_inf_lo'] / 1e3:.1f}, "
          f"{fit['R_inf_hi'] / 1e3:.1f}] kcps (95 %)")
print(f"P_sat {fit['P_sat']:.0f} uW, fit p-value {fit['p_value']:.1e}, "
      f"dispersion {fit['dispersion']:.1f}")
```

```
overdispersion=False: P_sat [362, 376] uW, R_inf [597.3, 615.5] kcps (95 %)
overdispersion=True : P_sat [293, 465] uW, R_inf [512.9, 727.7] kcps (95 %)
P_sat 369 uW, fit p-value 4.4e-67, dispersion 86.7
```

The intervals of example 21 assume Poisson counts. Here the points
scatter far more than that (with 4e4 to 3e5 counts per point, a drift
of 2 % is 4 to 11 times the Poisson scatter), the p-value rejects the
fit, and the Poisson interval for `P_sat` misses the true 350 uW. With
`overdispersion=True` (new in 0.16.0) the counts may scatter more than
Poisson counts by a factor that is the same at every power: their
variance is `dispersion` times their mean. That factor is estimated
from the scatter about the fit (the sum of (counts - fit)^2 / fit over
the points, divided by the number of points less the four fitted
parameters; taken as at least 1), and the intervals are widened by it,
with the quantile of the F distribution in place of the chi-square one,
because the factor itself comes from only six degrees of freedom. The
fitted curve does not change. In simulated scans (done once outside
the test suite, 400 each) the 95 % intervals for `P_sat` held the truth
in 391 runs with a 1 % drift and 387 with a 3 % drift, where the
Poisson intervals held it in 148 and 58; with plain Poisson counts the
widened intervals are cautious (396 of 400) and the Poisson ones right
(381 of 400). A drift is not exactly a fixed factor (the extra scatter
grows with the counts), so the widened interval is a fair, not an
exact, answer; it is no cure for a curve of the wrong shape.

## 26. A stationarity check with few counts

```python
import numpy as np
from sparq import EmitterSite, HBTConfig, expected_histogram, check_stationarity

params = dict(tau1=15.0, tau2=250.0, a=0.3, rate_kcps=150.0, rho=0.95,
              blinking=False)                       # illustrative values
one = EmitterSite(dict(params), n_emitters=1)
two = EmitterSite(dict(params), n_emitters=2)
cfg = HBTConfig()
t = np.full(10, 2.0)                                # ten snapshots of 2 s
rng = np.random.default_rng(26)
# a second emitter takes part from the sixth snapshot on
snaps = np.vstack([rng.poisson(np.outer(t[:5], expected_histogram(one, 1.0, cfg))),
                   rng.poisson(np.outer(t[5:], expected_histogram(two, 1.0, cfg)))])
print("zero-delay counts:", snaps[:, cfg.n_bins // 2])
try:
    check_stationarity(snaps, t, cfg)
except ValueError as err:
    print("chi-square law refused:", str(err).split(";")[0])
r = check_stationarity(snaps, t, cfg, method="monte_carlo")
print(f"by simulation: p-values rate {r['rate_p']:.2f}, window "
      f"{r['window_p']:.4f}, shape {r['shape_p']:.2f}; consistent: "
      f"{r['consistent']}")
```

```
zero-delay counts: [ 2  3  1  1  4  7 12  3  3  3]
chi-square law refused: the window test needs at least 5 expected counts in every cell
by simulation: p-values rate 0.23, window 0.0030, shape 0.01; consistent: False
```

The chi-square law behind example 19 needs about 5 expected counts in
every cell, and short snapshots do not have them, so it refuses. With
`method="monte_carlo"` (new in 0.16.0) each p-value comes instead from
2000 simulated series (`n_sim`) with the same totals, drawn from the
exact law of the counts given those totals when the source is steady,
and is the share of simulated series that look at least as uneven. Such
a p-value holds at any count (a steady source gets p below 0.01 in at
most 1 % of runs), is never below 1/(1 + n_sim), and varies by about
sqrt(p (1 - p) / n_sim) from one `seed` to another. Here the window test
sees the second emitter (p = 0.003, below 0.01/3). With so few counts
the test does not always see it: in 40 runs of this kind (done once
outside the test suite, 1000 simulated series each) 23 were called
inconsistent, while the chi-square law refused all 40. The counts must
be whole numbers.

## 27. Lifetime at high count rates (pile-up)

```python
import numpy as np
from sparq import fit_lifetime

# Illustrative: a bright ensemble (many emitters, so its photons are
# independent) with a 3.0 ns lifetime, at 80 MHz (12.5 ns period) and on
# average 1.5 photons per period at the detector. The card times only
# the first photon of each period.
rng = np.random.default_rng(27)
n = 200_000                                   # laser periods (the sync count)
k = rng.poisson(1.5, n)                       # photons in each period
t = (1.0 + rng.exponential(3.0, k.sum()) + rng.normal(0.0, 0.1, k.sum())) % 12.5
period = np.repeat(np.arange(n), k)
order = np.lexsort((t, period))
first = np.r_[True, period[order][1:] != period[order][:-1]]
counts, edges = np.histogram(t[order][first], bins=250, range=(0.0, 12.5))
delay = 0.5 * (edges[1:] + edges[:-1])

plain = fit_lifetime(delay, counts, t_rep=12.5)
fit = fit_lifetime(delay, counts, t_rep=12.5, n_cycles=n)
print(f"{counts.sum()} photons timed in {n} periods")
print(f"without n_cycles: lifetime {plain['tau'][0]:.3f} ns, p-value {plain['p_value']:.1e}")
print(f"with n_cycles:    lifetime {fit['tau'][0]:.3f} ns, 95 % interval "
      f"[{fit['tau_lo'][0]:.3f}, {fit['tau_hi'][0]:.3f}], p-value {fit['p_value']:.2f}")
print(f"photons per period before the loss: {fit['area'][0] / n:.3f}")
```

```
155697 photons timed in 200000 periods
without n_cycles: lifetime 1.604 ns, p-value 1.6e-194
with n_cycles:    lifetime 2.981 ns, 95 % interval [2.944, 3.018], p-value 0.60
photons per period before the loss: 1.500
```

A TCSPC card that times at most one photon per laser period (because
the detector or the card stays dead for the rest of the period) loses
every photon that arrives after an earlier one in the same period. The
early delays are then over-represented and the lifetime comes out too
short: here 1.6 ns for a true 3.0 ns, and the p-value rejects the fit.
With `n_cycles`, the number of laser periods of the measurement (the
sync count, or the acquisition time over the period), `fit_lifetime`
models the loss (new in 0.17.0): of the periods still waiting for
their first photon when a bin begins, each times a photon in it with
the probability that at least one arrives, so the counts are fitted
with the number of periods at risk in each bin. The lifetime then
comes out right, the fit passes, and the area is the photons per
period before the loss (1.5, as simulated). `expected_decay` takes
`n_cycles` too and returns the counts expected after the loss. This
holds for independent photons, as here (an ensemble of many emitters,
or laser light). A single emitter gives at most one photon per pulse,
so its own photons do not pile up: fit its decay without `n_cycles`.
The bins must start at the laser pulse, as the `dtime` of T3 records
do.

## 28. Random starts for a likelihood with several minima

```python
import numpy as np
from sparq import HBTConfig, g2_model, fit_model

# The data of example 10
cfg = HBTConfig(tau_max=10.05, n_bins=201, sigma_irf=0.05)
truth = dict(omega=3.0, gamma=1.4, gamma_deph=0.1, delta=0.0)
nodes, weights = cfg.bin_nodes()
T, rate = 120.0, 2e5
flat = (rate / 2) ** 2 * cfg.bin_width * 1e-9 * T
mean = flat * (g2_model(nodes, "coherent", truth, cfg.sigma_irf, rho2=0.9)
               @ weights)
counts = np.random.default_rng(0).poisson(mean)

for model, fixed in (("three_level", None), ("coherent", dict(delta=0.0))):
    one = fit_model(counts, T, rate, cfg, model, fixed=fixed, c0_prior=(1.0, 0.01))
    many = fit_model(counts, T, rate, cfg, model, fixed=fixed, c0_prior=(1.0, 0.01),
                     n_random=200, seed=0)
    print(f"{model:12s} default: deviance {one['deviance']:.2f}, g2(0) {one['g2_0']:.3f}; "
          f"{many['n_starts']} starts: deviance {many['deviance']:.2f}, "
          f"g2(0) {many['g2_0']:.3f}, {many['n_at_best']} starts at the best")
```

```
three_level  default: deviance 345.74, g2(0) 0.000; 206 starts: deviance 313.41, g2(0) 0.684, 4 starts at the best
coherent     default: deviance 200.48, g2(0) 0.110; 206 starts: deviance 200.48, g2(0) 0.110, 107 starts at the best
```

`fit_model` searches locally from a few default starts. When a model
describes the data, its likelihood has one clear minimum and the
default starts find it; here more than half of 206 starts end at the
coherent fit of example 10. When a model fits badly, the likelihood can
have several minima, and the default starts can miss the best: for the
three-level model they end at deviance 345.74 (348.81 with SciPy 1.10),
while 200 seeded random starts (`n_random`, new in 0.17.0; `seed` picks
them) reach 313.41, where the two lifetimes are nearly equal and g2(0)
is about 0.68 (0.683 to 0.689 with other NumPy and SciPy versions). Only
a few starts get there, which `n_at_best` reports; `deviances` lists
where every start ended. Both three-level fits are rejected by their
p-values, so neither g2(0) means anything: random starts help judge a
model by its best fit; they do not make it fit. Each random start
costs a local search, so this example takes about two minutes.
