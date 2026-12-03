# Tutorials

Three scripts in the [`examples`](../examples) folder of the source
repository (and, from 0.14.0, of the source distribution) go from data
to a final result with uncertainties. Each one makes its own data with a
fixed random seed (illustrative numbers, not measurements) and uses only
the package. Run them from the repository folder, for example `python
examples/tutorial_saturation.py`. The output below is what they printed
with sparq-triage 0.16.0 (Python 3.13, NumPy 2.5.3, SciPy 1.18.1); each
script quotes it at the top, and a test runs the scripts and checks
their numbers.

**Saturation curve** (`examples/tutorial_saturation.py`, about 2 s).
Counts at 15 powers (one with the laser blocked, for the dark counts)
are fitted with `fit_saturation`. The script prints `R_inf` and `P_sat`
with their 95 % intervals, the background and dark rates, the emitter's
share of the light at two powers, and what happens when the same
emitter is measured only far below saturation.

```
R_inf = 849.1 kcps, 95 % interval [843.2, 855.1] (true 850)
P_sat = 419.0 uW, 95 % interval [415.3, 422.7] (true 420)
background 89.9 cps/uW, dark 233 cps; fit p-value 0.95
signal fraction at 400 uW: 0.920; at 2400 uW: 0.770
powers up to 12 uW only: saturated False, P_sat upper end nan, warning issued: True
```

**From time tags to a verdict** (`examples/tutorial_timetags.py`, about
15 s). Two seconds of clicks from the photon-by-photon simulator, with
detector jitter and dead time, are written to a PicoQuant PTU file and
read back. The coincidence histogram then gives the window g2 with its
exact interval and test (example 22), the Bayesian probability of
example 2, and a profile-likelihood interval for g2(0) itself with the
flat level pinned by the counted rates (example 3). The zero-delay bin
holds only 12 counts (against about 90 per far bin), so both estimates
scatter: in this run both come out below the true g2(0) of 0.1536,
which lies inside both intervals.

```
399568 + 398752 clicks in 2 s (399.2 kcps counted)
window g2 = 0.133, exact 95 % interval [0.069, 0.233]; p-value of g2 >= 0.5: 6.6e-09
Bayesian P[window g2 < 0.5] = 1.000000
model g2(0) = 0.113, 95 % interval [0.068, 0.162] (true 0.1536)
```

**Lifetime from a TCSPC decay** (`examples/tutorial_lifetime.py`, about
6 s of computing time). Photon delays after the pulses of an 80 MHz
laser are made photon by photon (an exponential decay, Gaussian timing
jitter, dark counts) and histogrammed in 25 ps bins, as a TCSPC card in
T3 mode would record them. `fit_lifetime` gives the lifetime with its 95
% interval, the width of the instrument response and a p-value. A 6 ns
lifetime leaves 12 % of each decay for the next period; fitted as if
every decay ended within its period, the lifetime comes out at 4.1 ns
and the p-value rejects the fit. An emitter with two decays (0.9 ns and
5 ns) is rejected by the one-lifetime fit, and the two-lifetime fit
returns both lifetimes with intervals and the share of the photons in
each. One run is shown: its first p-value, 0.04, is small by chance (in
40 runs of this kind, done once outside the test suite, 1 fell below
0.05).

```
lifetime 5.938 ns, 95 % interval [5.606, 6.225] (true 6); IRF FWHM 276 ps (true 283); p-value 0.04
without the laser period: lifetime 4.074 ns, p-value 2.8e-09
one lifetime: 1.159 ns, p-value 1.5e-49
two lifetimes: 0.924 ns, 95 % interval [0.887, 0.953] (true 0.9), share of photons 0.704
two lifetimes: 5.821 ns, 95 % interval [4.213, 6.728] (true 5.0), share of photons 0.296
two lifetimes: p-value 0.02
```
