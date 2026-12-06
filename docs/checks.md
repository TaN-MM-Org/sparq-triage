# How the results are checked

280 automated tests run on every push to `main` and every pull
request. In CI they run on Python 3.10, 3.11, 3.12, 3.13 and 3.14 with
CPU PyTorch; once more on Python 3.14 without PyTorch, where the
machine-learning test files are skipped; and once more on Python 3.10
with the oldest versions the package allows (NumPy 1.24.0, SciPy
1.10.0, PyTorch 2.0.0). The PTU cross-checks run where the independent
readers `ptufile` and `phconvert` install, and are skipped elsewhere.
Most checks compare the package with something independent of it: a
closed-form result, a second calculation done another way, or the
known truth of a simulated data set. Tests that use random data use
fixed seeds. The main checks:

**Models and simulators**

- The ideal g2 is 0 at zero delay and 1 at very long delay, both to
  1e-12. `g2_zero` equals `g2_measured` at zero delay without jitter.
- The closed-form instrument-response blur matches a brute-force
  numerical convolution to 1e-4, and to 1e-6 for a lifetime of 0.05 ns
  under 0.5 ns of jitter (where 0.9.1 returned 0 or NaN); its extension
  to complex exponents matches the real formula to 1e-13 and a
  brute-force convolution to 1e-6.
- The exact three-level rate model gives the two-exponential formula,
  with the `tau1`, `tau2`, `a` computed from its rates, to 1e-10, on
  at least 25 of 30 random parameter sets (those whose eigenvalues are
  real). Its steady state leaves the rate equations unchanged to
  1e-12. `rates_for_params` round-trips through it to 1e-9 on 199 of
  200 random parameter sets (the other has no rates at that pump
  fraction and is refused).
- The two simulators against each other (chi-square tests, Poisson
  counts): the photon-by-photon histogram has the site's g2
  (p > 0.001; with the 0.9.1 rates p < 1e-6); with microsecond
  blinking the fast simulator's exact gate model passes and the 0.9.1
  flat-level model fails; with 45 ns dead time the detectors' counted
  rates match `deadtime_throughput` within 5 standard errors, while
  the Poisson-light formula r/(1 + r tau_d) is off by more, and the
  histogram passes with the dead time and fails without it.
- Bin averaging: the 8-point rule matches a 20 000-point average to
  1e-7. For a non-blinking site with bin averaging off, the fast
  simulator is the 0.9.1 formula bit for bit.
- The simulator's edge bin sits within 2 % of the accidental level and
  its central bin below 10 % of it; its Poisson draws have the right
  mean and variance; time slices add up to the same mean.
- Afterpulsing: the closed-form afterpulse integrals match numerical
  integration to 1e-12 (also where the shelving time equals the
  afterpulse time, a removable singularity); the site's g2 written as
  a sum of exponentials matches `site_g2` to 1e-12, with and without
  blinking. The jitter, left out of the afterpulse terms, changes them
  by less than 5e-4 of the flat level (times p) against a numerical
  integral of the blurred g2. With 20 % afterpulsing and 45 ns dead
  time the photon-by-photon histogram passes the chi-square test
  against the fast simulator (p > 1e-3) and fails it without the
  afterpulse terms (p < 1e-6), even with the flat level scaled to the
  counted rates; those rates match r (1 + p) within 5 standard errors.

**Analysis of histograms**

- Re-binning: a flat input of 0.25, 0.3, 0.5 or 0.7 ns bins gives a
  flat 1 ns histogram (within float32 rounding), while "whole" gives a
  ripple of more than 10 % where the widths do not divide; counts are
  kept; the split histogram is symmetric about the center. The dip
  center is found to 1e-3 ns on noise-free data and, over 15 noisy
  runs, with an rms error below 0.5 ns and below 0.6 times that of
  the 0.9.1 method.
- On noise-free bin-averaged data the fit recovers g2(0) to 1e-3; the
  0.9.1 center-sampled fit is off by more than 0.01.
- An analysis window that would reach beyond the recorded delays is
  refused (with the dip at +7 ns in a +-60.5 ns record the message
  names 53.5 ns, and with that window g2(0) comes out within 0.005).
  A dip narrower than a bin inside a 5 ns bunching peak is found to
  1e-3 ns (the 0.9.1 method put it tens of ns away); in records of
  +-500 ns (dip at +37 ns, with and without a shoulder) the dip is
  found within 1 ns in all 12 runs and is not reported as unclear,
  while a 0.5 ns dip on 1 ns bins in the same record is reported as
  unclear in every run (with a warning); a dip 1 ns beyond the range
  whose window fits is refused, not moved; a descending delay axis
  gives the same result as an ascending one.
- Over 15 simulated runs each of one and two emitters: with the
  singles rates every run is within 0.06 of the truth and the rms
  error is below 0.03, with no warning; without them the misses reach
  more than 0.1, and at least half of those are flagged. The fit
  p-value is not too small: over 20 runs (0.5 and 0.3 ns input bins)
  at most 15 % fall below 0.05 and the mean lies between 0.4 and
  0.75. (Over 300 runs, done once outside the test suite, 2 to 3 %
  fell below 0.05: the p-value errs on the large side.)
- `analyze_histogram` on one-emitter data with a 7 ns offset: dip
  found within 2 ns, g2(0) within 0.1, whole interval below 0.5; for a
  pair with the singles rates: within 0.05. The fit on a noise-free
  histogram lands within 0.05 of the true g2(0) for one and three
  emitters (this test needs PyTorch).
- A fast emitter (`tau1` = 0.15 ns, `tau2` = 5 ns): with the default
  ranges the fit is off by more than 0.2, sits on its limits and
  warns; with its own ranges or `"auto"` it is within 0.05, with no
  warning.
- Profile-likelihood intervals contain the truth where the instrument
  response matters, at 10 s and 60 s with `c0_prior` (the 60 s one
  less than half as wide), and without it (wider); they separate a
  single emitter from a pair. From 0.12.0, on the data of example 3,
  an independent Nelder-Mead profile (the model built from
  `g2_measured`) puts the deviance at both ends at the chi-square
  quantile 3.84 within 0.03 and its minimum within 2e-4 of `g2_hat`,
  with and without `c0_prior`; the 0.11.0 ends sat at 2.15 and 4.45
  (pinned) and at 2.63 and 1.16 (free).
- Pulsed data: `analyze_pulsed` within 0.05 of the true 0.12; the
  peak-area method within 0.03 on noise-free data with 1 ns lifetimes;
  the comb center within 2 bins (also, from 0.11.0, in a record of
  3.5 periods); the peak shape has unit area to 1e-3.
- Comb fit: `peak_cdf` matches a numerical integral of `peak_shape` to
  1e-7 and, without jitter, the two-sided exponential law to 1e-15;
  the exact bin shares match a midpoint sum over sixteen times finer
  bins of `expected_hist_pulsed` to 2e-5 of the largest bin (the
  midpoint rule's own error). On such noise-free data the fit returns
  g2(0) to 1e-4 at 80 MHz (1 and 2 ns lifetimes, with and without
  background) and at 160 MHz, where the peak-area method gives 0.104
  and 0 at 80 MHz and is refused at 160 MHz; with a blinking envelope
  it returns g2(0) to 1e-3, and its interval stays open above unless
  the singles rates are given. The interval's ends are confirmed by an
  independent Nelder-Mead minimization of the likelihood (deviance at
  the chi-square quantile within 0.03). The exact deviance moments
  behind the p-value match 200 000 simulated Poisson counts and direct
  sums to 1e-8 (their large-count expansion too, from 1000 to 1e5
  counts per bin), and a 65 536-bin histogram with peaks of 1e5 counts
  needs less than 100 MB for them. Done once
  outside the test suite (simulated runs at 80 MHz, 1 ns lifetime,
  g2(0) = 0.12): the 95 % intervals covered the truth in
  184 of 200 runs (0.92) with about 140 counts in the zero-delay peak,
  in 91 of 100 with a 2.5 ns lifetime and background, and in 94 of 100
  with about 7 counts in that peak; 6 % of 500 p-values fell below
  0.05.
- The pulsed simulator (from 0.13.0) equals a sum of `peak_shape` over
  161 peaks to 1e-12 for lifetimes of 1, 5 and 8 ns at 80 MHz, and the
  comb fit of its noise-free 8 ns histogram returns g2(0) = 0.12 to
  1e-4 (0.1031 with the 0.12.1 simulator, whose comb was cut short).

**Other dip shapes and the posterior of g2(0)**

- The three-level and multi-exponential models equal the package
  formula to 1e-12. The coherent model equals the closed form of
  Kimble, Dagenais and Mandel to 1e-12 without dephasing, and a direct
  integration of the optical Bloch equations to 1e-7 with dephasing
  and detuning.
- Fit p-values are uniform over 20 runs when the model is right
  (Kolmogorov-Smirnov p > 0.01, at most 20 % below 0.05). On a
  coherently driven emitter the three-level fit has p < 1e-3 and the
  coherent fit p > 0.01, recovering g2(0) within 0.05; the simulated
  p-value of `goodness_of_fit` agrees.
- The ensemble sampler reproduces the closed-form beta-prime posterior
  of `bayesian_g2` (quantiles within 0.02). `bayesian_g2_model`'s 90 %
  intervals contain the truth in at least 11 of 15 runs; its median
  and 95 % interval agree with the profile likelihood within 0.03 and
  0.04; without `c0_prior` the interval is at least 1.5 times wider.

**Bayesian verdict and planning**

- The hand-built posterior of `bayesian_g2` matches SciPy's
  independent beta-prime distribution (to 1e-12, quantiles 1e-9),
  integrates to 1, agrees with direct integration of the Poisson
  likelihood and with random Gamma-ratio draws, and its 95 % intervals
  cover the truth in 90 % to 100 % of 200 simulated histograms.
- The planner equals `bayesian_g2` on `expected_histogram`; the
  planned time reaches the confidence and 0.8 of it does not; at 4
  times the planned time more than 90 % of 200 simulated runs certify.
- `certification_probability` agrees with 2000 simulated runs within
  4 standard errors at three times; the assured time reaches its
  assurance, stays above it on 41 later times, and is missed just
  before; 2000 simulated runs at that time certify at the assured
  rate.

**Sequential tests**

- `SPRTCertifier`: the evidence does not depend on how the data are
  split; over 80 + 80 simulated runs the observed error rates are at
  most 0.125; mean decision times lie between Wald's prediction and
  twice it.
- `WindowSPRT`: over 500 simulated runs at each of g = 0.5 and 0.7 (and
  0.25 and 0.1), with a steady rate and with a rate that changes
  between increments, the wrong decisions stay within Wald's bounds
  (plus three standard errors), and every run decides.

**Stationarity of a series of snapshots**

- `check_stationarity`: its three statistics equal those of SciPy's
  `chisquare` and `chi2_contingency` (also after bins are merged,
  where every expected count is at least 5); over 200 simulated steady
  series of six snapshots its p-values are uniform (Kolmogorov-Smirnov
  p > 0.01, at most 9 % below 0.05) and at least 194 are called
  consistent; a second emitter from the fourth snapshot on gives a
  window p-value below 1e-6, and a 20 % dimmer source a rate p-value
  below 1e-6 while the window and shape tests stay above 1e-3.

**Corrections, heralded sources, time tags, files**

- The background correction inverts the simulator's own background
  model to 1e-12; the dead-time correction round-trips to 1e-12 and
  its forward formula matches the photon-by-photon detector chain on
  Poisson light within 2 %.
- `signal_fraction_from_counts`: its ends equal Clopper-Pearson limits
  solved independently from binomial tail sums (to 1e-9), and over
  2000 simulated pairs of counter readings (two settings) its 90 %
  intervals cover the true rho at least 90 % of the time (within three
  standard errors). With `rho_ci`, the corrected interval equals the
  smallest and largest value on a 201 x 201 grid over the two
  intervals (to 1e-12), for intervals below, across and above 1; and
  a 97.5 % g2 interval with a 97.5 % rho interval covered the true
  g2(0) in at least 95 % of 2000 simulated runs.
- Heralded formulas: both satisfy their defining quadratics; the
  smallest possible CAR gives exactly 1 (laser-pumped, CAR 1) and 1.5
  (thermal, CAR 2); at large CAR they approach 2/CAR and 4/CAR; the
  inversions round-trip; the net-CAR form equals the 0.9.1 thermal
  formula to 1e-15. The exact detector model reproduces both
  low-efficiency relations to 1e-5 for 1, 3 and infinitely many modes;
  a photon-by-photon Monte Carlo of four sources (with high
  efficiencies and dark counts) agrees with it within 4 standard
  errors; it shows g2_h(0) below 0.6 times the formula with an
  efficient herald and above 1.1 times with dark counts;
  `heralded_from_car` recovers mu to 1e-8 and finds both solutions
  when dark counts make two; a perfect signal efficiency gives the
  same result as one just below it.
- PTU files: every record type (six T2, six T3; with overflow records,
  including T2 records that carry 128 or more overflows, and marker
  records) is decoded to the written channels, times and delays
  exactly. The same files decoded by `phconvert` give identical times,
  channels and delays, and by `ptufile` identical times and delays;
  for a T2 record that carries 154 overflows, `ptufile` added 26
  (PicoQuant's demo reader and `phconvert` add all 154), so its T2
  check uses data without such long gaps. Simulated tags through a PTU file give the
  same histogram within 2 counts per bin. From 0.14.0 `save_ptu_t2`
  writes its records without a Python loop; for every T2 record type,
  with sync events, gaps of several wrap periods and a gap of more than
  twice what one overflow record can carry, the records equal those of
  the 0.13.0 loop exactly (they are whole numbers) and the files are the
  same byte for byte.
- `correlate` equals a brute-force count of every pair; start-stop
  never exceeds it; from 0.13.0 `correlate`, `correlate_start_stop` and
  the detectors' dead-time pass equal the 0.12.1 loops count for count
  (on simulated tags, dense random tags with ties and delays on bin
  edges, and with the pairs split into several blocks); independent click streams normalize to g2 = 1;
  histogram and time-tag files round-trip exactly and malformed ones
  are refused.

**Saturation curve and the exact window interval** (new in 0.13.0)

- The saturation law equals the emission rate of the three-level rate
  model, computed from the steady state of its rate matrix (an
  eigenvector, `sparq.exact`), to 1e-12 for 30 random rate sets and
  pump rates from 1e-3 to 100 times the radiative rate.
- `fit_saturation`: from nearly noise-free counts (1e4 s per power) it
  returns `R_inf` and `P_sat` to 1e-6. On a simulated curve an
  independent Nelder-Mead minimization of the Poisson likelihood finds
  no better fit, and at both ends of both 95 % intervals the deviance,
  computed independently, is the chi-square quantile 3.84 within 0.01.
  Of 40 simulated curves of a dim emitter (160 to 4600 counts per
  power), at least 34 of the 95 % intervals for `P_sat` hold the truth.
  Powers far below saturation give open intervals and a warning, and a
  curve of another shape, R (1 - e^(-P/P0)), gets a p-value below 1e-6.
  Done once outside the test suite, over 200 simulated curves each of
  a bright emitter (2e4 to 6e5 counts per power) and of the dim one, the
  95 % intervals held the true `P_sat` in 190 and 188 runs and the true
  `R_inf` in 190 and 191; 2.5 % and 1 % of the p-values fell below 0.05
  (the p-value errs on the large side).
- `count_ratio_ci`: its ends equal Clopper-Pearson limits solved
  independently from binomial tail sums (to 1e-9), and its p-value the
  binomial tail sum (to 1e-12). Over 2000 simulated runs whose count
  rate changes from run to run, the 95 % intervals hold the true window
  g2 in at least 95 % of runs (less three standard errors), and the
  test at 0.05 calls a site with window g2 of 0.5 single in at most 5 %
  (plus three standard errors) and one at 0.1 in more than half. On a
  300 s histogram `window_g2_ci` and the credible interval of
  `bayesian_g2` agree within 3 %.

**Lifetime fit** (new in 0.14.0)

- The bin integrals of `expected_decay` equal differences of SciPy's
  `exponnorm` distribution function (an independent implementation of
  the exponential blurred by a Gaussian) to 1e-12 of the decay's
  photons, for jitter from 1/2000 to 50 times the lifetime; the
  distribution function equals the convolution integral, computed by
  quadrature, to 1e-9. With a laser period, the closed geometric sum
  over earlier pulses equals the direct sum over the pulses to 1e-12 of
  the largest bin (lifetimes from a twentieth of the period to more
  than twice it), and the bins of one period hold exactly one pulse's
  photons (to 1e-12).
- `fit_lifetime`: on noise-free histograms built from `exponnorm` it
  returns the lifetime and the areas to 1e-6 (one lifetime, a lifetime
  whose decay reaches far into the next periods, two lifetimes, and a
  single decay without a laser period, also with the jitter and t0
  given). On a noisy decay an independent Nelder-Mead minimization of
  the Poisson likelihood finds no better fit, and at both ends of the
  95 % interval its profile deviance is the chi-square quantile 3.84
  within 0.01. Of 20 simulated dim decays (about 3100 photons, the
  jitter given), at least 16 of the 95 % intervals hold the true
  lifetime. Two lifetimes
  fitted with one, and an 8 ns lifetime at 80 MHz fitted without the
  laser period (it comes out below 6 ns), get p-values below 1e-6; a
  lifetime 100 times longer than the record leaves the upper end of
  its interval open, and one far shorter than the jitter the lower end,
  each with a warning. Done once outside the test suite, over 200
  simulated decays each of a dim emitter (2 ns lifetime, about 3100
  photons in 125 bins) and of a bright one (6 ns, about 1e5 photons in
  500 bins, at 80 MHz), the 95 % intervals held the true lifetime in 191
  and 190 runs; 6.5 % and 3 % of the p-values fell below 0.05.

**Measured instrument response, intervals under any dip model, and the
fixes** (new in 0.15.0)

- `expected_decay(..., irf=...)`: each bin's share of the decay equals
  the convolution integral of the response (its counts spread evenly
  over each bin) with the exponential, computed bin by bin with SciPy's
  `quad`, to 1e-12, for lifetimes from a fiftieth of a bin to many
  bins; with a laser period the closed geometric sum over earlier
  pulses equals the direct sum over the pulses to 1e-12 of the largest
  bin, and one period holds one pulse's photons to 1e-12. A response
  binned from a Gaussian gives the Gaussian model of 0.14.0 up to an
  error that falls by 3.5 to 4.5 times each time the bins are halved
  (it is of second order in the bin width).
- `fit_lifetime(..., irf=...)`: on noise-free decays it returns the
  lifetimes, areas, shift and background to 1e-6 (one and two
  lifetimes). On photons whose response has a slow tail, made photon by
  photon, the Gaussian fit is rejected (p < 1e-6) and its interval
  misses the true lifetime, while the fit with the measured response
  holds it with p > 0.01; an independent Nelder-Mead minimization finds
  no better fit and puts the profile deviance at both ends of the
  interval at 3.84 within 0.01. Of 20 simulated dim decays, at least 16
  of the 95 % intervals hold the truth. Done once outside the test
  suite, over 200 simulated decays each of a dim emitter (2 ns, about
  3100 photons in 125 bins) and a bright one (6 ns, about 1e5 photons
  in 500 bins, at 80 MHz), the 95 % intervals held the true lifetime in
  186 and 196 runs, and 4.5 % of the p-values fell below 0.05 in both.
- `fit_model(level=0.95)`: for the three-level model with the flat
  level pinned, its interval equals that of `profile_likelihood_ci` (a
  separate implementation) within 1e-3 at both ends; for the coherent
  fit of example 10 an independent Nelder-Mead profile puts the
  deviance at both ends at 3.84 within 0.02; at least 8 of 10 simulated
  95 % intervals hold the true g2(0). Done once outside the test suite,
  over 200 simulated runs each of that emitter at 120 s and at 20 s
  (about 15 and 2.5 counts in the zero-delay bin), the 95 % intervals
  held the true g2(0) in 190 and 188 runs.
- Fixes, each with a test that fails on 0.14.0: the comb fit at 400 MHz
  and 1 GHz returns g2(0) to 1e-4 and the peak position to 1e-3 ns
  (0.14.0: 0.000), and `calibrate_comb` gives exactly the 0.14.0 result
  at periods of 6 ns and more; `fit_model` ends within 2e-4 in g2(0) of
  an independent Nelder-Mead optimum (0.14.0: 0.0017 off); a decreasing
  delay axis gives the peak-area result of the increasing one; a
  bootstrap `ci` outside (0, 1) and a signal rate the photon simulator
  cannot give are refused.

**Overdispersed saturation scans, simulated stationarity p-values,
speed and the fixes** (new in 0.16.0)

- `fit_saturation(overdispersion=True)`: the dispersion equals the
  Pearson sum recomputed from the returned means (to 1e-12); the fit
  itself is that of the Poisson fit (to 1e-9, measured 6e-14); at both
  ends of the widened `P_sat` interval an independent Nelder-Mead
  profile puts the deviance at the dispersion times the F(1, 6)
  quantile (to 1.4e-7). Of 100 simulated scans whose
  counts scatter 4 times more than Poisson counts, the widened 95 %
  intervals held the true `P_sat` in 93 and the Poisson ones in 65; of
  40 scans with a 1 % drift from point to point, 38 and 19. Done once
  outside the test suite (400 scans each, `P_sat`): 381 and 263 (4
  times Poisson), 391 and 148 (1 % drift), 387 and 58 (3 % drift), and
  396 and 381 for plain Poisson counts; for `R_inf` (200 scans each):
  193 and 135 (4 times Poisson), 188 and 61 (1 % drift), 199 and 194
  (Poisson).
- `check_stationarity(method="monte_carlo")`: its simulated p-values
  agree with exact sums over every possible outcome (the multinomial
  law of the snapshot totals; the multiple hypergeometric law of a
  2 x 3 and a 3 x 3 table) within 0.19, 0.69 and 0.25 standard errors
  of the simulation (40 000 draws); over 200 steady series of five
  0.3 s snapshots (about 0.2 counts expected in each zero-delay bin),
  which the chi-square law refuses, at most 7 % of each test's p-values
  fell below 0.05; a pair that takes part from the fourth of six 2 s
  snapshots is flagged (window p < 0.01) in 20 of 40 runs, of which
  the chi-square law refuses 39; with many counts (example 19) the
  p-values agree with the chi-square ones within 0.004.
- Speed with the same results: the jitter blur equals the 0.15.0 code
  bit for bit on 40 sets of delays, lifetimes and jitters (scalars,
  arrays and broadcast arrays, lifetimes far below the jitter);
  `profile_likelihood_ci` gives the 0.15.0 interval of example 3 to
  3.5e-6, the gradient it gives its search equals central differences
  of its objective (relative error 3e-6, at 20 random points), and the
  independent Nelder-Mead checks of 0.12.0 pass.
- Fixes, each with a test that fails on 0.15.0: the inputs listed under
  "Corrections" are refused, a correlator bin of 16 785 409 pairs keeps
  its count, and `g2_three_level` takes an array of shelving times
  (each entry equal to the scalar result).

**Random starts and TCSPC pile-up** (new in 0.17.0)

- `expected_decay(n_cycles=...)` against a brute-force simulation of
  200 000 laser periods, each with Poisson numbers of decay and
  background photons of which only the first is timed: at 0.5 and 2
  photons per period on average the histogram passes a chi-square test
  (p > 0.001), and the expected counts add up to the share of periods
  with a photon, 1 - e^(-m), to 1e-6. With 1e12 periods it equals the
  model without pile-up to 1e-7.
- `fit_lifetime(n_cycles=...)` on such a simulation at 2 photons per
  period (true lifetime 5 ns): its 95 % interval holds 5 ns, its
  p-value is above 0.001 and its area is 2 photons per period within
  2.5 %, while the fit without `n_cycles` gives less than 3.5 ns and a
  p-value below 1e-6; a reversed delay axis gives the same lifetime to
  1e-5. Done once outside the test suite, over 900 histograms drawn
  from the exact law (multinomial over the first-photon bins) at 1
  photon per period, the 95 % intervals held the true lifetime in 842
  (93.6 %); the fit without pile-up on Poisson counts of the same size
  held it in 567 of 600 (94.5 %).
- `fit_model(n_random=...)`: on a model that fits (the coherent fit of
  example 10) the random starts end at the default fit (deviance within
  1e-4); on the three-level fit of example 10, 200 seeded random starts
  reach deviance below 313.6 with g2(0) within 0.01 of 0.68, where the
  default starts end above 340, and the same seed gives the same fit.
  Done once outside the test suite: with seeds 0 to 4 and 200 random
  starts each, every run reached 313.41 (3 to 5 of 206 starts each);
  with 60 random starts, 2 of 3 seeds did.

**Machine learning**

- An untrained convolutional or spiking network has a balanced
  accuracy below 0.7 (0.5 is chance); after
  150 training steps on simulated histograms its balanced accuracy on
  400 held-out sites is above 0.9, its training loss has halved, and
  its g2(0) error is below 0.7 times the untrained one.
- The soft actor-critic update learns a two-state, two-action problem
  with a known answer: Q-values within 0.1 of the rewards and the
  paying action chosen in each state.
- The graph encoder gives the same output (to 1e-6) for every
  numbering of the levels, passes finite gradients, and tells two
  platforms apart.
- `fisher_info_g2zero`: the scatter of the maximum-likelihood estimate
  over 300 simulated histograms is 1/I within 20 % (Cramer-Rao), and
  profiling out the other parameters gives less information.
- Shapes and interfaces of the networks, environment, baselines and
  replay buffer are checked as before; `load_fisequr` merges the parts
  of a series in synthetic files of its expected layout.
- The version matches the installed metadata and CITATION.cff; the
  core modules import with PyTorch blocked.
- The three tutorials run and print the numbers they quote (to 1 %, so
  that the check also holds with other NumPy and SciPy versions).

Not covered by tests: `TriageEnv` with a trained estimator and the
figures of the manuscript, and `load_fisequr` on the real data set.

## Corrections in earlier versions

**0.16.0 corrects these.**

- **Inputs that gave silent nonsense.** Up to 0.15.0 these were taken
  as given: `HBTConfig(tau_max=-60.5)` gave bins of negative width and
  `HBTConfig(sigma_irf=-0.3)` a model without jitter; a NaN
  `threshold` gave a verdict probability of 0 in `expected_posterior`
  and `certification_probability`, called every site not single in
  `analyze_histogram`, and made `required_acquisition_time` blame the
  confidence; a NaN Gamma prior made every result of `bayesian_g2`
  NaN; `WindowSPRT(g_reject=np.inf)` never decided (its evidence was
  NaN); `profile_likelihood_ci(g2_max=0)` returned an interval of NaN;
  `deadtime_throughput` with a dead time of -45 ns raised 100 kcps to
  100.4 kcps; `expected_histogram` with a negative time and
  `expected_hist_pulsed` with `g2_0=-1` gave negative mean counts;
  `normalize_g2` with an infinite click count gave g2 = 0 in every
  bin; `fit_pulsed` with a center outside the record fitted the wrong
  peak (g2(0) 0.29 for a true 0.12); `goodness_of_fit(n_boot=0)`
  returned the p-value 1.0; `fit_model` took `n_shoulders=-1` as 0.
  All are now refused with a message that says why (see "When it
  refuses").
- **Correlator counts above 2^24.** `correlate` and
  `correlate_start_stop` returned float32, which holds whole numbers
  exactly only up to 16 777 216: a bin with more pairs (a long run at
  high rates) was rounded, 16 785 409 pairs to 16 785 408. Such a
  histogram is now float64; every other histogram is float32 as before.
- **`g2_three_level` with an array of shelving times** failed ("The
  truth value of an array ... is ambiguous"); it now takes one.

**0.15.0 corrected these.**

- **The pulsed analysis at high laser rates.** Before the comb fit,
  `calibrate_comb` places the comb with windows of +-1.5 ns and +-3 ns,
  whatever the period. Below about 3 ns per period (above about
  330 MHz) those windows span a whole period, and the zero-delay peak
  was put in the wrong place. On noise-free data with g2(0) = 0.12 the
  fit then returned 0.000 at 400 MHz and at 1 GHz, and on a simulated
  400 MHz run with a true g2(0) of 0.6, `analyze_pulsed` said 0.000 and
  "single emitter", with no warning. The windows now shrink with the
  period: the fits return 0.1200, and the 400 MHz run gives 0.598 with
  the 95 % interval [0.507, 0.700]. At 6 ns per period and more nothing
  changes.
- **`fit_model` stopped short of its best fit.** Its objective was a
  number of the order of the total counts, on which the optimizer's
  relative stopping rule ends the search early (the same cause as the
  0.12.0 correction of `profile_likelihood_ci`). For a three-level site
  with the flat level pinned it returned g2(0) = 0.1751 where the best
  fit is 0.1733. It now reaches the best fit. The coherent fit of
  example 10 is unchanged; its rejected three-level fit now prints the
  p-value 2.2e-10 (was 8.3e-11).
- **Inputs accepted without a word.** `analyze_histogram` and
  `analyze_pulsed(method="area")` took a bootstrap level `ci` outside
  (0, 1): ci = -0.5 gave an interval whose low end lay above its high
  end. The peak-area analysis failed with an unrelated error on a
  decreasing delay axis. `simulate_photon_stream` gave fewer photons
  than asked for when the signal rate exceeded what the emitters give
  out (1.2e7 counts/s for 5e7 asked). The first and last are now
  refused, and a decreasing axis gives the same result as an increasing
  one.

**0.14.0 corrected this.**

- **A saturation fit that could not fit.** `fit_saturation` with
  `background="none"` and counts at zero power (the curve without dark
  counts is 0 there) returned, without intervals, `R_inf` = 429 and
  `P_sat` = 0.012 for counts whose fit with dark counts
  (`background="constant"`) gives 1974 and 190, with an infinite
  deviance and no explanation; with intervals
  it stopped with a NaN error from inside the interval search. It now
  refuses such data and names the cause.

**0.13.0 corrected these.**

- **The pulsed simulator cut its comb short.** `expected_hist_pulsed`
  added up the peaks only to one laser period beyond the recorded
  delays, so the tails of farther peaks were missing near the ends of
  the record. That is negligible for short lifetimes (below 4e-6 of the
  edge bins for 2 ns at 80 MHz) but not for long ones: the edge bins
  were 0.6 % low for 5 ns and 3.2 % low for 8 ns, and the comb fit of
  the noise-free 8 ns histogram gave g2(0) = 0.1031 (lifetime 7.65 ns)
  instead of 0.12. The comb now includes every peak whose tail reaches
  the record, and the fit returns 0.1200. The fit itself
  (`fit_pulsed`) was right; the simulated data were not.
- **Docstrings.** `fit_g2_histogram` and the module documentation
  called its fit Levenberg-Marquardt; with search limits, SciPy's
  `curve_fit` uses its trust-region reflective method. The docstring of
  `sparq.physics` said that the fast simulator models neither blinking
  nor dead time nor afterpulsing; it has modeled them since 0.10.0 and
  0.11.0.
- **Time tags that are not numbers.** `correlate` and
  `correlate_start_stop` left a NaN time tag out without a word; they
  now refuse tags that are not finite.

**0.12.0 corrected these.**

- **Profile-likelihood intervals were wrong.** `profile_likelihood_ci`
  minimized over the shelving time `tau2` in nanoseconds, a scale on
  which the optimizer hardly moved it from its start value (250 ns).
  It then measured the deviance from the smallest value on its grid
  of g2(0) (steps of 0.025) and drew the ends by straight lines
  between grid points. For the data of example 3 it gave
  [0.084, 0.126] with the flat level pinned and [0.067, 0.182] with it
  free; the profile computed independently gives [0.078, 0.124] and
  [0.064, 0.295]. The free interval was far too narrow. It now
  searches the lifetimes and the flat level on a log scale, writes the
  objective as half the Poisson deviance, and refines the best value
  and both ends between grid points. It takes two to three times as
  long as before (about 10 s for example 3).
- **Inputs that ran on.** `SPRTCertifier.update` accepted a NaN time
  step (the evidence became NaN and the test never decided) and
  negative counts; `deadtime_corrected_rate`, `signal_fraction` and
  `background_corrected_g2` returned NaN for NaN inputs; `fit_model`
  accepted an infinite `r_hat`. These are now refused.

**0.11.0 corrected these.**

- **Pulsed g2(0) too low when the peaks overlap.** The peak-area
  analysis, the default of `analyze_pulsed` up to 0.10.0, subtracts a
  background level taken more than 4.5 ns from every peak. With
  lifetimes that are not short compared with the laser period, the
  peaks' tails are still there, and the result is too low: on
  noise-free 80 MHz data with true g2(0) = 0.12 it gave 0.104 for a
  1 ns lifetime and 0.000 for 2 ns. The default is now a fit of the
  whole comb, which gives 0.120 for both (example 17). At periods
  below 9 ns the peak-area method returned NaN; it is now refused.
  With at most four peaks in the record, the zero-delay peak was
  always taken to be the first one; this is fixed.
- **Inputs accepted without a clear error.** `analyze_histogram`
  returned g2(0) = 1.0 (with `ok` False) for a negative acquisition
  time, and failed with unrelated errors for a zero time or NaN
  counts; `fit_g2_histogram` returned (1.0, False) for a histogram on
  another grid. These are now refused with a message that says why.

**0.10.0 corrected these.**

- **The two simulators disagreed.** The photon-by-photon simulator
  turned (`tau1`, `tau2`, `a`) into rates with an approximate formula,
  so its g2 was not the site's: for `tau1` = 8 ns, `tau2` = 100 ns,
  `a` = 1.5 the rates gave a shelving time of 43 ns instead of 100 ns.
  It now uses exact rates (`rates_for_params`), and a chi-square test
  against the fast simulator passes where the old rates fail it
  (p < 1e-6).
- **Blinking filled the dip in the fast simulator.** It added a flat
  level everywhere, including at zero delay, and switched the
  background off together with the emitter, unlike the
  photon-by-photon simulator. For the example of the tests the
  zero-delay value was 0.654 of the uncorrelated level instead of
  0.345. It is now the exact on/off-gate result, which matches the
  photon-by-photon simulator.
- **Model values at bin centers.** A correlator counts pairs anywhere
  in a bin, but the simulator and the fits used g2 at the bin center.
  On noise-free 1 ns bins of the README's site the fit then gave
  g2(0) = 0.086 instead of 0.0975. Both now average over the bin
  (`HBTConfig(bin_average=False)` restores the old behavior).
- **Re-binning.** Putting each input bin whole into one grid bin gave a
  ripple (for 0.3 ns input bins, grid bins of 3 and 4 input bins) and,
  even for 0.5 ns bins, a zero-delay bin centered 0.25 ns off the dip.
  On noise-free 0.3 ns data (true g2(0) 0.0975) the fit gave 0.180
  with "whole" and 0.087 with "split" without the singles rates, and
  0.095 and 0.098 with them. The
  default is now proportional sharing with the dip center found to a
  fraction of a bin, and the fits use the shared bins' true variance.
- **Heralded thermal formula.** The thermal branch returned
  `(4 CAR + 2)/(CAR + 1)^2`, the single-mode result written for the
  net ratio (C - A)/A, while the laser-pumped branch used the raw
  ratio C/A that the documentation described. Both now use C/A
  (`car_definition="net"` gives the net form). The formulas were also
  called lower limits; the exact detector model shows they are not
  (example 14).
- **The jitter blur failed for short lifetimes.** For a lifetime below
  about a seventh of the pair jitter (0.07 ns at the default 0.35 ns
  per detector) the blurred exponential lost all precision (0 instead
  of 0.080 at zero delay for 0.05 ns) and turned to NaN far from zero
  delay, so the simulator returned NaN bins. It is now computed with
  the scaled error function and matches a brute-force convolution.
- **Analysis windows beyond the data.** When the recorded delays did
  not reach the analysis window's edges around the dip (a +-60 ns
  record with a cable delay, analyzed with the default +-60.5 ns
  window), the outer grid bins were left empty or partly empty and the
  fit was wrong without a warning. This is now refused, with the
  largest window that fits. The dip is also found differently: as the
  most significant local minimum (below both sides) over a range of
  widths, then refined by the symmetry of g2. The 0.9.1 smoothed
  minimum missed a dip narrower than a bin inside a bunching peak by
  tens of ns. The bootstrap now also locates the dip anew in each copy,
  so its interval includes the uncertainty of the dip position.
- **README claims based on one lucky run.** 0.9.1 said the analysis
  was within 0.1 (one emitter) and 0.12 (two) of the truth, from a
  single seeded run each; over 40 runs the histogram-only fit missed
  by more than 0.12 in about a fifth of them. The claims now come from
  many runs, with and without the singles rates (example 1).

**0.9.1 fixed three silent failures.** `correlate` accepted unsorted
stop tags and lost most pairs; `analyze_histogram` accepted data
binned more coarsely than its grid and returned a wrong g2(0); and
`load_timetags_csv` read a one-column file with two rows as one tag.
All three are now refused.

**0.6.0 changed the fit model.** Before 0.6.0 the fit and the profile
likelihood used the form `1 - d e1 + a e2` with `d` capped at 1. That
biased g2(0) upward for any emitter with a strong shoulder. Both now
use the physical form (the dip depth multiplies both exponentials),
and both include the instrument response, so they estimate the
jitter-free g2(0).

The full history is in [CHANGELOG.md](../CHANGELOG.md).
