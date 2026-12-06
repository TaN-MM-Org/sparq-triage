# Limits, and when it refuses

## When it refuses, and why

`sparq` raises a `ValueError` instead of guessing when:

- delays and counts differ in length or are not 1-D, or counts are
  negative, or either holds a NaN or infinity, or `T_s` is not a
  positive number (`analyze_histogram`, `analyze_pulsed`);
  `singles_cps` is not one or two positive rates; `ci` lies outside
  (0, 1) when a bootstrap interval is asked for (from 0.15.0);
- `fit_g2_histogram` and `profile_likelihood_ci` get a histogram whose
  length is not `cfg.n_bins`, counts that are negative or not finite,
  or a `T_s` or `r_hat` that is not a positive number;
- `fit_pulsed` gets delays that are not strictly increasing or
  decreasing, a record shorter than three laser periods, no counts,
  `T_s` without `singles_cps` or the reverse, or a non-positive
  `t_rep` or `sigma_pair`; `analyze_pulsed` an unknown `method`, or
  fit options with `method="area"`; `g2_peak_area` a period so short
  that no delay lies 4.5 ns from every peak (use the fit);
- `expected_histogram` gets `afterpulse_p` outside [0, 1] or a
  non-positive `afterpulse_tau_ns`; `expected_hist_pulsed` a lifetime
  `tau_e` or period `t_rep` that is not positive and finite, a negative
  `sigma_pair` or a non-finite `center_off` (from 0.13.0);
- the data's bins are wider than the analysis grid's bins, which would
  leave grid bins empty or invent resolution (`rebin_real`, and so
  `analyze_histogram`; pass a coarser `cfg`); the analysis window
  centered on the dip reaches beyond the recorded delays (the message
  gives the dip position and the largest `tau_max` that fits);
  `method="split"` gets delays that are neither increasing nor
  decreasing;
- a `t1_bounds` / `t2_bounds` range is not `(low, high)` with
  0 < low < high, or a string other than `"auto"`;
- a histogram has too few counts to profile, or `c0_prior` is not a
  pair of positive, finite numbers (`profile_likelihood_ci`, and the
  same checks in `fit_g2_histogram`, `fit_model` and
  `bayesian_g2_model`); `profile_likelihood_ci` also refuses a `level`
  outside (0, 1) and fewer than 3 grid points;
- `check_stationarity` gets fewer than two snapshots, snapshots not on
  the grid `cfg`, negative or non-finite counts, durations that are
  not positive, or so few counts that a test would have an expected
  count below `min_expected` (default 5; `method="monte_carlo"` needs
  no such count, from 0.16.0, example 26);
- `bayesian_g2` gets a histogram of the wrong length, negative or
  non-finite counts, a grid with no bin centered on zero, an even or
  too-wide central window, an empty reference window, windows that
  overlap, or a prior with shape <= 0 or rate < 0; `G2Posterior.mean`
  when the mean does not exist (almost no far counts), and quantile or
  interval levels outside (0, 1);
- `fit_model` gets an unknown model, a fixed parameter the model does
  not have, a `T_s` or `r_hat` that is not positive and finite, or a
  `level` outside (0, 1) (from 0.15.0); `bayesian_g2_model` a
  histogram of the wrong length, no counts, or `a_max` <= 0;
- `SPRTCertifier` gets error rates outside (0, 1), a hypothesis with
  zero expected counts in some bin, data on a different grid, negative
  or non-finite counts, or a time step that is not a positive number; `WindowSPRT` error rates outside (0, 1),
  `g_accept` not below `g_reject`, a grid with no bin centered on zero,
  windows that are empty or overlap, or negative or non-finite counts;
- `site_from_numbers` gets non-positive or non-finite times or rate,
  a negative `a`, `rho` outside (0, 1], or a non-integer or zero
  emitter count; `expected_posterior` and `certification_probability`
  a non-positive time;
- `required_acquisition_time` and `assured_acquisition_time` get a
  confidence or assurance outside (0, 1) or a bad `t_max_s`, a site
  whose window g2 is not below the threshold (no run can certify it;
  example 4), or a target not reached within `t_max_s` (the message
  gives the probability reached);
- `background_corrected_g2` gets `rho` outside (0, 1], a `g2_meas`
  or interval that is not finite, an interval with low > high, or a
  `rho_ci` that reaches 0 or does not contain `rho`;
  `signal_fraction` negative or non-finite rates or a zero total;
  `signal_fraction_from_counts` counts that are negative or not whole,
  times that are not positive, no counts on the emitter, or a
  background rate not below the rate on the emitter;
  `deadtime_corrected_rate` negative or non-finite inputs or a
  measured rate at or above `1/tau_d` (example 6);
  `expected_histogram` a negative dead time;
- `rates_for_params` gets `tau2` not above `tau1` (with `a` > 0), a
  negative `a`, or a pump fraction for which no rates exist (the
  message names the smallest that works); `simulate_photon_stream`
  gets a site for which no three-level rates exist (for example
  `tau2` not above `tau1` with `a` > 0), or a signal rate above what
  its emitters give out even if every photon were detected (from
  0.15.0);
- `heralded_g2_limit` gets a raw CAR below 1 + 1/K (1 for
  laser-pumped, 2 for thermal) or not finite, an unknown `statistics`
  or `car_definition`, or a non-positive `modes`; `car_for_purity` a
  target outside (0, 1] (laser-pumped) or (0, 1.5] (thermal);
  `heralded_source` efficiencies outside (0, 1], dark-count
  probabilities outside [0, 1), or a non-positive `mu`;
- a histogram file has the wrong header, a row without exactly two
  fields, fewer than 5 bins, non-finite values, negative counts or a
  delay axis that is not strictly increasing (`load_hbt_csv`);
  `save_hbt_csv` gets arrays of unequal length or fewer than 5 bins;
- a time-tag file is empty, does not have two columns, has non-finite
  entries or unknown channels (`load_timetags_csv`; use `channel_a`,
  `channel_b` to map your numbering); `save_timetags_csv` gets arrays
  of different shapes;
- a PTU file does not start with `PQTTTR`, has an unknown tag or
  record type, or ends before the number of records its header gives
  (`read_ptu`); a requested channel has no events
  (`load_ptu_timetags`, which names the channels that do);
  `save_ptu_t2` gets times that are negative or not increasing,
  channels out of range, or a T3 record type;
- time tags are not sorted in time: the stop tags `t_b` for
  `correlate`, both channels for `correlate_start_stop`;
- `normalize_g2` gets a histogram of the wrong length, negative or
  non-finite counts, click counts that are not positive, or a
  non-positive time; `correlate` and `correlate_start_stop` time tags
  that are not finite (from 0.13.0);
- `fit_saturation` gets powers or counts that are not finite, negative
  powers, counts that are negative or not whole, counting times that
  are not positive, arrays of different lengths, fewer distinct powers
  than the curve's parameters plus one (5 with the default background),
  no positive power, no counts, an unknown `background` or `interval`,
  or a `level` outside (0, 1); `saturation_from_rates` rates that are
  not positive (`k_es` may be 0);
- `fit_saturation` also refuses counts at zero power with
  `background="none"`, a curve that is 0 there (from 0.14.0);
- `fit_lifetime` gets delays that are not finite or not strictly
  increasing or decreasing, fewer than 5 bins (or too few for the
  parameters), counts that are negative, not finite or all zero, arrays
  of different lengths, a `t_rep` that is not a positive number, a
  negative or non-finite `sigma_irf`, a non-finite `t0`, an
  `n_components` other than 1 or 2, or a `level` outside (0, 1);
  `expected_decay` lifetimes that are not positive, negative areas or
  background, or a different number of areas and lifetimes; with a
  measured response (`irf`, from 0.15.0) both also refuse a response
  of another length, with negative or non-finite counts or none, one
  given together with `sigma_irf`, and bins of unequal width;
- `window_g2_ci` gets what `bayesian_g2` refuses, counts that are not
  whole, or no counts in either window; `count_ratio_ci` counts that
  are negative or not whole, both counts zero, bin numbers that are not
  positive, a `level` outside (0, 1) or a threshold that is not
  positive;
- `register_platform` gets something that is not a `Platform`, a name
  already in use (unless `overwrite=True`), a range with low > high,
  non-positive bounds (negative ones for `a_rng`), `rho` outside (0, 1]
  or a blinking probability outside [0, 1];
- `load_fisequr` is not given an existing data directory.

From 0.16.0 also these, which up to 0.15.0 were taken as given: most
gave a wrong answer without a word, a few an unrelated error (the
"Corrections" section and the changelog say what each gave):

- `HBTConfig` with a `tau_max` that is not positive and finite, an
  `n_bins` that is not a whole number of at least 1, or a `sigma_irf`
  that is negative or not finite;
- a `threshold` that is not finite (`analyze_histogram`,
  `analyze_pulsed`, `G2Posterior.prob_below`) or not positive and
  finite (`expected_posterior`, `certification_probability` and the two
  planners); a Gamma prior that is not finite (`bayesian_g2`,
  `certification_probability`); `WindowSPRT` values `g_accept` or
  `g_reject` that are not finite; `site_from_numbers` with
  `n_emitters=True`;
- `profile_likelihood_ci` with a `g2_max` that is not positive;
  `goodness_of_fit` with an `n_boot` that is not a whole number of at
  least 1; `fit_model` with an `n_shoulders` that is not a whole number
  of at least 0;
- `expected_histogram` with a negative or non-finite `T_s`;
  `simulate_photon_stream` with a `T_s` that is not positive;
  `deadtime_throughput` with a negative or non-finite dead time or rate;
  `normalize_g2` with click counts that are not finite;
- `expected_hist_pulsed` with a `g2_0` or `bg_frac` that is negative, a
  `rate_cps` or `T_s` that is not positive, an `a` below -1 or a `tau2`
  that is not positive (all must be finite); `fit_pulsed` with a
  `center` outside the record or not finite;
- `fit_saturation` with an `overdispersion` that is not True or False;
  `check_stationarity` with an unknown `method`, and with
  `method="monte_carlo"` an `n_sim` below 1 or counts that are not
  whole.

## Limits

- Fits describe the three-level dip, several shoulders, or a
  coherently driven two-level emitter. Other shapes are not modeled;
  the fit p-value shows when a model does not describe the data, but
  cannot say which model would.
- A histogram alone pins g2(0) only loosely when the shoulder is slow
  compared with the window; give the detectors' singles rates. The
  warning about search limits catches most, not all, of the fits that
  go wrong this way.
- `"auto"` widens the lifetime ranges within fixed hard limits
  (1e-3 ns to 10 or 100 times the window).
- The dip is found automatically only when it stands out from the
  noise: in a check at about 7 counts per 0.5 ns bin, 2 of 20 runs of
  a 15 ns dip were placed more than 3 ns off (7 of 20 at 2 counts per
  bin). A dip about one bin wide can be lost in a long record even at
  high counts (a 0.5 ns dip on 1 ns bins in a +-500 ns record: 5 of 40
  runs at 170 counts per bin). A misplaced dip can make a pair or
  three emitters look like a single emitter. In every such run of
  these checks `locate_dip` reported the dip as unclear and
  `analyze_histogram` warned; the bootstrap, which locates the dip
  anew in each copy, then gives a wide interval. Heed the warning and
  pass `center` from a longer run or a calibration. Its refinement assumes a symmetric g2, which
  detectors with asymmetric timing jitter would break. The data must
  cover the analysis window around the dip.
- The fit p-value of `analyze_histogram` is approximate and errs on the
  large side; `fit_model` on native bins gives a calibrated one. Split re-binning makes
  neighboring grid bins share input bins, so the Poisson-count tools
  (`bayesian_g2`, `fit_model`, `bayesian_g2_model`, `WindowSPRT`)
  should get native bins or bins merged whole.
- `bayesian_g2` and `WindowSPRT` work with the window-averaged g2, an
  upper bound on g2(0). The g2(0) posterior of `bayesian_g2_model` is
  sampled, and its width depends on the stated priors when the flat
  level is free.
- The planners use the Bayesian verdict of `bayesian_g2`; the assured
  time holds for the Poisson scatter of runs of a site whose
  parameters are as given.
- `SPRTCertifier`'s error rates are exact only if its two hypotheses
  are known exactly; `WindowSPRT` has guaranteed bounds but tests the
  window g2.
- The heralded-source model assumes pair numbers from independent
  thermal modes, perfectly correlated signal and idler, independent
  losses and click/no-click detectors, and no detector dead time.
- The fast simulator's dead time changes the rates only (not the shape
  of g2); the photon-by-photon simulator changes both. Its afterpulsing
  follows the photon-by-photon detector chain (afterpulses are not
  themselves blocked by dead time and give no further afterpulses) and
  leaves the jitter out of the afterpulse terms. The analysis tools
  do not model afterpulsing: like background light, it raises the
  measured g2(0).
- `profile_likelihood_ci` takes about 2 s for a 121-bin histogram on a
  busy 2-core machine (about 8 s up to 0.15.0, on the same machine).
  Its interval is that of the three-level model within the search
  ranges; when a nuisance parameter ends on a range limit (a warning
  says so), check the interval with a wider range, as in example 3.
- `fit_model` searches locally from its default starts. When a model
  fits badly its likelihood has several minima, and which one the
  search ends in depends on the SciPy version (example 10: deviance
  345.74 with SciPy 1.18, 348.81 with SciPy 1.10), and neither is the
  best (313.41). `n_random` (new in 0.17.0) adds seeded random starts
  and found that minimum in each of 5 seeds with 200 starts (example
  28), but random starts make finding the best minimum likely, not
  certain: there only 3 to 5 of 206 starts got there, and `n_at_best`
  reports how many did. The g2(0) of a rejected model means nothing,
  whichever minimum it comes from. The interval for g2(0) (`level`)
  belongs to the chosen model, and it is followed outward from the
  best fit by local searches too.
- `check_stationarity` uses the chi-square law of its statistics, which
  needs at least about 5 expected counts per cell; it refuses smaller
  counts instead of guessing. With `method="monte_carlo"` it needs no
  such count, but its p-values are random to within about
  sqrt(p (1 - p) / n_sim), and with few counts it often misses a
  change (example 26: 23 of 40 runs flagged). It tells that the source
  changed, not how, and a change slower than the whole run, or faster
  than one snapshot, is not seen.
- The rho interval of `signal_fraction_from_counts` assumes that the
  background beside the emitter equals the background on it.
- `fit_saturation` assumes the curve `R_inf P/(P + P_sat) + b P + d`
  (continuous excitation, a pump rate proportional to the power, and
  background light proportional to the power) and Poisson counts. Its
  intervals are too narrow when the points scatter more than that, for
  example from a drifting focus; a small p-value warns of it, and
  `overdispersion=True` widens them by the scatter measured about the
  fit (example 25). That assumes the same extra scatter factor at every
  power; a drift adds scatter that grows with the counts, so the
  widened intervals are close to, not exactly at, their stated level
  (in simulations 94 % to 98 % for a 95 % interval). `P_sat` and
  `R_inf` are bounded only when the powers reach well into saturation.
- `window_g2_ci` and `count_ratio_ci` give exact but conservative
  intervals (they cover at least as often as the level says), and like
  `bayesian_g2` they are for the window g2, an upper bound on g2(0)
  when the dip is wider than the window.
- `fit_lifetime` assumes decays that are exponential (one or two
  lifetimes), a flat background and Poisson counts, and an instrument
  response that is either Gaussian or given as measured (`irf`). A
  response with a slower tail than a Gaussian needs `irf`; without it,
  with enough counts, the p-value shows the misfit. A measured response
  must be on the same equal bins as the decay, is taken to hold its
  counts spread evenly within each bin (fine when the bins are narrow
  compared with it), and its own counting noise is not in the
  intervals (record it with many more counts than the decay). High
  count rates distort a TCSPC histogram. `n_cycles` (new in 0.17.0)
  models the pile-up of independent photons (many emitters, an
  ensemble, laser light) when at most the first photon of each period
  is timed, which needs the number of periods and bins that start at
  the laser pulse (example 27). Not modeled: a dead time shorter than
  the rest of the period, which lets a second photon of a period be
  timed, and the photons of a single emitter, which gives at most one
  per pulse (so its own photons do not pile up). A decay much longer
  than the period looks flat
  and is taken for background, and one much shorter than the jitter
  cannot be told apart from it: the interval is then open on that side
  and a warning is issued. The decay's rise must be in the record. The
  search starts from lifetimes between the bin width and the record
  length (or the period) and is local from there; with two lifetimes
  the likelihood can have more than one minimum, and a component far
  outside that range is not looked for.
- The pulsed comb fit assumes that every peak, the zero-delay one
  included, has the same shape (a two-sided exponential blurred by
  Gaussian jitter) and that the background under the comb is flat;
  its p-value shows when the peaks do not fit that shape. Its 95 %
  intervals covered the truth in 91 % to 94 % of simulated runs, a
  little below 95 %. With `envelope=True` and no singles rates the
  interval often stays open above. The fit takes about a second, and
  the interval a few seconds more. It is tested at laser periods from
  1 ns to 12.5 ns (1 GHz to 80 MHz).
- PTU reading was checked against two independent readers on files
  written from PicoQuant's format description, not on files recorded
  by hardware. Other vendors' binary formats are not read; export
  them to the two-column CSV format.
- The machine-learning tests check that the networks learn on the
  simulator and that the agent's update solves a small problem with a
  known answer; they do not check the performance figures of the
  manuscript.
