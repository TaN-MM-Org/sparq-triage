# What is in the package

Everything below except the last group is importable straight from
`sparq`. Each function's docstring (`help(sparq.bayesian_g2)`, for
example) gives its inputs, units and conventions.

**Analysis core: measured data** (NumPy and SciPy only)

- `analyze_histogram`: g2(0) of a CW (continuous laser) histogram
  with a bootstrap interval, the fit's p-value and a check of the
  search limits (examples 1 and 9). `analyze_pulsed`: the same for
  a pulsed-laser histogram, by a fit of the whole comb (default) or
  from peak areas (example 17). `fit_pulsed`: that comb fit, with a
  profile-likelihood interval and a p-value; `peak_cdf`: the share
  of one peak below a given delay.
- `fit_g2_histogram`: the model fit that `analyze_histogram` runs
  once per copy; returns `(g2_0, ok)`, and with `return_details=True`
  the fitted parameters, which of them sit on a search limit, and the
  g2(0) of a refit with those limits ten times wider.
- `t1_bounds` / `t2_bounds` (arguments of `analyze_histogram`,
  `fit_g2_histogram`, `profile_likelihood_ci`): the ranges, in ns,
  searched for `tau1` and `tau2`, or `"auto"`.
- `profile_likelihood_ci`: model-based interval for g2(0), with
  optional `c0_prior` (example 3).
- `bayesian_g2`, `G2Posterior`: the exact posterior of the raw
  central-window g2 (example 2). `bayesian_g2_model`,
  `ModelPosterior`: the sampled posterior of g2(0) itself
  (example 11).
- `fit_model`, `goodness_of_fit`, `g2_model`,
  `exp_conv_gauss_complex`: other dip shapes and their p-values
  (example 10); `goodness_of_fit` gives a p-value by simulation, and
  `fit_model(level=...)` a profile-likelihood interval for g2(0)
  under any of the models, and `fit_model(n_random=...)` adds seeded
  random starts for a likelihood with several minima (example 28).
- `SPRTCertifier`: sequential test between two emitter models
  (example 5). `WindowSPRT`: sequential test with no emitter model
  (example 13).
- `load_hbt_csv`, `save_hbt_csv`: the `delay_ns,counts` file format.
  `rebin_real`: re-bins a histogram onto the analysis grid, centered
  on the dip (`method="split"` shares each input bin between the grid
  bins it overlaps; `"whole"` is the 0.9.1 method).
  `robust_flat_rate`: the singles rate implied by the median of the
  far bins. `locate_dip`: where the dip is and whether it stands out
  clearly (`analyze_histogram` warns when it does not).
- `background_corrected_g2`, `signal_fraction`,
  `deadtime_corrected_rate`: closed-form corrections (example 6).
  `signal_fraction_from_counts` gives rho from counter readings on
  and beside the emitter, with an exact interval, for
  `background_corrected_g2(rho_ci=...)` (example 20).
- `check_stationarity`: whether a series of snapshots comes from a
  source that did not change (example 19); with
  `method="monte_carlo"` also for snapshots with few counts
  (example 26).
- `window_g2_ci`, `count_ratio_ci`: the window g2 (or any ratio of
  two counts) with an exact confidence interval and the exact test of
  "g2 >= 0.5" (example 22).
- `fit_saturation`, `saturation_curve`, `saturation_from_rates`: the
  saturation curve: count rate against excitation power, fitted with
  intervals for `R_inf` and `P_sat` (example 21 and the first tutorial),
  and with `overdispersion=True` intervals that allow for counts that
  scatter more than Poisson counts (example 25).
- `fit_lifetime`, `expected_decay`: the excited-state lifetime (one or
  two) from a TCSPC decay histogram, with intervals, and the model's
  mean counts, with a Gaussian instrument response (example 23 and the
  third tutorial) or a measured one (`irf`, example 24), and with
  `n_cycles` the pile-up of independent photons at high count rates
  (example 27).
- `load_timetags_csv`, `save_timetags_csv`, `correlate`,
  `correlate_start_stop`, `normalize_g2`: time tags to g2
  (example 7). `read_ptu`, `load_ptu_timetags`, `save_ptu_t2`:
  PicoQuant PTU files (example 15).
- `site_from_numbers`, `expected_posterior`,
  `required_acquisition_time`, `certification_probability`,
  `assured_acquisition_time`: measurement planning (examples 4 and
  12).
- `heralded_g2_limit`, `car_for_purity`, `heralded_source`,
  `heralded_from_car`: heralded sources (examples 8 and 14).

**Analysis core: models and simulators**

- `g2_three_level`: the ideal model above. `g2_measured`: the same
  with several emitters, background and instrument response.
  `g2_zero`: g2(0) of a site with no instrument response.
  `site_g2`: the g2 the fast simulator uses for a site (with
  blinking).
- `HBTConfig`: the histogram grid (`tau_max`, `n_bins`, `sigma_irf`,
  `bin_average`; `bin_width`, `bin_centers`, `bin_nodes`).
- `EmitterSite`: one site (`params` dict and `n_emitters`; `g2_0`,
  and `is_good` = g2(0) < 0.5, brighter than 60 kcps and not
  blinking).
- `Platform`, `PLATFORMS`, `register_platform`, `sample_site`:
  parameter ranges per emitter type. Four are built in: NV, hBN, GaN
  and SiV. Their ranges are described in the source as anchored to
  published photophysics, with the citations in the manuscript; the
  package itself does not list them. `register_platform` adds your own.
- `expected_histogram`, `sample_histogram`, `sample_event_stream`:
  the fast simulator: the mean histogram (with exact blinking and
  optional dead time and afterpulsing), Poisson draws from it, and the
  same split into
  time slices. `mean_detected_rate_cps`, `deadtime_throughput`: the
  rates it uses.
- `simulate_photon_stream`, `DetectorImpairments`: a slower
  photon-by-photon simulator with optional detector jitter, dead time
  and afterpulsing, and blinking.
- `liouvillian`, `steady_state`, `g2_exact`, `effective_params`,
  `rates_for_params`, `rates_from_site`: an exact three-level
  rate-equation model of the emitter. `rates_for_params` gives rates
  whose g2 is exactly a given (`tau1`, `tau2`, `a`); the
  photon-by-photon simulator uses it.
- `expected_hist_pulsed`, `peak_shape`, `calibrate_comb`,
  `g2_peak_area`: the pulsed-laser simulator, the location of the
  zero-delay peak, and the peak-area analysis of
  `analyze_pulsed(method="area")` (default repetition period 12.5 ns,
  i.e. 80 MHz).
- `__version__`.

**Machine-learning layer** (needs the `ml` extra; import the modules
explicitly)

- `sparq.estimators`: a 1-D convolutional network (a standard
  pattern-recognizing neural network) on histograms (`HistCNN`,
  `TriageCNN`), a spiking neural network (whose model neurons pass
  on-off pulses, suited to data arriving over time) on time-sliced
  data (`SpikingG2Net`), their training loops and `evaluate`.
- `sparq.twin_torch`: a differentiable version of the simulator, as
  a function of laser power and window width, and
  `fisher_info_g2zero`.
- `sparq.rl_env`: a simulated field of sites to triage (`TriageEnv`):
  at each site the agent measures a little longer (three dwell
  times), rejects the site or certifies it. Also two simple fixed
  strategies to compare against. `sparq.sac_per`: a soft
  actor-critic agent, a standard reinforcement-learning method that
  learns such decisions by trial and error (Haarnoja et al., ICML
  2018; discrete-action variant: Christodoulou, arXiv:1910.07207),
  with prioritized replay, which re-uses past experience and replays
  the most surprising steps more often (Schaul et al., ICLR 2016).
- `sparq.gnn`: a graph encoder, that is, a neural network that turns an
  emitter's energy-level diagram into a list of numbers (Gilmer et
  al., 2017).
- `sparq.datasets`: batch generators for training (NumPy only) and
  `load_fisequr`, a loader for a public quantum-dot data set (see
  [Where it comes from](../README.md#where-it-comes-from)).
