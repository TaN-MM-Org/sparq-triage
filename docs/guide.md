# Words, units and conventions

## A short guide to the words used here

- **HBT experiment** (Hanbury Brown and Twiss): the light is split
  onto two detectors, A and B, and every pair of clicks is sorted by
  the time between them (the **delay**, in nanoseconds).
- **Coincidence histogram**: the count of click pairs in each small
  delay interval (**bin**). By default the package uses 121 bins of
  1 ns, from -60.5 ns to +60.5 ns (`HBTConfig`).
- **Flat level, accidentals**: two detectors that see unrelated
  light still fire together by chance. This chance rate sets the
  **flat level** of the histogram far from zero delay.
- **g2(tau)**: the histogram divided by that flat level. It is 1 for
  unrelated clicks. **g2(0)**, its value at zero delay, is the key
  number: 0 for a perfect single emitter, 1 - 1/N for N equal
  independent emitters (0.5 for two). The usual rule, used throughout
  this package, is that g2(0) below 0.5 means "single emitter".
- **Antibunching time** `tau1`: how fast the dip closes around zero
  delay. **Shelving (bunching) time** `tau2` and **amplitude** `a`:
  many emitters sometimes park in a dark state; this lifts g2 above 1
  (a "shoulder") at delays around `tau2`. The model used is
  `g2(tau) = 1 - (1 + a) exp(-|tau|/tau1) + a exp(-|tau|/tau2)`.
- **Signal fraction** `rho`: the share of detected light that comes
  from the emitter, S/(S+B). Unrelated background light makes the dip
  shallower: `g2_meas = 1 + rho^2 (g2_true - 1)`.
- **Instrument response (IRF)**: detector timing jitter. It blurs
  the dip, so the raw histogram shows a shallower dip than the
  emitter really has. The fits include it (`sigma_irf`, 0.35 ns per
  detector by default).
- **Time tags**: the raw list of (detector channel, click time)
  pairs that a time-tagging card records.
- **Site**: one candidate spot on a sample, described in code by an
  `EmitterSite`.
- **Twin**: the package's simulator of the HBT experiment. It is
  used to test the analysis against a known truth.
- **Confidence interval, credible interval**: a range that should
  hold the true value with a stated probability. **Bootstrap**,
  **profile likelihood** and **Bayesian posterior** are three standard
  ways to get one; the package offers all three. A **posterior
  probability** such as P[g2 < 0.5] is the probability, given the data,
  that the value lies below 0.5.
- **SPRT** (sequential probability ratio test): a test that looks at
  the data as it arrives and stops as soon as the evidence is strong
  enough.
- **Heralded source**: a source that makes photons in pairs; detecting
  one photon announces ("heralds") the other. **CAR**
  (coincidence-to-accidental ratio) is its usual quality number: the
  coincidences between the two detectors in the same time window
  divided by those between different windows (the accidentals). Some
  papers subtract the accidentals first ("net" CAR, one less).
- **Bin average**: a correlator counts every pair whose delay falls
  anywhere in a bin, so a bin's expected count is g2 averaged over the
  bin, not g2 at the bin's center. The package uses the average.
- **Goodness of fit, p-value**: the chance that data really drawn
  from the fitted model would fit at least this badly. A p-value near
  0 means the model does not describe the data.
- **PTU file, T2 and T3 mode**: PicoQuant's time-tag file format. In
  T2 mode every click has an absolute time; in T3 mode it has a laser
  pulse number and a delay after that pulse.
- **Dead time**: after a click a detector is blind for a while (tens
  of ns for common single-photon detectors).
- **Afterpulse**: a false click that a detector sometimes gives some
  time after a real one. `afterpulse_p` is the chance of one per click.
- **Pulsed excitation, comb**: with a pulsed laser the emitter gives
  at most about one photon per pulse, so the histogram is a row of
  peaks, one per laser period (`t_rep`, 12.5 ns at 80 MHz). g2(0) is
  the area of the peak at zero delay divided by that of the other
  (side) peaks.
- **Poisson counts, standard error**: counts of random, independent
  clicks follow the Poisson distribution: a bin that expects N counts
  scatters by about sqrt(N) from run to run. The standard error of an
  average is how much that average itself scatters.
- **Reduced chi-square**: the average of (deviation / expected
  scatter)^2 over all bins; it is close to 1 when the scatter of the
  data matches the stated error bars.
- **Emitter types** named in the code: **NV** (nitrogen-vacancy center
  in diamond), **SiV** (silicon-vacancy center in diamond), and defects
  in **hBN** (hexagonal boron nitride) and **GaN** (gallium nitride).

## Install, requirements and units

```
pip install sparq-triage        # analysis core: NumPy and SciPy only
pip install sparq-triage[ml]    # adds PyTorch for the machine-learning layer
```

It needs Python 3.10 or newer, NumPy 1.24 or newer and SciPy 1.10 or
newer. The `ml` extra adds PyTorch 2.0 or newer. `import sparq` and
everything listed under "Analysis core" below work without PyTorch.

Units:

- delays, lifetimes (`tau1`, `tau2`, `tau_e`), bin widths, IRF widths,
  dead times, afterpulse delays and laser periods (`t_rep`):
  nanoseconds (ns);
- acquisition times (`T_s`): seconds;
- count rates: `rate_kcps` in an `EmitterSite` is kilocounts per
  second, summed over both detectors; `r_hat` and `rate_cps` in
  results are counts per second, also summed over both detectors;
  `deadtime_corrected_rate` takes one detector's rate in counts per
  second;
- g2, `a`, `rho`, CAR: no unit.
