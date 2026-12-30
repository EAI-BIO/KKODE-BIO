"""
Bayesian-model tests for kkode_engine.py (added after external biostatistics review).
Same style as test_kkode_engine.py: synthetic data with a KNOWN planted truth.
Run:  python test_kkode_bayesian.py
Requires pymc and arviz. Each test takes roughly 20-60 seconds.
"""
import sys, traceback, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
import kkode_engine as ke
from kkode_engine import KKodeApexEngine

BASE = pd.Timestamp("2020-01-01")


def make_log_cohort(n=40, slope=0.5, floor_threshold=None, seed=7):
    """log y = a - b t with patient random intercept/slope; optional floor censoring."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n):
        a = 2.0 + rng.normal(0, 0.4)
        b = -slope + rng.normal(0, 0.15)
        for v in range(6):
            t = v * 0.5
            y = float(np.exp(a + b * t + rng.normal(0, 0.15)))
            if floor_threshold is not None and y < floor_threshold:
                y = floor_threshold   # a floored reading is recorded AT the floor
            rows.append({"patient_id": f"P{p}", "visit_date": BASE + pd.Timedelta(days=int(t * 365.25)),
                         "ez": max(y, 0.05)})
    return pd.DataFrame(rows)


def make_engine(df, floor=0.05):
    e = KKodeApexEngine(df, "ez", measurement_floor=floor, dayfirst=False)
    e.clean_and_transform()
    return e


def test_bayesian_recovers_planted_slope_and_converges():
    e = make_engine(make_log_cohort(slope=0.5, seed=7))
    r = e.fit_bayesian_censored_nlme(model="Log-Exponential")
    assert "error" not in r, r
    assert r["convergence_ok"], r
    assert r["r_hat_max_all_parameters"] < 1.01 and r["ess_bulk_min"] > 400 and r["ess_tail_min"] > 400, r
    assert r["n_divergences"] == 0, r
    lo, hi = r["population_mean_decay_rate_95pct_hdi"]
    assert lo <= 0.5 <= hi, (lo, hi)
    assert abs(r["population_mean_decay_rate"] - 0.5) < 0.05, r["population_mean_decay_rate"]


def test_bayesian_recovers_slope_with_floor_censoring():
    df = make_log_cohort(slope=0.6, floor_threshold=3.0, seed=11)
    assert (df.ez <= 3.0).mean() > 0.2, "test needs heavy censoring"
    e = make_engine(df, floor=3.0)
    r = e.fit_bayesian_censored_nlme(model="Log-Exponential")
    assert "error" not in r and r["convergence_ok"], r
    assert r["n_censored_observations_included"] > 0
    lo, hi = r["population_mean_decay_rate_95pct_hdi"]
    assert lo <= 0.6 <= hi, (lo, hi)


def test_halfnormal_and_halfcauchy_priors_agree():
    e = make_engine(make_log_cohort(slope=0.5, seed=7))
    s = e.compare_prior_sensitivity(model="Log-Exponential", run_prior_predictive=False)
    a, b = s["runs"]["halfnormal"], s["runs"]["halfcauchy"]
    assert "decay_rate" in a and "decay_rate" in b, s
    assert a["convergence_ok"] and b["convergence_ok"], s
    assert s["difference_as_fraction_of_hdi_width"] < 0.10, s


def test_prior_predictive_check_is_reported_and_priors_are_plausible():
    e = make_engine(make_log_cohort(slope=0.5, seed=7))
    r = e.fit_bayesian_censored_nlme(model="Log-Exponential")
    pp = r["prior_predictive_check"]
    assert pp and "error" not in pp, pp
    assert pp["fraction_within_plausible_range"] > 0.8, pp


def test_sensitivity_run_does_not_overwrite_stored_results():
    e = make_engine(make_log_cohort(slope=0.5, seed=7))
    e.bayesian_censored_nlme_results = {"sentinel": True}
    e.compare_prior_sensitivity(model="Log-Exponential", run_prior_predictive=False)
    assert e.bayesian_censored_nlme_results == {"sentinel": True}


def test_non_converged_fit_is_flagged_not_trusted():
    e = make_engine(make_log_cohort(slope=0.5, seed=7))
    r = e.fit_bayesian_censored_nlme(model="Log-Exponential", draws=30, tune=30, chains=2,
                                     target_accept=0.8, run_prior_predictive=False)
    assert "error" not in r, r
    assert r["convergence_ok"] is False and "convergence_warning" in r, r  # ESS cannot reach 400 with 60 draws


def test_bad_prior_name_is_refused():
    e = make_engine(make_log_cohort(n=20, seed=3))
    r = e.fit_bayesian_censored_nlme(sd_prior="uniform")
    assert "error" in r and "sd_prior" in r["error"], r


def test_prior_intervals_are_reported_and_match_hand_calculation():
    e = make_engine(make_log_cohort(slope=0.5, seed=7))
    r = e.fit_bayesian_censored_nlme(model="Log-Exponential", run_prior_predictive=False,
                                     draws=200, tune=200, chains=2)
    pi = r["prior_95pct_intervals"]
    # Normal(0, 1.5): central 95% interval is +/- 1.96 * 1.5
    lo, hi = pi["mu_b_population_slope_95pct_per_year"]
    assert abs(hi - 2.94) < 0.01 and abs(lo + 2.94) < 0.01, pi
    # HalfNormal(0.75): 95% of its mass lies below about 1.47
    assert abs(pi["sd_priors_95pct_upper_bound"]["sigma"] - 1.47) < 0.01, pi
    assert pi["data_reference_residual_sd_rough"] > 0 and "sigma_prior_note" in pi, pi
    # half-Cauchy puts much more weight in the tail than half-normal
    r2 = e.fit_bayesian_censored_nlme(model="Log-Exponential", sd_prior="halfcauchy",
                                      run_prior_predictive=False, draws=200, tune=200, chains=2)
    assert r2["prior_95pct_intervals"]["sd_priors_95pct_upper_bound"]["sigma"] > 5 * 1.47, r2["prior_95pct_intervals"]


TESTS = [v for k, v in sorted(globals().items()) if k.startswith("test_")]

if __name__ == "__main__":
    failed = 0
    for fn in TESTS:
        try:
            fn(); print(f"PASS  {fn.__name__}")
        except Exception:
            failed += 1; print(f"FAIL  {fn.__name__}"); traceback.print_exc()
    print(f"\n{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
