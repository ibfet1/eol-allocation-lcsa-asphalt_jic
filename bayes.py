"""
Conjugate Bayesian calibration (Normal-Inverse-Gamma) of LCI parameters from published data points,
plus elicited priors. All results are analytical (no sampling).

For each data-driven parameter the transformed data y_i = h(x_i) (log, logit or identity) are modelled as
y_i ~ N(mu, sigma^2) with (mu, sigma^2) ~ NIG(mu0, k0, a0, b0). The posterior predictive of a new value is a
Student-t; for Wiener-Hermite chaos it is approximated by the moment-matched normal on the transformed scale.
"""
import numpy as np
from scipy import stats, optimize
from data_sources import DATA, PRIORS_NIG, ELICITED, PARAM_ORDER


def nig_update(y, mu0, k0, a0, s0):
    y = np.asarray(y, float)
    n = y.size
    b0 = (a0 - 1.0) * s0 ** 2                      # prior mean of sigma^2 equals s0^2
    ybar = y.mean()
    ss = ((y - ybar) ** 2).sum()
    kn = k0 + n
    mun = (k0 * mu0 + n * ybar) / kn
    an = a0 + n / 2.0
    bn = b0 + 0.5 * ss + k0 * n * (ybar - mu0) ** 2 / (2 * kn)
    nu = 2 * an
    scale = np.sqrt(bn * (kn + 1) / (an * kn))     # Student-t predictive scale
    sd_pred = scale * np.sqrt(nu / (nu - 2))       # predictive SD (moment-matched)
    return dict(n=n, ybar=ybar, kn=kn, mun=mun, an=an, bn=bn, nu=nu, t_scale=scale, sd=sd_pred,
                prior_pred_sd=s0 * np.sqrt((k0 + 1) / k0))


def _fwd(scale):
    return {"log": np.log, "logit": lambda p: np.log(p / (1 - p)), "lin": lambda x: x}[scale]


def _inv(scale):
    return {"log": np.exp, "logit": lambda z: 1 / (1 + np.exp(-z)), "lin": lambda z: z}[scale]


def beta_from_mean_q(mean, q05, q95):
    """Find Beta(a,b) with given mean whose 5-95 % interval best matches (q05, q95)."""
    def loss(logc):
        c = np.exp(logc)
        a, b = mean * c, (1 - mean) * c
        return (stats.beta.ppf(0.05, a, b) - q05) ** 2 + (stats.beta.ppf(0.95, a, b) - q95) ** 2
    r = optimize.minimize_scalar(loss, bounds=(np.log(0.5), np.log(500)), method="bounded")
    c = np.exp(r.x)
    return mean * c, (1 - mean) * c


class Marginal:
    """Map a standard-normal germ xi to the physical parameter (isoprobabilistic transform)."""

    def __init__(self, name):
        self.name = name
        if name in DATA:
            d, p = DATA[name], PRIORS_NIG[name]
            self.kind = "nig"
            self.scale = d["scale"]
            y = _fwd(d["scale"])(np.asarray(d["values"], float))
            self.post = nig_update(y, **p)
            self.mu, self.sd = self.post["mun"], self.post["sd"]
            self.prior = dict(mu=p["mu0"], sd=self.post["prior_pred_sd"])
        else:
            fam, prm, desc, src = ELICITED[name]
            self.kind = fam
            self.desc, self.src = desc, src
            if fam == "lognormal_q":
                self.scale = "log"
                self.mu = np.log(prm["median"])
                self.sd = (np.log(prm["q95"]) - np.log(prm["q05"])) / (2 * 1.6449)
            elif fam == "normal":
                self.scale = "lin"
                self.mu, self.sd = prm["mean"], prm["sd"]
            elif fam == "beta_q":
                self.scale = "beta"
                self.a, self.b = beta_from_mean_q(prm["mean"], prm["q05"], prm["q95"])
            else:
                raise ValueError(fam)

    def __call__(self, xi):
        xi = np.asarray(xi, float)
        if self.scale == "beta":
            u = stats.norm.cdf(xi)
            u = np.clip(u, 1e-15, 1 - 1e-15)
            return stats.beta.ppf(u, self.a, self.b)
        return _inv(self.scale)(self.mu + self.sd * xi)

    # summaries ------------------------------------------------------------------------
    def quantiles(self, q=(0.05, 0.5, 0.95)):
        return np.array([self(stats.norm.ppf(qq)) for qq in q])

    def t_quantiles(self, q=(0.05, 0.5, 0.95)):
        """Exact Student-t posterior-predictive quantiles (data-driven parameters only)."""
        if self.kind != "nig":
            return self.quantiles(q)
        p = self.post
        z = p["mun"] + p["t_scale"] * stats.t.ppf(q, p["nu"])
        return _inv(self.scale)(z)

    def mean(self):
        # numerical expectation by Gauss-Hermite quadrature (deterministic)
        x, w = np.polynomial.hermite_e.hermegauss(80)
        return float((self(x) * w).sum() / w.sum())


MARGINALS = {k: Marginal(k) for k in PARAM_ORDER}


def transform(XI):
    """XI: array (d, N) of standard normal germs -> dict of physical parameter arrays."""
    return {k: MARGINALS[k](XI[i]) for i, k in enumerate(PARAM_ORDER)}


def nominal():
    """Median values (xi = 0)."""
    return {k: MARGINALS[k](np.array([0.0]))[0] for k in PARAM_ORDER}


if __name__ == "__main__":
    for k in PARAM_ORDER:
        m = MARGINALS[k]
        q = m.quantiles()
        extra = ""
        if m.kind == "nig":
            tq = m.t_quantiles()
            extra = f"  t-pred 5/50/95: {tq[0]:.4g} {tq[1]:.4g} {tq[2]:.4g}  nu={m.post['nu']:.1f}"
        print(f"{k:10s} {m.kind:12s} 5/50/95: {q[0]:.4g} {q[1]:.4g} {q[2]:.4g}{extra}")
