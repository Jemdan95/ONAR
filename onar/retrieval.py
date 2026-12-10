"""Shared VIS, NIR and joint posterior for broadband planet photometry."""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import tomllib
import warnings
from types import SimpleNamespace

import emcee
import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.special import log_ndtr

from .stellar import ck04_photons
from .model import (Bandpass, PicasoCloudEvaluator, band_average_contrast,
                    band_average_fnu_mjy, fnu_mjy_to_abmag, logg_radius_to_mass_mjup)

PARAMS = ("teff_k", "radius_rjup", "logg_cgs", "cloud_fsed", "cloud_metallicity_xsolar")
QUANTITY = {"contrast": "contrast", "contrast_upper": "contrast", "abmag": "abmag",
            "flux_mjy": "flux_mjy", "flux_upper_mjy": "flux_mjy"}
LIMITS = {"contrast_upper", "flux_upper_mjy"}


def load_config(path):
    path = Path(path).resolve()
    with path.open("rb") as stream:
        settings = tomllib.load(stream)
    cfg = SimpleNamespace(**settings["model"])
    cfg.pt_file = path.parent / cfg.pt_file
    required = {"picaso_refdata": ["config.json", "opacities/ck_cx_cont_opacities.db"],
                "PICASO_CK_DB": ["ascii_data", "full_abunds"],
                "PYSYN_CDBS": ["grid/ck04models/catalog.fits"],
                "VIRGA_MIEFF": [f"{c}.mieff" for c in cfg.cloud_condensates]}
    if not cfg.cloud_condensates:
        raise ValueError("Select at least one Virga condensate.")
    for key, files in required.items():
        value = settings["data"].get(key) or os.environ.get(key)
        if not value:
            raise ValueError(f"Set {key} in [data] or in the environment (see README.md).")
        folder = (path.parent / Path(value).expanduser()).resolve()
        for name in files:
            if not (folder / name).is_file():
                raise FileNotFoundError(f"{key} is missing {name} under {folder}")
        os.environ[key] = str(folder)
    ref = Path(os.environ["picaso_refdata"])
    if str(json.loads((ref / "config.json").read_text())["version"]) != "4.1":
        raise ValueError("Set picaso_refdata to the v4.1 reference directory.")
    cfg.continuum_db = str(ref / "opacities/ck_cx_cont_opacities.db")
    cfg.ck_db = os.environ["PICASO_CK_DB"]
    cfg.mieff_dir = os.environ["VIRGA_MIEFF"]
    return settings, cfg


def load_bands(folder, settings, cfg, mode):

    obs = pd.read_csv(folder / settings["observations"], dtype={"band": str})
    if mode not in ("vis", "nir", "joint") or not obs.channel.isin(["vis", "nir"]).all():
        raise ValueError("Use vis/nir channel labels and vis/nir/joint retrieval modes.")
    if mode != "joint":
        obs = obs.loc[obs.channel == mode].copy()
    if (obs.empty or obs.band.isna().any() or obs.band.duplicated().any()
            or not obs.kind.isin(QUANTITY).all()
            or not np.isfinite(obs[["value", "sigma"]]).all().all() or (obs.sigma <= 0).any()):
        raise ValueError("Check selected observations: unique bands, kinds, finite values and positive sigma.")
    curves = pd.read_csv(folder / settings["filters"], dtype={"band": str})
    star_wave, star_flux = ck04_photons(os.environ["PYSYN_CDBS"], cfg.weight_temperature_k,
                                       cfg.weight_metallicity, cfg.weight_logg)
    bands = {}
    for name in obs.band:
        curve = curves.loc[curves.band == name].sort_values("wavelength_um")
        wave, response = curve[["wavelength_um", "throughput"]].to_numpy().T
        if (not np.isfinite([wave, response]).all() or (wave <= 0).any()
                or (np.diff(wave) <= 0).any() or (response < 0).any()
                or np.count_nonzero(response > 0) < 2):
            raise ValueError(f"Missing or invalid response for {name}.")
        # The archive integrates between the first and last positive samples.
        # Keep internal zero-response gaps when a custom band has multiple lobes.
        active = np.flatnonzero(response > 0)
        region = slice(active[0], active[-1] + 1)
        wave, response = wave[region], response[region]
        photons = np.interp(wave * 1e4, star_wave, star_flux, left=np.nan, right=np.nan)
        if not (np.isfinite(photons).all() and (photons > 0).all()):
            raise ValueError(f"CK04 spectrum does not cover band {name}.")
        effective = trapezoid(wave * response, wave) / trapezoid(response, wave)
        bands[name] = Bandpass(name, wave, response, photons, effective)
    return obs, bands


def predict(spec, bands):
    rows = []
    for name, band in bands.items():
        flux = band_average_fnu_mjy(spec, band)
        rows.append((name, band.lambda_eff_um, flux, fnu_mjy_to_abmag(flux),
                     band_average_contrast(spec, band)))
    return pd.DataFrame(rows, columns=["band", "wavelength_um", "flux_mjy", "abmag", "contrast"])


def log_prior(theta, priors):
    lp = 0.0
    for name, x in zip(PARAMS, theta):
        low, high, density = priors[name]
        if not low <= x <= high:
            return -np.inf
        if density == "log_uniform":
            lp -= np.log(x)
    mass = logg_radius_to_mass_mjup(theta[2], theta[1])
    low, high = priors["mass_mjup"]
    return lp if low <= mass <= high else -np.inf


def log_likelihood(obs, pred):
    table = pred.set_index("band")
    terms = []
    for row in obs.itertuples():
        z = (row.value - table.at[row.band, QUANTITY[row.kind]]) / row.sigma
        if row.kind in LIMITS:
            terms.append(log_ndtr(z))
        else:
            terms.append(-0.5 * z**2 - np.log(np.sqrt(2 * np.pi) * row.sigma))
    total = np.sum(terms)
    return total if np.isfinite(total) else -np.inf


def retrieve(path, mode=None, check=False):
    path = Path(path).resolve()
    settings, cfg = load_config(path)
    mode = mode or settings["mode"]
    obs, bands = load_bands(path.parent, settings, cfg, mode)
    priors, sampler = settings["priors"], settings["sampler"]
    for name in PARAMS:
        low, high, density = priors[name]
        if (not low < high or density not in ("uniform", "log_uniform")
                or (density == "log_uniform" and low <= 0)):
            raise ValueError(f"Invalid prior bounds or density for {name}.")
    center, widths = np.array(sampler["center"]), np.array(sampler["width"])
    if (center.shape != (5,) or widths.shape != (5,) or not (widths > 0).all()
            or not np.isfinite(log_prior(center, priors))):
        raise ValueError("Set a valid five-parameter center and five positive widths.")
    walkers, steps, burn, thin = (sampler[k] for k in ("walkers", "steps", "burn", "thin"))
    if walkers < 10 or not 0 <= burn < steps or not 1 <= thin <= steps - burn:
        raise ValueError("Use >=10 walkers, 0 <= burn < steps and 1 <= thin <= steps - burn.")

    with contextlib.redirect_stdout(io.StringIO()):
        evaluator = PicasoCloudEvaluator(cfg)

    def posterior(theta, *, preflight=False):
        lp = log_prior(theta, priors)
        if not np.isfinite(lp):
            return -np.inf
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                spec = evaluator.spectrum(theta)
            return lp + log_likelihood(obs, predict(spec, bands))
        except (ValueError, RuntimeError, ArithmeticError) as exc:
            if preflight:
                raise
            # An invalid atmosphere at one proposed point need not end the chain.
            warnings.warn(f"Rejected a model proposal ({type(exc).__name__}).", RuntimeWarning)
            return -np.inf

    initial_score = posterior(center, preflight=True)
    if not np.isfinite(initial_score):
        raise ValueError("Non-finite initial posterior. Check atmosphere, passbands and data.")
    print(f"{mode}: {len(obs)} bands, initial log posterior {initial_score:.10f}", flush=True)
    if check:
        return

    rng = np.random.default_rng(sampler["seed"])
    initial = []
    for _ in range(500 * walkers):
        offset = rng.normal(size=len(center)) * widths
        point = center + offset
        point[-1] = center[-1] * 10**offset[-1]
        if np.isfinite(log_prior(point, priors)):
            initial.append(point)
        if len(initial) == walkers:
            break
    if len(initial) != walkers:
        raise ValueError("Initial widths are too large for the supplied priors.")
    ensemble = emcee.EnsembleSampler(walkers, len(center), posterior)
    ensemble.random_state = np.random.RandomState(sampler["seed"]).get_state()
    ensemble.run_mcmc(initial, steps, progress=True)
    samples = ensemble.get_chain(discard=burn, thin=thin, flat=True)
    scores = ensemble.get_log_prob(discard=burn, thin=thin, flat=True)
    samples, scores = samples[np.isfinite(scores)], scores[np.isfinite(scores)]
    if not len(samples):
        raise RuntimeError("No finite retained draws.")
    best = samples[np.argmax(scores)]
    with contextlib.redirect_stdout(io.StringIO()):
        spec = evaluator.spectrum(best)
    root = (path.parent / settings["output"]).resolve()
    root.mkdir(exist_ok=True, parents=True)
    out = Path(tempfile.mkdtemp(prefix=f"{mode}-", dir=root))
    np.savez_compressed(out / "chain.npz", chain=ensemble.get_chain(), log_prob=ensemble.get_log_prob(),
                        parameters=PARAMS, burn=burn, thin=thin)
    pd.DataFrame(vars(spec)).to_csv(out / "spectrum.csv", index=False)
    obs.merge(predict(spec, bands), on="band", validate="one_to_one").to_csv(out / "photometry.csv", index=False)
    mass = [logg_radius_to_mass_mjup(row[2], row[1]) for row in samples]
    q = np.percentile(np.column_stack((samples, mass)), [16, 50, 84], axis=0)
    table = pd.DataFrame(q.T, columns=["p16", "median", "p84"])
    table.insert(0, "parameter", [*PARAMS, "mass_mjup"])
    table["max_posterior_draw"] = [*best, logg_radius_to_mass_mjup(best[2], best[1])]
    table.to_csv(out / "posterior.csv", index=False)
    return out
