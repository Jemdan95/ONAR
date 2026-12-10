"""PICASO atmosphere and passband integrals adapted from Zhu et al. (2026).

The original MIT notice is reproduced in THIRD_PARTY.md.
"""
from dataclasses import dataclass

import astropy.units as u
from astropy.constants import M_sun, R_sun, c, h, k_B
import numpy as np
import pandas as pd
from scipy.integrate import trapezoid

C_UM_S = 2.99792458e14       # speed of light [um s^-1]
AB_ZERO_MJY = 3.631e6        # 3631 Jy = 3.631e6 mJy
RJ_CM = 6.9911e9             # Jupiter radius [cm]
G_CGS = 6.67430e-8           # cgs
MJUP_G = 1.89813e30          # Jupiter mass [g]


@dataclass
class ModelSpectrum:
    wavelength_um: np.ndarray
    total_flux_erg_cm2_s_um: np.ndarray
    thermal_flux_erg_cm2_s_um: np.ndarray
    reflected_flux_erg_cm2_s_um: np.ndarray
    total_contrast: np.ndarray
    thermal_contrast: np.ndarray
    reflected_contrast: np.ndarray


def logg_radius_to_mass_mjup(logg: float, radius_rj: float) -> float:
    g_cgs = 10.0 ** float(logg)
    radius_cm = float(radius_rj) * RJ_CM
    mass_g = g_cgs * radius_cm**2 / G_CGS
    return mass_g / MJUP_G


def flambda_erg_cm2_s_um_to_fnu_mjy(wavelength_um: np.ndarray, flux_erg_cm2_s_um: np.ndarray) -> np.ndarray:
    wavelength_um = np.asarray(wavelength_um, dtype=float)
    flux_erg_cm2_s_um = np.asarray(flux_erg_cm2_s_um, dtype=float)
    return flux_erg_cm2_s_um * wavelength_um**2 / C_UM_S * 1.0e26


def fnu_mjy_to_abmag(fnu_mjy: np.ndarray | float) -> np.ndarray | float:
    arr = np.asarray(fnu_mjy, dtype=float)
    out = np.full_like(arr, np.nan, dtype=float)
    good = np.isfinite(arr) & (arr > 0.0)
    out[good] = -2.5 * np.log10(arr[good] / AB_ZERO_MJY)
    if np.ndim(fnu_mjy) == 0:
        return float(out)
    return out


def abmag_to_fnu_mjy(abmag: np.ndarray | float) -> np.ndarray | float:
    arr = np.asarray(abmag, dtype=float)
    out = AB_ZERO_MJY * 10.0 ** (-0.4 * arr)
    if np.ndim(abmag) == 0:
        return float(out)
    return out


def as_array(value):
    if hasattr(value, "values"):
        value = value.values
    return np.asarray(value, dtype=float).squeeze()


def get_field(result, name: str):
    if hasattr(result, "data_vars") and name in result.data_vars:
        return as_array(result[name])
    if hasattr(result, "coords") and name in result.coords:
        return as_array(result.coords[name])
    if hasattr(result, "keys") and name in result:
        return as_array(result[name])
    raise KeyError(f"Missing field: {name}")


def wavenumber_to_wavelength_um(wavenumber_cm: np.ndarray) -> np.ndarray:
    return 1.0e4 / np.asarray(wavenumber_cm, dtype=float)


def planck_lambda_cgs(wavelength_cm: np.ndarray, temperature_k: float) -> np.ndarray:
    exponent = h.cgs.value * c.cgs.value / (wavelength_cm * k_B.cgs.value * temperature_k)
    numerator = 2.0 * h.cgs.value * c.cgs.value**2
    denominator = wavelength_cm**5 * (np.exp(exponent) - 1.0)
    return numerator / denominator


class PicasoCloudEvaluator:
    """One opacity connection per retrieval, shared by all selected bands."""

    def __init__(self, cfg):
        import picaso.justdoit as jdi

        self.jdi = jdi
        self.cfg = cfg
        self.opacity = jdi.opannection(
            ck_db=cfg.ck_db,
            filename_db=cfg.continuum_db,
            wave_range=cfg.wave_range,
            method="preweighted"
        )
        self.star_radius_cm = (cfg.star_radius_rsun * R_sun).cgs.value
        self.system_distance_cm = (cfg.system_distance_pc * u.pc).to(u.cm).value
        self.stellar_logg = np.log10(G_CGS * (cfg.star_mass_msun * M_sun).cgs.value
                                     / self.star_radius_cm**2)
        self.fixed_profile = pd.read_csv(cfg.pt_file)
        pt = self.fixed_profile[["pressure_bar", "temperature_k"]].to_numpy()
        if (len(pt) < 3 or not np.isfinite(pt).all() or (pt <= 0).any()
                or not (np.diff(pt[:, 0]) > 0).all()):
            raise ValueError("Supply positive temperatures and strictly increasing pressures.")

    def _build_planet_case(self, mass_mjup: float, radius_rjup: float, teff_k: float):
        case = self.jdi.inputs(calculation="planet")
        case.gravity(
            mass=mass_mjup,
            mass_unit=u.M_jup,
            radius=radius_rjup,
            radius_unit=u.R_jup,
        )
        case.effective_temp(teff_k)
        case.star(
            self.opacity,
            temp=self.cfg.star_temperature_k,
            metal=self.cfg.star_metallicity,
            logg=self.stellar_logg,
            radius=self.cfg.star_radius_rsun,
            radius_unit=u.R_sun,
            semi_major=self.cfg.orbit_radius_au,
            semi_major_unit=u.AU,
        )
        return case

    def spectrum(self, theta):
        teff_k, radius_rjup, logg, fsed, cloud_mh = theta
        mass_mjup = logg_radius_to_mass_mjup(logg, radius_rjup)
        case = self._build_planet_case(mass_mjup, radius_rjup, teff_k)
        cfg = self.cfg
        case.atmosphere(df=pd.DataFrame({
            "pressure": self.fixed_profile.pressure_bar,
            "temperature": self.fixed_profile.temperature_k,
            "H2": 0.86,
            "He": 0.14,
        }))
        profile = case.inputs["atmosphere"]["profile"].copy()
        profile["kz"] = cfg.cloud_kzz_cm2_s
        case.inputs["atmosphere"]["profile"] = profile
        # This Virga version supports H2O at solar metallicity only.
        mh = 1.0 if "H2O" in cfg.cloud_condensates else cloud_mh
        case.virga(cfg.cloud_condensates, cfg.mieff_dir, fsed=float(fsed), mh=float(mh),
                   mmw=2.2, kz_min=1e5, sig=2.0, verbose=False, do_virtual=True)
        # Thermal spectrum.
        case.phase_angle(phase=0.0, num_tangle=1, num_gangle=10)
        thermal_output = case.spectrum(self.opacity, calculation="thermal", full_output=True)

        # Archived full-phase geometry for reflected and thermal light.
        case.phase_angle(phase=0.0, num_tangle=1, num_gangle=10)
        reflected_output = case.spectrum(self.opacity, calculation="reflected", full_output=True)

        thermal_wavenumber = get_field(thermal_output, "wavenumber")
        thermal_contrast = get_field(thermal_output, "fpfs_thermal")
        reflected_wavenumber = get_field(reflected_output, "wavenumber")
        reflected_contrast = get_field(reflected_output, "fpfs_reflected")

        if not np.allclose(thermal_wavenumber, reflected_wavenumber):
            reflected_contrast = np.interp(thermal_wavenumber, reflected_wavenumber, reflected_contrast)
            wavenumber_cm = thermal_wavenumber
        else:
            wavenumber_cm = thermal_wavenumber

        wavelength_um = wavenumber_to_wavelength_um(wavenumber_cm)
        wavelength_cm = wavelength_um * 1.0e-4

        stellar_flux_surface_um = np.pi * planck_lambda_cgs(wavelength_cm, self.cfg.star_temperature_k) * 1.0e-4
        stellar_flux_earth_um = stellar_flux_surface_um * (self.star_radius_cm / self.system_distance_cm) ** 2

        thermal_flux = thermal_contrast * stellar_flux_earth_um
        reflected_flux = reflected_contrast * stellar_flux_earth_um
        total_flux = thermal_flux + reflected_flux
        total_contrast = thermal_contrast + reflected_contrast

        order = np.argsort(wavelength_um)
        wavelength_um = wavelength_um[order]
        total_flux = total_flux[order]
        thermal_flux = thermal_flux[order]
        reflected_flux = reflected_flux[order]
        total_contrast = total_contrast[order]
        thermal_contrast = thermal_contrast[order]
        reflected_contrast = reflected_contrast[order]

        mask = (
            np.isfinite(wavelength_um)
            & np.isfinite(total_flux)
            & np.isfinite(total_contrast)
            & (wavelength_um >= cfg.wave_range[0])
            & (wavelength_um <= cfg.wave_range[1])
            & (total_flux > 0.0)
        )
        if np.count_nonzero(mask) < 3:
            raise RuntimeError("PICASO model returned too few valid wavelength points in the fitted range.")

        return ModelSpectrum(
            wavelength_um=wavelength_um[mask],
            total_flux_erg_cm2_s_um=total_flux[mask],
            thermal_flux_erg_cm2_s_um=thermal_flux[mask],
            reflected_flux_erg_cm2_s_um=reflected_flux[mask],
            total_contrast=total_contrast[mask],
            thermal_contrast=thermal_contrast[mask],
            reflected_contrast=reflected_contrast[mask],
        )


@dataclass
class Bandpass:
    name: str
    wavelength_um: np.ndarray
    throughput: np.ndarray
    star_photlam: np.ndarray
    lambda_eff_um: float


def band_average_fnu_mjy(spec: ModelSpectrum, filt: Bandpass) -> float:
    wave = spec.wavelength_um
    fnu = flambda_erg_cm2_s_um_to_fnu_mjy(wave, spec.total_flux_erg_cm2_s_um)
    fw = filt.wavelength_um
    ft = filt.throughput
    if fw.min() < wave.min() or fw.max() > wave.max():
        raise RuntimeError(
            f"Filter {filt.name} range {fw.min():.4f}-{fw.max():.4f} um is outside model range "
            f"{wave.min():.4f}-{wave.max():.4f} um."
        )
    fnu_on_filter = np.interp(fw, wave, fnu)
    return trapezoid(fnu_on_filter * ft, fw) / trapezoid(ft, fw)


def band_average_contrast(spec: ModelSpectrum, filt: Bandpass) -> float:
    wave = spec.wavelength_um
    contrast = spec.total_contrast
    fw = filt.wavelength_um
    ft = filt.throughput
    star = filt.star_photlam
    if fw.min() < wave.min() or fw.max() > wave.max():
        raise RuntimeError(
            f"Filter {filt.name} range {fw.min():.4f}-{fw.max():.4f} um is outside model range "
            f"{wave.min():.4f}-{wave.max():.4f} um."
        )
    contrast_on_filter = np.interp(fw, wave, contrast)
    # Match the VIS simulator logic: planet photon rate is star_photlam * contrast.
    numerator = trapezoid(star * ft * contrast_on_filter, fw)
    denominator = trapezoid(star * ft, fw)
    return numerator / denominator
