# ONAR

**Optical and Near-infrared Atmospheric Retrieval (ONAR)** fits broadband photometry of directly imaged giant exoplanets. Using a single PICASO atmosphere, it jointly predicts reflected light and thermal emission across the full model spectrum—allowing you to fit optical, near-infrared, or joint observations without modifying the forward model.

## Installation

ONAR requires **64-bit CPython 3.11**. Clone the repository and install it in an isolated environment (for example, using Conda):

```
git clone https://github.com/Jemdan95/ONAR.git
cd ONAR
conda create -n onar python=3.11 pip
conda activate onar
python -m pip install .
```

ONAR builds on **PICASO 4.1**, **Virga 2.0.2**, and **emcee**, along with Astropy, NumPy, and SciPy. See [pyproject.toml](https://gemini.google.com/app/pyproject.toml) and the [PICASO installation guide](https://natashabatalha.github.io/picaso/installation.html) for dependency details.

### Reference data

Download and extract the external reference datasets once and reuse them across targets. The four Virga Mie tables required for the bundled example (2.80 MiB) are already included in `example/virga/`.

Specify the paths to the remaining three directories under the `[data]` section of [example/config.toml](https://gemini.google.com/app/example/config.toml), or export environment variables with the same names before launching Python. Relative paths in the TOML file are resolved relative to that file. On Windows, forward slashes (e.g., `D:/models/cdbs`) are supported.

| **Setting**      | **What to obtain**                                           | **Directory to select**                                      |
| ---------------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| `picaso_refdata` | Reference folder from the **v4.1** source distribution (chemistry, climate inputs, and continuum opacity). [PICASO v4.1 release](https://github.com/natashabatalha/picaso/releases/tag/v4.1) | Extracted `reference/` directory containing `config.json` (v4.1), `climate_INPUTS/`, and `opacities/ck_cx_cont_opacities.db`. |
| `PICASO_CK_DB`   | Solar-composition 196-window opacity table (`sonora_2020_feh+000_co_100.data.196.tar.gz`). [Opacity archive](https://zenodo.org/records/7542068) | Directory containing `binary_data`, `ascii_data`, and `full_abunds` (distinct from Sonora emergent-spectrum grids). |
| `VIRGA_MIEFF`    | **Bundled in `example/virga/`** (spherical-particle Mie efficiencies, `virga_1e-7`). [Virga data](https://doi.org/10.5281/zenodo.3992294) · [Virga guide](https://natashabatalha.github.io/virga/installation.html) | Directory containing `H2O.mieff`, `MnS.mieff`, `Mg2SiO4.mieff`, and `Al2O3.mieff`. |
| `PYSYN_CDBS`     | CK04 stellar atlas (catalog and FITS spectra) and associated CDBS calibration files. [STScI reference atlases](https://archive.stsci.edu/hlsp/reference-atlases) · [CDBS file tree](https://ssb.stsci.edu/trds/) | Root directory containing `grid/ck04models/`, preserving the archive directory structure. |

> **Note:** The correlated-$k$ calculation uses the continuum database inside the v4.1 `reference/` folder and does **not** require the multi-GB line-by-line opacity database.

## Quick start

Run `run.py` from your IDE or from the repository root:

```
python run.py                          # Default: joint fit and both plots
python run.py --mode vis               # Optical observations only
python run.py --mode nir               # Near-infrared observations only
python run.py --mode joint --check     # Single forward model and initial log posterior
```

The bundled example runs a short chain (**12 walkers, 6 steps**) to verify your installation and illustrate the output format. For scientific inference, increase the chain length, inspect the saved chains, and check convergence and effective sample sizes.

To verify your setup with `python run.py --mode joint --check`, the expected initial log posteriors for the bundled example are `64.18495590` (VIS), `-10.87979212` (NIR), and `53.30516378` (joint).

To preview the bundled example plots immediately after installing Python dependencies—without loading the atmospheric databases—run:

```
python run.py --plot example/output
```

### Example output

The figure below shows a short joint run on the bundled synthetic dataset. Blue points and downward arrows mark detections and explicit upper limits on a common planet-to-star contrast axis. For display only, absolute-flux measurements are mapped onto the contrast axis using the best-fit band normalization (planetary flux density divided by model contrast); the likelihood is always evaluated in the native input units. The black curve shows the total model spectrum, decomposed into thermal emission (orange) and reflected light (green).

[Corner plot](https://gemini.google.com/app/example/output/corner.png) · [Parameter summary](https://gemini.google.com/app/example/output/posterior.csv) · [Measured vs. predicted photometry](https://gemini.google.com/app/example/output/photometry.csv)

## Supplying your own observations

Copy the `example/` directory, edit its input files, and run:

```
python run.py --config my_target/config.toml
```

You can also set the default `mode` directly inside `config.toml` when running from an IDE. Filter names are user-defined.

| **File**           | **Description and required columns**                         |
| ------------------ | ------------------------------------------------------------ |
| `observations.csv` | One row per band: `band` (matches `filters.csv`), `channel` (`vis` or `nir`), `kind` (likelihood type), and `value` / `sigma` in the same units with $\sigma > 0$. |
| `filters.csv`      | Long-format table with `band,wavelength_um,throughput`. Provide at least two positive samples per band with distinct wavelengths and finite, nonnegative throughput, fully within the model opacity wavelength range. |
| `pt.csv`           | Pressure (bar, strictly increasing) and temperature (K). Replace this fixed profile when modeling a different atmosphere. |
| `config.toml`      | Host star properties (temperature, mass, radius, metallicity, distance, orbital separation), stellar photon-weighting spectrum, cloud configuration, priors, derived mass bounds, and MCMC sampler settings (seed, initialization, steps, burn-in, thinning). Units and ordering are documented inline. |

### Measurement types (`kind`)

The `channel` column controls which subset of bands enters a `vis`, `nir`, or `joint` run, while `kind` selects the likelihood function for each row:

- `contrast` / `flux_mjy` — Independent Gaussian errors in planet-to-star contrast or flux density (mJy).
- `abmag` — Independent Gaussian errors in AB magnitudes.
- `contrast_upper` / `flux_upper_mjy` — Explicit upper limits evaluated with the one-sided Gaussian cumulative distribution function; supply the upper limit as `value` and its $1\sigma$ **noise** as `sigma`.

## Forward model and modeling conventions

- **Passband integration and flux conversion:** Both reflected and thermal PICASO components contribute to every passband. Contrast is weighted by stellar photon flux $\times$ filter throughput. Flux density and AB photometry use the throughput-weighted mean of planetary flux density in frequency units integrated over wavelength, where absolute flux is computed from the sum of the two PICASO contrasts multiplied by a Planck stellar spectrum diluted by stellar radius and distance. Verify this convention against your instrument's photometric calibration before comparing absolute fluxes.
- **Atmospheric setup and priors:** The example uses a fixed 91-level pressure–temperature ($P$–$T$) profile, full-phase geometry, an $\mathrm{H_2/He}$ background atmosphere, and Virga clouds (with the virtual layer below the model base enabled). Free parameters are effective temperature, planet radius, $\log g$, sedimentation efficiency ($f_{\mathrm{sed}}$), and cloud metallicity, each with uniform or log-uniform priors, plus an additional cut enforcing the derived planet-mass bounds implied by $\log g$ and radius.
- **Fixed** $P$**–**$T$ **and** $\mathrm{H_2O}$ **cloud caveats:** The fixed $P$–$T$ profile does not respond to the sampled effective temperature. When $\mathrm{H_2O}$ clouds are active, Virga fixes cloud metallicity to solar; under that configuration, the cloud-metallicity posterior recovers its prior, and the effective-temperature parameter should not be interpreted as an independently retrieved thermal profile. Stellar photon weights are set directly by the CK04 temperature, metallicity, and surface gravity.

### Bundled example dataset

The example includes eight synthetic measurements through idealized triangular passbands (named after their central wavelengths in nm) and a 91-level $P$–$T$ profile (`pt.csv`): four optical detections ($\sigma = 10\%$ contrast), three NIR detections ($\sigma = 0.12\text{ mag}$), and one NIR $3\sigma$ flux upper limit (`B1050`).

## Outputs

Each run writes to a new `results/<mode>-<unique-id>/` directory containing:

- `spectrum.csv` — Wavelength-resolved total, reflected, and thermal spectra in both contrast and $\mathrm{erg\,cm^{-2}\,s^{-1}\,\mu m^{-1}}$.
- `photometry.csv` — Input measurements paired with predicted contrast, AB magnitude, and flux density.
- `posterior.csv` — 16th, 50th, and 84th percentiles and the highest-posterior retained draw for all sampled parameters and derived planet mass.
- `chain.npz` — Full ensemble in `(step, walker, parameter)` order, along with log posterior values, parameter names, burn-in, and thinning metadata.
- `spectrum.png` and `corner.png` — Diagnostic plots that can be regenerated offline via `python run.py --plot results/<run-directory>`.

## Citation

If you use ONAR in your research, please cite **Yiming Zhu, ONAR** (specifying the version used) along with the methods paper:

> Zhu, Y., et al. (2026), "Optical–Near-infrared Multiband Photometric Analysis and Characterization of Giant Exoplanets with CPI-C," *The Astronomical Journal*, **172**, 212. https://doi.org/10.3847/1538-3881/ae9b04

Please also cite PICASO, Virga, `emcee`, and the external opacity, cloud, and stellar-atlas datasets used in your runs.

## License

ONAR is released under the **GNU General Public License v3.0 (GPL-3.0)**; see [LICENSE](https://gemini.google.com/app/LICENSE) for the full text. Third-party data attributions are documented in [THIRD_PARTY.md](https://gemini.google.com/app/THIRD_PARTY.md).