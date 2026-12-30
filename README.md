# limblight

Which exoplanet atmospheres can JWST read, and what does a spectrum say?

When a planet crosses its star, starlight filters through the limb of its atmosphere. limblight turns that into:

- **A tested catalogue.** 5,288 confirmed planets, cleaned and modelled in DuckDB with dbt, orchestrated by Dagster.
- **A physics engine.** A radiative transfer model simulates the transmission spectrum of 3,617 transiting planets and counts the JWST transits needed to detect each molecule.
- **A neural retrieval.** A normalising flow reads a spectrum back into temperature, gases, clouds and haze, with uncertainties, in under a second. It also runs in the browser.

![The explorer](docs/explorer.png)

## Why use it

limblight gives quick first answers to two questions:

- **Which planets are worth observing?** It ranks 1,720 planets by the JWST transits they need, and names the gas that is easiest to detect.
- **What might this spectrum contain?** It estimates temperature, gases and clouds in about a second. Classical retrievals can take hours.

| If you are | Use it for |
|---|---|
| A student, teacher or just curious | Seeing how we read the air of another world, with nothing to install |
| A researcher | A first filter or sanity check before a full retrieval |
| A data engineer | A worked example of DuckDB, dbt, Dagster and ML on open science data |

It does not replace petitRADTRANS, POSEIDON or PLATON for publishable results, or PandExo for proposals.

## Using the explorer

**[Open the live page](https://mixstam1821.github.io/limblight/)**

1. **Pick a planet.** Search, click a dot on the map, or press *Surprise me*.
2. **Read the spectrum.** Peaks are gases. Dots are simulated JWST measurements.
3. **Move the *JWST passes* slider.** More passes mean less noise and narrower answers.
4. **Check the right panel.** The dark band is the 68% range, the pale band is 95%, and the coral mark is the true value that was put in.
5. **Try real data.** Press *Real JWST data: WASP-39 b*.
6. **Filter the shortlist** by planet type and temperature.

## Using the command line

After the install below and `limblight refresh`:

```bash
# Best sub-Neptunes cooler than 500 K
limblight targets --planet-class sub-Neptune --max-teq 500

# Read your own spectrum
limblight retrieve spectrum.csv --t-eq 1120 --gravity 4.3 --radius 1.27 --star-radius 0.9 --ppm
```

The CSV has no header and three columns: wavelength (micron), transit depth, error.

| Option | Meaning |
|---|---|
| `--t-eq` | Equilibrium temperature, K |
| `--gravity` | Planet gravity, m/s² |
| `--radius` | Planet radius, Jupiter radii |
| `--star-radius` | Star radius, solar radii |
| `--ppm` | Depths are in parts per million |
| `--exact` | Check the answer against the full physics model (slower) |


## Quick start

```bash
git clone <this repository> && cd limblight
uv venv && uv pip install -e ".[dev,orchestration]"
source .venv/bin/activate

limblight refresh                      # download, build every table, simulate all planets (about 6 min on 2 cores)
limblight targets --max-teq 500        # best cool planets
limblight validate                     # test the shipped network (about 10 min)
limblight web && python -m http.server -d data/web
```

Read your own spectrum from a CSV of wavelength (micron), transit depth and error:

```bash
limblight retrieve spectrum.csv --t-eq 1120 --gravity 4.3 --radius 1.27 --star-radius 0.9 --ppm --exact
```

A trained network ships in `models/`. `limblight train` makes a new one (about 30 min on 2 cores).
For the scheduled version: `dagster dev -m limblight.definitions`, or `docker build -t limblight . && docker run -p 3000:3000 -v limblight:/data limblight`.

### Live page

`docs/` holds the built explorer, served by GitHub Pages (Settings, Pages, branch `main`, folder `/docs`). To update it:

```bash
limblight refresh && limblight validate && limblight web && cp data/web/* docs/
```

## How it fits together

```
Open Exoplanet Catalogue ─► bronze parquet ─► dbt staging ─► int_transiting ─► mass model (scikit-learn)
                                                                                      │
                     explorer ◄─ targets ◄─ atlas (radiative transfer) ◄─ planets ◄───┘
                        ▲                          ▲
             retrieval network (PyTorch) ◄── 100,000 simulated spectra
```

| Table | What it holds |
|---|---|
| `planets` | One row per transiting planet: orbit, mass (measured or predicted), gravity, scale height, TSM |
| `targets` | Observing shortlist with transits, instrument mode and cautions |
| `catalogue_issues` | 32 source entries that break Kepler's third law by more than 30% |
| `catalogue_health` | Completeness of the inputs, to watch after each refresh |

## How well it works

**Physics.** Matches the analytic isothermal solution to 0.05 scale heights. Matches the reference spectrum shipped with Exo-Transmit to 0.03 scale heights (median) over a 14-scale-height range, when copying its interpolation scheme.

**Retrieval, simulated planets.** On 2,000 unseen planets, 68% intervals hold the truth 67 to 69% of the time for every parameter. Importance sampling with the exact model was conclusive in 7 of 24 test cases; there, network medians agreed to 0.11 sigma (median).

**Retrieval, real data.** On the JWST NIRISS spectrum of WASP-39 b, water is found decisively in five independent data reductions. The rest is a rough guide only: the fit prefers about 570 K and several percent water, colder and wetter than the published picture of roughly 10 to 30 times solar composition with patchy clouds.

**Masses.** 0.35 dex scatter in cross-validation against 0.49 dex for a power law, and the 68% interval covers 70%. For planets below 4 Earth radii it only ties the power law (0.32 dex).

**Noise.** Uncalibrated photon noise came within 14% (median) of the published NIRISS errors. The NIRISS efficiency curve is now set from those same errors; NIRSpec values are round numbers.

## Limits

- **Coarse opacities.** The tables sample cross sections at R = 1000. For WASP-39 b that adds about 0.2 scale heights of error per bin, more than JWST's own 0.11. limblight measures this and widens the error bars. ExoMolOP or Exo-REM k-tables would be the most valuable upgrade.
- **Simple atmospheres.** One temperature, uniform clouds, no starspots. The network knows hydrogen-rich atmospheres only.
- **Atlas assumptions.** Clouds at 10 mbar, equilibrium chemistry, metallicity from a solar-system trend. Signals the assumptions hide will be missed: methane on K2-18 b, reported from JWST data, comes out as very hard here.
- **Catalogue gaps.** The newest listed discovery is from 2023, some planets lack a radius (WASP-107 b), and there is no record of what JWST has already observed.
- **Planning only.** Use PandExo before writing a proposal.

## Development

```bash
pytest -m "not data"   # fast, offline
pytest                 # also checks against Exo-Transmit, real JWST data and calibration
ruff check .
```

## Credits

Please cite these if you use the results:

- Catalogue: [Open Exoplanet Catalogue](https://github.com/OpenExoplanetCatalogue/open_exoplanet_catalogue), Rein (2012), MIT
- Opacities and chemistry: [Exo-Transmit](https://github.com/elizakempton/Exo_Transmit), Kempton et al. (2017), with Freedman et al. (2008, 2014) and Lupu et al. (2014). GPL-3, downloaded at run time and not included here
- WASP-39 b: [Feinstein et al. (2023)](https://github.com/afeinstein20/wasp39b_niriss_paper), MIT
- Methods: Kempton et al. (2018) for TSM, Chen & Kipping (2017), Durkan et al. (2019) for spline flows, Romano et al. (2019) for conformal intervals

Related tools for full retrievals: petitRADTRANS, POSEIDON, PLATON, TauREx.

Code is MIT licensed.
