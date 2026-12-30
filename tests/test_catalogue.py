import xml.etree.ElementTree as ET
from datetime import UTC, datetime

import numpy as np

from limblight import catalogue, massmodel, noise
from limblight.atlas import metallicity_guess

XML = """<systems><system><name>S</name><distance>10</distance>
<binary><star><name>S A</name><radius>0.5</radius><temperature>3500</temperature>
  <planet><name>EPIC 1 b</name><name>K2-1 b</name><list>Confirmed planets</list><mass upperlimit="2" />
    <radius errorminus="0.1" errorplus="0.3">1.1</radius><istransiting>1</istransiting><discoveryyear>2015</discoveryyear></planet>
</star><planet><name>S(AB) c</name><mass type="msini">3</mass><radius/></planet></binary></system></systems>"""


def test_flattens_stars_binaries_and_limits():
    a, b = catalogue.rows(ET.fromstring(XML), datetime.now(UTC))
    assert a["planet_name"] == "K2-1 b" and "EPIC 1 b" in a["aliases"]
    assert a["mass_mjup"] is None and a["mass_kind"] == "limit"
    assert a["radius_rjup"] == 1.1 and np.isclose(a["radius_err_rjup"], 0.2)
    assert a["star_teff_k"] == 3500 and a["distance_pc"] == 10 and a["is_transiting"]
    assert b["star_name"] is None and b["mass_kind"] == "msini" and b["radius_rjup"] is None


def test_mass_intervals_cover_what_they_claim():
    rng = np.random.default_rng(0)
    x = np.column_stack([rng.uniform(-0.1, 1.2, 900), rng.normal(size=(900, 3))])
    y = 2 * x[:, 0] + rng.normal(0, 0.2, 900)
    m = massmodel.cross_validate(x, y, np.arange(900) // 2, folds=4)
    assert 0.62 < m["coverage_68"] < 0.76 and m["rms_dex"] < 0.25


def test_noise_scales_like_photons():
    a = noise.depth_error(2.0, 0.02, 5000, 12, 2, 0.4, 1)
    b = noise.depth_error(2.0, 0.02, 5000, 12, 2, 0.4, 4)
    photon = [np.sqrt(e**2 - noise.FLOOR**2) for e in (a, b)]
    assert np.isclose(photon[0] / photon[1], 2)
    assert noise.pick_mode(11).name == "NIRSpec PRISM" and noise.pick_mode(3) is None


def test_metallicity_follows_the_solar_system():
    assert 3 < metallicity_guess(317.8) < 5 and 40 < metallicity_guess(17) <= 100
