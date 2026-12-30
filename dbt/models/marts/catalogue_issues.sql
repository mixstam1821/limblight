-- Entries in the source catalogue that contradict physics. Worth reporting upstream.
select
    planet_name,
    'semi-major axis disagrees with period and star mass' as issue,
    semi_major_axis_au as listed_value,
    a_kepler_au as expected_value,
    semi_major_axis_au / a_kepler_au as ratio
from {{ ref('int_transiting') }}
where semi_major_axis_au / a_kepler_au not between 0.77 and 1.3
    and not star_mass_is_estimated
order by abs(ln(ratio)) desc
