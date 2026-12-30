-- The table to start from: one row per transiting planet, measured or predicted mass, and
-- the usual back-of-the-envelope atmosphere numbers.
with joined as (
    select
        t.*,
        coalesce(t.measured_mass_mearth, m.mass_p50) as mass_mearth,
        case when t.measured_mass_mearth is null then 'predicted' else 'measured' end as mass_source,
        m.mass_p16 as predicted_mass_p16,
        m.mass_p50 as predicted_mass_p50,
        m.mass_p84 as predicted_mass_p84
    from {{ ref('int_transiting') }} as t
    inner join {{ source('ml', 'mass_predictions') }} as m using (planet_name)
),

physical as (
    select
        *,
        9.80665 * mass_mearth / power(radius_rearth, 2) as gravity_ms2,
        5.514 * mass_mearth / power(radius_rearth, 3) as density_gcc,
        case
            when radius_rearth < 1.6 then 'rocky'
            when radius_rearth < 4 then 'sub-Neptune'
            when radius_rearth < 8 then 'Neptune-like'
            else 'giant'
        end as planet_class
    from joined
)

select
    *,
    1.380649e-23 * t_eq_k / (2.3 * 1.66053907e-27 * gravity_ms2) / 1000 as scale_height_km,
    -- Transmission spectroscopy metric, Kempton et al. (2018)
    case
        when radius_rearth < 1.5 then 0.190
        when radius_rearth < 2.75 then 1.26
        when radius_rearth < 4 then 1.28
        else 1.15
    end * power(radius_rearth, 3) * t_eq_k / (mass_mearth * power(star_radius_rsun, 2))
        * power(10, -mag_j_used / 5) as tsm,
    -- Escape velocity against starlight, relative to Mars. Above zero: holds on to gas better
    -- than Mars does. A rough guide in the spirit of the "cosmic shoreline".
    log10(power(11.186 * sqrt(mass_mearth / radius_rearth) / 5.03, 4) / (insolation_earth / 0.43)) as retention_vs_mars
from physical
