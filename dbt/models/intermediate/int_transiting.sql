-- Transiting planets with everything the physics needs, derived where the catalogue is silent.
with base as (
    select
        *,
        radius_rjup * 11.209 as radius_rearth,
        case when mass_kind = 'true' then mass_mjup * 317.83 end as measured_mass_mearth,
        coalesce(star_mass_msun, power(star_radius_rsun, 1.25)) as star_mass_used,
        star_mass_msun is null as star_mass_is_estimated
    from {{ ref('stg_planets') }}
    where is_transiting
),

kepler as (
    select
        *,
        power(star_mass_used * power(period_days / 365.25, 2), 1.0 / 3) as a_kepler_au,
        -- J magnitude of a blackbody with this star's size, temperature and distance,
        -- plus the average offset of the stars where both are known (see mag_j_offset)
        -2.5 * log10(
            3.7418e8 / power(1.235, 5) / (exp(14387.8 / (1.235 * star_teff_k)) - 1)
            * power(star_radius_rsun * 2.2546e-8 / distance_pc, 2) / 3.129e-9
        ) as mag_j_blackbody
    from base
),

mag_j_offset as (
    select
        round(least(star_teff_k, 7000) / 500) as teff_bin,
        median(mag_j - mag_j_blackbody) as offset_mag
    from kepler
    where mag_j is not null
    group by 1
),

orbit as (
    select
        kepler.*,
        coalesce(mag_j, mag_j_blackbody + offset_mag) as mag_j_used,
        case
            when mag_j is not null then 'measured'
            when mag_j_blackbody + offset_mag is not null then 'estimated'
        end as mag_j_source,
        -- Trust the listed orbit unless it breaks Kepler's third law outright;
        -- those cases are reported in catalogue_issues
        case
            when semi_major_axis_au / a_kepler_au between 0.77 and 1.3 then semi_major_axis_au
            else a_kepler_au
        end as a_au
    from kepler
    left join mag_j_offset on round(least(star_teff_k, 7000) / 500) = teff_bin
)

select
    *,
    -- Zero albedo, full heat redistribution
    star_teff_k * sqrt(star_radius_rsun * 0.00465047 / (2 * a_au)) as t_eq_k,
    power(star_radius_rsun, 2) * power(star_teff_k / 5772, 4) / power(a_au, 2) as insolation_earth,
    power(radius_rjup * 0.10276 / star_radius_rsun, 2) as transit_depth,
    -- Chord across the star; impact parameter defaults to 0.3 when it is unknown
    period_days * 24 / pi() * asin(least(1.0,
        star_radius_rsun * 0.00465047 / a_au * sqrt(greatest(0.05,
            power(1 + radius_rjup * 0.10276 / star_radius_rsun, 2)
            - power(least(coalesce(
                impact_parameter,
                a_au / (star_radius_rsun * 0.00465047) * abs(cos(radians(inclination_deg))),
                0.3), 0.95), 2)
        ))
    )) as duration_hours
from orbit
where radius_rjup is not null
    and period_days is not null
    and star_radius_rsun is not null
    and star_teff_k is not null
