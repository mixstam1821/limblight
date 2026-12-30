-- One clean row per confirmed planet. Impossible values become null rather than
-- dropping the planet, so a typo in one column costs only that column.
with ranked as (
    select
        *,
        row_number() over (
            partition by planet_name
            order by (radius_rjup is not null)::int + (mass_mjup is not null)::int + (mag_j is not null)::int desc,
                system_name
        ) as copy
    from {{ source('bronze', 'oec_planets') }}
    where list_contains(lists, 'Confirmed planets')
        and not list_contains(lists, 'Retracted planet candidate')
        and not list_contains(lists, 'Solar System')
)

select
    planet_name,
    aliases,
    system_name,
    star_name,
    list_contains(lists, 'Controversial') as is_controversial,
    is_transiting,
    discovery_method,
    discovery_year,
    distance_pc,
    ra,
    dec,
    case when radius_rjup between 0.02 and 3 then radius_rjup end as radius_rjup,
    radius_err_rjup,
    case when mass_mjup between 0.00001 and 80 then mass_mjup end as mass_mjup,
    mass_err_mjup,
    mass_kind,
    case when period_days > 0 then period_days end as period_days,
    case when semi_major_axis_au > 0 then semi_major_axis_au end as semi_major_axis_au,
    case when eccentricity between 0 and 0.99 then eccentricity end as eccentricity,
    case when inclination_deg between 60 and 120 then inclination_deg end as inclination_deg,
    impact_parameter,
    case when star_mass_msun between 0.05 and 10 then star_mass_msun end as star_mass_msun,
    case when star_radius_rsun between 0.05 and 100 then star_radius_rsun end as star_radius_rsun,
    case when star_teff_k between 1500 and 50000 then star_teff_k end as star_teff_k,
    star_metallicity,
    mag_v,
    mag_j,
    mag_k,
    ingested_at
from ranked
where copy = 1
