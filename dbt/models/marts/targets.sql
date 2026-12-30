-- Observing shortlist: how many JWST transits each planet needs for its easiest molecule.
with best as (
    select
        planet_name,
        any_value(scenario) as scenario,
        any_value(mode) as jwst_mode,
        any_value(metallicity) as assumed_metallicity,
        arg_max(molecule, snr_one_pass) as easiest_molecule,
        max(snr_one_pass) as snr_one_pass,
        min(transits_5sigma) as transits_5sigma,
        count(*) filter (where transits_5sigma <= 3) as molecules_within_3_transits
    from {{ source('ml', 'atlas') }}
    where transits_5sigma is not null
    group by planet_name
)

select
    row_number() over (order by b.transits_5sigma, b.snr_one_pass desc, p.planet_name) as rank,
    b.*,
    p.planet_class,
    p.t_eq_k,
    p.radius_rearth,
    p.mass_mearth,
    p.mass_source,
    p.mag_j_used as mag_j,
    p.mag_j_source,
    p.tsm,
    p.duration_hours,
    p.distance_pc,
    p.is_controversial,
    -- Reasons to look twice before writing a proposal
    concat_ws('; ',
        case when p.density_gcc < 0.1 then 'very low density, haze is a risk' end,
        case when p.mass_source = 'predicted' then 'mass is predicted' end,
        case when p.mag_j_source = 'estimated' then 'brightness is estimated' end,
        case when p.is_controversial then 'existence is disputed' end
    ) as caution,
    -- Hours on target, with as much time out of transit as in it plus an hour to settle
    ceil(b.transits_5sigma) * (2 * p.duration_hours + 1) as hours_needed
from best as b
inner join {{ ref('planets') }} as p using (planet_name)
