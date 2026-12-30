-- Well-studied planets must come out close to their textbook values.
with truth (planet_name, t_eq_k, duration_hours, mass_mearth) as (
    values
        ('HD 209458 b', 1450, 3.0, 219),
        ('WASP-39 b', 1120, 2.8, 89),
        ('GJ 1214 b', 580, 0.88, 8.2),
        ('K2-18 b', 280, null, 8.6),
        ('TRAPPIST-1 e', 250, 0.93, 0.7)
)
select truth.planet_name, p.t_eq_k, p.duration_hours, p.mass_mearth
from truth
left join {{ ref('planets') }} as p using (planet_name)
where p.planet_name is null
    or abs(p.t_eq_k / truth.t_eq_k - 1) > 0.08
    or abs(p.duration_hours / truth.duration_hours - 1) > 0.15
    or abs(p.mass_mearth / truth.mass_mearth - 1) > 0.25
