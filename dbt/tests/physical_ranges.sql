-- Any row here is a planet whose derived numbers cannot be right.
select planet_name, t_eq_k, transit_depth, duration_hours, predicted_mass_p16, predicted_mass_p84
from {{ ref('planets') }}
where t_eq_k not between 20 and 6000
    or transit_depth not between 0 and 1.2
    or duration_hours not between 0.1 and 200
    or not (predicted_mass_p16 <= predicted_mass_p50 and predicted_mass_p50 <= predicted_mass_p84)
