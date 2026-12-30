-- How complete the inputs are. Watch this after every refresh.
select
    count(*) as confirmed_planets,
    count(*) filter (where is_transiting) as transiting,
    (select count(*) from {{ ref('planets') }}) as usable_for_physics,
    (select count(*) from {{ ref('planets') }} where mass_source = 'measured') as with_measured_mass,
    (select count(*) from {{ ref('planets') }} where mag_j is not null) as with_j_magnitude,
    max(discovery_year) as newest_discovery,
    max(ingested_at) as ingested_at
from {{ ref('stg_planets') }}
