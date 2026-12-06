-- ============================================================
-- Stage fetched events (data/events_normalized.jsonl from fetch_events.py) into the events catalog.
--   * locate: real coordinates, else the named park (NYC Parks properties), else borough-only (approximate)
--   * clip to the five boroughs, attach borough / neighborhood (2020 NTAs) and nearest subway
--   * drop duplicates (same title + venue + start; and Ticketmaster <-> SeatGeek pairs)
--   * map each event onto the model's categories, type groups, price levels and vibe flags (no refit needed)
-- Output: data/staging/events.parquet ; copy into SideQuest-ML/data/events_v1.parquet
-- Run from the pipeline working folder:  duckdb < <SideQuest-ML>/data_pipeline/stage_events.sql
-- ============================================================
.bail on
LOAD spatial;
SET geometry_always_xy = true;

CREATE OR REPLACE MACRO haversine_m(lat1, lng1, lat2, lng2) AS
  2 * 6371000 * asin(sqrt(pow(sin(radians(lat2 - lat1) / 2), 2) +
      cos(radians(lat1)) * cos(radians(lat2)) * pow(sin(radians(lng2 - lng1) / 2), 2)));
CREATE OR REPLACE MACRO nkey(s) AS trim(regexp_replace(lower(coalesce(s, '')), '[^a-z0-9]+', ' ', 'g'));

CREATE OR REPLACE TEMP TABLE e AS
SELECT * FROM read_json('data/events_normalized.jsonl', format = 'newline_delimited',
  columns = {event_id: 'VARCHAR', source: 'VARCHAR', title: 'VARCHAR', segment: 'VARCHAR', genre: 'VARCHAR',
             subgenre: 'VARCHAR', family: 'BOOLEAN', start_local: 'VARCHAR', end_local: 'VARCHAR',
             venue_name: 'VARCHAR', location_text: 'VARCHAR', lat: 'DOUBLE', lng: 'DOUBLE',
             location_approximate: 'BOOLEAN', borough_hint: 'VARCHAR', price_min: 'DOUBLE', price_max: 'DOUBLE',
             is_free: 'BOOLEAN', url: 'VARCHAR', image_url: 'VARCHAR', description: 'VARCHAR', categories: 'VARCHAR'});
UPDATE e SET start_local = left(start_local, 16), end_local = left(end_local, 16);   -- YYYY-MM-DDTHH:MM everywhere
DELETE FROM e WHERE start_local IS NULL OR length(start_local) < 16;
-- permitted "street events" that are services, not outings
DELETE FROM e WHERE source = 'nyc_permitted' AND regexp_matches(lower(title),
  'outreach|health|wellness|clean[- ]?up|screening|vaccin|blood drive|food distribution|registration|census|voter|enrollment|testing|clinic');

-- ---------- locate events without coordinates via the named park ----------
CREATE OR REPLACE TEMP TABLE parks AS
SELECT nkey(coalesce(signname, name311)) AS pkey, ST_Y(ST_PointOnSurface(geom)) AS plat, ST_X(ST_PointOnSurface(geom)) AS plng,
       try_cast(acres AS DOUBLE) AS acres
FROM ST_Read('data/raw/parks_properties.geojson') WHERE NOT retired AND coalesce(signname, name311) IS NOT NULL;

CREATE OR REPLACE TEMP TABLE e_loc AS
SELECT e.* REPLACE (coalesce(e.lat, p.plat) AS lat, coalesce(e.lng, p.plng) AS lng),
       e.lat IS NULL AND p.plat IS NOT NULL AS located_by_park
FROM e LEFT JOIN (
  SELECT pkey, arg_max(plat, acres) AS plat, arg_max(plng, acres) AS plng FROM parks GROUP BY pkey   -- biggest park per name
) p ON e.lat IS NULL AND p.pkey = nkey(e.venue_name);

-- ---------- borough / neighborhood; clip to NYC ----------
CREATE OR REPLACE TEMP TABLE nta AS SELECT nta2020, ntaname, boroname, geom FROM ST_Read('data/raw/nta2020.geojson');
CREATE OR REPLACE TEMP TABLE e_geo AS
SELECT x.*, n.nta2020 AS nta_code, n.ntaname AS neighborhood,
       coalesce(n.boroname, CASE WHEN x.lat IS NULL THEN x.borough_hint END) AS borough
FROM e_loc x LEFT JOIN nta n ON x.lat IS NOT NULL AND ST_Contains(n.geom, ST_Point(x.lng, x.lat));
DELETE FROM e_geo WHERE borough IS NULL;                          -- outside the five boroughs (NJ, Long Island, ...)

-- ---------- nearest subway ----------
CREATE OR REPLACE TEMP TABLE s AS SELECT stop_name, lat, lng FROM 'data/staging/subway_stations.parquet';
CREATE OR REPLACE TEMP TABLE e_sub AS
SELECT e.event_id, arg_min(s.stop_name, haversine_m(e.lat, e.lng, s.lat, s.lng)) AS nearest_subway,
       round(min(haversine_m(e.lat, e.lng, s.lat, s.lng))) AS nearest_subway_m
FROM e_geo e JOIN s ON e.lat IS NOT NULL AND abs(e.lat - s.lat) < 0.09 AND abs(e.lng - s.lng) < 0.12
GROUP BY e.event_id;

-- ---------- duplicates ----------
-- (a) one venue at one start time is one performance (Ticketmaster lists e.g. "Wicked" and "Wicked (NY)"
--     separately); keep the listing with a price and image, then the shortest title
CREATE OR REPLACE TEMP TABLE e_dedup AS
SELECT * FROM e_geo
QUALIFY row_number() OVER (PARTITION BY source, coalesce(nkey(venue_name), nkey(title)), start_local
                           ORDER BY (price_min IS NULL), image_url IS NULL, length(title), event_id) = 1;
-- (b) Ticketmaster <-> SeatGeek: same start (+-30 min), venue within 150 m, similar title -> keep Ticketmaster,
--     take SeatGeek's price where Ticketmaster has none
CREATE OR REPLACE TEMP TABLE xpair AS
SELECT t.event_id AS tm_id, g.event_id AS sg_id, g.price_min AS sg_min, g.price_max AS sg_max, g.image_url AS sg_img
FROM e_dedup t JOIN e_dedup g ON t.source = 'ticketmaster' AND g.source = 'seatgeek'
 AND abs(epoch(strptime(t.start_local, '%Y-%m-%dT%H:%M')) - epoch(strptime(g.start_local, '%Y-%m-%dT%H:%M'))) <= 1800
 AND haversine_m(t.lat, t.lng, g.lat, g.lng) <= 150
 AND jaro_winkler_similarity(nkey(t.title), nkey(g.title)) >= 0.8
QUALIFY row_number() OVER (PARTITION BY t.event_id ORDER BY g.event_id) = 1;
CREATE OR REPLACE TEMP TABLE e_final AS
SELECT d.* REPLACE (coalesce(d.price_min, x.sg_min) AS price_min, coalesce(d.price_max, x.sg_max) AS price_max,
                    coalesce(d.image_url, x.sg_img) AS image_url)
FROM e_dedup d LEFT JOIN xpair x ON x.tm_id = d.event_id
WHERE d.event_id NOT IN (SELECT sg_id FROM xpair);

-- ---------- venue rating: events have none, so borrow the venue's (a place within 150 m, similar name) ----------
SET VARIABLE places = coalesce(nullif(getenv('SIDEQUEST_PLACES'), ''), 'SideQuest-ML/data/places_v1.parquet');
CREATE OR REPLACE TEMP TABLE venues AS
SELECT name AS vname, nkey(name) AS vkey, rating, rating_count, lat, lng FROM read_parquet(getvariable('places'))
WHERE rating IS NOT NULL;
CREATE OR REPLACE TEMP TABLE e_venue AS
SELECT f.event_id, arg_max(v.vname, jaro_winkler_similarity(nkey(split_part(f.venue_name, ' - ', 1)), v.vkey)) AS venue_match,
       arg_max(v.rating, jaro_winkler_similarity(nkey(split_part(f.venue_name, ' - ', 1)), v.vkey)) AS venue_rating,
       arg_max(v.rating_count, jaro_winkler_similarity(nkey(split_part(f.venue_name, ' - ', 1)), v.vkey)) AS venue_rating_count
FROM e_final f JOIN venues v
  ON f.lat IS NOT NULL AND abs(f.lat - v.lat) < 0.0014 AND abs(f.lng - v.lng) < 0.0018
 AND haversine_m(f.lat, f.lng, v.lat, v.lng) <= 150
 AND jaro_winkler_similarity(nkey(split_part(f.venue_name, ' - ', 1)), v.vkey) >= 0.85
GROUP BY f.event_id;

-- ---------- map onto the model ----------
CREATE OR REPLACE TABLE events AS
WITH m AS (
  SELECT f.*, sub.nearest_subway, sub.nearest_subway_m, ev.venue_rating, ev.venue_rating_count,
    lower(coalesce(f.categories, '') || ' ' || coalesce(f.title, '')) AS txt,
    hour(strptime(f.start_local, '%Y-%m-%dT%H:%M')) AS start_hour
  FROM e_final f LEFT JOIN e_sub sub USING (event_id) LEFT JOIN e_venue ev USING (event_id)
)
SELECT
  event_id AS master_id, source, title AS name,
  CASE
    WHEN source IN ('ticketmaster', 'seatgeek') AND regexp_matches(txt, 'museum|exhibit|experience|immersive') THEN 'Attractions & Tours'
    WHEN source IN ('ticketmaster', 'seatgeek') THEN 'Shows & Live Events'
    WHEN source = 'nyc_parks' AND regexp_matches(txt, 'fitness|yoga|dance|running|run |sports|swim|zumba|tai chi|exercise|workout|shape up') THEN 'Sports & Fitness'
    WHEN source = 'nyc_parks' AND regexp_matches(txt, 'film|movie|concert|music|perform|theater|theatre|arts|festival') THEN 'Shows & Live Events'
    WHEN source = 'nyc_parks' THEN 'Parks & Outdoors'
    WHEN segment = 'Parade' OR regexp_matches(txt, 'parade|festival|tree lighting|holiday|celebration|carnival') THEN 'Attractions & Tours'
    ELSE 'Shopping'
  END AS activity_category,
  CASE
    WHEN source IN ('ticketmaster', 'seatgeek') AND regexp_matches(txt, 'museum|exhibit|experience|immersive') THEN 'Exhibits & experiences'
    WHEN source IN ('ticketmaster', 'seatgeek') AND (segment = 'Sports' OR segment ILIKE '%sport%' OR segment IN ('nba','nhl','nfl','mlb','ncaa_basketball','ncaa_football','mls','tennis','boxing','wrestling')) THEN 'Sports games'
    WHEN source IN ('ticketmaster', 'seatgeek') AND (segment = 'Family' OR segment = 'family') THEN 'Family shows'
    WHEN source IN ('ticketmaster', 'seatgeek') AND (genre ILIKE '%comedy%' OR segment = 'comedy') THEN 'Comedy'
    WHEN source IN ('ticketmaster', 'seatgeek') AND (segment = 'Arts & Theatre' OR segment IN ('theater','broadway_tickets_national','classical','dance_performance_tour')) THEN 'Theater'
    WHEN source IN ('ticketmaster', 'seatgeek') THEN 'Live music & concerts'
    WHEN source = 'nyc_parks' AND regexp_matches(txt, 'fitness|yoga|dance|running|run |sports|swim|zumba|tai chi|exercise|workout|shape up') THEN 'Free fitness classes'
    WHEN source = 'nyc_parks' AND regexp_matches(txt, 'film|movie|concert|music|perform|theater|theatre|arts|festival') THEN 'Free shows & movies'
    WHEN source = 'nyc_parks' THEN 'Park programs & tours'
    WHEN segment = 'Parade' OR regexp_matches(txt, 'parade|festival|tree lighting|holiday|celebration|carnival') THEN 'Festivals & parades'
    ELSE 'Street fairs & markets'
  END AS type_group,
  coalesce(genre, segment) AS genre,
  start_local, end_local, venue_name, location_text,
  lat, lng, borough, neighborhood, nta_code, nearest_subway, nearest_subway_m,
  (lat IS NULL OR location_approximate) AND NOT coalesce(located_by_park, false) AS location_approximate,
  price_min, price_max,
  CASE WHEN is_free THEN 0
       WHEN price_min IS NULL THEN NULL
       WHEN price_min <= 20 THEN 1 WHEN price_min <= 30 THEN 2 WHEN price_min <= 90 THEN 3 ELSE 4 END AS price_final,
  CASE WHEN is_free THEN 'free' WHEN price_min IS NOT NULL THEN source || '_ticket_price' END AS price_final_source,
  -- vibe flags in the same columns the places use (NULL = unknown)
  CASE WHEN coalesce(family, false) OR regexp_matches(txt, 'kids|family|children') THEN true END AS good_for_children,
  NULL::BOOLEAN AS good_for_groups,
  CASE WHEN source IN ('nyc_parks', 'nyc_permitted') THEN true END AS outdoor_seating,
  CASE WHEN segment IN ('Music', 'concert') OR regexp_matches(txt, 'concert|music') THEN true END AS live_music,
  NULL::BOOLEAN AS allows_dogs, NULL::BOOLEAN AS serves_cocktails, NULL::BOOLEAN AS serves_beer,
  NULL::BOOLEAN AS serves_wine, NULL::BOOLEAN AS reservable,
  start_hour >= 21 AS open_late,
  venue_rating AS rating, venue_rating_count AS rating_count,       -- the venue's Google rating (for ranking)
  url, image_url, left(description, 300) AS description
FROM m;

COPY events TO 'data/staging/events.parquet' (FORMAT parquet);
SELECT source, activity_category, type_group, count(*) AS n, count(price_final) AS priced,
       count(*) FILTER (WHERE location_approximate) AS approx_location
FROM events GROUP BY ALL ORDER BY source, n DESC;
SELECT borough, count(*) AS n FROM events GROUP BY 1 ORDER BY 2 DESC;
SELECT count(*) AS events, count(rating) AS with_venue_rating FROM events;
