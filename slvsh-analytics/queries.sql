-- Example analytics over schema.sql. Each query starts with "-- name: <id>"
-- (tests/test_schema.py runs every one). Parameters use :name; pass NULL to
-- skip a filter.
--
-- Every rate comes with its sample size. A trick tried twice says almost
-- nothing about difficulty, so callers should show n and use :min_n.


-- name: trick_frequency
-- How often each trick was set, attempted and landed, kept apart so retries
-- don't inflate "most common". Counts attempt_tricks, never footage segments,
-- so replays and other angles are not double-counted.
SELECT
  t.canonical_name,
  t.feature_type,
  (SELECT COUNT(*) FROM set_tricks st WHERE st.trick_id = t.id)                         AS times_set,
  (SELECT COUNT(*) FROM attempt_trick_detail d
     WHERE d.intended_trick_id = t.id AND d.result <> 'not_attempted')                  AS times_attempted,
  (SELECT COUNT(*) FROM attempt_trick_detail d
     WHERE d.performed_trick_id = t.id AND d.result = 'accepted')                       AS times_landed,
  (SELECT COUNT(DISTINCT s.game_id) FROM set_tricks st JOIN sets s ON s.id = st.set_id
     WHERE st.trick_id = t.id)                                                         AS games,
  (SELECT COUNT(DISTINCT d.skier_id) FROM attempt_trick_detail d
     WHERE d.performed_trick_id = t.id AND d.result = 'accepted')                       AS skiers_landed
FROM tricks t
ORDER BY times_set DESC, times_landed DESC, t.canonical_name;


-- name: rarest_tricks
-- Tricks set at least once, fewest first. "Rare" only means rare in the
-- games loaded so far; coverage of the archive matters more than this sort.
SELECT t.canonical_name, COUNT(*) AS times_set, COUNT(DISTINCT s.game_id) AS games
FROM set_tricks st
JOIN sets s   ON s.id = st.set_id
JOIN tricks t ON t.id = st.trick_id
GROUP BY t.id
ORDER BY times_set ASC, t.canonical_name
LIMIT 20;


-- name: match_success_rate
-- For each trick, how often opponents landed it when trying to match it.
-- A first measure of difficulty, confounded by who set it, who matched it,
-- the course and the sample size. Filter with :min_n.
SELECT
  t.canonical_name,
  COUNT(*)                                             AS n,
  SUM(d.result = 'accepted')                           AS landed,
  ROUND(1.0 * SUM(d.result = 'accepted') / COUNT(*), 2) AS success_rate
FROM attempt_trick_detail d
JOIN tricks t ON t.id = d.intended_trick_id
WHERE d.role IN ('match', 'revenge')
  AND d.result IN ('accepted', 'rejected')
GROUP BY t.id
HAVING COUNT(*) >= COALESCE(:min_n, 1)
ORDER BY success_rate ASC, n DESC;


-- name: search_tricks
-- Find footage by components. Uses the performed trick when known, else the
-- intended one. Returns a YouTube link at the moment the trick starts.
SELECT
  sk.display_name                          AS skier,
  COALESCE(tp.canonical_name, ti.canonical_name) AS trick,
  CASE WHEN tp.id IS NULL THEN 'intended' ELSE 'performed' END AS label_basis,
  (SELECT o.display_name FROM game_participants gp2 JOIN skiers o ON o.id = gp2.skier_id
    WHERE gp2.game_id = d.game_id AND gp2.skier_id <> d.skier_id LIMIT 1) AS opponent,
  g.title                                  AS game,
  g.played_on                              AS played_on,
  d.role, d.result, d.t_start,
  CASE WHEN v.platform = 'youtube' AND d.t_start IS NOT NULL
       THEN 'https://www.youtube.com/watch?v=' || v.external_id || '&t=' || CAST(d.t_start AS INTEGER) || 's'
  END                                      AS link
FROM attempt_trick_detail d
JOIN skiers sk         ON sk.id = d.skier_id
JOIN games g           ON g.id = d.game_id
JOIN source_videos v   ON v.id = g.source_video_id
JOIN tricks ti         ON ti.id = d.intended_trick_id
LEFT JOIN tricks tp    ON tp.id = d.performed_trick_id
JOIN tricks t          ON t.id = COALESCE(tp.id, ti.id)
WHERE (:takeoff    IS NULL OR t.takeoff = :takeoff)
  AND (:spin       IS NULL OR t.spin_degrees = :spin)
  AND (:inversions IS NULL OR t.inversions = :inversions)
  AND (:axis       IS NULL OR t.axis = :axis)
  AND (:grab       IS NULL OR EXISTS (SELECT 1 FROM trick_grabs tg WHERE tg.trick_id = t.id AND tg.grab = :grab))
  AND (:skier      IS NULL OR sk.display_name = :skier)
  AND (:result     IS NULL OR d.result = :result)
ORDER BY g.played_on, d.game_id, d.t_start;


-- name: closest_games
-- Several closeness measures side by side, so "closest" can be agreed on
-- later instead of hard-coded: final letter gap, tied states, lead changes,
-- and whether both skiers were one letter from losing.
WITH states AS (
  SELECT game_id, seq, letters_seat1 AS l1, letters_seat2 AS l2,
         CASE WHEN letters_seat1 < letters_seat2 THEN 1
              WHEN letters_seat2 < letters_seat1 THEN 2 END AS leader
  FROM game_events
  WHERE letters_seat1 IS NOT NULL AND letters_seat2 IS NOT NULL
),
leads AS (
  SELECT game_id, leader,
         LAG(leader) OVER (PARTITION BY game_id ORDER BY seq) AS prev_leader
  FROM states WHERE leader IS NOT NULL
)
SELECT
  g.title,
  ABS(MAX(CASE WHEN p.seat = 1 THEN p.final_letters END)
    - MAX(CASE WHEN p.seat = 2 THEN p.final_letters END))                     AS final_gap,
  (SELECT COUNT(*) FROM states s WHERE s.game_id = g.id AND s.l1 = s.l2 AND s.l1 > 0) AS tied_states,
  (SELECT COUNT(*) FROM leads l WHERE l.game_id = g.id
      AND l.prev_leader IS NOT NULL AND l.leader <> l.prev_leader)           AS lead_changes,
  (SELECT MAX(s.l1 >= 4 AND s.l2 >= 4) FROM states s WHERE s.game_id = g.id) AS both_on_last_letter
FROM games g
JOIN game_participants p ON p.game_id = g.id
WHERE EXISTS (SELECT 1 FROM states s WHERE s.game_id = g.id)
GROUP BY g.id
ORDER BY final_gap ASC, lead_changes DESC, tied_states DESC;


-- name: comebacks
-- Largest letter deficit the eventual winner came back from.
SELECT
  g.title,
  w.display_name AS winner,
  MAX(CASE WHEN p.seat = 1 THEN e.letters_seat1 - e.letters_seat2
           ELSE e.letters_seat2 - e.letters_seat1 END) AS max_deficit_overcome
FROM games g
JOIN game_participants p ON p.game_id = g.id AND p.is_winner = 1
JOIN skiers w            ON w.id = p.skier_id
JOIN game_events e       ON e.game_id = g.id
WHERE e.letters_seat1 IS NOT NULL AND e.letters_seat2 IS NOT NULL
GROUP BY g.id
HAVING max_deficit_overcome > 0
ORDER BY max_deficit_overcome DESC;


-- name: dogs_lives
-- Dog's lives per skier, and how many of the attempts they led to landed.
SELECT
  sk.display_name,
  COUNT(*)                     AS dogs_lives,
  SUM(a.outcome = 'landed')    AS landed,
  COUNT(DISTINCT e.game_id)    AS games
FROM game_events e
JOIN skiers sk     ON sk.id = e.skier_id
LEFT JOIN attempts a ON a.id = e.attempt_id
WHERE e.kind = 'dogs_life'
GROUP BY sk.id
ORDER BY dogs_lives DESC;


-- name: skier_profile
-- Per skier: what they set, how often they matched, which grabs they land.
SELECT
  sk.display_name,
  (SELECT COUNT(*) FROM sets s WHERE s.setter_skier_id = sk.id)                       AS sets_called,
  (SELECT COUNT(*) FROM attempts a WHERE a.skier_id = sk.id AND a.role IN ('match', 'revenge')
      AND a.outcome IN ('landed', 'failed'))                                          AS match_attempts,
  (SELECT COUNT(*) FROM attempts a WHERE a.skier_id = sk.id AND a.role IN ('match', 'revenge')
      AND a.outcome = 'landed')                                                       AS matches_landed,
  (SELECT COUNT(DISTINCT d.performed_trick_id) FROM attempt_trick_detail d
      WHERE d.skier_id = sk.id AND d.result = 'accepted')                             AS distinct_tricks_landed,
  (SELECT GROUP_CONCAT(grab, ', ') FROM (
      SELECT tg.grab FROM attempt_trick_detail d JOIN trick_grabs tg ON tg.trick_id = d.performed_trick_id
      WHERE d.skier_id = sk.id AND d.result = 'accepted'
      GROUP BY tg.grab ORDER BY COUNT(*) DESC, tg.grab LIMIT 3))                       AS top_grabs
FROM skiers sk
ORDER BY sk.display_name;


-- name: review_queue
-- Everything a person still has to check, oldest game first.
SELECT 'attempt_trick' AS kind, d.attempt_trick_id AS id, g.title, d.t_start, d.result
FROM attempt_trick_detail d JOIN games g ON g.id = d.game_id
WHERE d.review_status <> 'reviewed'
UNION ALL
SELECT 'ocr_read', o.id, v.title, o.t_start, o.raw_text
FROM ocr_reads o JOIN source_videos v ON v.id = o.source_video_id
WHERE o.review_status <> 'reviewed'
ORDER BY 3, 4;
