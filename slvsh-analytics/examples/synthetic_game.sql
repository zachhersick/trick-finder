-- SYNTHETIC EXAMPLE. This game never happened. The skiers, tricks, times and
-- scores are made up to exercise the scoring queries (letters, comebacks,
-- closeness, dog's lives), which the real example can't, because the
-- annotations it came from have no letters.
--
-- Scoring convention used here (an assumption until SLVSH confirms the rules):
-- a failed match gives the matcher a letter, a failed set passes the turn,
-- five letters lose, and a dog's life gives a skier on their last letter a
-- second try (try_no 2).

PRAGMA foreign_keys = ON;

INSERT INTO source_videos (platform, external_id, title) VALUES ('example', 'synthetic-001', 'Synthetic example game') ON CONFLICT DO NOTHING;
INSERT INTO skiers (display_name) VALUES ('Example Skier A') ON CONFLICT DO NOTHING;
INSERT INTO skiers (display_name) VALUES ('Example Skier B') ON CONFLICT DO NOTHING;
INSERT INTO tricks (canonical_name, feature_type, takeoff, direction, spin_degrees, axis, inversions, definition_status) VALUES ('Switch Double 1080 Japan', 'jump', 'switch', NULL, 1080, NULL, 2, 'partial') ON CONFLICT DO NOTHING;
INSERT INTO trick_grabs (trick_id, ord, grab, hand) VALUES ((SELECT id FROM tricks WHERE canonical_name = 'Switch Double 1080 Japan'), 1, 'japan', NULL) ON CONFLICT DO NOTHING;
INSERT INTO tricks (canonical_name, feature_type, takeoff, direction, spin_degrees, axis, inversions, definition_status) VALUES ('Right 720 Blunt', 'jump', NULL, 'right', 720, NULL, NULL, 'partial') ON CONFLICT DO NOTHING;
INSERT INTO trick_grabs (trick_id, ord, grab, hand) VALUES ((SELECT id FROM tricks WHERE canonical_name = 'Right 720 Blunt'), 1, 'blunt', NULL) ON CONFLICT DO NOTHING;
INSERT INTO tricks (canonical_name, feature_type, takeoff, direction, spin_degrees, axis, inversions, definition_status) VALUES ('Flat 540 Critical', 'jump', NULL, NULL, 540, 'flat', 0, 'partial') ON CONFLICT DO NOTHING;
INSERT INTO trick_grabs (trick_id, ord, grab, hand) VALUES ((SELECT id FROM tricks WHERE canonical_name = 'Flat 540 Critical'), 1, 'critical', NULL) ON CONFLICT DO NOTHING;
INSERT INTO tricks (canonical_name, feature_type, takeoff, direction, spin_degrees, axis, inversions, definition_status) VALUES ('Switch Bio 900 Japan', 'jump', 'switch', NULL, 900, 'bio', 1, 'partial') ON CONFLICT DO NOTHING;
INSERT INTO trick_grabs (trick_id, ord, grab, hand) VALUES ((SELECT id FROM tricks WHERE canonical_name = 'Switch Bio 900 Japan'), 1, 'japan', NULL) ON CONFLICT DO NOTHING;

INSERT INTO games (id, source_video_id, title, season, event_name, review_status, notes) VALUES (9001, (SELECT id FROM source_videos WHERE platform = 'example' AND external_id = 'synthetic-001'), 'Synthetic: A vs. B', 'example', 'Synthetic examples', 'reviewed', 'Made-up game for testing queries.');
INSERT INTO game_participants (game_id, skier_id, seat, final_letters, is_winner) VALUES (9001, (SELECT id FROM skiers WHERE display_name = 'Example Skier A'), 1, 5, 0);
INSERT INTO game_participants (game_id, skier_id, seat, final_letters, is_winner) VALUES (9001, (SELECT id FROM skiers WHERE display_name = 'Example Skier B'), 2, 3, 1);

-- Set 1: Example Skier A sets Switch Double 1080 Japan
INSERT INTO sets (id, game_id, seq, setter_skier_id, announced_text, source, review_status) VALUES (900101, 9001, 1, (SELECT id FROM skiers WHERE display_name = 'Example Skier A'), 'SWITCH DOUBLE 1080 JAPAN', 'manual', 'reviewed');
INSERT INTO set_tricks (set_id, pos, trick_id) VALUES (900101, 1, (SELECT id FROM tricks WHERE canonical_name = 'Switch Double 1080 Japan'));
INSERT INTO attempts (id, set_id, skier_id, role, try_no, outcome, t_start, t_end, source, review_status) VALUES (90011, 900101, (SELECT id FROM skiers WHERE display_name = 'Example Skier A'), 'set', 1, 'landed', 10.0, 14.0, 'manual', 'reviewed');
INSERT INTO attempt_tricks (id, attempt_id, pos, performed_trick_id, result, t_start, t_end, source, review_status) VALUES (9001001, 90011, 1, (SELECT id FROM tricks WHERE canonical_name = 'Switch Double 1080 Japan'), 'accepted', 10.0, 14.0, 'manual', 'reviewed');
INSERT INTO attempts (id, set_id, skier_id, role, try_no, outcome, t_start, t_end, source, review_status) VALUES (90012, 900101, (SELECT id FROM skiers WHERE display_name = 'Example Skier B'), 'match', 1, 'failed', 20.0, 24.0, 'manual', 'reviewed');
INSERT INTO attempt_tricks (id, attempt_id, pos, performed_trick_id, result, t_start, t_end, source, review_status) VALUES (9001002, 90012, 1, NULL, 'rejected', 20.0, 24.0, 'manual', 'reviewed');
INSERT INTO game_events (game_id, seq, t, kind, skier_id, attempt_id, letters_seat1, letters_seat2) VALUES (9001, 1, 30.0, 'letter', (SELECT id FROM skiers WHERE display_name = 'Example Skier B'), 90012, 0, 1);

-- Set 2: Example Skier A sets Right 720 Blunt
INSERT INTO sets (id, game_id, seq, setter_skier_id, announced_text, source, review_status) VALUES (900102, 9001, 2, (SELECT id FROM skiers WHERE display_name = 'Example Skier A'), 'RIGHT 720 BLUNT', 'manual', 'reviewed');
INSERT INTO set_tricks (set_id, pos, trick_id) VALUES (900102, 1, (SELECT id FROM tricks WHERE canonical_name = 'Right 720 Blunt'));
INSERT INTO attempts (id, set_id, skier_id, role, try_no, outcome, t_start, t_end, source, review_status) VALUES (90013, 900102, (SELECT id FROM skiers WHERE display_name = 'Example Skier A'), 'set', 1, 'landed', 30.0, 34.0, 'manual', 'reviewed');
INSERT INTO attempt_tricks (id, attempt_id, pos, performed_trick_id, result, t_start, t_end, source, review_status) VALUES (9001003, 90013, 1, (SELECT id FROM tricks WHERE canonical_name = 'Right 720 Blunt'), 'accepted', 30.0, 34.0, 'manual', 'reviewed');
INSERT INTO attempts (id, set_id, skier_id, role, try_no, outcome, t_start, t_end, source, review_status) VALUES (90014, 900102, (SELECT id FROM skiers WHERE display_name = 'Example Skier B'), 'match', 1, 'failed', 40.0, 44.0, 'manual', 'reviewed');
INSERT INTO attempt_tricks (id, attempt_id, pos, performed_trick_id, result, t_start, t_end, source, review_status) VALUES (9001004, 90014, 1, NULL, 'rejected', 40.0, 44.0, 'manual', 'reviewed');
INSERT INTO game_events (game_id, seq, t, kind, skier_id, attempt_id, letters_seat1, letters_seat2) VALUES (9001, 2, 50.0, 'letter', (SELECT id FROM skiers WHERE display_name = 'Example Skier B'), 90014, 0, 2);

-- Set 3: Example Skier A sets Flat 540 Critical + Right 720 Blunt
INSERT INTO sets (id, game_id, seq, setter_skier_id, announced_text, source, review_status) VALUES (900103, 9001, 3, (SELECT id FROM skiers WHERE display_name = 'Example Skier A'), 'FLAT 540 CRITICAL / RIGHT 720 BLUNT', 'manual', 'reviewed');
INSERT INTO set_tricks (set_id, pos, trick_id) VALUES (900103, 1, (SELECT id FROM tricks WHERE canonical_name = 'Flat 540 Critical'));
INSERT INTO set_tricks (set_id, pos, trick_id) VALUES (900103, 2, (SELECT id FROM tricks WHERE canonical_name = 'Right 720 Blunt'));
INSERT INTO attempts (id, set_id, skier_id, role, try_no, outcome, t_start, t_end, source, review_status) VALUES (90015, 900103, (SELECT id FROM skiers WHERE display_name = 'Example Skier A'), 'set', 1, 'landed', 50.0, 58.0, 'manual', 'reviewed');
INSERT INTO attempt_tricks (id, attempt_id, pos, performed_trick_id, result, t_start, t_end, source, review_status) VALUES (9001005, 90015, 1, (SELECT id FROM tricks WHERE canonical_name = 'Flat 540 Critical'), 'accepted', 50.0, 54.0, 'manual', 'reviewed');
INSERT INTO attempt_tricks (id, attempt_id, pos, performed_trick_id, result, t_start, t_end, source, review_status) VALUES (9001006, 90015, 2, (SELECT id FROM tricks WHERE canonical_name = 'Right 720 Blunt'), 'accepted', 54.0, 58.0, 'manual', 'reviewed');
INSERT INTO attempts (id, set_id, skier_id, role, try_no, outcome, t_start, t_end, source, review_status) VALUES (90016, 900103, (SELECT id FROM skiers WHERE display_name = 'Example Skier B'), 'match', 1, 'failed', 64.0, 72.0, 'manual', 'reviewed');
INSERT INTO attempt_tricks (id, attempt_id, pos, performed_trick_id, result, t_start, t_end, source, review_status) VALUES (9001007, 90016, 1, (SELECT id FROM tricks WHERE canonical_name = 'Flat 540 Critical'), 'accepted', 64.0, 68.0, 'manual', 'reviewed');
INSERT INTO attempt_tricks (id, attempt_id, pos, performed_trick_id, result, t_start, t_end, source, review_status) VALUES (9001008, 90016, 2, NULL, 'rejected', 68.0, 72.0, 'manual', 'reviewed');
INSERT INTO game_events (game_id, seq, t, kind, skier_id, attempt_id, letters_seat1, letters_seat2) VALUES (9001, 3, 78.0, 'letter', (SELECT id FROM skiers WHERE display_name = 'Example Skier B'), 90016, 0, 3);

-- Set 4: Example Skier A sets Switch Bio 900 Japan
INSERT INTO sets (id, game_id, seq, setter_skier_id, announced_text, source, review_status) VALUES (900104, 9001, 4, (SELECT id FROM skiers WHERE display_name = 'Example Skier A'), 'SWITCH BIO 900 JAPAN', 'manual', 'reviewed');
INSERT INTO set_tricks (set_id, pos, trick_id) VALUES (900104, 1, (SELECT id FROM tricks WHERE canonical_name = 'Switch Bio 900 Japan'));
INSERT INTO attempts (id, set_id, skier_id, role, try_no, outcome, t_start, t_end, source, review_status) VALUES (90017, 900104, (SELECT id FROM skiers WHERE display_name = 'Example Skier A'), 'set', 1, 'failed', 78.0, 82.0, 'manual', 'reviewed');
INSERT INTO attempt_tricks (id, attempt_id, pos, performed_trick_id, result, t_start, t_end, source, review_status) VALUES (9001009, 90017, 1, NULL, 'rejected', 78.0, 82.0, 'manual', 'reviewed');

-- Set 5: Example Skier B sets Switch Bio 900 Japan
INSERT INTO sets (id, game_id, seq, setter_skier_id, announced_text, source, review_status) VALUES (900105, 9001, 5, (SELECT id FROM skiers WHERE display_name = 'Example Skier B'), 'SWITCH BIO 900 JAPAN', 'manual', 'reviewed');
INSERT INTO set_tricks (set_id, pos, trick_id) VALUES (900105, 1, (SELECT id FROM tricks WHERE canonical_name = 'Switch Bio 900 Japan'));
INSERT INTO attempts (id, set_id, skier_id, role, try_no, outcome, t_start, t_end, source, review_status) VALUES (90018, 900105, (SELECT id FROM skiers WHERE display_name = 'Example Skier B'), 'set', 1, 'landed', 88.0, 92.0, 'manual', 'reviewed');
INSERT INTO attempt_tricks (id, attempt_id, pos, performed_trick_id, result, t_start, t_end, source, review_status) VALUES (9001010, 90018, 1, (SELECT id FROM tricks WHERE canonical_name = 'Switch Bio 900 Japan'), 'accepted', 88.0, 92.0, 'manual', 'reviewed');
INSERT INTO attempts (id, set_id, skier_id, role, try_no, outcome, t_start, t_end, source, review_status) VALUES (90019, 900105, (SELECT id FROM skiers WHERE display_name = 'Example Skier A'), 'match', 1, 'failed', 98.0, 102.0, 'manual', 'reviewed');
INSERT INTO attempt_tricks (id, attempt_id, pos, performed_trick_id, result, t_start, t_end, source, review_status) VALUES (9001011, 90019, 1, NULL, 'rejected', 98.0, 102.0, 'manual', 'reviewed');
INSERT INTO game_events (game_id, seq, t, kind, skier_id, attempt_id, letters_seat1, letters_seat2) VALUES (9001, 4, 108.0, 'letter', (SELECT id FROM skiers WHERE display_name = 'Example Skier A'), 90019, 1, 3);

-- Set 6: Example Skier B sets Switch Double 1080 Japan
INSERT INTO sets (id, game_id, seq, setter_skier_id, announced_text, source, review_status) VALUES (900106, 9001, 6, (SELECT id FROM skiers WHERE display_name = 'Example Skier B'), 'SWITCH DOUBLE 1080 JAPAN', 'manual', 'reviewed');
INSERT INTO set_tricks (set_id, pos, trick_id) VALUES (900106, 1, (SELECT id FROM tricks WHERE canonical_name = 'Switch Double 1080 Japan'));
INSERT INTO attempts (id, set_id, skier_id, role, try_no, outcome, t_start, t_end, source, review_status) VALUES (90020, 900106, (SELECT id FROM skiers WHERE display_name = 'Example Skier B'), 'set', 1, 'landed', 108.0, 112.0, 'manual', 'reviewed');
INSERT INTO attempt_tricks (id, attempt_id, pos, performed_trick_id, result, t_start, t_end, source, review_status) VALUES (9001012, 90020, 1, (SELECT id FROM tricks WHERE canonical_name = 'Switch Double 1080 Japan'), 'accepted', 108.0, 112.0, 'manual', 'reviewed');
INSERT INTO attempts (id, set_id, skier_id, role, try_no, outcome, t_start, t_end, source, review_status) VALUES (90021, 900106, (SELECT id FROM skiers WHERE display_name = 'Example Skier A'), 'match', 1, 'failed', 118.0, 122.0, 'manual', 'reviewed');
INSERT INTO attempt_tricks (id, attempt_id, pos, performed_trick_id, result, t_start, t_end, source, review_status) VALUES (9001013, 90021, 1, NULL, 'rejected', 118.0, 122.0, 'manual', 'reviewed');
INSERT INTO game_events (game_id, seq, t, kind, skier_id, attempt_id, letters_seat1, letters_seat2) VALUES (9001, 5, 128.0, 'letter', (SELECT id FROM skiers WHERE display_name = 'Example Skier A'), 90021, 2, 3);

-- Set 7: Example Skier B sets Right 720 Blunt
INSERT INTO sets (id, game_id, seq, setter_skier_id, announced_text, source, review_status) VALUES (900107, 9001, 7, (SELECT id FROM skiers WHERE display_name = 'Example Skier B'), 'RIGHT 720 BLUNT', 'manual', 'reviewed');
INSERT INTO set_tricks (set_id, pos, trick_id) VALUES (900107, 1, (SELECT id FROM tricks WHERE canonical_name = 'Right 720 Blunt'));
INSERT INTO attempts (id, set_id, skier_id, role, try_no, outcome, t_start, t_end, source, review_status) VALUES (90022, 900107, (SELECT id FROM skiers WHERE display_name = 'Example Skier B'), 'set', 1, 'landed', 128.0, 132.0, 'manual', 'reviewed');
INSERT INTO attempt_tricks (id, attempt_id, pos, performed_trick_id, result, t_start, t_end, source, review_status) VALUES (9001014, 90022, 1, (SELECT id FROM tricks WHERE canonical_name = 'Right 720 Blunt'), 'accepted', 128.0, 132.0, 'manual', 'reviewed');
INSERT INTO attempts (id, set_id, skier_id, role, try_no, outcome, t_start, t_end, source, review_status) VALUES (90023, 900107, (SELECT id FROM skiers WHERE display_name = 'Example Skier A'), 'match', 1, 'landed', 138.0, 142.0, 'manual', 'reviewed');
INSERT INTO attempt_tricks (id, attempt_id, pos, performed_trick_id, result, t_start, t_end, source, review_status) VALUES (9001015, 90023, 1, (SELECT id FROM tricks WHERE canonical_name = 'Right 720 Blunt'), 'accepted', 138.0, 142.0, 'manual', 'reviewed');

-- Set 8: Example Skier B sets Flat 540 Critical
INSERT INTO sets (id, game_id, seq, setter_skier_id, announced_text, source, review_status) VALUES (900108, 9001, 8, (SELECT id FROM skiers WHERE display_name = 'Example Skier B'), 'FLAT 540 CRITICAL', 'manual', 'reviewed');
INSERT INTO set_tricks (set_id, pos, trick_id) VALUES (900108, 1, (SELECT id FROM tricks WHERE canonical_name = 'Flat 540 Critical'));
INSERT INTO attempts (id, set_id, skier_id, role, try_no, outcome, t_start, t_end, source, review_status) VALUES (90024, 900108, (SELECT id FROM skiers WHERE display_name = 'Example Skier B'), 'set', 1, 'landed', 148.0, 152.0, 'manual', 'reviewed');
INSERT INTO attempt_tricks (id, attempt_id, pos, performed_trick_id, result, t_start, t_end, source, review_status) VALUES (9001016, 90024, 1, (SELECT id FROM tricks WHERE canonical_name = 'Flat 540 Critical'), 'accepted', 148.0, 152.0, 'manual', 'reviewed');
INSERT INTO attempts (id, set_id, skier_id, role, try_no, outcome, t_start, t_end, source, review_status) VALUES (90025, 900108, (SELECT id FROM skiers WHERE display_name = 'Example Skier A'), 'match', 1, 'failed', 158.0, 162.0, 'manual', 'reviewed');
INSERT INTO attempt_tricks (id, attempt_id, pos, performed_trick_id, result, t_start, t_end, source, review_status) VALUES (9001017, 90025, 1, NULL, 'rejected', 158.0, 162.0, 'manual', 'reviewed');
INSERT INTO game_events (game_id, seq, t, kind, skier_id, attempt_id, letters_seat1, letters_seat2) VALUES (9001, 6, 168.0, 'letter', (SELECT id FROM skiers WHERE display_name = 'Example Skier A'), 90025, 3, 3);

-- Set 9: Example Skier B sets Flat 540 Critical + Right 720 Blunt
INSERT INTO sets (id, game_id, seq, setter_skier_id, announced_text, source, review_status) VALUES (900109, 9001, 9, (SELECT id FROM skiers WHERE display_name = 'Example Skier B'), 'FLAT 540 CRITICAL / RIGHT 720 BLUNT', 'manual', 'reviewed');
INSERT INTO set_tricks (set_id, pos, trick_id) VALUES (900109, 1, (SELECT id FROM tricks WHERE canonical_name = 'Flat 540 Critical'));
INSERT INTO set_tricks (set_id, pos, trick_id) VALUES (900109, 2, (SELECT id FROM tricks WHERE canonical_name = 'Right 720 Blunt'));
INSERT INTO attempts (id, set_id, skier_id, role, try_no, outcome, t_start, t_end, source, review_status) VALUES (90026, 900109, (SELECT id FROM skiers WHERE display_name = 'Example Skier B'), 'set', 1, 'landed', 168.0, 176.0, 'manual', 'reviewed');
INSERT INTO attempt_tricks (id, attempt_id, pos, performed_trick_id, result, t_start, t_end, source, review_status) VALUES (9001018, 90026, 1, (SELECT id FROM tricks WHERE canonical_name = 'Flat 540 Critical'), 'accepted', 168.0, 172.0, 'manual', 'reviewed');
INSERT INTO attempt_tricks (id, attempt_id, pos, performed_trick_id, result, t_start, t_end, source, review_status) VALUES (9001019, 90026, 2, (SELECT id FROM tricks WHERE canonical_name = 'Right 720 Blunt'), 'accepted', 172.0, 176.0, 'manual', 'reviewed');
INSERT INTO attempts (id, set_id, skier_id, role, try_no, outcome, t_start, t_end, source, review_status) VALUES (90027, 900109, (SELECT id FROM skiers WHERE display_name = 'Example Skier A'), 'match', 1, 'failed', 182.0, 190.0, 'manual', 'reviewed');
INSERT INTO attempt_tricks (id, attempt_id, pos, performed_trick_id, result, t_start, t_end, source, review_status) VALUES (9001020, 90027, 1, (SELECT id FROM tricks WHERE canonical_name = 'Flat 540 Critical'), 'accepted', 182.0, 186.0, 'manual', 'reviewed');
INSERT INTO attempt_tricks (id, attempt_id, pos, performed_trick_id, result, t_start, t_end, source, review_status) VALUES (9001021, 90027, 2, NULL, 'rejected', 186.0, 190.0, 'manual', 'reviewed');
INSERT INTO game_events (game_id, seq, t, kind, skier_id, attempt_id, letters_seat1, letters_seat2) VALUES (9001, 7, 196.0, 'letter', (SELECT id FROM skiers WHERE display_name = 'Example Skier A'), 90027, 4, 3);

-- Set 10: Example Skier B sets Switch Double 1080 Japan
INSERT INTO sets (id, game_id, seq, setter_skier_id, announced_text, source, review_status) VALUES (900110, 9001, 10, (SELECT id FROM skiers WHERE display_name = 'Example Skier B'), 'SWITCH DOUBLE 1080 JAPAN', 'manual', 'reviewed');
INSERT INTO set_tricks (set_id, pos, trick_id) VALUES (900110, 1, (SELECT id FROM tricks WHERE canonical_name = 'Switch Double 1080 Japan'));
INSERT INTO attempts (id, set_id, skier_id, role, try_no, outcome, t_start, t_end, source, review_status) VALUES (90028, 900110, (SELECT id FROM skiers WHERE display_name = 'Example Skier B'), 'set', 1, 'landed', 196.0, 200.0, 'manual', 'reviewed');
INSERT INTO attempt_tricks (id, attempt_id, pos, performed_trick_id, result, t_start, t_end, source, review_status) VALUES (9001022, 90028, 1, (SELECT id FROM tricks WHERE canonical_name = 'Switch Double 1080 Japan'), 'accepted', 196.0, 200.0, 'manual', 'reviewed');
INSERT INTO attempts (id, set_id, skier_id, role, try_no, outcome, t_start, t_end, source, review_status) VALUES (90029, 900110, (SELECT id FROM skiers WHERE display_name = 'Example Skier A'), 'match', 1, 'failed', 206.0, 210.0, 'manual', 'reviewed');
INSERT INTO attempt_tricks (id, attempt_id, pos, performed_trick_id, result, t_start, t_end, source, review_status) VALUES (9001023, 90029, 1, NULL, 'rejected', 206.0, 210.0, 'manual', 'reviewed');
INSERT INTO attempts (id, set_id, skier_id, role, try_no, outcome, t_start, t_end, source, review_status) VALUES (90030, 900110, (SELECT id FROM skiers WHERE display_name = 'Example Skier A'), 'match', 2, 'landed', 216.0, 220.0, 'manual', 'reviewed');
INSERT INTO attempt_tricks (id, attempt_id, pos, performed_trick_id, result, t_start, t_end, source, review_status) VALUES (9001024, 90030, 1, (SELECT id FROM tricks WHERE canonical_name = 'Switch Double 1080 Japan'), 'accepted', 216.0, 220.0, 'manual', 'reviewed');
INSERT INTO game_events (game_id, seq, t, kind, skier_id, attempt_id, letters_seat1, letters_seat2) VALUES (9001, 8, 226.0, 'dogs_life', (SELECT id FROM skiers WHERE display_name = 'Example Skier A'), 90030, 4, 3);

-- Set 11: Example Skier B sets Switch Bio 900 Japan
INSERT INTO sets (id, game_id, seq, setter_skier_id, announced_text, source, review_status) VALUES (900111, 9001, 11, (SELECT id FROM skiers WHERE display_name = 'Example Skier B'), 'SWITCH BIO 900 JAPAN', 'manual', 'reviewed');
INSERT INTO set_tricks (set_id, pos, trick_id) VALUES (900111, 1, (SELECT id FROM tricks WHERE canonical_name = 'Switch Bio 900 Japan'));
INSERT INTO attempts (id, set_id, skier_id, role, try_no, outcome, t_start, t_end, source, review_status) VALUES (90031, 900111, (SELECT id FROM skiers WHERE display_name = 'Example Skier B'), 'set', 1, 'landed', 226.0, 230.0, 'manual', 'reviewed');
INSERT INTO attempt_tricks (id, attempt_id, pos, performed_trick_id, result, t_start, t_end, source, review_status) VALUES (9001025, 90031, 1, (SELECT id FROM tricks WHERE canonical_name = 'Switch Bio 900 Japan'), 'accepted', 226.0, 230.0, 'manual', 'reviewed');
INSERT INTO attempts (id, set_id, skier_id, role, try_no, outcome, t_start, t_end, source, review_status) VALUES (90032, 900111, (SELECT id FROM skiers WHERE display_name = 'Example Skier A'), 'match', 1, 'failed', 236.0, 240.0, 'manual', 'reviewed');
INSERT INTO attempt_tricks (id, attempt_id, pos, performed_trick_id, result, t_start, t_end, source, review_status) VALUES (9001026, 90032, 1, NULL, 'rejected', 236.0, 240.0, 'manual', 'reviewed');
INSERT INTO game_events (game_id, seq, t, kind, skier_id, attempt_id, letters_seat1, letters_seat2) VALUES (9001, 9, 246.0, 'letter', (SELECT id FROM skiers WHERE display_name = 'Example Skier A'), 90032, 5, 3);
INSERT INTO game_events (game_id, seq, t, kind, skier_id, attempt_id, letters_seat1, letters_seat2) VALUES (9001, 10, 246.0, 'game_end', (SELECT id FROM skiers WHERE display_name = 'Example Skier B'), NULL, 5, 3);

-- One raw OCR read, kept next to its normalised text and the set it was linked to.
INSERT INTO ocr_reads (source_video_id, t_start, t_end, region, template_version, raw_text, confidence, normalized_text, set_id, review_status) VALUES ((SELECT id FROM source_videos WHERE platform = 'example' AND external_id = 'synthetic-001'), 10.0, 14.0, 'lower_third', 'example-v1', 'SW 10 DUB JAPAN', 0.93, 'Switch Double 1080 Japan', 900101, 'reviewed');
