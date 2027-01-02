"""Number extractor: every number in report prose, linked to the claim marker that follows it."""

from nfl_scout.graph.state import Claim
from nfl_scout.numbers import check_numbers, extract_numbers, marker_problems


def values(text):
    return [(m.text, m.value, m.kind) for m in extract_numbers(text)]


def test_extracts_percents_decimals_and_negatives():
    assert values("Drops back on 61.2% of plays [oc1] at -0.14 EPA [oc2] and 6.5 men [oc3].") == [
        ("61.2%", 61.2, "percent"),
        ("-0.14", -0.14, "number"),
        ("6.5", 6.5, "number"),
    ]


def test_extracts_rankings_and_ratios():
    text = "SEA is 3rd in the league [oc1], first in the NFL [oc2], and runs twice as often [oc3]."
    assert values(text) == [
        ("3rd", 3, "ordinal"),
        ("first", 1, "ordinal"),
        ("twice", 2, "ratio"),
    ]
    assert values("Blitzes three times as often [dc1], 1.5x the rate [dc2].") == [
        ("three times", 3, "ratio"),
        ("1.5x", 1.5, "ratio"),
    ]


def test_ignores_downs_weeks_years_thresholds_and_markers():
    text = (
        "On 3rd-and-long and 1st and 2nd down, in weeks 1-5 of 2026 and week 4, "
        "third down, 5+ rushers, 20+ yard plays, the first half [oc12]."
    )
    assert values(text) == []


def test_ranges_are_not_negative_numbers():
    assert values("Gains 6-7 yards [oc1].") == [("6", 6, "number"), ("7", 7, "number")]


def test_links_each_number_to_the_next_marker_in_its_sentence():
    text = (
        "Opponents pass with 40.4% success [dc6] against 34.5% on runs [dc5]. "
        "It is only 11 drives. Box count is 6.5 [dc9]."
    )
    links = [(m.text, m.claim_id) for m in extract_numbers(text)]
    assert links == [("40.4%", "dc6"), ("34.5%", "dc5"), ("11", None), ("6.5", "dc9")]


def test_multi_marker_groups_pair_from_the_end():
    text = "Runs right 41.7% and left 30.3% [oc19, oc20]; total 72.0 and 9 [oc21]."
    links = [(m.text, m.claim_id) for m in extract_numbers(text)]
    assert links == [("41.7%", "oc19"), ("30.3%", "oc20"), ("72.0", None), ("9", "oc21")]


def _claim(cid, value, measure="value"):
    return Claim(claim_id=cid, text="t", stated_value=value, tool_call_id="o1", measure=measure)


def test_check_flags_unlinked_unknown_and_changed_numbers():
    text = (
        "Passes 61.2% [oc1], runs 38.0% [oc2], EPA 0.10 [oc9] on 27 plays. "
        "PROE is 5.1 points below expected [oc3]."
    )
    claims = [_claim("oc1", 61.2), _claim("oc2", 38.8), _claim("oc3", -5.1)]
    statuses = [(r.mention.text, r.status) for r in check_numbers(text, claims)]
    assert statuses == [
        ("61.2%", "ok"),
        ("38.0%", "value_mismatch"),  # the editor changed the number
        ("0.10", "unknown_claim"),
        ("27", "unlinked"),
        ("5.1", "ok"),  # sign carried by the words ("below")
    ]


def test_check_matches_at_the_precision_written():
    claims = [_claim("oc1", 85.18518), _claim("oc2", 3)]
    results = check_numbers("Passes 85.2% [oc1], 3rd in the league [oc2].", claims)
    assert [r.status for r in results] == ["ok", "ok"]


def test_adjacent_marker_groups_merge_and_plus_wording_is_a_threshold():
    text = "It allows -0.09 EPA on 183 dropbacks [dc1][dc2], and 4.9% go 20-plus yards [dc4]."
    links = [(m.text, m.claim_id) for m in extract_numbers(text)]
    assert links == [("-0.09", "dc1"), ("183", "dc2"), ("4.9%", "dc4")]


def test_check_pairs_one_marker_with_the_number_it_states():
    # One marker after two numbers: the marker belongs to 80.7, so 57 is the unsupported one.
    results = check_numbers("Drops back on 80.7% of 57 snaps [oc4].", [_claim("oc4", 80.7)])
    assert [(r.mention.text, r.mention.claim_id, r.status) for r in results] == [
        ("80.7%", "oc4", "ok"),
        ("57", None, "unlinked"),
    ]


def test_ignores_field_position_team_names_and_league_size():
    """Not stats: a yard line ("inside the 20"), the 49ers, and the 32 teams in the league. These
    were 40 of the 44 unlinked numbers in the live reports."""
    text = (
        "Only 34.1% [kc7] land inside the 20, 40.0% [kc8] inside the opponent's 20, and 31.6% "
        "[kc9] pin them inside their 20. The 49ers rank 24th [oc9] among 32 teams and 11th of 32 "
        "[sc11] in EPA."
    )
    assert values(text) == [
        ("34.1%", 34.1, "percent"),
        ("40.0%", 40.0, "percent"),
        ("31.6%", 31.6, "percent"),
        ("24th", 24.0, "ordinal"),
        ("11th", 11.0, "ordinal"),
    ]


def test_a_count_out_of_32_is_still_a_number():
    assert values("He converted 10 of 32 attempts [oc1].") == [
        ("10", 10.0, "number"),
        ("32", 32.0, "number"),
    ]


def test_ranked_n_of_32_keeps_the_rank_and_drops_the_league_size():
    assert values("Ranked 32 of 32 [dc3] and ranks 23 out of 32 teams [dc17].") == [
        ("32", 32.0, "number"),
        ("23", 23.0, "number"),
    ]


def test_marker_problems_name_the_claim_that_states_the_number():
    """The editor once shifted every marker by two: "76.7% [oc5]" where oc7 states 76.7."""
    claims = [_claim("oc5", 3.2), _claim("oc7", 76.7)]
    problems = marker_problems("Motion is used on 76.7% of plays [oc5].", claims)
    assert problems == ['"76.7%" cites [oc5], but oc5 states 3.2 (oc7 states 76.7)']


def test_marker_problems_flag_a_marker_with_no_claim():
    problems = marker_problems("They pass on 50.0% of plays [oc9].", [_claim("oc1", 50.0)])
    assert problems == ['"50.0%" cites [oc9], which is not a claim (oc1 states 50.0)']


def test_marker_problems_ignore_correct_and_unlinked_numbers():
    text = "They pass on 50.0% of plays [oc1] and rank second in the league."
    assert marker_problems(text, [_claim("oc1", 50.0)]) == []


def test_marker_problems_prefer_a_claim_from_the_same_section():
    claims = [_claim("oc5", 3.2), _claim("ic8", 76.7), _claim("oc7", 76.7), _claim("mc6", 76.7)]
    problems = marker_problems("Motion is used on 76.7% of plays [oc5].", claims)
    assert problems == ['"76.7%" cites [oc5], but oc5 states 3.2 (oc7 states 76.7)']


def test_a_distance_range_in_words_is_a_threshold():
    text = "He made 66.7% from 50 yards and beyond [kc3] and 90.0% [kc4] from 40 yards or longer."
    assert values(text) == [("66.7%", 66.7, "percent"), ("90.0%", 90.0, "percent")]


def test_a_kick_distance_band_is_a_threshold():
    text = "He is 66.7% [kc4] from beyond 50 and 57.1% [kc5] from 40 to 49 yards, 9 attempts [kc6]."
    assert values(text) == [
        ("66.7%", 66.7, "percent"),
        ("57.1%", 57.1, "percent"),
        ("9", 9.0, "number"),
    ]


def test_a_hyphenated_inside_the_20_is_a_yard_line():
    text = "Punting has a 32.1% [kc9] inside-the-20 rate."
    assert values(text) == [("32.1%", 32.1, "percent")]
