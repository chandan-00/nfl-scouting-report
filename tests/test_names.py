from nfl_scout.names import TEAM_NAMES, team_name_problems


def test_a_state_name_used_for_a_team_is_flagged_with_the_city():
    problems = team_name_problems("Indiana's run game leans right [oc5].")
    assert len(problems) == 1
    assert "Indiana" in problems[0] and "Indianapolis" in problems[0]


def test_correct_team_names_pass():
    text = (
        "Indianapolis leans on the run; the Colts and IND rank 22nd. Houston, the Texans, "
        "Arizona, Minnesota, Tennessee, Carolina, New England and Washington are fine."
    )
    assert team_name_problems(text) == []


def test_former_team_names_are_flagged():
    problems = team_name_problems("Oakland and the Redskins")
    assert any("Las Vegas" in p for p in problems)
    assert any("Commanders" in p for p in problems)


def test_college_names_are_not_flagged():
    assert team_name_problems("The rookie from Ohio State and Texas A&M") == []


def test_each_wrong_name_is_reported_once():
    assert len(team_name_problems("Indiana runs. Indiana passes.")) == 1


def test_every_current_team_has_a_full_name():
    assert len({v for k, v in TEAM_NAMES.items() if k != "LAR"}) == 32
    assert TEAM_NAMES["IND"] == "Indianapolis Colts"


# --- Venue -------------------------------------------------------------------------------------

from nfl_scout.names import venue_problems  # noqa: E402


def test_away_at_home_passes_in_any_naming():
    for text in ("IND at HOU Week 11", "Colts at Texans", "Indianapolis @ Houston",
                 "Indianapolis Colts at the Houston Texans"):  # fmt: skip
        assert venue_problems(text, home="HOU", away="IND") == [], text


def test_backwards_venue_is_flagged():
    problems = venue_problems("Green Bay at Dallas Week 6", home="GB", away="DAL")
    assert len(problems) == 1
    assert "DAL at GB" in problems[0]


def test_visits_and_hosts_name_the_home_team_too():
    assert venue_problems("Colts Visit Texans", home="HOU", away="IND") == []
    assert venue_problems("Houston visits Indianapolis", home="HOU", away="IND") != []
    assert venue_problems("Houston hosts the Colts", home="HOU", away="IND") == []
    assert venue_problems("Indianapolis hosts Houston", home="HOU", away="IND") != []


def test_at_without_two_teams_is_not_a_venue():
    text = "IND at 36.4% on third down; HOU at home is strong; the Colts at their best"
    assert venue_problems(text, home="HOU", away="IND") == []


def test_the_rams_two_codes_both_count():
    assert venue_problems("SF at LA", home="LA", away="SF") == []
    assert venue_problems("Rams at 49ers", home="LA", away="SF") != []


def test_team_codes_match_only_in_capitals():
    assert venue_problems("Atlanta at no point trailed", home="ATL", away="NO") == []
    assert venue_problems("ATL at NO", home="ATL", away="NO") != []


# --- Player names -------------------------------------------------------------------------------

from nfl_scout.names import player_name_problems, players_in_results  # noqa: E402

PLAYERS = ["Khalil Shakir", "DJ Moore", "Dalton Kincaid", "Kenneth Walker III", "A.J. Brown"]


def test_an_invented_first_name_is_flagged_with_the_real_one():
    """A week-13 report expanded "K.Shakir" and "D.Moore" into Keiland Shakir and Dalton Moore."""
    text = "Keiland Shakir leads targets, then Dalton Moore. Keiland Shakir again."
    assert player_name_problems(text, PLAYERS) == [
        '"Keiland Shakir" is not a player in this report\'s data: write Khalil Shakir',
        '"Dalton Moore" is not a player in this report\'s data: write DJ Moore',
    ]


def test_real_names_short_forms_surnames_and_positions_pass():
    text = (
        "Khalil Shakir, DJ Moore, D.J. Moore, Ken Walker, AJ Brown and Dalton Kincaid play. "
        "Shakir leads; WR Moore and TE Kincaid follow. Then Walker runs, and Both Brown..."
    )
    assert player_name_problems(text, PLAYERS) == []


def test_players_who_share_a_surname_are_both_accepted():
    text = "Bijan Robinson and Brian Robinson split carries; Bryce Robinson does not."
    problems = player_name_problems(text, ["Bijan Robinson", "Brian Robinson"])
    assert problems == [
        '"Bryce Robinson" is not a player in this report\'s data: write Bijan Robinson or '
        "Brian Robinson"
    ]


def test_players_in_results_reads_full_names_and_injury_reports():
    results = [
        {"value": [{"player": "K.Shakir", "full_name": "Khalil Shakir"}, {"player": "D.Moore"}]},
        {"value": [{"player": "A.J. Brown", "status": "Out"}]},
        {
            "value": 14.0,
            "query_meta": {"player": {"name": "D.Kincaid", "full_name": "Dalton Kincaid"}},
        },
        None,
    ]
    assert players_in_results(results) == ["A.J. Brown", "Dalton Kincaid", "Khalil Shakir"]


def test_sentence_ends_and_capitalized_verbs_are_not_first_names():
    """Found on the saved reports: "Questionable. Spears", "Losing Brown", "Treat Dowdle"."""
    text = (
        "Kincaid is Questionable. Shakir leads. Losing Brown hurts; Keep Moore in front. "
        "Amon-Ra St. Brown is listed."
    )
    assert player_name_problems(text, PLAYERS) == []


def test_possessives_and_imperatives_are_not_first_names():
    text = "Confirm Tate's status. Tennessee's Pollard runs; Check Pollard early."
    assert player_name_problems(text, ["Carnell Tate", "Tony Pollard", "Kenneth Tate"]) == []
