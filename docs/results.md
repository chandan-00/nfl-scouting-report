# Evaluation results

- **Generated:** 2027-01-02
- **Model:** claude-haiku-5-5 on every node
- **Matchups:** eval/matchups_v1.json (40 games, 2026 weeks 4–7, after every model's training cutoff)
- **Data snapshot:** data/snapshots/nfl_2026-11-02.duckdb (sha256 75d205650945)

## Main comparison

Percentages show a 95% bootstrap interval over reports.

| Metric | Full graph | No fact-checker | Single agent |
|---|---|---|---|
| Reports | 120 | 120 | 120 |
| Reports with no tool calls | 0 | 0 | 0 |
| Draft claims | 10,611 | 10,647 | 5,706 |
| Draft claim accuracy | 99.0% (98.7–99.2) | 99.1% (98.9–99.3) | 99.2% (99.0–99.5) |
| Final claim accuracy | 100.0% (100.0–100.0) | 99.5% (99.3–99.7) | 99.5% (99.3–99.7) |
| Draft wording correct | 97.7% | 97.2% | 98.8% |
| Final wording correct | 100.0% | 96.9% | 98.8% |
| Claims written with no source | 0 | 0 | 1 |
| Unsupported numbers per draft | 1.3 | 1.5 | 0.7 |
| Report numbers per report | 65.9 | 69.0 | 47.2 |
| Report numbers unsupported | 0.1% | 0.3% | 1.5% |
| Report numbers mismatched | 0.0% | 0.1% | 0.3% |
| Claims corrected by revision | 247 | 0 | 0 |
| Claims dropped | 120 | 0 | 0 |
| Independent sample: tool agrees | 100.0% | 100.0% | 100.0% |
| Independent sample: stated value agrees | 99.5% | 99.8% | 99.1% |
| Seeded errors caught | 99.9% | 100.0% | 99.9% |
| Checker false positives (seeded) | 1 | 1 | 1 |
| Tool error rate | 1.7% | 2.3% | 5.7% |
| Output tokens per report | 48,797 | 33,243 | 22,803 |
| Cost per report | $0.031 | $0.021 | $0.014 |

## Seeded errors caught, by kind

| Kind | Full graph | No fact-checker | Single agent |
|---|---|---|---|
| unlinked_number | 100.0% | 100.0% | 100.0% |
| wrong_split | 99.7% | 100.0% | 99.7% |
| wrong_team | 100.0% | 100.0% | 100.0% |
| wrong_value | 100.0% | 100.0% | 100.0% |

## Draft claim accuracy by repeat

| Config | r1 | r2 | r3 |
|---|---|---|---|
| full | 99.1% | 98.9% | 98.8% |
| no_checker | 99.3% | 98.9% | 99.1% |
| single | 99.2% | 99.2% | 99.4% |

## Forward check

For each team-level number a final report cites: is the season-to-date value closer to the same metric in the game itself than the league average through the same week? Each (game, metric, split) counts once.

| Config | Claims | Report closer than league average |
|---|---|---|
| Full graph | 1,214 | 46.8% |
| No fact-checker | 1,249 | 46.2% |
| Single agent | 1,150 | 46.8% |

By metric (Full graph):

| Metric | Claims | Report closer | MAE report | MAE league |
|---|---|---|---|---|
| average_depth_of_target | 39 | 41.0% | 2.166 | 1.762 |
| epa_per_play | 290 | 47.2% | 0.206 | 0.201 |
| explosive_play_rate | 194 | 47.4% | 4.544 | 4.376 |
| pass_rate | 116 | 44.8% | 10.254 | 9.622 |
| pressure_proxy_rate | 106 | 41.5% | 5.028 | 4.375 |
| run_direction_rate | 107 | 58.9% | 11.383 | 12.210 |
| sack_rate | 79 | 45.6% | 3.746 | 3.449 |
| success_rate | 157 | 45.2% | 8.415 | 7.925 |
| third_down_conversion_rate | 126 | 45.2% | 10.977 | 10.120 |


## Hand grading

Blind grades (1-5) of 10 matchups per config, one grader (the project owner). Each matchup's three reports were shown as A/B/C in a shuffled order, and ranked 1-3.

| Criterion | Full graph | No fact-checker | Single agent |
|---|---|---|---|
| Relevance | 4.3 | 3.8 | 3.0 |
| Reasoning | 4.1 | 3.8 | 3.5 |
| Actionability | 4.2 | 3.8 | 3.6 |
| Coverage | 3.9 | 3.7 | 3.5 |
| Mean rank | 1.4 | 1.7 | 2.8 |
| Wins (ranked first) | 7 | 3 | 0 |

Paired by matchup: difference in the average of the four grades, with a 95% bootstrap interval over matchups.

| Comparison | Grade difference | Ranked higher |
|---|---|---|
| Full graph vs No fact-checker | +0.35 (-0.05 to +0.68) | 7/10 |
| Full graph vs Single agent | +0.72 (+0.33 to +1.10) | 8/10 |
| No fact-checker vs Single agent | +0.38 (+0.25 to +0.53) | 10/10 |

## Notes

- **Single-agent harness bug, fixed.** The first results (commit c817ace) were wrong for this config. About 10% of single-agent runs replied "ready" on turn 1, as the baseline prompt invites, and the forced final call then had no data. That produced 12 empty placeholder reports and very likely the 8 "no source" crashes (their traces weren't saved). This was a bug in the harness, not a weakness of the single agent, so those failures don't count against it. The agent is now sent back if it stops before calling a tool, and the prompt is unchanged. The 20 affected runs were regenerated, and all 120 now made at least 18 tool calls. The empty runs are kept in `runs/_invalid/`.
- **Checker tightened after the first scoring (2026-11-13).** The missed `wrong_split` errors all had claim texts that named both splits ("explosive run rate ... of pass plays"): the check only required the right word somewhere. It now also fails a claim that names the other play kind. In 28,133 real claims only 5 name both kinds, all of them mis-worded, so this adds almost no false positives. Seeding also now skips claims that already fail the clean check: some "misses" were seeded swaps that turned a wrong claim into a right one. Rescoring with the stricter check moved seeded catch to 99.9–100% and the full graph's final wording from 100% to 99.97% (one final claim fails). **Still not caught:** a claim that names the right team or side and also a wrong one ("Jeanty (KC) rush share of LV runs"). Many correct claims name both teams ("vs. Tennessee offense"), so a stricter rule there would raise false positives.
- **Seeded-error rows describe the checker, not the config.** Each config's drafts were seeded and run through the same deterministic checker. In the pipeline, the checker only runs in the full graph.
- **How accuracy is judged.** The project's checker re-runs each cited tool call. As an independent check, about 2,840 claims were re-derived with separate code. The tools agreed 100%, and the stated values agreed 99.3–99.8%.
- **Forward check is about the data, not the configs.** Season-to-date numbers through weeks 3–6 are no closer to the next game than the league average (46–48% "closer" in every config). The one exception is run direction. With 3–6 games of data, team splits regress toward the mean.
- **Forward check on live reports:** one document per week in [docs/forward/](forward/README.md). Week 10 is at 50.7% of 215 claims, week 11 at 49.5% of 311, week 12 at 50.0% of 372, week 13 at 46.3% of 350, week 14 at 51.8% of 342, week 15 at 47.8% of 395 and week 16 at 45.8% of 297 (13 of 16 games), all about or a little below the league average. Run direction is the one metric that beats it most weeks (62% in week 12, and a lower average miss than the league average again in week 13); third-down rate and pass rate are the weakest. The week-10 split between tendencies and efficiency did not hold up in weeks 11 to 16. Week 10 was first reported at 52.1%. nflverse has since re-computed EPA and success for every 2026 game: weeks 1–6 have the same 16,380 plays, but total EPA moved from +93.9 to −132.8. Re-scored on the current data, week 10's EPA result fell from 49% to 43%. The eval is unaffected because it is scored on the frozen Nov 2 snapshot.
- **Hand grading (usefulness).** The full graph scored highest on every criterion and was ranked first for 7 of 10 matchups. Against the single agent the gap is clear: +0.72 on the 1–5 scale (interval +0.33 to +1.10), and the full graph was ranked higher in 8 of 10. Against the no-checker graph the gap (+0.35) has an interval that crosses zero (−0.05 to +0.68), so with 10 matchups it is suggestive, not shown. The no-checker graph beat the single agent in all 10. Caveats: one grader (the project owner), blind but not independent, and only 10 matchups. The single agent's reports are also shorter (median 559 words against 658 for the full graph), which may weigh on relevance and coverage.
- **Readers found four errors the fact-checker can't see.** (1) **Venue.** "Green Bay at Dallas" was written for a game at Green Bay. The agents were never told who was at home. Of the eval titles that name a venue, 34% (full and no-checker) and 58% (single) get it wrong. Every message now states the home team (live reports from week 11). From 2026-11-21 a deterministic venue check also runs on each new live report. On the saved eval titles it reproduces the hand count exactly (34%, 34% and 58% of titles that name a venue). On the live reports it flags 5 of 14 in week 10 and 0 of 26 in week 11 and 0 of 32 in week 12, after the prompt fix. (2) **Point of view.** One single-agent report put Detroit's own defense under "Opponent defense", wrote its advice for Arizona, and added a fifth section. The numbers were all correct and correctly attributed, so only a reader could catch it. A scan of all 360 reports found this in that one report only. (3) **Team names** (found 2026-11-20 by comparing a live report with the game). One eval report (no-checker, TEN vs IND) and one week-11 live report call Indianapolis "Indiana". A team-name check now flags state and former names. It runs in the fact-checker and on the editor's report, and on every saved report it flags only those two reports, with no false alarms. (4) **Player first names** (found 2026-12-08 reading a week-13 report). Play-by-play names players "K.Shakir", and analysts made up first names from the initial: "Keiland Shakir" for Khalil Shakir, "Dalton Moore" for DJ Moore. The numbers were right. Player tools now return the roster full name, and the editor flags a first name that shares a known player's initial but isn't theirs. On the saved reports it flags 9, 7 and 2 of 120 eval reports (full, no-checker, single) and 5 of 100 live reports.
- **Scope:** one model (Claude Haiku 5.5), 40 matchups, 3 repeats per config. The MLflow store also holds an earlier 2-matchup pilot scoring.
