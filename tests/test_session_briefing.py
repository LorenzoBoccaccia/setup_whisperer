# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for the pure briefing rules in coaching/session_briefing.py.

Zero mocks: nothing under test touches a database, a voice queue or a background thread."""
import ast
import dataclasses
import math
import re
import unittest
from pathlib import Path

from coaching.canonical import compound_class
from coaching.session_briefing import (
    QUALI_MODE_FINISH,
    QUALI_MODE_MULTI,
    RUN_REASON_SEED,
    RUN_REASON_TOPUP,
    PitService,
    PracticeRun,
    PracticeRunPlan,
    TyreFamily,
    TyreEvidence,
    TyreOption,
    admissible_families,
    plan_practice_runs,
    plan_qualifying,
    render_box_call,
    render_practice_plan,
    render_qualifying_plan,
    render_conditions_change,
    render_no_race_data,
    render_unknown_degradation,
    render_unsized_qualifying_tyre,
    tyre_family,
)
# The qualifying arithmetic is tested term by term, so its private helpers are
# imported deliberately: a wrong lap count checked only end to end tells you
# nothing about which of six terms moved.
from coaching.session_briefing import (
    _attempt_seconds,
    _best_lap_attempt,
    _feasible_attempts,
    _flying_laps_covered_by,
    _fuel_attempt,
    _fuel_mean,
    _lap_time,
)
from coaching.strategy_config import (
    DAMP_BAND_MAX_PERCENT,
    DAMP_BAND_MIN_PERCENT,
    DEFAULT_STRATEGY_PARAMETERS,
    SLICK_CLASSES,
    WET_CLASSES,
    admissible_compound_classes,
)
from models.track.constants import WETNESS_BUCKETS

# The values coaching/pit_planner.py passes in live: MIN_STINTS_FOR_SEVERITY
# from coaching/degradation_pooling.py and COLLECTION_LOCAL_WEIGHT_TARGET from
# the planner. They are literals here because these tests are about the RULE,
# not about the current tuning of the two thresholds.
MIN_LOCAL_STINTS = 2
MIN_LOCAL_WEIGHT = 0.7

PARAMS = DEFAULT_STRATEGY_PARAMETERS


def _option(
    compound="Medium",
    compound_cls="medium",
    base_lap_seconds=100.0,
    fuel_per_lap=3.0,
    cumulative_loss=(0.0, 0.02, 0.04),
    has_pace_curve=True,
    from_default_shape=False,
    shape_data_weight=0.5,
    local_weight=0.9,
    local_stints=5,
    local_laps=40,
    evidence_known=True,
):
    """A well-covered tyre; every test names only the field it is about.

    evidence_known=False is a compound the pooled model refuses to assess, not one with no laps."""
    return TyreOption(
        compound=compound,
        compound_cls=compound_cls,
        base_lap_seconds=base_lap_seconds,
        fuel_per_lap=fuel_per_lap,
        cumulative_loss=cumulative_loss,
        has_pace_curve=has_pace_curve,
        from_default_shape=from_default_shape,
        shape_data_weight=shape_data_weight,
        local_evidence=(
            TyreEvidence(
                local_weight=local_weight,
                local_stints=local_stints,
                local_laps=local_laps,
            )
            if evidence_known
            else None
        ),
    )


def _quali_option(
    compound="Soft",
    compound_cls="soft",
    base_lap_seconds=90.0,
    fuel_per_lap=3.0,
    loss_per_lap=0.02,
    age_horizon=30,
    cumulative_loss=None,
    **overrides,
):
    """The worked example's tyre: 90.0 s base, 3.0 L/lap, 0.020 s of loss a lap; age_horizon is longer than any planned run."""
    if cumulative_loss is None:
        cumulative_loss = tuple(loss_per_lap * age for age in range(age_horizon + 1))
    return _option(
        compound=compound,
        compound_cls=compound_cls,
        base_lap_seconds=base_lap_seconds,
        fuel_per_lap=fuel_per_lap,
        cumulative_loss=cumulative_loss,
        **overrides,
    )


def _quali(
    options=None,
    wetness_bucket=0,
    wetness_percent=None,
    session_seconds=1800.0,
    tank_liters=100.0,
    params=PARAMS,
):
    return plan_qualifying(
        wetness_bucket=wetness_bucket,
        wetness_percent=wetness_percent,
        options=[_quali_option()] if options is None else options,
        session_seconds=session_seconds,
        tank_liters=tank_liters,
        params=params,
    )


def _plan(options, wetness_bucket=0, wetness_percent=None, session_seconds=None):
    return plan_practice_runs(
        wetness_bucket=wetness_bucket,
        wetness_percent=wetness_percent,
        options=options,
        session_seconds=session_seconds,
        params=PARAMS,
        min_local_stints=MIN_LOCAL_STINTS,
        min_local_weight=MIN_LOCAL_WEIGHT,
    )


class TestCompoundPartition(unittest.TestCase):
    """The two class sets must jointly and exclusively cover compound_class()."""

    def test_wet_and_slick_classes_are_disjoint(self):
        """A compound cannot be in both class sets."""
        self.assertEqual(frozenset(), WET_CLASSES & SLICK_CLASSES)

    def test_every_class_the_classifier_can_produce_is_covered(self):
        """Every class the classifier can produce belongs to one of the two class sets."""
        produced = set()
        for name in (
            "Soft",
            "Slick Medium (M)",
            "Hard",
            "Intermediate",
            "Rain (WET)",
            "dry_compound",
        ):
            cls = compound_class("Le Mans Ultimate", name)
            self.assertIsNotNone(cls, f"{name} should classify")
            produced.add(cls)

        self.assertEqual({"soft", "medium", "hard", "inter", "wet", "dry"}, produced)
        self.assertEqual(produced, set(WET_CLASSES | SLICK_CLASSES))


class TestAdmissibleCompoundClassesByBucket(unittest.TestCase):
    """The bucket-only path: the lower-information fallback."""

    def test_dry_bucket_admits_only_slicks(self):
        """A dry bucket admits only slick classes."""
        self.assertEqual(SLICK_CLASSES, admissible_compound_classes(0))

    def test_damp_bucket_admits_both_families(self):
        """34-50% is genuinely ambiguous; both families are admissible."""
        self.assertEqual(SLICK_CLASSES | WET_CLASSES, admissible_compound_classes(1))

    def test_wet_buckets_admit_only_wets(self):
        """Wet buckets admit only wet classes."""
        self.assertEqual(WET_CLASSES, admissible_compound_classes(2))
        self.assertEqual(WET_CLASSES, admissible_compound_classes(3))

    def test_bucket_out_of_range_raises(self):
        """A bucket outside the known range raises."""
        for bad in (-1, 4):
            with self.assertRaises(ValueError):
                admissible_compound_classes(bad)


class TestAdmissibleCompoundClassesByPercent(unittest.TestCase):
    """The raw-percent path: the only one that can see the drizzle band."""

    def test_light_drizzle_below_the_bucket_edge_asks_for_both(self):
        """A damp percent inside bucket 0 asks for both families."""
        self.assertEqual(
            SLICK_CLASSES | WET_CLASSES,
            admissible_compound_classes(0, 25.0),
        )

    def test_genuinely_dry_track_still_gets_slicks_only(self):
        """A genuinely dry track gets slicks only."""
        self.assertEqual(SLICK_CLASSES, admissible_compound_classes(0, 2.0))
        self.assertEqual(SLICK_CLASSES, admissible_compound_classes(0, 0.0))

    def test_band_edges_are_inclusive_and_named(self):
        """The damp band edges are inclusive."""
        self.assertEqual(
            SLICK_CLASSES | WET_CLASSES,
            admissible_compound_classes(0, DAMP_BAND_MIN_PERCENT),
        )
        self.assertEqual(
            SLICK_CLASSES,
            admissible_compound_classes(0, DAMP_BAND_MIN_PERCENT - 0.1),
        )
        self.assertEqual(
            SLICK_CLASSES | WET_CLASSES,
            admissible_compound_classes(1, DAMP_BAND_MAX_PERCENT),
        )
        self.assertEqual(
            WET_CLASSES,
            admissible_compound_classes(2, DAMP_BAND_MAX_PERCENT + 0.1),
        )

    def test_soaked_track_admits_only_wets(self):
        self.assertEqual(WET_CLASSES, admissible_compound_classes(3, 80.0))

    def test_percent_out_of_range_raises(self):
        """A percent outside 0-100 raises."""
        for bad in (-0.5, 100.5):
            with self.assertRaises(ValueError):
                admissible_compound_classes(0, bad)

    def test_missing_percent_falls_back_to_the_bucket(self):
        """A missing percent falls back to the bucket."""
        for bucket in (0, 1, 2, 3):
            self.assertEqual(
                admissible_compound_classes(bucket),
                admissible_compound_classes(bucket, None),
            )

    def test_the_two_paths_agree_at_every_bucket_boundary(self):
        """The percent and bucket paths agree outside bucket 0."""
        for bucket, (lo, hi) in enumerate(WETNESS_BUCKETS):
            for percent in (float(lo), float(hi), (lo + hi) / 2.0):
                by_percent = admissible_compound_classes(bucket, percent)
                by_bucket = admissible_compound_classes(bucket)
                if bucket == 0 and percent >= DAMP_BAND_MIN_PERCENT:
                    self.assertEqual(SLICK_CLASSES | WET_CLASSES, by_percent)
                else:
                    self.assertEqual(by_bucket, by_percent)

    def test_upper_edge_tracks_the_bucket_table(self):
        """The damp band's upper edge tracks the bucket table."""
        self.assertEqual(float(WETNESS_BUCKETS[1][1]), DAMP_BAND_MAX_PERCENT)


class TestModulePurity(unittest.TestCase):
    """The import list IS the contract."""

    def test_purity(self):
        """Pure rule modules import no storage, voice or thread machinery."""
        source = (
            Path(__file__).resolve().parents[1] / "coaching" / "session_briefing.py"
        ).read_text(encoding="utf-8")

        imported = set()
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                # level > 0 would be a relative import, which cannot be checked
                # by name here — the module has none and must not grow one.
                self.assertEqual(0, node.level, "relative imports are not allowed")
                imported.add(node.module)

        forbidden = ("storage", "game_monitor", "voice", "models", "coaching.pit_planner")
        for module in imported:
            for prefix in forbidden:
                self.assertFalse(
                    module == prefix or module.startswith(prefix + "."),
                    f"coaching/session_briefing.py must not import {module}",
                )

        self.assertEqual(
            {"math", "dataclasses", "enum", "typing", "coaching.strategy_config"},
            imported,
        )


class TestTyreFamily(unittest.TestCase):
    """Placing a compound class in a family, including the ones we cannot place."""

    def test_wet_and_slick_classes_land_in_their_families(self):
        for cls in WET_CLASSES:
            self.assertIs(TyreFamily.WET, tyre_family(cls))
        for cls in SLICK_CLASSES:
            self.assertIs(TyreFamily.SLICK, tyre_family(cls))

    def test_unclassifiable_compound_is_either(self):
        """An unclassifiable compound is either family, never dropped."""
        self.assertIs(TyreFamily.EITHER, tyre_family(None))

    def test_unknown_class_raises(self):
        """An unknown compound class raises."""
        with self.assertRaises(ValueError):
            tyre_family("supersoft")


class TestAdmissibleFamilies(unittest.TestCase):
    """The family view must be derived from the class view, never re-derived."""

    def test_dry_admits_slicks_and_the_unclassifiable(self):
        self.assertEqual(
            frozenset({TyreFamily.SLICK, TyreFamily.EITHER}), admissible_families(0)
        )

    def test_damp_admits_both_real_families(self):
        self.assertEqual(
            frozenset({TyreFamily.SLICK, TyreFamily.WET, TyreFamily.EITHER}),
            admissible_families(1),
        )

    def test_soaked_admits_wets_and_the_unclassifiable(self):
        self.assertEqual(
            frozenset({TyreFamily.WET, TyreFamily.EITHER}), admissible_families(3)
        )

    def test_drizzle_percent_widens_the_dry_bucket(self):
        """A drizzle percent widens the dry bucket to ask for both families."""
        self.assertEqual(
            frozenset({TyreFamily.SLICK, TyreFamily.WET, TyreFamily.EITHER}),
            admissible_families(0, 25.0),
        )


class TestTyreOptionValidation(unittest.TestCase):
    """A contradictory option must die where it is built, not three calls later."""

    def test_non_zero_loss_at_age_zero_raises(self):
        """Non-zero loss at age zero raises."""
        with self.assertRaises(ValueError):
            _option(cumulative_loss=(0.02, 0.04))

    def test_non_monotone_loss_raises(self):
        """A non-monotone loss tuple raises."""
        with self.assertRaises(ValueError):
            _option(cumulative_loss=(0.0, 0.05, 0.03))

    def test_non_positive_base_lap_raises(self):
        """A non-positive base lap raises."""
        with self.assertRaises(ValueError):
            _option(base_lap_seconds=0.0)

    def test_non_positive_fuel_raises(self):
        with self.assertRaises(ValueError):
            _option(fuel_per_lap=0.0)


class TestPracticeNeed(unittest.TestCase):
    """Which tyres get asked for, and for how many laps."""

    def test_cold_option_asks_for_a_seed_run(self):
        """A compound with no pace curve is asked for a seed run."""
        plan = _plan([_option(compound="Soft", compound_cls="soft", has_pace_curve=False)])

        self.assertEqual(
            (PracticeRun("Soft", PARAMS.PRACTICE_RUN_LAPS_SEED, RUN_REASON_SEED),),
            plan.runs,
        )

    def test_thin_option_asks_for_a_topup(self):
        """A thin option is asked for a top-up run."""
        plan = _plan([_option(local_stints=1)])

        self.assertEqual(1, len(plan.runs))
        self.assertEqual(PARAMS.PRACTICE_RUN_LAPS_TOPUP, plan.runs[0].laps)
        self.assertEqual(RUN_REASON_TOPUP, plan.runs[0].reason)

    def test_thin_option_with_almost_no_local_laps_asks_for_a_full_run(self):
        """A thin option with almost no local laps is asked for a seed-sized run."""
        plan = _plan([_option(local_stints=1, local_laps=3)])

        self.assertEqual(PARAMS.PRACTICE_RUN_LAPS_SEED, plan.runs[0].laps)

    def test_an_option_with_no_evidence_reading_is_asked_for_nothing(self):
        """An option with evidence_known=False is asked for nothing."""
        plan = _plan([_option(evidence_known=False)])

        self.assertEqual((), plan.runs)

    def test_an_option_with_no_evidence_reading_and_no_curve_still_gets_a_seed(self):
        """A cold option still gets a seed run even without an evidence reading."""
        plan = _plan([_option(evidence_known=False, has_pace_curve=False)])

        self.assertEqual(
            (PracticeRun("Medium", PARAMS.PRACTICE_RUN_LAPS_SEED, RUN_REASON_SEED),),
            plan.runs,
        )

    def test_low_local_weight_is_thin_even_with_many_stints(self):
        """Low local weight is thin even with many stints."""
        plan = _plan([_option(local_stints=9, local_weight=0.2)])

        self.assertEqual(1, len(plan.runs))

    def test_covered_option_is_not_asked_for(self):
        """A covered option is not asked for."""
        self.assertEqual((), _plan([_option()]).runs)

    def test_fully_shrunk_shape_is_treated_as_prior_only(self):
        """A fully shrunk shape counts as prior-only."""
        option = _option(
            from_default_shape=False,
            shape_data_weight=0.0,
            local_weight=0.9,
            local_stints=5,
        )
        self.assertTrue(option.is_prior_only)

        plan = _plan([option])
        self.assertEqual(1, len(plan.runs))
        self.assertTrue(plan.prior_only)


class TestPracticeWeatherGate(unittest.TestCase):
    """The same one gate the race filter and the qualifying choice use."""

    def _thin(self, compound, compound_cls, base_lap_seconds=100.0):
        return _option(
            compound=compound,
            compound_cls=compound_cls,
            base_lap_seconds=base_lap_seconds,
            local_stints=1,
        )

    def test_wet_bucket_excludes_slicks(self):
        """A wet bucket excludes slick families."""
        plan = _plan(
            [self._thin("Soft", "soft"), self._thin("Rain (WET)", "wet")],
            wetness_bucket=3,
        )

        self.assertEqual(["Rain (WET)"], [run.compound for run in plan.runs])

    def test_damp_bucket_asks_for_both(self):
        """A damp bucket asks for both families."""
        plan = _plan(
            [self._thin("Soft", "soft"), self._thin("Rain (WET)", "wet")],
            wetness_bucket=1,
        )

        self.assertEqual(
            ["Rain (WET)", "Soft"],
            [run.compound for run in plan.runs],
            "wets lead: a slick cannot be evaluated on a wet track, but a wet "
            "run on a drying one still produces the wet data nobody has",
        )

    def test_unclassifiable_compound_is_never_excluded(self):
        """An unclassifiable compound is never excluded by the weather gate."""
        plan = _plan(
            [self._thin("Street (ST)", None)],
            wetness_bucket=3,
        )

        self.assertEqual(["Street (ST)"], [run.compound for run in plan.runs])

    def test_seed_runs_lead_topups_within_a_family(self):
        """Seed runs precede top-ups within a family."""
        plan = _plan(
            [
                _option(compound="Medium", base_lap_seconds=100.0, local_stints=1),
                _option(
                    compound="Soft",
                    compound_cls="soft",
                    base_lap_seconds=101.0,
                    has_pace_curve=False,
                ),
            ]
        )

        self.assertEqual(["Soft", "Medium"], [run.compound for run in plan.runs])


class TestUnnamedFamilies(unittest.TestCase):
    """No sim API in this repo enumerates the compounds a car can fit."""

    def test_missing_family_is_named_by_family_not_by_compound(self):
        """A missing family is named by family, not by an invented compound."""
        plan = _plan([_option(compound="Soft", compound_cls="soft")], wetness_bucket=3)

        self.assertEqual((), plan.runs)
        self.assertEqual((TyreFamily.WET,), plan.unnamed_families)

        spoken = render_practice_plan(plan, PARAMS)
        self.assertIn("wets", spoken)
        self.assertNotIn("Soft", spoken)

    def test_a_covered_family_is_not_reported_missing(self):
        plan = _plan([_option(compound="Rain (WET)", compound_cls="wet")], wetness_bucket=3)

        self.assertEqual((), plan.unnamed_families)

    def test_unclassifiable_compound_suppresses_the_missing_family_call(self):
        """An unclassifiable compound suppresses the missing-family call."""
        plan = _plan([_option(compound="Street (ST)", compound_cls=None)], wetness_bucket=3)

        self.assertEqual((), plan.unnamed_families)


class TestSessionBudget(unittest.TestCase):
    """Fitting the ask into the clock the driver actually has."""

    def _two_thin_runs(self):
        # Thin with no local laps -> two seed-sized 8-lap runs, both with a
        # pace curve so a reference lap time exists to budget against.
        return [
            _option(compound="Medium", base_lap_seconds=100.0, local_stints=1, local_laps=0),
            _option(
                compound="Hard",
                compound_cls="hard",
                base_lap_seconds=101.0,
                local_stints=1,
                local_laps=0,
            ),
        ]

    def test_budget_charges_out_and_in_lap_per_run(self):
        """Each run is charged its own out-lap and in-lap."""
        plan = _plan(self._two_thin_runs(), session_seconds=1900.0 / 0.8)

        self.assertTrue(plan.length_known)
        self.assertEqual([8, 7], [run.laps for run in plan.runs])

    def test_run_truncated_below_four_laps_is_dropped(self):
        """A run truncated below frontier_fit.MIN_LAPS_FOR_FIT is dropped."""
        plan = _plan(self._two_thin_runs(), session_seconds=1500.0 / 0.8)

        self.assertEqual([8], [run.laps for run in plan.runs])

    def test_a_run_that_does_not_fit_drops_everything_after_it(self):
        """An unaffordable run drops every run after it."""
        plan = _plan(self._two_thin_runs(), session_seconds=200.0)

        self.assertEqual((), plan.runs)
        self.assertTrue(plan.length_known)

    def test_unknown_length_still_produces_runs(self):
        """An unknown length still produces unbudgeted runs that say the length was unknown."""
        plan = _plan(self._two_thin_runs(), session_seconds=None)

        self.assertEqual([8, 8], [run.laps for run in plan.runs])
        self.assertFalse(plan.length_known)

    def test_the_default_model_caveat_describes_only_the_runs_that_survived(self):
        """The default-model caveat describes only the runs that survive trimming."""
        medium = _option(
            compound="Medium",
            compound_cls="medium",
            base_lap_seconds=88.0,
            from_default_shape=False,
            shape_data_weight=0.45,
            local_weight=0.30,
            local_stints=1,
            local_laps=3,
        )
        hard = _option(
            compound="Hard",
            compound_cls="hard",
            base_lap_seconds=92.0,
            from_default_shape=False,
            shape_data_weight=0.0,
            local_weight=0.9,
            local_stints=5,
            local_laps=20,
        )

        plan = _plan([medium, hard], session_seconds=900.0)

        self.assertEqual(["Medium"], [run.compound for run in plan.runs])
        self.assertFalse(plan.prior_only)
        self.assertNotIn("default tyre model", render_practice_plan(plan, PARAMS))

    def test_the_caveat_survives_when_the_prior_only_run_survives(self):
        """The caveat survives when the prior-only run survives trimming."""
        medium = _option(
            compound="Medium",
            compound_cls="medium",
            base_lap_seconds=88.0,
            from_default_shape=True,
            local_weight=0.30,
            local_stints=1,
            local_laps=3,
        )
        hard = _option(
            compound="Hard",
            compound_cls="hard",
            base_lap_seconds=92.0,
            from_default_shape=False,
            shape_data_weight=0.8,
            local_weight=0.30,
            local_stints=1,
            local_laps=3,
        )

        plan = _plan([medium, hard], session_seconds=900.0)

        self.assertEqual(["Medium"], [run.compound for run in plan.runs])
        self.assertTrue(plan.prior_only)
        self.assertIn("default tyre model", render_practice_plan(plan, PARAMS))

    def test_no_pace_curve_means_no_budget_to_measure_against(self):
        """No pace curve means no budget to measure against."""
        plan = _plan(
            [_option(compound="Soft", compound_cls="soft", has_pace_curve=False)],
            session_seconds=600.0,
        )

        self.assertEqual([8], [run.laps for run in plan.runs])
        self.assertFalse(plan.length_known)


class TestRenderPracticePlan(unittest.TestCase):
    """One string, one speak() call, no number the synthesiser will spell out."""

    def test_runs_render_as_one_sentence(self):
        plan = PracticeRunPlan(
            runs=(
                PracticeRun("Medium", 8, RUN_REASON_SEED),
                PracticeRun("Soft", 5, RUN_REASON_TOPUP),
            ),
            unnamed_families=(),
            length_known=True,
            prior_only=False,
            dropped_for_time=False,
        )

        self.assertEqual(
            "Practice plan. 8 laps on Medium to seed the model, then 5 on Soft.",
            render_practice_plan(plan, PARAMS),
        )

    def test_a_plan_the_budget_emptied_is_not_called_complete(self):
        """A plan emptied by the budget is not rendered as complete."""
        plan = _plan(
            [
                _option(compound="Medium", base_lap_seconds=100.0, local_stints=1, local_laps=0),
                _option(
                    compound="Hard",
                    compound_cls="hard",
                    base_lap_seconds=101.0,
                    local_stints=1,
                    local_laps=0,
                ),
            ],
            session_seconds=200.0,
        )

        self.assertEqual((), plan.runs)
        self.assertTrue(plan.dropped_for_time)
        self.assertEqual(
            "There is not enough session time here for a useful tyre run. "
            "Practice is yours for setup.",
            render_practice_plan(plan, PARAMS),
        )

    def test_empty_plan_is_spoken_not_swallowed(self):
        """An empty plan is spoken, not swallowed."""
        plan = _plan([_option()])

        self.assertFalse(plan.dropped_for_time)
        self.assertEqual(
            "Tyre data here is complete for these conditions. "
            "Practice is yours for setup.",
            render_practice_plan(plan, PARAMS),
        )

    def test_prior_only_plan_says_so_out_loud(self):
        """A prior-only practice plan says so out loud."""
        plan = _plan(
            [_option(compound="Rain (WET)", compound_cls="wet", from_default_shape=True)],
            wetness_bucket=3,
        )

        self.assertIn(
            "That is off our default tyre model, not your data here.",
            render_practice_plan(plan, PARAMS),
        )

    def test_no_rendered_string_contains_a_number_over_999(self):
        """No rendered practice string contains a number over 999."""
        grids = []
        for bucket in (0, 1, 2, 3):
            for seconds in (None, 200.0, 1800.0, 7200.0, 86400.0):
                grids.append(
                    _plan(
                        [
                            _option(compound="Medium", local_stints=1, local_laps=0),
                            _option(
                                compound="Rain (WET)",
                                compound_cls="wet",
                                has_pace_curve=False,
                            ),
                            _option(compound="Street (ST)", compound_cls=None),
                        ],
                        wetness_bucket=bucket,
                        session_seconds=seconds,
                    )
                )

        for plan in grids:
            spoken = render_practice_plan(plan, PARAMS)
            for number in re.findall(r"\d+", spoken):
                self.assertLess(
                    int(number), 1000, f"{number} would be spelled out digit by digit"
                )


class TestQualifyingArithmetic(unittest.TestCase):
    """The private terms, checked against the worked example unit by unit.

    L0 = 90.0 s, f = 3.0 L/lap, loss(n) = 0.020n s, Wup = 0.60 s, W = 0.0001 per litre."""

    def test_fuel_pays_for_the_out_lap_and_the_in_lap(self):
        """Qualifying fuel covers the out-lap, flying laps and the in-lap."""
        self.assertEqual(13, _fuel_attempt(3.0, 2, PARAMS))
        self.assertEqual(22, _fuel_attempt(3.0, 5, PARAMS))

        shipped_forgetting_the_in_lap = math.ceil(3.0 * (5 + 1)) + 1
        self.assertEqual(19, shipped_forgetting_the_in_lap)
        self.assertGreater(_fuel_attempt(3.0, 5, PARAMS), shipped_forgetting_the_in_lap)

    def test_fuel_mean_is_the_load_at_mid_lap(self):
        """The fuel basis is the mean load at mid-lap."""
        self.assertEqual(8.5, _fuel_mean(13.0, 3.0, 1))
        self.assertEqual(5.5, _fuel_mean(13.0, 3.0, 2))

    def test_fuel_mean_going_negative_raises(self):
        """A run that goes dry raises."""
        with self.assertRaises(ValueError):
            _fuel_mean(10.0, 3.0, 4)

    def test_warmup_is_charged_on_the_first_flying_lap_only(self):
        """Warm-up is charged on the first flying lap only."""
        option = _quali_option()

        # Lap 1: 90.0 + 0.60 warm-up + 0.020 of age, on a mean of 8.5 L.
        self.assertAlmostEqual(90.6970, _lap_time(option, 13, 1, PARAMS), places=4)
        # Lap 2: no warm-up, 0.040 of age, on a mean of 5.5 L.
        self.assertAlmostEqual(90.0895, _lap_time(option, 13, 2, PARAMS), places=4)

    def test_best_lap_of_an_attempt_is_found_by_scanning(self):
        """The best lap of an attempt is found by scanning, not a closed form."""
        seconds, index = _best_lap_attempt(_quali_option(), 2, PARAMS)

        self.assertEqual(2, index)
        self.assertAlmostEqual(90.0895, seconds, places=4)

    def test_attempt_duration_sums_out_lap_flying_laps_and_in_lap(self):
        """Attempt duration sums out-lap, flying laps and in-lap."""
        self.assertAlmostEqual(
            410.4533, _attempt_seconds(_quali_option(), 2, PARAMS), places=3
        )


class TestPlanQualifying(unittest.TestCase):
    """The decision: several short attempts, or one run to the flag."""

    def test_thirty_minute_session_runs_two_flying_laps_three_times(self):
        """The worked example: a 30-minute session runs two flying laps three times."""
        plan = _quali(session_seconds=1800.0)

        self.assertEqual(QUALI_MODE_MULTI, plan.mode)
        self.assertEqual("Soft", plan.compound)
        self.assertEqual(2, plan.flying_laps)
        self.assertEqual(13, plan.fuel_liters)
        self.assertEqual(3, plan.attempts)
        self.assertEqual(2, plan.best_lap_index)
        self.assertEqual(30, plan.session_minutes)

    def test_ten_minute_session_runs_to_the_flag(self):
        """Ten minutes runs to the flag rather than boxing."""
        plan = _quali(session_seconds=600.0)

        self.assertEqual(QUALI_MODE_FINISH, plan.mode)
        self.assertEqual(3, plan.flying_laps)
        self.assertEqual(16, plan.fuel_liters)
        self.assertEqual(1, plan.attempts)
        self.assertEqual(3, plan.best_lap_index)

    def test_warmup_is_what_makes_a_second_flying_lap_correct(self):
        """Warm-up is what makes a second flying lap correct."""
        no_warmup = dataclasses.replace(PARAMS, QUALI_TYRE_WARMUP_PENALTY_SECONDS=0.0)

        plan = _quali(session_seconds=1800.0, params=no_warmup)

        self.assertEqual(QUALI_MODE_MULTI, plan.mode)
        self.assertEqual(1, plan.flying_laps)

    def test_high_degradation_shortens_the_run(self):
        """High degradation shortens the run."""
        plan = _quali(
            options=[_quali_option(loss_per_lap=0.8)], session_seconds=1800.0
        )

        self.assertEqual(QUALI_MODE_MULTI, plan.mode)
        self.assertEqual(1, plan.flying_laps)
        self.assertEqual(10, plan.fuel_liters)

    def test_three_attempts_must_fit_or_we_run_to_finish(self):
        """Three attempts must fit or the plan runs to the flag."""
        plan = _quali(session_seconds=1200.0)

        self.assertEqual(QUALI_MODE_FINISH, plan.mode)

    def test_pit_services_are_charged(self):
        """Pit services are charged between attempts."""
        session_seconds = 1090.0
        usable_seconds = session_seconds - 90.0 * PARAMS.QUALI_SESSION_END_MARGIN_LAPS
        option = _quali_option()

        # Three one-lap attempts fit the clock with the stops ignored ...
        self.assertLess(3 * _attempt_seconds(option, 1, PARAMS), usable_seconds)
        # ... and do not once the two stops between them are charged.
        self.assertEqual(2, _feasible_attempts(option, 1, usable_seconds, PARAMS))
        self.assertEqual(QUALI_MODE_FINISH, _quali(session_seconds=session_seconds).mode)

    def test_tank_capacity_caps_the_run_to_finish_load(self):
        """Tank capacity caps the run-to-finish fuel load and lap count."""
        plan = _quali(session_seconds=1200.0, tank_liters=12.0)

        self.assertEqual(QUALI_MODE_FINISH, plan.mode)
        self.assertEqual(12, plan.fuel_liters)
        self.assertEqual(2, plan.flying_laps)

    def test_a_load_covers_the_out_lap_the_flying_laps_and_the_in_lap(self):
        """A fuel load covers the out-lap, every flying lap, and the in-lap."""
        self.assertEqual(6, _flying_laps_covered_by(30.0, 3.5))
        self.assertEqual(2, _flying_laps_covered_by(12.0, 3.0))

        # The bound is the exact inverse of the sizing rule: fuel sized for N
        # flying laps covers N, so the run-to-finish walk can never hand back a
        # lap count the load it was given does not pay for.
        for flying_laps in range(1, 11):
            for fuel_per_lap in (1.5, 2.0, 2.7, 3.0, 3.5, 4.4, 5.0):
                load = _fuel_attempt(fuel_per_lap, flying_laps, PARAMS)
                self.assertGreaterEqual(
                    _flying_laps_covered_by(load, fuel_per_lap), flying_laps
                )

    def test_no_realistic_session_leaves_the_plan_unfuelled_or_unplanned(self):
        """Over the adapter's space, every plan exists and its fuel covers out-lap, flying laps and in-lap."""
        under_fuelled = []

        for base_lap_seconds in (45.0, 60.0, 75.0, 90.0, 105.0, 120.0, 210.0):
            for fuel_per_lap in (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0):
                for loss_per_lap in (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4):
                    for tank_liters in (20.0, 30.0, 45.0, 60.0, 80.0, 100.0):
                        for minutes in (10, 12, 15, 20, 25, 30, 40, 45, 60):
                            session_seconds = minutes * 60.0
                            # The horizon the real adapter builds, so the loss
                            # tuple is exactly as long as production makes it.
                            age_horizon = min(
                                max(
                                    PARAMS.QUALI_MAX_FLYING_LAPS,
                                    math.ceil(session_seconds / base_lap_seconds),
                                ),
                                60,
                            )
                            option = _quali_option(
                                base_lap_seconds=base_lap_seconds,
                                fuel_per_lap=fuel_per_lap,
                                loss_per_lap=loss_per_lap,
                                age_horizon=age_horizon,
                            )

                            # No try/except: a raise here IS the failure, and
                            # swallowing it would hide the crash this pins.
                            plan = _quali(
                                options=[option],
                                session_seconds=session_seconds,
                                tank_liters=tank_liters,
                            )
                            if plan is None:
                                continue

                            needed = fuel_per_lap * (plan.flying_laps + 2)
                            if plan.fuel_liters < needed:
                                under_fuelled.append(
                                    (base_lap_seconds, fuel_per_lap, loss_per_lap,
                                     tank_liters, minutes, plan)
                                )

        self.assertEqual([], under_fuelled)

    def test_the_twenty_five_minute_qualifying_session_that_crashed(self):
        """A 25-minute qualifying session at 60 s laps, 2 L/lap, 0.1 s/lap loss and a 100 L tank returns a plan."""
        plan = _quali(
            options=[
                _quali_option(
                    base_lap_seconds=60.0,
                    fuel_per_lap=2.0,
                    loss_per_lap=0.1,
                    age_horizon=25,
                )
            ],
            session_seconds=1500.0,
            tank_liters=100.0,
        )

        self.assertIsNotNone(plan)

    def test_unknown_length_returns_none(self):
        """An unknown session length returns None."""
        self.assertIsNone(_quali(session_seconds=None))

    def test_zero_or_negative_length_raises(self):
        """A zero or negative session length raises."""
        with self.assertRaises(ValueError):
            _quali(session_seconds=0.0)
        with self.assertRaises(ValueError):
            _quali(session_seconds=-60.0)

    def test_zero_tank_raises(self):
        """A non-positive tank capacity raises."""
        with self.assertRaises(ValueError):
            _quali(session_seconds=1800.0, tank_liters=0.0)

    def test_session_too_short_for_one_lap_returns_none(self):
        """A session too short for one lap returns None."""
        self.assertIsNone(_quali(session_seconds=60.0))

    def test_non_monotone_loss_raises(self):
        """A non-monotone loss tuple raises."""
        with self.assertRaises(ValueError):
            _quali_option(cumulative_loss=(0.0, 0.05, 0.02))
        with self.assertRaises(ValueError):
            _quali_option(cumulative_loss=(0.3, 0.5))

    def test_wet_track_never_chooses_a_slick(self):
        """A wet track never chooses a slick."""
        plan = _quali(
            options=[
                _quali_option(compound="Soft", compound_cls="soft", base_lap_seconds=90.0),
                _quali_option(
                    compound="Rain (WET)", compound_cls="wet", base_lap_seconds=105.0
                ),
            ],
            wetness_bucket=3,
            session_seconds=1800.0,
        )

        self.assertEqual("Rain (WET)", plan.compound)

    def test_no_admissible_compound_returns_none(self):
        """When no compound is admissible, returns None."""
        self.assertIsNone(
            _quali(
                options=[_quali_option(compound="Soft", compound_cls="soft")],
                wetness_bucket=3,
                session_seconds=1800.0,
            )
        )

    def test_a_compound_with_no_measured_fuel_burn_is_not_chosen(self):
        """A compound with no measured fuel burn is not chosen."""
        plan = _quali(
            options=[
                _quali_option(
                    compound="Soft", base_lap_seconds=88.0, fuel_per_lap=None
                ),
                _quali_option(compound="Medium", compound_cls="medium"),
            ],
            session_seconds=1800.0,
        )

        self.assertEqual("Medium", plan.compound)


class TestRenderQualifyingPlan(unittest.TestCase):
    """One string, one speak() call, nothing the synthesiser will spell out."""

    def test_multi_attempt_wording(self):
        self.assertEqual(
            "Qualifying plan. Quickest tyre is Soft. Run 2 flying laps then box "
            "for new tyres and a splash of fuel. Carry 13 liters each attempt. "
            "3 runs fit the 30 minutes; we need 3.",
            render_qualifying_plan(_quali(session_seconds=1800.0), PARAMS),
        )

    def test_run_to_finish_wording(self):
        self.assertEqual(
            "Qualifying plan. Quickest tyre is Soft. Run it to the flag on one "
            "set: about 3 flying laps, load 16 liters. Your best lap should come "
            "around lap 3.",
            render_qualifying_plan(_quali(session_seconds=600.0), PARAMS),
        )

    def test_single_flying_lap_is_not_called_laps(self):
        """A single flying lap is not called 'laps'."""
        no_warmup = dataclasses.replace(PARAMS, QUALI_TYRE_WARMUP_PENALTY_SECONDS=0.0)

        self.assertIn(
            "Run 1 flying lap then box",
            render_qualifying_plan(
                _quali(session_seconds=1800.0, params=no_warmup), PARAMS
            ),
        )

    def test_prior_only_plan_says_so_out_loud(self):
        """A prior-only qualifying plan says so out loud."""
        plan = _quali(
            options=[
                _quali_option(
                    compound="Rain (WET)", compound_cls="wet", from_default_shape=True
                )
            ],
            wetness_bucket=3,
            session_seconds=1800.0,
        )

        self.assertTrue(plan.prior_only)
        self.assertIn(
            "That is off our default tyre model, not your data here.",
            render_qualifying_plan(plan, PARAMS),
        )

    def test_no_rendered_string_contains_a_number_over_999(self):
        """No rendered qualifying string contains a number over 999."""
        for session_seconds in (200.0, 600.0, 1800.0, 7200.0, 86400.0):
            for loss_per_lap in (0.02, 0.8):
                for tank_liters in (12.0, 100.0):
                    plan = _quali(
                        options=[_quali_option(loss_per_lap=loss_per_lap)],
                        session_seconds=session_seconds,
                        tank_liters=tank_liters,
                    )
                    if plan is None:
                        continue
                    spoken = render_qualifying_plan(plan, PARAMS)
                    for number in re.findall(r"\d+", spoken):
                        self.assertLess(
                            int(number),
                            1000,
                            f"{number} would be spelled out digit by digit in "
                            f"{spoken!r}",
                        )


class UnsizedQualifyingTests(unittest.TestCase):
    """What is still true when the session clock never arrives."""

    def test_names_the_tyre_and_says_what_is_missing(self):
        """An unknown length still names the tyre and says what is missing."""
        message = render_unsized_qualifying_tyre(
            wetness_bucket=0,
            wetness_percent=None,
            options=[
                _quali_option(compound="Soft", base_lap_seconds=90.0),
                _quali_option(
                    compound="Hard", compound_cls="hard", base_lap_seconds=92.0
                ),
            ],
        )

        self.assertEqual(
            message,
            "Qualifying plan. Quickest tyre is Soft. "
            "Session length not known yet. I will size the run when I have it.",
        )

    def test_quotes_no_number_sized_against_the_missing_clock(self):
        """No number sized against the missing clock is quoted."""
        message = render_unsized_qualifying_tyre(
            wetness_bucket=0, wetness_percent=None, options=[_quali_option()]
        )

        self.assertNotIn("liters", message.lower())
        self.assertEqual(re.findall(r"\d+", message), [])

    def test_a_tyre_with_no_measured_fuel_burn_can_still_be_named(self):
        """A tyre with no measured fuel burn can still be named in the unsized plan."""
        message = render_unsized_qualifying_tyre(
            wetness_bucket=0,
            wetness_percent=None,
            options=[_quali_option(compound="Soft", fuel_per_lap=None)],
        )

        self.assertIn("Quickest tyre is Soft", message)

    def test_a_slick_is_never_named_on_a_soaked_track(self):
        """A slick is never named on a soaked track, even in the degraded plan."""
        message = render_unsized_qualifying_tyre(
            wetness_bucket=3,
            wetness_percent=None,
            options=[_quali_option(compound="Soft")],
        )

        self.assertIsNone(message)

    def test_the_default_model_caveat_survives_the_degraded_path(self):
        """The default-model caveat survives the degraded path."""
        message = render_unsized_qualifying_tyre(
            wetness_bucket=3,
            wetness_percent=None,
            options=[
                _quali_option(
                    compound="Rain",
                    compound_cls="wet",
                    from_default_shape=True,
                    shape_data_weight=0.0,
                )
            ],
        )

        self.assertIn("Quickest tyre is Rain", message)
        self.assertIn("That is off our default tyre model, not your data here.", message)


class RaceWordingTests(unittest.TestCase):
    """The two lines the race path speaks when the optimiser cannot."""

    def test_a_wet_grid_with_no_data_is_told_to_start_on_wets(self):
        message = render_no_race_data(wetness_bucket=2, wetness_percent=None)
        self.assertEqual(
            message,
            "No race data for these conditions. Start on wets, minimum fuel "
            "for a short first stint, and I will build the plan from live laps.",
        )

    def test_a_dry_grid_with_no_data_is_told_to_start_on_slicks(self):
        message = render_no_race_data(wetness_bucket=0, wetness_percent=None)
        self.assertIn("Start on slicks", message)

    def test_unknown_degradation_gives_the_load_and_refuses_the_stops(self):
        # Pinned as a literal for the same reason as the no-data line: a
        # reworded grid call is a visible diff, not a silent change to what a
        # driver is told at the one moment they can still act on it.
        self.assertEqual(
            render_unknown_degradation(fuel_liters=48, compound="Medium", race_laps=21),
            "LOAD 48 LITER OF FUEL AND START WITH Medium TIRES. That is 21 laps, "
            "the full race. Unable to estimate stops: not enough tyre wear data. "
            "Watch your pace and call your own stop.",
        )

    def test_the_refusal_is_spoken_not_implied(self):
        # Silence on the stop count reads as "no stops needed", which is a plan
        # - and one nobody made.
        message = render_unknown_degradation(
            fuel_liters=48, compound="Medium", race_laps=21
        )
        self.assertIn("Unable to estimate stops", message)

    def test_a_load_that_reaches_no_flag_is_a_broken_producer(self):
        for bad in ({"fuel_liters": 0}, {"race_laps": 0}):
            kwargs = {"fuel_liters": 48, "compound": "Medium", "race_laps": 21}
            kwargs.update(bad)
            with self.assertRaises(ValueError):
                render_unknown_degradation(**kwargs)

    def test_the_damp_band_is_sent_out_on_wets(self):
        """The damp band picks wets as the survivable error."""
        self.assertIn(
            "Start on wets",
            render_no_race_data(wetness_bucket=1, wetness_percent=None),
        )
        self.assertIn(
            "Start on wets",
            render_no_race_data(wetness_bucket=0, wetness_percent=20.0),
        )

    def test_the_nodata_line_never_names_a_compound(self):
        """The no-data line never names a compound."""
        for bucket in (0, 1, 2, 3):
            message = render_no_race_data(wetness_bucket=bucket, wetness_percent=None)
            for compound in ("Soft", "Medium", "Hard", "Rain", "Inter"):
                self.assertNotIn(compound, message)

    def test_slicks_in_the_wet_are_told_to_box_for_wets(self):
        self.assertEqual(
            render_conditions_change(current_family=TyreFamily.SLICK),
            "Conditions changed. Box for wet tyres.",
        )

    def test_wets_on_a_dry_track_are_told_to_box_for_slicks(self):
        self.assertEqual(
            render_conditions_change(current_family=TyreFamily.WET),
            "Conditions changed. Box for dry tyres.",
        )

    def test_an_unclassifiable_tyre_can_never_have_reached_here(self):
        """An unclassifiable tyre cannot reach the renderer as a rejected running tyre."""
        with self.assertRaises(ValueError):
            render_conditions_change(current_family=TyreFamily.EITHER)

    def test_the_race_lines_speak_no_number_at_all(self):
        """The race lines speak no number at all."""
        messages = [
            render_no_race_data(wetness_bucket=bucket, wetness_percent=None)
            for bucket in (0, 1, 2, 3)
        ] + [
            render_conditions_change(current_family=family)
            for family in (TyreFamily.SLICK, TyreFamily.WET)
        ]
        for message in messages:
            self.assertEqual(re.findall(r"\d+", message), [])


class BoxCallTests(unittest.TestCase):
    """The pit call is the one mid-race message that carries a service list."""

    def test_the_bare_call_is_still_made_without_a_service(self):
        """A stop with no describable service still gets the bare call."""
        self.assertEqual(render_box_call(None), "Box box this lap.")

    def test_a_full_service_names_tyres_and_both_fuel_figures(self):
        """A full service names tyres and both fuel figures."""
        self.assertEqual(
            render_box_call(
                PitService(change_tyres=True, add_liters=34, target_liters=60)
            ),
            "Box box this lap. New tyres. Load 34 liters, to 60.",
        )

    def test_keeping_the_tyres_is_said_out_loud(self):
        """Keeping the tyres is said out loud."""
        self.assertEqual(
            render_box_call(
                PitService(change_tyres=False, add_liters=12, target_liters=40)
            ),
            "Box box this lap. Stay on these tyres. Load 12 liters, to 40.",
        )

    def test_a_splash_free_stop_says_no_fuel(self):
        """A zero-fuel stop says no fuel in its own words."""
        self.assertEqual(
            render_box_call(
                PitService(change_tyres=True, add_liters=0, target_liters=60)
            ),
            "Box box this lap. New tyres. No fuel.",
        )

    def test_an_unspeakable_fuel_figure_drops_only_the_fuel(self):
        """An unspeakable fuel figure drops only the fuel half."""
        self.assertEqual(
            render_box_call(
                PitService(change_tyres=True, add_liters=5, target_liters=1000)
            ),
            "Box box this lap. New tyres.",
        )

    def test_every_spoken_service_figure_stays_under_a_thousand(self):
        for add in (0, 1, 37, 999):
            for target in (1, 60, 999):
                message = render_box_call(
                    PitService(change_tyres=True, add_liters=add, target_liters=target)
                )
                for number in re.findall(r"\d+", message):
                    self.assertLess(int(number), 1000, message)

    def test_a_negative_fuel_ask_is_a_bug_and_raises(self):
        """A negative fuel ask raises."""
        with self.assertRaises(ValueError):
            PitService(change_tyres=True, add_liters=-1, target_liters=60)

    def test_an_empty_target_tank_is_a_bug_and_raises(self):
        with self.assertRaises(ValueError):
            PitService(change_tyres=True, add_liters=10, target_liters=0)


if __name__ == "__main__":
    unittest.main()
