# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for coaching.canonical — the pooling identity mapping.

The literal strings below are acceptance criteria from real records and
connector code paths (AC 'folder - config' names, LMU display names and
'(M)'-suffixed compounds, ACC's literal 'dry_compound').
"""
import json
import unittest

from coaching.canonical import (
    CarKey,
    TrackKey,
    canonical_car,
    canonical_track,
    compound_class,
)

AC = "Assetto Corsa"
ACC = "Assetto Corsa Competizione"
LMU = "Le Mans Ultimate"


class CanonicalTrackTests(unittest.TestCase):
    def test_paul_ricard_variants_pool_to_one_circuit(self):
        # The motivating case: one venue, four-plus names.
        variants = [
            (LMU, "Paul Ricard - 1A-V2-Short"),
            (LMU, "Paul Ricard - ELMS"),
            (AC, "jt_paul_ricard - long_chic"),
            (AC, "jt_paul_ricard - long_nochic"),
            (AC, "paul ricard"),
        ]
        keys = [canonical_track(sim, name) for sim, name in variants]
        self.assertEqual({key.circuit for key in keys}, {"paul ricard"})
        # Layouts must NOT merge: they are different track lengths.
        self.assertEqual(
            [key.layout for key in keys],
            ["1a v2 short", "elms", "long chic", "long nochic", ""],
        )
        self.assertEqual(len({key.layout for key in keys}), 5)

    def test_silverstone_1967_is_a_different_circuit(self):
        # The 1967 perimeter course is a physically different track, not a
        # layout of modern Silverstone — the two must never pool.
        old = canonical_track(AC, "ks_silverstone1967")
        modern = canonical_track(LMU, "Silverstone Grand Prix Circuit - ELMS")
        self.assertNotEqual(old.circuit, modern.circuit)
        self.assertEqual(modern.circuit, "silverstone")

    def test_spa_display_name_and_folder_id_pool(self):
        display = canonical_track(LMU, "Circuit de Spa-Francorchamps")
        folder = canonical_track(AC, "ks_spa")
        self.assertEqual(display.circuit, "spa francorchamps")
        self.assertEqual(folder.circuit, "spa francorchamps")

    def test_imola_display_name_and_folder_id_pool(self):
        display = canonical_track(LMU, "Autodromo Enzo e Dino Ferrari")
        folder = canonical_track(AC, "ks_imola")
        self.assertEqual(display.circuit, "imola")
        self.assertEqual(folder.circuit, "imola")

    def test_bahrain_display_names_share_circuit_distinct_layouts(self):
        international = canonical_track(LMU, "Bahrain International Circuit")
        outer = canonical_track(LMU, "Bahrain Outer Circuit")
        self.assertEqual(international.circuit, "bahrain")
        self.assertEqual(outer.circuit, "bahrain")
        self.assertNotEqual(international.layout, outer.layout)

    def test_bahrain_layout_hint_combines_with_parsed_layout(self):
        # A ' - <config>' suffix on an aliased display name must not collapse
        # the embedded layout: the two ELMS configs stay distinct.
        international = canonical_track(LMU, "Bahrain International Circuit - ELMS")
        outer = canonical_track(LMU, "Bahrain Outer Circuit - ELMS")
        self.assertEqual(international.circuit, "bahrain")
        self.assertEqual(outer.circuit, "bahrain")
        self.assertNotEqual(international.layout, outer.layout)

    def test_laguna_seca_folder_id_and_display_name_pool(self):
        folder = canonical_track(AC, "ks_laguna_seca")
        display = canonical_track(LMU, "Laguna Seca")
        self.assertEqual(folder, TrackKey(circuit="laguna seca", layout=""))
        self.assertEqual(display, TrackKey(circuit="laguna seca", layout=""))

    def test_fuji_speedway_maps_to_fuji(self):
        self.assertEqual(
            canonical_track(LMU, "Fuji Speedway"),
            TrackKey(circuit="fuji", layout=""),
        )

    def test_sebring_display_names_share_circuit_distinct_layouts(self):
        full = canonical_track(LMU, "Sebring International Raceway")
        school = canonical_track(LMU, "Sebring School Circuit")
        self.assertEqual(full.circuit, "sebring")
        self.assertEqual(school.circuit, "sebring")
        self.assertNotEqual(full.layout, school.layout)

    def test_unknown_mod_track_falls_through_to_generic_normalization(self):
        key = canonical_track(AC, "acu_shuto_revival - c1_outer")
        self.assertEqual(key, TrackKey(circuit="shuto revival", layout="c1 outer"))

    def test_unknown_display_track_falls_through(self):
        key = canonical_track(LMU, "Some Random Raceway")
        self.assertEqual(key, TrackKey(circuit="some random raceway", layout=""))

    def test_broken_input_never_raises(self):
        self.assertEqual(canonical_track(AC, ""), TrackKey("unknown", ""))
        self.assertEqual(canonical_track(AC, "   "), TrackKey("unknown", ""))
        self.assertEqual(canonical_track(AC, "---"), TrackKey("unknown", ""))
        self.assertEqual(canonical_track(AC, None), TrackKey("unknown", ""))

    def test_idempotent(self):
        # Canonicalizing a canonical value must be a fixed point, otherwise
        # re-migrated rows would drift away from freshly-written ones.
        sources = [
            (LMU, "Paul Ricard - 1A-V2-Short"),
            (AC, "jt_paul_ricard - long_chic"),
            (LMU, "Circuit de Spa-Francorchamps"),
            (AC, "ks_silverstone1967"),
            (LMU, "Bahrain Outer Circuit"),
            (LMU, "Sebring School Circuit"),
            (AC, "acu_shuto_revival - c1_outer"),
        ]
        for sim, name in sources:
            with self.subTest(name=name):
                key = canonical_track(sim, name)
                recomposed = (
                    f"{key.circuit} - {key.layout}" if key.layout else key.circuit
                )
                self.assertEqual(canonical_track(sim, recomposed), key)


class CanonicalCarTests(unittest.TestCase):
    def test_ac_folder_id_and_display_name_pool(self):
        # The dual-name car: both forms must land on ONE key.
        folder = canonical_car(AC, "ks_ferrari_488_gt3")
        display = canonical_car(AC, "Ferrari 488 GT3")
        self.assertEqual(folder, CarKey(car_id="ferrari 488 gt3", car_class="GT3"))
        self.assertEqual(display, folder)

    def test_ac_table_class_wins_over_hint(self):
        key = canonical_car(AC, "ks_ferrari_488_gt3", car_class_hint="GTE")
        self.assertEqual(key.car_class, "GT3")

    def test_same_car_id_always_gets_same_class(self):
        # The AC table maps 'Toyota GT86' to two classes under different
        # folder ids (Road/Sport); the canonical key must be a function of
        # the car, not of which folder id happened to be recorded.
        keys = {
            canonical_car(AC, "toyota_gt86"),
            canonical_car(AC, "ks_toyota_gt86"),
            canonical_car(AC, "Toyota GT86"),
        }
        self.assertEqual(len(keys), 1)

    def test_lmu_model_pools_with_the_same_car_from_another_sim(self):
        # The AC table supplies the class for cars both sims have.
        # Team/livery strings are deliberately NOT resolved here: the LMU
        # connector names the car before anything is written, and resolving a
        # livery would require the sim's installed-car list, which exists only
        # while the game is running.
        expected = CarKey(car_id="ferrari 499p", car_class="LMH")
        self.assertEqual(canonical_car(LMU, "Ferrari 499P"), expected)
        self.assertEqual(canonical_car(AC, "ferrari_499p"), expected)

    def test_lmu_models_resolve_a_class_without_any_hint(self):
        # Exact car_name strings from records.db. The seed path
        # (race_stints -> lap_samples) has no class hint to pass - the table
        # never stored one - so the class must be derivable from the model name
        # alone.
        expected = {
            "Ford Mustang LMGT3": "GT3",
            "Mercedes-AMG LMGT3": "GT3",
            "McLaren 720S LMGT3 Evo": "GT3",
            "Aston Martin Vantage AMR LMGT3 Evo": "GT3",
            "Oreca 07": "LMP2",
            "Aston Martin Vantage AMR": "GTE",
        }
        for car_name, car_class in expected.items():
            with self.subTest(car_name=car_name):
                self.assertEqual(canonical_car(LMU, car_name).car_class, car_class)

    def test_class_token_survives_mojibake_model_names(self):
        # 'Lamborghini Huracán LMGT3 Evo 2' can reach the DB with its encoding
        # damaged. A model-NAME table would miss damaged spellings; the class
        # token is pure ASCII and survives, so all three pool as GT3.
        spellings = [
            "Lamborghini Huracán LMGT3 Evo 2",
            "Lamborghini Hurac�n LMGT3 Evo 2",
            "Lamborghini HuracÃ¡n LMGT3 Evo 2",
        ]
        keys = {canonical_car(LMU, name) for name in spellings}
        self.assertEqual(len(keys), 1)
        self.assertEqual(next(iter(keys)).car_class, "GT3")

    def test_lmgt3_pools_with_ac_gt3_but_not_with_lmp2(self):
        # AC GT3 and LMU LMGT3 laps at one circuit identify one k_track only if
        # they share a car_class. LMGT3 cars are BoP'd GT3 chassis, so they do;
        # the Oreca is a genuinely different wear regime and must stay out.
        ac_gt3 = canonical_car(AC, "ks_ferrari_488_gt3")
        lmu_gt3 = canonical_car(LMU, "Ford Mustang LMGT3")
        oreca = canonical_car(LMU, "Oreca 07")
        self.assertEqual(lmu_gt3.car_class, ac_gt3.car_class)
        self.assertNotEqual(oreca.car_class, lmu_gt3.car_class)

    def test_name_derived_class_outranks_hint(self):
        # Seed/live parity: the seed path only ever has the name, so a live
        # hint must not key the same car differently or the two halves of one
        # car's history stop pooling. LMU's own live label agrees anyway
        # ('LMGT3' aliases onto 'GT3'); an odd or stale hint loses.
        name_only = canonical_car(LMU, "Oreca 07")
        with_live_hint = canonical_car(LMU, "Oreca 07", car_class_hint="LMP2")
        with_odd_hint = canonical_car(LMU, "Oreca 07", car_class_hint="Prototype")
        self.assertEqual(name_only.car_class, "LMP2")
        self.assertEqual(with_live_hint, name_only)
        self.assertEqual(with_odd_hint, name_only)
        self.assertEqual(
            canonical_car(LMU, "Ford Mustang LMGT3", car_class_hint="LMGT3").car_class,
            "GT3",
        )

    def test_unclassifiable_car_keeps_unknown_rather_than_guessing(self):
        # Cars the model table cannot classify: a wrong class pools a car into
        # someone else's wear regime, which is worse than not pooling.
        for car_name in ("ks_mazda_miata", "ks_mazda_mx5_cup"):
            with self.subTest(car_name=car_name):
                self.assertEqual(canonical_car(AC, car_name).car_class, "unknown")
        # Class tokens match whole words only - no substring near-misses.
        self.assertEqual(canonical_car(AC, "Toyota GT86").car_class, "Road")
        self.assertEqual(canonical_car(AC, "gtevo_mod_car").car_class, "unknown")

    def test_unmapped_car_falls_back_to_normalized_input(self):
        with_hint = canonical_car(AC, "some_mod_car_xyz", car_class_hint="GT3")
        self.assertEqual(with_hint, CarKey(car_id="some mod car xyz", car_class="GT3"))
        without_hint = canonical_car(AC, "some_mod_car_xyz")
        self.assertEqual(
            without_hint, CarKey(car_id="some mod car xyz", car_class="unknown")
        )

    def test_lmu_unknown_placeholder_never_raises(self):
        # car_mapping's miss sentinel reaches the DB as literal 'Unknown'.
        # The 'Hypercar' hint normalizes to the AC table's 'LMH' label so the
        # class key still pools with table-classified hypercars.
        key = canonical_car(LMU, "Unknown", car_class_hint="Hypercar")
        self.assertEqual(key, CarKey(car_id="unknown", car_class="LMH"))

    def test_lmu_hypercar_grid_pools_into_one_class(self):
        # The Porsche 963 is in the AC table (class 'LMH') while the Cadillac
        # V-Series.R takes LMU's live hint 'Hypercar'; the class-alias
        # normalization must land both on one car_class pooling key.
        porsche = canonical_car(LMU, "Porsche 963", "Hypercar")
        cadillac = canonical_car(LMU, "Cadillac V-Series.R", "Hypercar")
        self.assertEqual(porsche.car_id, "porsche 963")
        self.assertEqual(cadillac.car_id, "cadillac v series r")
        self.assertEqual(porsche.car_class, "LMH")
        self.assertEqual(cadillac.car_class, porsche.car_class)

    def test_broken_input_never_raises(self):
        self.assertEqual(canonical_car(AC, ""), CarKey("unknown", "unknown"))
        self.assertEqual(canonical_car(AC, "   "), CarKey("unknown", "unknown"))
        self.assertEqual(canonical_car(AC, None), CarKey("unknown", "unknown"))
        self.assertEqual(
            canonical_car(AC, None, car_class_hint="GT3"), CarKey("unknown", "GT3")
        )
        self.assertEqual(canonical_car(AC, "###"), CarKey("unknown", "unknown"))

    def test_idempotent(self):
        sources = [
            (AC, "ks_ferrari_488_gt3", None),
            (AC, "Ferrari 488 GT3", "GTE"),
            (LMU, "Ferrari AF Corse 2024 #50:WEC", "Hypercar"),
            (LMU, "Aston Martin Vantage AMR LMGT3 Evo", "GT3"),
            # Name-derived classes must survive a round trip through car_id:
            # 'GT3' is not a token of 'ford mustang lmgt3', and re-running the
            # table lookup on an already-normalized model name must agree.
            (LMU, "Ford Mustang LMGT3", None),
            (LMU, "Oreca 07", None),
            (LMU, "Aston Martin Vantage AMR", None),
            (LMU, "Lamborghini Huracán LMGT3 Evo 2", None),
            (AC, "some_mod_car_xyz", "GT3"),
        ]
        for sim, name, hint in sources:
            with self.subTest(name=name):
                key = canonical_car(sim, name, car_class_hint=hint)
                again = canonical_car(sim, key.car_id, car_class_hint=key.car_class)
                self.assertEqual(again, key)


class CompoundClassTests(unittest.TestCase):
    def test_ac_word_compounds(self):
        self.assertEqual(compound_class(AC, "Soft"), "soft")
        self.assertEqual(compound_class(AC, "Medium"), "medium")
        self.assertEqual(compound_class(AC, "Hard"), "hard")

    def test_lmu_slick_names(self):
        self.assertEqual(compound_class(LMU, "Slick Medium (M)"), "medium")
        self.assertEqual(compound_class(LMU, "Slick Hard (H)"), "hard")
        # 'Slick (S)' carries its class only in the suffix marker.
        self.assertEqual(compound_class(LMU, "Slick (S)"), "soft")

    def test_acc_literal_compounds(self):
        # ACC has no S/M/H granularity at all — just these two strings.
        self.assertEqual(compound_class(ACC, "dry_compound"), "dry")
        self.assertEqual(compound_class(ACC, "wet_compound"), "wet")

    def test_lmu_wet_and_intermediate(self):
        self.assertEqual(compound_class(LMU, "Wet"), "wet")
        self.assertEqual(compound_class(LMU, "Intermediate"), "inter")
        self.assertEqual(compound_class(LMU, "Inter"), "inter")

    def test_unclassifiable_dry_slick_maps_to_dry(self):
        self.assertEqual(compound_class(LMU, "Slick"), "dry")

    def test_json_wheel_map_uniform(self):
        # session.player_compound's encoding (session_state_manager
        # _extract_tyre_compound_from_wheel_compounds): JSON of 4 wheels.
        encoded = json.dumps(
            {"fl": "Soft", "fr": "Soft", "rl": "Soft", "rr": "Soft"},
            sort_keys=True,
        )
        self.assertEqual(compound_class(AC, encoded), "soft")

    def test_json_wheel_map_front_wins_tie(self):
        # LMU legitimately mixes front/rear compounds; fronts decide 2-2 ties.
        encoded = json.dumps(
            {
                "fl": "Slick Medium (M)",
                "fr": "Slick Medium (M)",
                "rl": "Slick Hard (H)",
                "rr": "Slick Hard (H)",
            },
            sort_keys=True,
        )
        self.assertEqual(compound_class(LMU, encoded), "medium")

    def test_json_wheel_map_majority_beats_front(self):
        encoded = json.dumps(
            {"fl": "Hard", "fr": "Medium", "rl": "Medium", "rr": "Medium"},
            sort_keys=True,
        )
        self.assertEqual(compound_class(AC, encoded), "medium")

    def test_none_empty_and_garbage_return_none(self):
        self.assertIsNone(compound_class(AC, None))
        self.assertIsNone(compound_class(AC, ""))
        self.assertIsNone(compound_class(AC, "   "))
        self.assertIsNone(compound_class(AC, "Compound_7"))
        self.assertIsNone(compound_class(AC, '{"a": "b"}'))
        self.assertIsNone(compound_class(AC, '{"fl": 1, "fr": 2}'))

    def test_malformed_json_salvages_via_substring(self):
        self.assertEqual(compound_class(AC, '{"fl": "Soft", "fr"'), "soft")

    def test_idempotent(self):
        for value in ("soft", "medium", "hard", "inter", "wet", "dry"):
            with self.subTest(value=value):
                self.assertEqual(compound_class(AC, value), value)


if __name__ == "__main__":
    unittest.main()
