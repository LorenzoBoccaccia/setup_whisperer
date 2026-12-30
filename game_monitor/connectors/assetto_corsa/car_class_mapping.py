# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Assetto Corsa car model to (car name, class label) mapping; unknown models return "DEF"."""



import logging
from typing import Dict

logger = logging.getLogger(__name__)

# Exact-match AC car_model -> (car_name, class_label).
CAR_CLASS_MAPPING: Dict[str, tuple[str, str]] = {
    "ks_ferrari_488_gt3": ("Ferrari 488 GT3", "GT3"),
    "ks_nissan_gtr_gt3": ("Nissan GT-R GT3", "GT3"),
    "mclaren_mp412c_gt3": ("McLaren MP4-12C GT3", "GT3"),
    "mercedes_sls_gt3": ("Mercedes SLS AMG GT3", "GT3"),
    "ks_mclaren_650_gt3": ("McLaren 650S GT3", "GT3"),
    "ks_porsche_911_gt3_r": ("Porsche 911 GT3 R", "GT3"),
    "ks_porsche_991_gt3_r": ("Porsche 991 GT3 R", "GT3"),
    "ks_lamborghini_huracan_gt3": ("Lamborghini Huracan GT3", "GT3"),
    "ks_mclaren_720s_gt3": ("McLaren 720S GT3", "GT3"),
    "ks_bmw_m6_gt3": ("BMW M6 GT3", "GT3"),
    "ks_audi_r8_lms": ("Audi R8 LMS", "GT3"),
    "ks_audi_r8_lms_evo": ("Audi R8 LMS Evo", "GT3"),
    "ks_mercedes_amg_gt3": ("Mercedes AMG GT3", "GT3"),
    "ks_aston_martin_v12_vantage_gt3": ("Aston Martin V12 Vantage GT3", "GT3"),
    "trr_gt3_aston_martin_vantage_gt3_evo": ("Aston Martin Vantage GT3 Evo", "GT3"),
    "ks_bentley_continental_gt3_2018": ("Bentley Continental GT3 2018", "GT3"),
    "ks_nissan_gt_r_gt3": ("Nissan GT-R GT3", "GT3"),
    "ks_honda_nsx_gt3": ("Honda NSX GT3", "GT3"),
    "ks_corvette_c7r": ("Corvette C7.R", "GT3"),
    "ks_corvette_c8_stingray": ("Corvette C8 Stingray", "GT3"),
    "bmw_m6_gtlm": ("BMW M6 GTLM", "GT3"),
    "bmw_z4_gt3": ("BMW Z4 GT3", "GT3"),
    "ferrari_458_challenge": ("Ferrari 458 Challenge", "GT3"),
    "ferrari_488_gt3": ("Ferrari 488 GT3", "GT3"),
    "ferrari_488_challenge": ("Ferrari 488 Challenge", "GT3"),
    "lamborghini_huracan_gt3": ("Lamborghini Huracan GT3", "GT3"),
    "mclaren_650s_gt3": ("McLaren 650S GT3", "GT3"),
    "mercedes_amg_gt3": ("Mercedes AMG GT3", "GT3"),
    "mercedes_sls_amg_gt3": ("Mercedes SLS AMG GT3", "GT3"),
    "nissan_gt_r_gt3": ("Nissan GT-R GT3", "GT3"),
    "porsche_911_gt3_r": ("Porsche 911 GT3 R", "GT3"),
    "porsche_911_gt3_cup": ("Porsche 911 GT3 Cup", "GT3"),
    "porsche_911_cup": ("Porsche 911 Cup", "GT3"),

    "gt4_alpine_a110": ("Alpine A110 GT4", "GT4"),
    "gt4_aston_martin_vantage": ("Aston Martin Vantage GT4", "GT4"),
    "gt4_audi_r8": ("Audi R8 GT4", "GT4"),
    "gt4_bmw_m4": ("BMW M4 GT4", "GT4"),
    "gt4_camaro": ("Chevrolet Camaro GT4", "GT4"),
    "gt4_ford_mustang": ("Ford Mustang GT4", "GT4"),
    "gt4_ginetta_g55": ("Ginetta G55 GT4", "GT4"),
    "gt4_mclaren_570s": ("McLaren 570S GT4", "GT4"),
    "gt4_mercedes_amg": ("Mercedes AMG GT4", "GT4"),
    "gt4_porsche_cayman_718": ("Porsche Cayman 718 GT4", "GT4"),
    "gt4_saleen_s1": ("Saleen S1 GT4", "GT4"),
    "gt4_sin_r1": ("Sin R1 GT4", "GT4"),
    "gt4_toyota_supra": ("Toyota Supra GT4", "GT4"),
    "ks_bmw_m4_gt4": ("BMW M4 GT4", "GT4"),
    "lotus_evora_gtc": ("Lotus Evora GTC", "GT4"),
    "mclaren_570s_gt4": ("McLaren 570S GT4", "GT4"),
    "porsche_cayman_gt4": ("Porsche Cayman GT4", "GT4"),

    "bmw_m_v8_hybride": ("BMW M Hybrid V8", "LMH"),
    "glickenhaus_scg007": ("Glickenhaus SCG007", "LMH"),
    "toyota_gr010": ("Toyota GR010 Hybrid", "LMH"),
    "porsche_963": ("Porsche 963", "LMH"),
    "ferrari_499p": ("Ferrari 499P", "LMH"),

    "ks_porsche_911_gt3_cup_2017": ("Porsche 911 GT3 Cup 2017", "Cup"),

    "ks_ferrari_488_gte": ("Ferrari 488 GTE", "GTE"),

    "ks_porsche_911_gt2_cup": ("Porsche 911 GT2 Cup", "GT2"),
    "ks_maserati_mc20_gt2": ("Maserati MC20 GT2", "GT2"),
    "chevrolet_corvette_c6_gt2": ("Corvette C6 GT2", "GT2"),
    "ferrari_458_gt2": ("Ferrari 458 GT2", "GT2"),
    "porsche_911_gt2_cup": ("Porsche 911 GT2 Cup", "GT2"),

    "ks_porsche_911_rsr_72": ("Porsche 911 RSR '72", "GT1"),
    "mclaren_f1_gt": ("McLaren F1 GT", "GT1"),
    "mclaren_f1_lm": ("McLaren F1 LM", "GT1"),

    "ks_formula_reno_3_5": ("Formula Renault 3.5", "Formula"),
    "ks_formula_reno_2020": ("Formula Renault 2020", "Formula"),
    "ks_ferrari_sf23": ("Ferrari SF23", "F1"),
    "ferrari_f138": ("Ferrari F138", "F1"),
    "ferrari_f2004": ("Ferrari F2004", "F1"),
    "ferrari_sf70h": ("Ferrari SF70H", "F1"),
    "ferrari_sf15_t": ("Ferrari SF15-T", "F1"),
    "tatuus_fa01": ("Tatuus FA01", "Formula"),

    "ks_lamborghini_huracan_st": ("Lamborghini Huracan ST", "ST"),

    "abarth_500": ("Abarth 500", "Road"),
    "alfa_romeo_4c": ("Alfa Romeo 4C", "Road"),
    "alfa_romeo_giulietta": ("Alfa Romeo Giulietta", "Road"),
    "alfa_romeo_giulia": ("Alfa Romeo Giulia", "Road"),
    "alfa_romeo_giulia_quadrifoglio": ("Alfa Romeo Giulia Quadrifoglio", "Road"),
    "alfa_romeo_stelvio_quadrifoglio": ("Alfa Romeo Stelvio Quadrifoglio", "Road"),
    "audi_r8_v10": ("Audi R8 V10", "Road"),
    "audi_rs3_sportback": ("Audi RS3 Sportback", "Road"),
    "audi_rs4_avant": ("Audi RS4 Avant", "Road"),
    "audi_rs5_coupe": ("Audi RS5 Coupe", "Road"),
    "audi_s3": ("Audi S3", "Road"),
    "audi_tts_coupe": ("Audi TTS Coupe", "Road"),
    "bmw_m235i_racing": ("BMW M235i Racing", "Road"),
    "bmw_m3_e30": ("BMW M3 E30", "Road"),
    "bmw_m3_e92": ("BMW M3 E92", "Road"),
    "bmw_m4_coup": ("BMW M4 Coupe", "Road"),
    "bmw_z4_e89": ("BMW Z4 E89", "Road"),
    "chevrolet_c7_stingray": ("Chevrolet C7 Stingray", "Road"),
    "chevrolet_corvette_c7": ("Chevrolet Corvette C7", "Road"),
    "chevrolet_corvette_c6": ("Chevrolet Corvette C6", "Road"),
    "chevrolet_el_camino_ss": ("Chevrolet El Camino SS", "Road"),
    "ferrari_458_italia": ("Ferrari 458 Italia", "Road"),
    "ferrari_458_spyder": ("Ferrari 458 Spider", "Road"),
    "ferrari_f40": ("Ferrari F40", "Road"),
    "ferrari_italia": ("Ferrari Italia", "Road"),
    "fiat_500_x": ("Fiat 500X", "Road"),
    "fiat_abarth_500": ("Fiat Abarth 500", "Road"),
    "lamborghini_aventador": ("Lamborghini Aventador", "Road"),
    "lamborghini_aventador_sv": ("Lamborghini Aventador SV", "Road"),
    "lamborghini_gallardo": ("Lamborghini Gallardo", "Road"),
    "lamborghini_huracan_lp610": ("Lamborghini Huracan LP610-4", "Road"),
    "lamborghini_huracan_lp610_2": ("Lamborghini Huracan LP610-2", "Road"),
    "lamborghini_huracan_spyder": ("Lamborghini Huracan Spyder", "Road"),
    "lamborghini_countach": ("Lamborghini Countach", "Road"),
    "lotus_elise_sc": ("Lotus Elise SC", "Road"),
    "lotus_exige_s": ("Lotus Exige S", "Road"),
    "mclaren_mp4_12c": ("McLaren MP4-12C", "Road"),
    "mclaren_720s": ("McLaren 720S", "Road"),
    "mercedes_sls_amg": ("Mercedes SLS AMG", "Road"),
    "nissan_gtr_nismo": ("Nissan GT-R Nismo", "Road"),
    "nissan_370z": ("Nissan 370Z", "Road"),
    "porsche_panamera_turbo": ("Porsche Panamera Turbo", "Road"),
    "seat_leon_cupra": ("Seat Leon Cupra", "Road"),
    "toyota_gt86": ("Toyota GT86", "Road"),
    "toyota_ae86": ("Toyota AE86", "Road"),
    "toyota_supra_mkiv": ("Toyota Supra MkIV", "Road"),

    "bmw_m3_e30_drift": ("BMW M3 E30 Drift", "Drift"),
    "ks_toyota_ae86_drift": ("Toyota AE86 Drift", "Drift"),

    "ks_toyota_gt86": ("Toyota GT86", "Sport"),

    "ferrari_599xx_evo": ("Ferrari 599XX Evo", "Hyper"),
    "ferrari_la_ferrari": ("Ferrari LaFerrari", "Hyper"),
    "ferrari_laferrari": ("Ferrari LaFerrari", "Hyper"),
    "ferrari_lferrari": ("Ferrari LaFerrari", "Hyper"),
    "lamborghini_veneno": ("Lamborghini Veneno", "Hyper"),
    "mclaren_p1": ("McLaren P1", "Hyper"),
    "pagani_huayra": ("Pagani Huayra", "Hyper"),
    "pagani_zonda_r": ("Pagani Zonda R", "Hyper"),
    "porsche_918_spyder": ("Porsche 918 Spyder", "Hyper"),
    "toyota_gt_one": ("Toyota GT-One", "Hyper"),

    "lamborghini_urus": ("Lamborghini Urus", "SUV"),
}


# Unmapped models already warned about, so each logs once rather than per frame.
_warned_unmapped_models: set = set()


def get_car_info(car_model: str) -> tuple[str, str]:
    """Return (car_name, class_label) for an AC car_model, or (car_model, "DEF") if unmapped."""
    if not car_model:
        raise ValueError("AC car_class_mapping: car_model is empty")

    car_info = CAR_CLASS_MAPPING.get(car_model)
    if car_info is None:
        if car_model not in _warned_unmapped_models:
            _warned_unmapped_models.add(car_model)
            logger.warning(
                "AC car_class_mapping: car_model '%s' not found in mapping, returning 'DEF'. "
                "Add this car to CAR_CLASS_MAPPING in "
                "game_monitor/connectors/assetto_corsa/car_class_mapping.py",
                car_model,
            )
        return (car_model, "DEF")

    return car_info
