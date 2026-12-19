from fastapi import FastAPI
from pydantic import BaseModel

# Inisialisasi aplikasi FastAPI
app = FastAPI()

# =====================================================================
# KONSTANTA BOBOT COMFORT BERBASIS JURNAL (Chiang & Lai, 2002)
# Building and Environment, 37(4), 387-392 (DOI: 10.1016/S0360-1323(01)00034-8)
# Normalisasi 2 domain (IAQ = 0.290, Thermal Comfort = 0.208)
# =====================================================================
W_IAQ     = 0.290 / (0.290 + 0.208)  # 0.5823 (58.23% - Kualitas Udara / Gas)
W_THERMAL = 0.208 / (0.290 + 0.208)  # 0.4177 (41.77% - Kenyamanan Termal)

# Bobot domain Safety (Gas utama 85% + Anomali Suhu Ekstrem 15%)
W_SAFETY_GAS  = 0.85
W_SAFETY_TEMP = 0.15

# =====================================================================
# KONSTANTA KALIBRASI POWER-LAW SENSOR MQ (Hanwei/Winsen Datasheets & JTAF)
# Ref: Hanwei Electronics Technical Datasheets (MQ-135, MQ-9, MQ-4, MQ-8)
# Ref: Jurnal Teori dan Aplikasi Fisika (DOI: 10.23960/jtaf.v11i2.314)
# R0 dikalibrasi dari baseline udara bersih ruang AC (2026-12-01)
# =====================================================================
ADC_MAX = 4095.0
VC      = 5.0
RL      = 10.0  # kOhm
PPM_MAX_CAP = 100000.0

MQ_CALIBRATION = {
    'mq135': {'a': 116.6021,  'b': -2.7690, 'r0': 14.5894},  # CO2 (adc_clean=2160 -> 450 ppm)
    'mq9':   {'a': 599.6500,  'b': -2.2440, 'r0': 0.7481},   # CO  (adc_clean=2100 -> 2 ppm)
    'mq4':   {'a': 1012.7000, 'b': -2.7860, 'r0': 2.3945},   # CH4 (adc_clean=1815 -> 10 ppm)
    'mq8':   {'a': 1000.0000, 'b': -1.4500, 'r0': 2.1504},   # H2  (adc_clean=440  -> 5 ppm)
}


class PayloadSensorMentah(BaseModel):
    mq135_value: float
    mq8_value: float
    mq4_value: float
    mq9_value: float
    temperature: float
    humidity: float = 50.0  # Default jika tidak dikirim


class PayloadSensorPpm(BaseModel):
    mq135_ppm: float
    mq8_ppm: float
    mq4_ppm: float
    mq9_ppm: float
    temperature: float
    humidity: float = 50.0


# =====================================================================
# 1. FUNGSI KONVERSI ADC KE PPM (Power-Law Regression Rs/R0)
# SAMA PERSIS 100% DENGAN FuzzyService.php LARAVEL
# =====================================================================
def konversi_ke_ppm(value: float, sensor_type: str) -> float:
    if value <= 0:
        return 0.0

    key = sensor_type.lower()
    if key not in MQ_CALIBRATION:
        return 0.0

    cal = MQ_CALIBRATION[key]
    adc = max(1.0, min(4090.0, float(value)))

    # Step 1: Tegangan output VRL dari ADC 12-bit ESP32
    vrl = (adc / ADC_MAX) * VC
    # Step 2: Resistansi sensor Rs (kOhm)
    rs = RL * ((VC - vrl) / vrl)
    # Step 3: Power-Law Regression PPM = a * (Rs / R0)^b
    ppm = cal['a'] * ((rs / cal['r0']) ** cal['b'])
    return min(ppm, PPM_MAX_CAP)


# =====================================================================
# HELPER: INFERENSI & DEFUZZIFIKASI TSUKAMOTO PER VARIABEL (Skala 0-100)
# =====================================================================
def hitung_tsukamoto_1var(mu_aman: float, mu_bahaya: float) -> float:
    z_aman   = 50.0 + (mu_aman * 50.0)    # Monoton naik: 50 -> 100
    z_bahaya = 50.0 - (mu_bahaya * 50.0)  # Monoton turun: 50 -> 0
    penyebut = mu_aman + mu_bahaya
    if penyebut == 0.0:
        return 50.0
    return ((mu_aman * z_aman) + (mu_bahaya * z_bahaya)) / penyebut


# =====================================================================
# CORE ENGINE: FUZZY TSUKAMOTO DUAL-INDEX (SAFETY + COMFORT)
# =====================================================================
def hitung_fuzzy_dari_ppm(
    ppm_co2: float,
    ppm_co: float,
    ppm_ch4: float,
    ppm_h2: float,
    suhu: float,
    humi: float = 50.0,
) -> dict:
    # [1] Suhu Comfort — SNI 03-6572-2001 Nyaman Optimal 22.8–25.8°C; Permenkes 2/2023 18–30°C
    if suhu <= 18.0:
        mu_t_dingin, mu_t_normal, mu_t_panas = 1.0, 0.0, 0.0
    elif suhu < 22.8:
        mu_t_normal = (suhu - 18.0) / 4.8
        mu_t_dingin = 1.0 - mu_t_normal
        mu_t_panas  = 0.0
    elif suhu <= 25.8:
        mu_t_dingin, mu_t_normal, mu_t_panas = 0.0, 1.0, 0.0
    elif suhu < 30.0:
        mu_t_dingin = 0.0
        mu_t_normal = (30.0 - suhu) / 4.2
        mu_t_panas  = 1.0 - mu_t_normal
    else:
        mu_t_dingin, mu_t_normal, mu_t_panas = 0.0, 0.0, 1.0
    mu_t_ekstrem = max(mu_t_dingin, mu_t_panas)

    # [2] Kelembapan Comfort — SNI 03-6572-2001 & Permenkes 2/2023 optimal 40–60%, transisi 25–40% & 60–75%
    if humi <= 25.0:
        mu_h_kering, mu_h_ideal, mu_h_lembap = 1.0, 0.0, 0.0
    elif humi < 40.0:
        mu_h_ideal  = (humi - 25.0) / 15.0
        mu_h_kering = 1.0 - mu_h_ideal
        mu_h_lembap = 0.0
    elif humi <= 60.0:
        mu_h_kering, mu_h_ideal, mu_h_lembap = 0.0, 1.0, 0.0
    elif humi < 75.0:
        mu_h_kering = 0.0
        mu_h_ideal  = (75.0 - humi) / 15.0
        mu_h_lembap = 1.0 - mu_h_ideal
    else:
        mu_h_kering, mu_h_ideal, mu_h_lembap = 0.0, 0.0, 1.0
    mu_h_ekstrem = max(mu_h_kering, mu_h_lembap)

    # [2b] Suhu Safety Ekstrem — WHO 2018 (>=18°C) & OSHA/NIOSH (<=32.2°C, ekstrem >=35-38°C)
    if suhu <= 14.0:
        mu_ts_aman, mu_ts_bahaya = 0.0, 1.0
    elif suhu < 18.0:
        mu_ts_aman   = (suhu - 14.0) / 4.0
        mu_ts_bahaya = 1.0 - mu_ts_aman
    elif suhu <= 32.2:
        mu_ts_aman, mu_ts_bahaya = 1.0, 0.0
    elif suhu < 38.0:
        mu_ts_aman   = (38.0 - suhu) / 5.8
        mu_ts_bahaya = 1.0 - mu_ts_aman
    else:
        mu_ts_aman, mu_ts_bahaya = 0.0, 1.0

    # [3] CO2 (MQ-135) — Udara segar <=400 ppm, gradien 400 -> 1000 ppm (ASHRAE 62.1 / WHO / Permenkes 2/2023)
    mu_co2_aman   = 1.0 if ppm_co2 <= 400.0 else ((1000.0 - ppm_co2) / 600.0 if ppm_co2 < 1000.0 else 0.0)
    mu_co2_bahaya = 1.0 - mu_co2_aman

    # [4] CO (MQ-9) — Gradien 0 -> 35 ppm (WHO 8h = 10 ppm, WHO 1h = 30-35 ppm)
    mu_co_aman    = 1.0 if ppm_co <= 0.0 else ((35.0 - ppm_co) / 35.0 if ppm_co < 35.0 else 0.0)
    mu_co_bahaya  = 1.0 - mu_co_aman

    # [5] CH4 (MQ-4) — Gradien 0 -> 1000 ppm (Batas alert NIOSH = 200 ppm)
    mu_mq4_aman   = 1.0 if ppm_ch4 <= 0.0 else ((1000.0 - ppm_ch4) / 1000.0 if ppm_ch4 < 1000.0 else 0.0)
    mu_mq4_bahaya = 1.0 - mu_mq4_aman

    # [6] H2 (MQ-8) — Gradien 0 -> 150 ppm (Batas alert OSHA/NIOSH = 100 ppm)
    mu_mq8_aman   = 1.0 if ppm_h2 <= 0.0 else ((150.0 - ppm_h2) / 150.0 if ppm_h2 < 150.0 else 0.0)
    mu_mq8_bahaya = 1.0 - mu_mq8_aman

    # Domain IAQ / Gas — Worst-Pollutant Sub-Index (Saad et al., 2017 / US EPA IAQI)
    z_co2 = hitung_tsukamoto_1var(mu_co2_aman, mu_co2_bahaya)
    z_co  = hitung_tsukamoto_1var(mu_co_aman, mu_co_bahaya)
    z_ch4 = hitung_tsukamoto_1var(mu_mq4_aman, mu_mq4_bahaya)
    z_h2  = hitung_tsukamoto_1var(mu_mq8_aman, mu_mq8_bahaya)
    z_iaq = min(z_co2, z_co, z_ch4, z_h2)

    # Domain Thermal Comfort (Suhu 50% + Kelembapan 50%)
    z_suhu_comfort = hitung_tsukamoto_1var(mu_t_normal, mu_t_ekstrem)
    z_humi_comfort = hitung_tsukamoto_1var(mu_h_ideal, mu_h_ekstrem)
    z_thermal      = (0.50 * z_suhu_comfort) + (0.50 * z_humi_comfort)

    # Suhu Safety Ekstrem
    z_suhu_safety  = hitung_tsukamoto_1var(mu_ts_aman, mu_ts_bahaya)

    # [C1] SAFETY INDEX (Gas 85% + Suhu Ekstrem 15% + Override)
    skor_safety_gabungan = (W_SAFETY_GAS * z_iaq) + (W_SAFETY_TEMP * z_suhu_safety)

    ov_co  = 0.0 if ppm_co  <= 10.0  else min(1.0, (ppm_co  - 10.0)  / 25.0)
    ov_ch4 = 0.0 if ppm_ch4 <= 200.0 else min(1.0, (ppm_ch4 - 200.0) / 800.0)
    ov_h2  = 0.0 if ppm_h2  <= 100.0 else min(1.0, (ppm_h2  - 100.0) / 50.0)
    mu_tier1_gas = max(ov_co, ov_ch4, ov_h2)

    ov_t_hot  = 0.0 if suhu < 35.0 else min(1.0, (suhu - 35.0) / 3.0)
    ov_t_cold = 0.0 if suhu > 15.0 else min(1.0, (15.0 - suhu) / 3.0)
    mu_thermal_override = max(ov_t_hot, ov_t_cold)

    mu_tier1_bahaya = max(mu_tier1_gas, mu_thermal_override)
    tier1_override = mu_tier1_bahaya > 0.0

    if tier1_override:
        batas_aman_tier1 = 50.0 * (1.0 - mu_tier1_bahaya)
        skor_safety = min(skor_safety_gabungan, batas_aman_tier1)
    else:
        skor_safety = skor_safety_gabungan

    status_safety = "AMAN" if skor_safety >= 50.0 else "BAHAYA"

    # [C2] COMFORT INDEX (Chiang & Lai 2002 + Syarat Gas Aman & Termal Nyaman)
    skor_comfort_gabungan = (W_IAQ * z_iaq) + (W_THERMAL * z_thermal)
    if skor_safety < 50.0 or z_suhu_comfort < 50.0 or z_humi_comfort < 50.0:
        skor_comfort = min(skor_comfort_gabungan, skor_safety, z_suhu_comfort, z_humi_comfort)
    else:
        skor_comfort = skor_comfort_gabungan

    status_comfort = "NYAMAN" if skor_comfort >= 50.0 else "TIDAK NYAMAN"

    return {
        "data_ppm": {
            "mq135_ppm": round(ppm_co2, 2),
            "mq4_ppm": round(ppm_ch4, 2),
            "mq8_ppm": round(ppm_h2, 2),
            "mq9_ppm": round(ppm_co, 2),
        },
        "suhu_humi": {
            "temperature": round(suhu, 2),
            "humidity": round(humi, 2),
        },
        "status": status_safety,
        "defuzzifikasi_score": round(skor_safety, 2),
        "comfort_status": status_comfort,
        "comfort_score": round(skor_comfort, 2),
        "persentase_aman": round(skor_safety, 1),
        "persentase_bahaya": round(100.0 - skor_safety, 1),
        "detail_domain": {
            "skor_iaq": round(z_iaq, 2),
            "skor_thermal": round(z_thermal, 2),
            "skor_suhu_safety": round(z_suhu_safety, 2),
            "bobot_iaq": round(W_IAQ, 4),
            "bobot_thermal": round(W_THERMAL, 4),
            "bobot_safety_gas": W_SAFETY_GAS,
            "bobot_safety_temp": W_SAFETY_TEMP,
            "tier1_override_aktif": tier1_override,
            "mu_tier1_bahaya": round(mu_tier1_bahaya, 4),
        },
    }


@app.post("/hitung-fuzzy")
def proses_sistem_pakar(data: PayloadSensorMentah):
    ppm_mq135 = konversi_ke_ppm(data.mq135_value, 'mq135')  # CO2
    ppm_mq9   = konversi_ke_ppm(data.mq9_value, 'mq9')      # CO
    ppm_mq4   = konversi_ke_ppm(data.mq4_value, 'mq4')      # CH4
    ppm_mq8   = konversi_ke_ppm(data.mq8_value, 'mq8')      # H2
    return hitung_fuzzy_dari_ppm(
        ppm_co2=ppm_mq135,
        ppm_co=ppm_mq9,
        ppm_ch4=ppm_mq4,
        ppm_h2=ppm_mq8,
        suhu=data.temperature,
        humi=data.humidity,
    )


@app.post("/hitung-fuzzy-ppm")
def proses_sistem_pakar_ppm(data: PayloadSensorPpm):
    return hitung_fuzzy_dari_ppm(
        ppm_co2=data.mq135_ppm,
        ppm_co=data.mq9_ppm,
        ppm_ch4=data.mq4_ppm,
        ppm_h2=data.mq8_ppm,
        suhu=data.temperature,
        humi=data.humidity,
    )
