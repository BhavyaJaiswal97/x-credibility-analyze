"""Official UN, World Bank, WHO, IMF, and government statistical verifier."""

import concurrent.futures
import os
import re
import threading
import time
import urllib.parse

import requests

TIMEOUT_S = 6.0
CACHE_TTL_S = 6 * 3600

_cache = {}
_cache_lock = threading.Lock()
_wb_countries = None
_un_geoareas = None
_meta_lock = threading.Lock()

USER_AGENT = "x-credibility-analyzer/1.0 (fact-check statistical verifier)"

# Scale multipliers for parsing numbers in claims
SCALE_MAP = {
    "thousand": 1e3,
    "k": 1e3,
    "lakh": 1e5,
    "lakhs": 1e5,
    "million": 1e6,
    "mn": 1e6,
    "m": 1e6,
    "crore": 1e7,
    "crores": 1e7,
    "cr": 1e7,
    "billion": 1e9,
    "bn": 1e9,
    "b": 1e9,
    "trillion": 1e12,
    "tn": 1e12,
}

# Common country/region aliases -> ISO3 (supplemented dynamically by World Bank API)
COUNTRY_ALIASES = {
    "india": "IND",
    "indian": "IND",
    "bharat": "IND",
    "united states": "USA",
    "us": "USA",
    "u.s.": "USA",
    "u.s": "USA",
    "usa": "USA",
    "america": "USA",
    "american": "USA",
    "china": "CHN",
    "chinese": "CHN",
    "united kingdom": "GBR",
    "uk": "GBR",
    "u.k.": "GBR",
    "britain": "GBR",
    "british": "GBR",
    "russia": "RUS",
    "russian": "RUS",
    "ukraine": "UKR",
    "ukrainian": "UKR",
    "germany": "DEU",
    "german": "DEU",
    "france": "FRA",
    "french": "FRA",
    "japan": "JPN",
    "japanese": "JPN",
    "brazil": "BRA",
    "brazilian": "BRA",
    "canada": "CAN",
    "canadian": "CAN",
    "australia": "AUS",
    "australian": "AUS",
    "pakistan": "PAK",
    "bangladesh": "BGD",
    "indonesia": "IDN",
    "nigeria": "NGA",
    "south africa": "ZAF",
    "mexico": "MEX",
    "italy": "ITA",
    "spain": "ESP",
    "turkey": "TUR",
    "turkiye": "TUR",
    "south korea": "KOR",
    "world": "WLD",
    "global": "WLD",
    "globally": "WLD",
    "worldwide": "WLD",
    "earth": "WLD",
    "planet": "WLD",
    "european union": "EUU",
    "eu": "EUU",
}

UN_M49_FALLBACK = {
    "WLD": "1",
    "IND": "356",
    "USA": "840",
    "CHN": "156",
    "GBR": "826",
    "RUS": "643",
    "UKR": "804",
    "DEU": "276",
    "FRA": "250",
    "JPN": "392",
    "BRA": "076",
    "CAN": "124",
    "AUS": "036",
    "PAK": "586",
    "BGD": "050",
    "IDN": "360",
    "NGA": "566",
    "ZAF": "710",
    "MEX": "484",
    "ITA": "380",
    "ESP": "724",
    "TUR": "792",
    "KOR": "410",
}

ISO3_TO_DISPLAY = {
    "WLD": "World", "IND": "India", "USA": "United States", "CHN": "China",
    "GBR": "United Kingdom", "RUS": "Russia", "UKR": "Ukraine", "DEU": "Germany",
    "FRA": "France", "JPN": "Japan", "BRA": "Brazil", "CAN": "Canada",
    "AUS": "Australia", "PAK": "Pakistan", "BGD": "Bangladesh", "IDN": "Indonesia",
    "NGA": "Nigeria", "ZAF": "South Africa", "MEX": "Mexico", "ITA": "Italy",
    "ESP": "Spain", "TUR": "Turkiye", "KOR": "South Korea", "EUU": "European Union",
}

# Verified indicator registry (codes verified against official APIs)
# wb_scale / imf_scale convert provider units into canonical unit
INDICATORS = [
    {
        "id": "gdp_growth",
        "label": "Real GDP Growth (annual %)",
        "unit": "%",
        "is_rate": True,
        "wb": ("NY.GDP.MKTP.KD.ZG", 1.0),
        "imf": ("NGDP_RPCH", 1.0),
        "keywords": re.compile(r"\b(gdp\s+grow(?:th|s|ing)?|economic\s+grow(?:th|s|ing)?|gdp\s+grew|economy\s+grew|gdp\s+expanded|real\s+gdp)\b", re.I),
        "methodology_note": "GDP growth is reported as annual % change; fiscal-year national releases (e.g., April–March) can differ slightly from calendar-year series.",
    },
    {
        "id": "gdp_per_capita",
        "label": "GDP per Capita (current US$)",
        "unit": "USD",
        "is_rate": False,
        "wb": ("NY.GDP.PCAP.CD", 1.0),
        "imf": ("NGDPDPC", 1.0),
        "keywords": re.compile(r"\b(gdp\s+per\s+capita|per\s+capita\s+gdp|gdp\s+per\s+person)\b", re.I),
        "methodology_note": "Nominal current US$ values move with exchange rates and differ from PPP-adjusted per-capita income.",
    },
    {
        "id": "gdp_total",
        "label": "GDP (current US$)",
        "unit": "USD",
        "is_rate": False,
        "wb": ("NY.GDP.MKTP.CD", 1.0),
        "imf": ("NGDPD", 1e9),  # IMF NGDPD is in billions of US$
        "keywords": re.compile(r"\b(gdp|gross\s+domestic\s+product|economy\s+(?:is\s+|worth\s+|hit\s+|reached\s+|exceeded\s+)?\$?\d)\b", re.I),
        "methodology_note": "Nominal current US$ GDP (IMF NGDPD includes WEO projections for recent/upcoming years). Excludes PPP adjustments.",
    },
    {
        "id": "inflation",
        "label": "Consumer Price Inflation (annual %)",
        "unit": "%",
        "is_rate": True,
        "wb": ("FP.CPI.TOTL.ZG", 1.0),
        "imf": ("PCPIPCH", 1.0),
        "mospi_product": "cpi",
        "keywords": re.compile(r"\b(inflation|cpi|consumer\s+price(?:s)?)\b", re.I),
        "methodology_note": "World Bank and IMF report annual average CPI inflation; monthly headline readings can spike above or below annual averages.",
    },
    {
        "id": "unemployment",
        "label": "Unemployment Rate (% of labor force)",
        "unit": "%",
        "is_rate": True,
        "wb": ("SL.UEM.TOTL.ZS", 1.0),
        "imf": ("LUR", 1.0),
        "keywords": re.compile(r"\b(unemployment|jobless(?:ness)?)\b", re.I),
        "methodology_note": "World Bank SL.UEM.TOTL.ZS uses modeled ILO definitions, which may differ from national survey methodologies (e.g., PLFS).",
    },
    {
        "id": "population",
        "label": "Total Population",
        "unit": "people",
        "is_rate": False,
        "wb": ("SP.POP.TOTL", 1.0),
        "keywords": re.compile(r"\b(population|inhabitants|citizens|people\s+live\s+in)\b", re.I),
        "methodology_note": "Mid-year total resident population estimates.",
    },
    {
        "id": "poverty",
        "label": "Extreme Poverty Rate ($3.00/day, 2021 PPP)",
        "unit": "%",
        "is_rate": True,
        "wb": ("SI.POV.DDAY", 1.0),
        "keywords": re.compile(r"\b(extreme\s+poverty|poverty\s+rate|poverty\s+headcount|below\s+the\s+poverty\s+line|living\s+in\s+poverty)\b", re.I),
        "methodology_note": "As of July 2025, World Bank SI.POV.DDAY uses the $3.00/day (2021 PPP) line rather than the older $2.15/day (2017 PPP) line. National poverty lines differ substantially.",
    },
    {
        "id": "co2_per_capita",
        "label": "CO2 Emissions per Capita (excl. LULUCF, t CO2e)",
        "unit": "t CO2e/capita",
        "is_rate": False,
        "wb": ("EN.GHG.CO2.PC.CE.AR5", 1.0),
        "keywords": re.compile(r"\b(co2|carbon(?:\s+dioxide)?)\b.{0,30}\bper\s+capita\b|\bper\s+capita\b.{0,30}\b(co2|carbon)\b", re.I),
        "methodology_note": "Updated World Bank GHG series (EN.GHG.CO2.PC.CE.AR5) replacing older emissions indicators as of Jan 2025; excludes LULUCF.",
    },
    {
        "id": "co2_total",
        "label": "CO2 Emissions Total (excl. LULUCF, Mt CO2e)",
        "unit": "Mt CO2e",
        "is_rate": False,
        "wb": ("EN.GHG.CO2.MT.CE.AR5", 1.0),
        "keywords": re.compile(r"\b(co2|carbon\s+dioxide|carbon\s+emissions?|emissions?)\b", re.I),
        "methodology_note": "Updated World Bank GHG series (EN.GHG.CO2.MT.CE.AR5) replacing deprecated EN.ATM.CO2E.KT in Jan 2025; excludes LULUCF.",
    },
    {
        "id": "life_expectancy",
        "label": "Life Expectancy at Birth (years)",
        "unit": "years",
        "is_rate": False,
        "wb": ("SP.DYN.LE00.IN", 1.0),
        "who": ("WHOSIS_000001", "SEX_BTSX"),
        "keywords": re.compile(r"\b(life\s+expectancy|average\s+lifespan|expected\s+to\s+live)\b", re.I),
        "methodology_note": "WHO GHO WHOSIS_000001 reports model-based estimates with 95% confidence bounds (both sexes).",
    },
    {
        "id": "literacy",
        "label": "Adult Literacy Rate (%)",
        "unit": "%",
        "is_rate": True,
        "wb": ("SE.ADT.LITR.ZS", 1.0),
        "keywords": re.compile(r"\b(literacy|literate)\b", re.I),
        "methodology_note": "World Bank SE.ADT.LITR.ZS reflects census/survey observations (ages 15+); surveys occur intermittently so the latest year may lag.",
    },
    {
        "id": "health_spend",
        "label": "Health Expenditure (% of GDP)",
        "unit": "% of GDP",
        "is_rate": True,
        "wb": ("SH.XPD.CHEX.GD.ZS", 1.0),
        "keywords": re.compile(r"\b(health(?:care)?\s+spending|health\s+expenditure|spending\s+on\s+health)\b", re.I),
        "methodology_note": "Current health expenditure as % of GDP (public + private out-of-pocket combined).",
    },
    {
        "id": "public_debt",
        "label": "General Govt Gross Debt (% of GDP)",
        "unit": "% of GDP",
        "is_rate": True,
        "imf": ("GGXWDG_NGDP", 1.0),
        "keywords": re.compile(r"\b(public\s+debt|national\s+debt|government\s+debt|debt[- ]to[- ]gdp)\b", re.I),
        "methodology_note": "IMF WEO GGXWDG_NGDP measures general government gross debt (central + subnational) as % of GDP; central-only figures are lower.",
    },
    {
        "id": "electricity_access",
        "label": "Population with Electricity Access (%)",
        "unit": "%",
        "is_rate": True,
        "un_series": "EG_ELC_ACCS",
        "keywords": re.compile(r"\b(electricity\s+access|access\s+to\s+electricity|electrification)\b", re.I),
        "methodology_note": "UN SDG Series EG_ELC_ACCS (Indicator 7.1.1) tracks % of population with access to electricity.",
    },
    {
        "id": "undernourished",
        "label": "Undernourished Population (millions)",
        "unit": "millions",
        "is_rate": False,
        "un_series": "SN_ITK_DEFCN",
        "keywords": re.compile(r"\b(undernourished|facing\s+hunger|face\s+hunger|people\s+hungry|malnourished)\b", re.I),
        "methodology_note": "UN SDG / FAO series SN_ITK_DEFCN (Indicator 2.1.1) reports count in millions; revisions occur annually across SOFI editions.",
    },
    {
        "id": "safe_water",
        "label": "Safely Managed Drinking Water (%)",
        "unit": "%",
        "is_rate": True,
        "un_series": "SH_H2O_SAFE",
        "keywords": re.compile(r"\b(clean\s+water|safe(?:ly\s+managed)?\s+(?:drinking\s+)?water|potable\s+water)\b", re.I),
        "methodology_note": "UN SDG / WHO-UNICEF JMP series SH_H2O_SAFE (Indicator 6.1.1), strictly stricter than basic water access.",
    },
    {
        "id": "safe_sanitation",
        "label": "Safely Managed Sanitation (%)",
        "unit": "%",
        "is_rate": True,
        "un_series": "SH_SAN_SAFE",
        "keywords": re.compile(r"\b(safe(?:ly\s+managed)?\s+sanitation|sanitation\s+access)\b", re.I),
        "methodology_note": "UN SDG / WHO-UNICEF JMP series SH_SAN_SAFE (Indicator 6.2.1).",
    },
    {
        "id": "infant_mortality",
        "label": "Infant Mortality Rate (per 1,000 live births)",
        "unit": "per 1,000",
        "is_rate": False,
        "who": ("MDG_0000000001", "SEX_BTSX"),
        "keywords": re.compile(r"\b(infant\s+mortality|infant\s+deaths?)\b", re.I),
        "methodology_note": "WHO GHO MDG_0000000001 (deaths under age 1 per 1,000 live births).",
    },
    {
        "id": "ncd_mortality",
        "label": "NCD Premature Mortality 30–70 (%)",
        "unit": "%",
        "is_rate": True,
        "who": ("NCDMORT3070", "SEX_BTSX"),
        "keywords": re.compile(r"\b(ncd\s+mortality|non[- ]communicable\s+disease.{0,20}(?:death|mortality))\b", re.I),
        "methodology_note": "WHO GHO NCDMORT3070 (SDG 3.4.1 probability of dying from cardiovascular disease, cancer, diabetes, or chronic respiratory disease between ages 30–70).",
    },
]

NUM_RE = re.compile(
    r"(?P<curr>\$|US\$|USD\s*)?"
    r"(?P<num>\d+(?:,\d+)*(?:\.\d+)?)"
    r"\s*(?P<scale>trillion|billion|million|thousand|crores?|lakhs?|tn|bn|mn|cr|k|m|b)?"
    r"\s*(?P<pct>%|percent|per\s+cent)?",
    re.I,
)
YEAR_RE = re.compile(r"\b(19\d{2}|20[0-3]\d)\b")
RISE_RE = re.compile(r"\b(rose|risen|increased?|jumped?|surged?|soared?|doubled?|tripled?|skyrocketed|up\s+by|higher)\b", re.I)
FALL_RE = re.compile(r"\b(fell|fallen|dropped?|declined?|plunged?|slumped?|collapsed?|halved?|down\s+by|lower|shrank|shrunk)\b", re.I)


def _get_json(url, params=None, headers=None, timeout=TIMEOUT_S):
    cache_key = url + "|" + urllib.parse.urlencode(sorted((params or {}).items()))
    now = time.monotonic()
    with _cache_lock:
        hit = _cache.get(cache_key)
        if hit and (now - hit[0]) < CACHE_TTL_S:
            return hit[1]
    hdrs = {"User-Agent": USER_AGENT}
    if headers:
        hdrs.update(headers)
    resp = requests.get(url, params=params, headers=hdrs, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    with _cache_lock:
        if len(_cache) > 512:
            _cache.clear()
        _cache[cache_key] = (now, data)
    return data


def _load_wb_country_map():
    global _wb_countries
    if _wb_countries is not None:
        return _wb_countries
    with _meta_lock:
        if _wb_countries is not None:
            return _wb_countries
        mapping = dict(COUNTRY_ALIASES)
        try:
            res = _get_json("https://api.worldbank.org/v2/country", params={"format": "json", "per_page": 350}, timeout=5.0)
            if isinstance(res, list) and len(res) >= 2 and isinstance(res[1], list):
                for row in res[1]:
                    iso3 = (row.get("id") or "").upper()
                    name = (row.get("name") or "").strip().lower()
                    if iso3 and name:
                        mapping[name] = iso3
                        ISO3_TO_DISPLAY.setdefault(iso3, (row.get("name") or iso3).strip())
        except Exception:
            pass
        _wb_countries = mapping
        return _wb_countries


def _load_un_m49(iso3):
    global _un_geoareas
    if iso3 in UN_M49_FALLBACK:
        return UN_M49_FALLBACK[iso3]
    target_name = ISO3_TO_DISPLAY.get(iso3, "").lower()
    if not target_name:
        return None
    with _meta_lock:
        if _un_geoareas is None:
            try:
                rows = _get_json("https://unstats.un.org/sdgapi/v1/sdg/GeoArea/List", timeout=5.0)
                if isinstance(rows, list):
                    _un_geoareas = {
                        str(r.get("geoAreaName", "")).strip().lower(): str(r.get("geoAreaCode", "")).strip()
                        for r in rows
                    }
                else:
                    _un_geoareas = {}
            except Exception:
                _un_geoareas = {}
    return _un_geoareas.get(target_name)


def detect_country(text):
    t = (text or "").lower()
    cmap = _load_wb_country_map()
    best = None
    # Match longest alias/name first so "south africa" beats "africa"
    for alias in sorted(cmap.keys(), key=len, reverse=True):
        if len(alias) < 2:
            continue
        pat = rf"(?<![A-Za-z]){re.escape(alias)}(?![A-Za-z])"
        # Require uppercase US/EU in original text if 2-letter alias to avoid pronoun "us"
        if alias == "us":
            if re.search(r"(?<![A-Za-z])U\.?S\.?(?![A-Za-z])", text or ""):
                return "USA", "United States"
            continue
        if alias == "eu":
            if re.search(r"(?<![A-Za-z])E\.?U\.?(?![A-Za-z])", text or ""):
                return "EUU", "European Union"
            continue
        if re.search(pat, t):
            iso3 = cmap[alias]
            return iso3, ISO3_TO_DISPLAY.get(iso3, iso3)
    return best, None


def detect_indicators(text, max_ind=3):
    t = text or ""
    hits = []
    seen = set()
    # Specificity order matters: gdp_growth & gdp_per_capita precede gdp_total; co2_per_capita precedes co2_total
    for ind in INDICATORS:
        if ind["keywords"].search(t):
            # Avoid firing gdp_total if gdp_growth or gdp_per_capita already matched the same phrase
            if ind["id"] == "gdp_total" and ("gdp_growth" in seen or "gdp_per_capita" in seen):
                continue
            if ind["id"] == "co2_total" and "co2_per_capita" in seen:
                continue
            hits.append(ind)
            seen.add(ind["id"])
            if len(hits) >= max_ind:
                break
    return hits


def _parse_claimed_number(text, ind, target_year):
    """Extract the most relevant numeric value for indicator `ind` from `text`."""
    candidates = []
    unit = ind["unit"]
    is_rate = ind["is_rate"]

    for m in NUM_RE.finditer(text or ""):
        raw = m.group("num").replace(",", "")
        try:
            val = float(raw)
        except ValueError:
            continue
        scale_tok = (m.group("scale") or "").lower()
        pct_tok = bool(m.group("pct"))
        curr_tok = bool(m.group("curr"))

        # Skip standalone single-letter "m"/"b"/"k" if part of a word like "5m" handled cleanly,
        # and skip bare year numbers unless no other unit matches.
        if not scale_tok and not pct_tok and not curr_tok:
            if 1900 <= val <= 2035 and raw.isdigit() and len(raw) == 4:
                continue
            if target_year and int(val) == target_year and raw.isdigit():
                continue

        mult = SCALE_MAP.get(scale_tok, 1.0)
        # Skip single-letter ambiguous suffix like "b" when followed immediately by letter (already guarded by regex)
        scaled = val * mult

        # Unit normalization to canonical series units
        if unit == "millions" and mult >= 1.0:
            if scale_tok in ("million", "mn", "m"):
                norm_val = val
            elif scale_tok in ("billion", "bn", "b"):
                norm_val = val * 1000.0
            elif scale_tok in ("crore", "crores", "cr"):
                norm_val = val * 10.0
            elif scale_tok in ("lakh", "lakhs"):
                norm_val = val * 0.1
            elif scale_tok in ("thousand", "k"):
                norm_val = val / 1000.0
            else:
                norm_val = val / 1e6 if val > 1e5 else val
        elif unit == "Mt CO2e":
            if scale_tok in ("billion", "bn", "b"):
                norm_val = val * 1000.0  # 1 billion tonnes = 1,000 Mt
            elif scale_tok in ("million", "mn", "m"):
                norm_val = val
            else:
                norm_val = scaled
        else:
            norm_val = scaled

        # Score relevance to expected unit
        score = 0
        if is_rate and pct_tok:
            score += 5
        if is_rate and not pct_tok and val > 120:
            score -= 2
        if unit == "USD" and (curr_tok or mult >= 1e6 or "dollar" in (text or "").lower()):
            score += 4
        if unit == "people" and mult >= 1e5:
            score += 4
        if unit == "years" and 20 <= val <= 130 and not pct_tok and not curr_tok:
            score += 4
        if unit == "millions" and scale_tok in ("million", "billion", "crore", "lakh", "mn", "bn"):
            score += 4
        if unit == "Mt CO2e" and mult >= 1e6:
            score += 3
        if unit == "per 1,000" and not pct_tok and val <= 300:
            score += 2
        candidates.append((score, m.group(0).strip(), norm_val, raw_num := val, scale_tok, pct_tok))

    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0], reverse=True)
    best = candidates[0]
    if best[0] < 0 and is_rate:
        return None
    return {
        "raw_span": best[1],
        "value": best[2],
        "has_pct": best[5],
        "scale_token": best[4],
    }


def _fetch_worldbank(iso3, code, mult):
    url = f"https://api.worldbank.org/v2/country/{iso3}/indicator/{code}"
    res = _get_json(url, params={"format": "json", "per_page": 80})
    if not isinstance(res, list) or len(res) < 2 or not isinstance(res[1], list):
        return None
    series = {}
    for row in res[1]:
        yr_str = str(row.get("date") or "")
        val = row.get("value")
        if yr_str.isdigit() and val is not None:
            series[int(yr_str)] = float(val) * mult
    if not series:
        return None
    meta = res[1][0].get("indicator") or {}
    return {
        "provider": "World Bank WDI",
        "code": code,
        "name": meta.get("value") or code,
        "series": dict(sorted(series.items())),
        "source_url": f"https://data.worldbank.org/indicator/{code}?locations={iso3}",
        "is_forecast_capable": False,
    }


def _fetch_imf(iso3, code, mult):
    url = f"https://www.imf.org/external/datamapper/api/v1/{code}/{iso3}"
    res = _get_json(url)
    vals = (((res or {}).get("values") or {}).get(code) or {}).get(iso3)
    if not isinstance(vals, dict):
        return None
    series = {}
    for yr_str, v in vals.items():
        if str(yr_str).isdigit() and v is not None:
            try:
                series[int(yr_str)] = float(v) * mult
            except (TypeError, ValueError):
                continue
    if not series:
        return None
    return {
        "provider": "IMF DataMapper (WEO)",
        "code": code,
        "name": code,
        "series": dict(sorted(series.items())),
        "source_url": f"https://www.imf.org/external/datamapper/{code}@WEO/{iso3}",
        "is_forecast_capable": True,
    }


def _fetch_who(iso3, code, dim1_pref):
    url = f"https://ghoapi.azureedge.net/api/{code}"
    flt = f"SpatialDim eq '{iso3}'"
    res = _get_json(url, params={"$filter": flt})
    rows = (res or {}).get("value") or []
    if not rows:
        return None
    preferred = [r for r in rows if (r.get("Dim1") in (dim1_pref, "BTSX", None))] or rows
    series = {}
    bounds = {}
    for r in preferred:
        yr = r.get("TimeDim")
        nv = r.get("NumericValue")
        if yr is not None and nv is not None:
            try:
                y_int = int(yr)
                series[y_int] = float(nv)
                if r.get("Low") is not None and r.get("High") is not None:
                    bounds[y_int] = (float(r["Low"]), float(r["High"]))
            except (TypeError, ValueError):
                continue
    if not series:
        return None
    return {
        "provider": "WHO GHO",
        "code": code,
        "name": code,
        "series": dict(sorted(series.items())),
        "bounds": bounds,
        "source_url": f"https://www.who.int/data/gho/data/indicators/indicator-details/GHO/{code}",
        "is_forecast_capable": False,
    }


def _fetch_un_sdg(iso3, series_code):
    m49 = _load_un_m49(iso3)
    if not m49:
        return None
    url = "https://unstats.un.org/sdgapi/v1/sdg/Series/Data"
    res = _get_json(url, params={"seriesCode": series_code, "areaCode": m49, "pageSize": 100})
    rows = (res or {}).get("data") or []
    if not rows:
        return None

    def _is_total_row(r):
        dims = r.get("dimensions") or {}
        for k, v in dims.items():
            kl = str(k).lower()
            vl = str(v).upper()
            if kl in ("location", "sex", "age") and vl not in ("ALLAREA", "BOTHSEX", "ALLAGE", ""):
                return False
        return True

    filtered = [r for r in rows if _is_total_row(r)] or rows
    series = {}
    desc = ""
    for r in filtered:
        yr = r.get("timePeriodStart")
        val = r.get("value")
        desc = desc or (r.get("seriesDescription") or "")
        if yr is None or val is None:
            continue
        try:
            series[int(yr)] = float(str(val).replace(",", ""))
        except ValueError:
            continue
    if not series:
        return None
    return {
        "provider": "UN SDG Global DB",
        "code": series_code,
        "name": desc or series_code,
        "series": dict(sorted(series.items())),
        "source_url": "https://unstats.un.org/sdgs/dataportal",
        "is_forecast_capable": False,
    }


def _fetch_mospi_link_note(iso3, ind):
    """Best-effort reference to MoSPI eSankhyiki for India macroeconomic claims."""
    if iso3 != "IND" or not ind.get("mospi_product"):
        return None
    product = ind["mospi_product"]
    token = os.getenv("MOSPI_API_TOKEN", "").strip()
    headers = {"Authorization": f"Bearer {token}"} if token else None
    endpoint_map = {
        "cpi": "https://api.mospi.gov.in/api/cpi/getCPIIndex",
        "wpi": "https://api.mospi.gov.in/api/wpi/getWpiRecords",
        "iip": "https://api.mospi.gov.in/api/iip/getIIPAnnual",
        "nas": "https://api.mospi.gov.in/api/nas/getNASData",
    }
    ep = endpoint_map.get(product)
    live_ok = False
    if ep:
        try:
            resp = requests.get(ep, headers=headers or {"User-Agent": USER_AGENT}, timeout=3.5)
            live_ok = resp.status_code == 200
        except Exception:
            live_ok = False
    return {
        "provider": "MoSPI eSankhyiki (India)",
        "url": f"https://esankhyiki.mospi.gov.in/macroindicators?product={product}",
        "api_reachable": live_ok,
        "note": "Official Government of India portal for CPI/WPI/IIP/NAS micro & state-level verification.",
    }


def _evaluate_numeric(claimed, ind, provider_data, target_year, claim_text):
    series = provider_data["series"]
    years = sorted(series.keys())
    if not years:
        return None

    ref_year = target_year if target_year in series else (
        max(y for y in years if y <= target_year) if (target_year and any(y <= target_year for y in years))
        else years[-1]
    )
    official_val = series[ref_year]
    is_rate = ind["is_rate"]
    year_gap = abs(ref_year - target_year) if target_year else 0

    if claimed is None:
        # Check directional claims ("rose"/"fell") against recent trend
        trend_res = None
        if len(years) >= 2:
            prev_y = years[-2]
            delta = series[years[-1]] - series[prev_y]
            says_rise = bool(RISE_RE.search(claim_text))
            says_fall = bool(FALL_RE.search(claim_text))
            if says_rise and delta < -1e-6:
                trend_res = ("DIRECTION_REVERSED", f"Claim suggests an increase, but official series fell from {series[prev_y]:.2f} ({prev_y}) to {series[years[-1]]:.2f} ({years[-1]}).")
            elif says_fall and delta > 1e-6:
                trend_res = ("DIRECTION_REVERSED", f"Claim suggests a decline, but official series rose from {series[prev_y]:.2f} ({prev_y}) to {series[years[-1]]:.2f} ({years[-1]}).")
            elif says_rise and delta > 0:
                trend_res = ("DIRECTION_ALIGNED", f"Direction matches official data: rose from {series[prev_y]:.2f} ({prev_y}) to {series[years[-1]]:.2f} ({years[-1]}).")
            elif says_fall and delta < 0:
                trend_res = ("DIRECTION_ALIGNED", f"Direction matches official data: fell from {series[prev_y]:.2f} ({prev_y}) to {series[years[-1]]:.2f} ({years[-1]}).")
        return {
            "verdict": trend_res[0] if trend_res else "CONTEXT_ONLY",
            "ref_year": ref_year,
            "official_value": round(official_val, 3),
            "claimed_value": None,
            "pct_error": None,
            "multiplier": None,
            "explanation": trend_res[1] if trend_res else f"Latest official value for {ref_year}: {official_val:,.3f} {ind['unit']}. No explicit claimed number parsed.",
            "cherry_picked_year": None,
            "unit_swap_factor": None,
        }

    c_val = claimed["value"]
    abs_diff = abs(c_val - official_val)
    denom = max(abs(official_val), 1e-9)
    rel_err = abs_diff / denom
    mult = (c_val / official_val) if abs(official_val) > 1e-9 else None

    # Check if claim matches an older historical year (cherry-picking / stale figure)
    cherry_year = None
    for y in reversed(years):
        if y == ref_year:
            continue
        ov = series[y]
        if abs(ov) > 1e-9 and (abs(c_val - ov) / abs(ov) <= 0.05 or (is_rate and abs(c_val - ov) <= 0.4)):
            cherry_year = y
            break

    # Check unit/scale swaps (thousand, lakh, million, crore, billion)
    swap_factor = None
    for f, lbl in ((1e3, "1,000x"), (1e5, "1 lakh (100,000x)"), (1e6, "1 million (10^6x)"), (1e7, "1 crore (10^7x)"), (1e9, "1 billion (10^9x)")):
        if official_val > 0 and (
            abs((c_val * f) - official_val) / official_val <= 0.12
            or abs((c_val / f) - official_val) / official_val <= 0.12
        ):
            swap_factor = lbl
            break

    # Classify verdict
    if is_rate:
        if abs_diff <= 0.5 or rel_err <= 0.05:
            verdict = "VERIFIED_STAT"
        elif abs_diff <= 1.5 or rel_err <= 0.15:
            verdict = "ROUNDED_OR_MINOR_DRIFT"
        elif cherry_year is not None and (ref_year - cherry_year) >= 2:
            verdict = "CHERRY_PICKED_OR_OUTDATED_YEAR"
        elif abs_diff <= 5.0 and rel_err <= 1.0:
            verdict = "EXAGGERATED_STAT" if c_val > official_val else "UNDERSTATED_STAT"
        else:
            verdict = "WILDLY_OFF_STAT"
    else:
        if rel_err <= 0.05:
            verdict = "VERIFIED_STAT"
        elif rel_err <= 0.15:
            verdict = "ROUNDED_OR_MINOR_DRIFT"
        elif cherry_year is not None and (ref_year - cherry_year) >= 2:
            verdict = "CHERRY_PICKED_OR_OUTDATED_YEAR"
        elif swap_factor is not None:
            verdict = "UNIT_OR_SCALE_ERROR"
        elif rel_err <= 1.0:
            verdict = "EXAGGERATED_STAT" if c_val > official_val else "UNDERSTATED_STAT"
        else:
            verdict = "WILDLY_OFF_STAT"

    # Compose plain-English explanation
    m_txt = f"{mult:.2f}x" if (mult is not None and 0.01 <= mult <= 1000) else "order-of-magnitude off from"
    if verdict == "VERIFIED_STAT":
        expl = f"Claimed {c_val:,.2f} {ind['unit']} aligns closely with {provider_data['provider']}'s {ref_year} figure ({official_val:,.2f} {ind['unit']}; diff {rel_err * 100:.1f}%)."
    elif verdict == "ROUNDED_OR_MINOR_DRIFT":
        expl = f"Close to official {ref_year} figure ({official_val:,.2f} {ind['unit']}), differing by {rel_err * 100:.1f}% (possible rounding or release revision)."
    elif verdict == "CHERRY_PICKED_OR_OUTDATED_YEAR":
        expl = (
            f"Off for {ref_year} ({official_val:,.2f} {ind['unit']}), but claimed {c_val:,.2f} matches "
            f"the older {cherry_year} figure ({series[cherry_year]:,.2f} {ind['unit']}). Outdated or cherry-picked baseline."
        )
    elif verdict == "UNIT_OR_SCALE_ERROR":
        expl = (
            f"Claimed {c_val:,.2f} differs from {ref_year} official {official_val:,.2f} {ind['unit']} by roughly {swap_factor} — "
            "likely a unit/scale swap (e.g., million vs. billion or lakh vs. crore)."
        )
    else:
        direction = "higher" if c_val > official_val else "lower"
        expl = (
            f"Claimed {c_val:,.2f} {ind['unit']} is {rel_err * 100:.1f}% {direction} ({m_txt}) than "
            f"{provider_data['provider']}'s {ref_year} value ({official_val:,.2f} {ind['unit']})."
        )
    if year_gap >= 2 and target_year:
        expl += f" Note: requested year {target_year} was unavailable; compared against closest year {ref_year}."

    return {
        "verdict": verdict,
        "ref_year": ref_year,
        "official_value": round(official_val, 3),
        "claimed_value": round(c_val, 3),
        "pct_error": round(rel_err * 100.0, 1),
        "multiplier": round(mult, 2) if (mult is not None and abs(mult) < 1e5) else None,
        "explanation": expl,
        "cherry_picked_year": cherry_year,
        "unit_swap_factor": swap_factor,
    }


def _fetch_one_indicator(ind, iso3, country_name, claim_text, target_year):
    claimed = _parse_claimed_number(claim_text, ind, target_year)
    provider_results = []
    jobs = {}
    if ind.get("wb"):
        jobs["wb"] = (_fetch_worldbank, iso3, ind["wb"][0], ind["wb"][1])
    if ind.get("imf"):
        jobs["imf"] = (_fetch_imf, iso3, ind["imf"][0], ind["imf"][1])
    if ind.get("who"):
        jobs["who"] = (_fetch_who, iso3, ind["who"][0], ind["who"][1])
    if ind.get("un_series"):
        jobs["un"] = (_fetch_un_sdg, iso3, ind["un_series"])

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(jobs))) as ex:
        futs = {k: ex.submit(*v) for k, v in jobs.items()}
        for k, f in futs.items():
            try:
                res = f.result(timeout=TIMEOUT_S + 1)
                if res:
                    provider_results.append(res)
            except Exception:
                continue

    if not provider_results:
        return None

    # Use primary provider (preferring non-forecast official actuals matching target year, else first available)
    primary = provider_results[0]
    ev = _evaluate_numeric(claimed, ind, primary, target_year, claim_text)
    if ev is None:
        return None

    # Keep compact last-10-years series for inline SVG chart
    series_items = sorted(primary["series"].items())[-12:]
    cross_checks = []
    for pr in provider_results[1:]:
        yrs = sorted(pr["series"].keys())
        ry = ev["ref_year"] if ev["ref_year"] in pr["series"] else yrs[-1]
        cross_checks.append({
            "provider": pr["provider"],
            "code": pr["code"],
            "year": ry,
            "value": round(pr["series"][ry], 3),
            "url": pr["source_url"],
            "is_forecast_capable": pr.get("is_forecast_capable", False),
        })

    mospi_ref = _fetch_mospi_link_note(iso3, ind)

    return {
        "indicator_id": ind["id"],
        "label": ind["label"],
        "unit": ind["unit"],
        "country": country_name,
        "iso3": iso3,
        "primary_provider": primary["provider"],
        "primary_code": primary["code"],
        "source_url": primary["source_url"],
        "verdict": ev["verdict"],
        "ref_year": ev["ref_year"],
        "official_value": ev["official_value"],
        "claimed_value": ev["claimed_value"],
        "claimed_span": claimed["raw_span"] if claimed else None,
        "pct_error": ev["pct_error"],
        "multiplier": ev["multiplier"],
        "cherry_picked_year": ev["cherry_picked_year"],
        "unit_swap_factor": ev["unit_swap_factor"],
        "explanation": ev["explanation"],
        "series": [{"year": y, "value": round(v, 3)} for y, v in series_items],
        "cross_checks": cross_checks,
        "mospi_reference": mospi_ref,
        "methodology_note": ind["methodology_note"],
    }


def verify_statistical_claims(text):
    """Detect statistical indicators in text and verify against UN/World Bank/WHO/IMF APIs."""
    t = (text or "").strip()
    if not t:
        return None
    inds = detect_indicators(t, max_ind=3)
    if not inds:
        return None

    iso3, country_name = detect_country(t)
    if not iso3:
        return {
            "checked": False,
            "reason": "Detected statistical keywords but no country or 'global/world' scope. Include a country name (e.g., India, USA, global) to query UN/World Bank/WHO/IMF data.",
            "checks": [],
            "overall_verdict": "NEEDS_SCOPE",
            "stat_credibility_score": None,
        }

    year_hits = [int(y) for y in YEAR_RE.findall(t) if 1960 <= int(y) <= 2027]
    target_year = year_hits[0] if year_hits else None

    checks = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(inds)) as ex:
        futs = [ex.submit(_fetch_one_indicator, ind, iso3, country_name, t, target_year) for ind in inds]
        for f in futs:
            try:
                res = f.result(timeout=TIMEOUT_S + 2)
                if res:
                    checks.append(res)
            except Exception:
                continue

    if not checks:
        return {
            "checked": False,
            "country": country_name,
            "iso3": iso3,
            "reason": f"Matched indicator(s) for {country_name}, but official APIs timed out or returned no observations.",
            "checks": [],
            "overall_verdict": "DATA_UNAVAILABLE",
            "stat_credibility_score": None,
        }

    score_map = {
        "VERIFIED_STAT": 96.0,
        "DIRECTION_ALIGNED": 85.0,
        "ROUNDED_OR_MINOR_DRIFT": 74.0,
        "CHERRY_PICKED_OR_OUTDATED_YEAR": 35.0,
        "UNIT_OR_SCALE_ERROR": 28.0,
        "UNDERSTATED_STAT": 30.0,
        "EXAGGERATED_STAT": 22.0,
        "DIRECTION_REVERSED": 15.0,
        "WILDLY_OFF_STAT": 6.0,
    }
    scored = [score_map[c["verdict"]] for c in checks if c["verdict"] in score_map]
    stat_score = round(sum(scored) / len(scored), 1) if scored else None

    bad_verdicts = {"WILDLY_OFF_STAT", "EXAGGERATED_STAT", "UNDERSTATED_STAT", "DIRECTION_REVERSED", "CHERRY_PICKED_OR_OUTDATED_YEAR", "UNIT_OR_SCALE_ERROR"}
    if any(c["verdict"] == "WILDLY_OFF_STAT" for c in checks):
        overall = "FAKE_OR_WILDLY_EXAGGERATED_STAT"
    elif any(c["verdict"] in ("EXAGGERATED_STAT", "UNDERSTATED_STAT", "DIRECTION_REVERSED") for c in checks):
        overall = "EXAGGERATED_STAT"
    elif any(c["verdict"] in ("CHERRY_PICKED_OR_OUTDATED_YEAR", "UNIT_OR_SCALE_ERROR") for c in checks):
        overall = "MISLEADING_STAT"
    elif any(c["verdict"] == "VERIFIED_STAT" for c in checks) and not any(c["verdict"] in bad_verdicts for c in checks):
        overall = "VERIFIED_STAT"
    elif any(c["verdict"] == "ROUNDED_OR_MINOR_DRIFT" for c in checks):
        overall = "ROUNDED_OR_MINOR_DRIFT"
    else:
        overall = "CONTEXT_ONLY"

    return {
        "checked": True,
        "country": country_name,
        "iso3": iso3,
        "target_year": target_year,
        "overall_verdict": overall,
        "stat_credibility_score": stat_score,
        "checks": checks,
        "caveat": "Official series are periodically revised and may differ across definitions (calendar vs. fiscal year, PPP vs. nominal USD, modeled ILO vs. national surveys).",
    }
