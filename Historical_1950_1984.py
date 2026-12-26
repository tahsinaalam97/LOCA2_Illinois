#!/usr/bin/env python3
"""LOCA2 historical extension. Uses the Illinois notebook calculations from
https://github.com/tahsinaalam97/LOCA2_Illinois and St_Pierre_Adaptation.py.
Run with --list, --limit 1, or no arguments for all historical members.
CONUS inputs must already be masked to CONUS. No future data are opened.
"""

import os, calendar, argparse, traceback, tempfile, json
from datetime import date, timedelta
from contextlib import ExitStack
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
import dask
import loca2_common as common

from loca2_common import (
    aggregate_to_illinois_counties,
    annual_day_count,
    annual_sum,
    annual_temperature_bin_counts,
    bounded_degree_days,
    daily_mean_temperature,
    degree_days_above_threshold,
    monthly_sum,
    monthly_temperature_bin_counts,
    select_growing_season,
    to_fahrenheit,
)

ALIASES = {
    "tasmin": ("tasmin",),
    "tasmax": ("tasmax",),
    "hursmin": ("hursmin", "rel_humid_min"),
    "hursmax": ("hursmax", "rel_humid_max"),
}


# St_Pierre_Adaptation
def normalize_daily_time(data):
    if "time" not in data.dims or data.sizes["time"] == 0:
        raise ValueError("Empty or missing daily time axis")
    if np.issubdtype(data.time.dtype, np.datetime64):
        dates = data.time.values.astype("datetime64[D]")
    else:
        dates = [
            t.replace(hour=0, minute=0, second=0, microsecond=0)
            for t in data.time.values
        ]
    data = data.assign_coords(time=dates).sortby("time")
    if not data.indexes["time"].is_unique:
        raise ValueError(
            "Duplicate calendar dates in daily source; inspect overlapping files"
        )
    return data


# St_Pierre_Adaptation
def convert_source(data, variable):
    original_units = str(data.attrs.get("units", ""))
    units = original_units.strip().lower().replace(" ", "").replace("_", "")
    attrs = dict(data.attrs)
    if variable in ("tasmin", "tasmax"):
        if units in {"k", "kelvin", "degreek", "degreesk"}:
            result = data - 273.15
            conversion = "Kelvin to Celsius: subtract 273.15"
        elif units in {"c", "degc", "degreecelsius", "degreescelsius", "celsius", "°c"}:
            result = data
            conversion = "Already Celsius"
        else:
            raise ValueError(f"{variable}: unsupported units {original_units!r}")
        output_units = "degree_Celsius"
    else:
        if units in {"%", "percent", "percentage"}:
            result = data
            conversion = "Already percent"
        elif units in {"1", "fraction", "0-1"}:
            result = data * 100.0
            conversion = "Fraction to percent: multiply by 100"
        else:
            raise ValueError(f"{variable}: unsupported RH units {original_units!r}")
        output_units = "%"
    result.attrs = attrs
    result.attrs.update(
        units=output_units, original_units=original_units, conversion=conversion
    )
    return result.where(np.isfinite(result))


# St_Pierre_Adaptation
def open_experiment(
    stack, variable, model, member, experiment, start, end, manifest, missing
):
    folder = INPUT_ROOT / variable / experiment / model / member
    paths = daily_files(folder)
    if not paths:
        if variable.startswith("hurs"):
            missing.append(f"{variable}/{experiment}: no daily files at {folder}")
            return None
        raise FileNotFoundError(f"Missing required temperature files: {folder}")
    pieces = []
    for path in paths:
        ds = stack.enter_context(
            xr.open_dataset(path, chunks={"time": 366}, decode_timedelta=False)
        )
        name = next((n for n in ALIASES[variable] if n in ds.data_vars), None)
        if name is None:
            raise KeyError(
                f"{path.name}: expected {ALIASES[variable]}, found {list(ds.data_vars)}"
            )
        data = ds[name]
        rename = {
            n: target
            for n, target in [("latitude", "lat"), ("longitude", "lon")]
            if n in data.dims
        }
        data = data.rename(rename)
        if set(data.dims) != {"time", "lat", "lon"}:
            raise ValueError(f"{path.name}: expected time/lat/lon, found {data.dims}")
        data = data.sel(time=(data.time.dt.year >= start) & (data.time.dt.year <= end))
        if data.sizes["time"] == 0:
            continue
        data = (
            (
                common.to_daily_precip_inches(data)
                if variable == "pr"
                else convert_source(data, variable)
            )
            .rename(variable)
            .sortby("lat")
            .sortby("lon")
        )
        pieces.append(data)
        manifest.append(
            {
                "variable": variable,
                "file": str(path),
                "original_units": ds[name].attrs.get("units", ""),
                "conversion": data.attrs.get("conversion", "precipitation to inches"),
            }
        )
    if not pieces:
        if variable.startswith("hurs"):
            missing.append(f"{variable}/{experiment}: no records in {start}-{end}")
            return None
        raise ValueError(f"{variable}/{experiment}: no records in {start}-{end}")
    return normalize_daily_time(
        xr.concat(pieces, dim="time", join="exact", coords="minimal", compat="equals")
    )


# St_Pierre_Adaptation
def expected_days(year, calendar_name):
    if calendar_name == "360_day":
        return 360
    if calendar_name in ("noleap", "365_day"):
        return 365
    if calendar_name in ("all_leap", "366_day"):
        return 366
    if calendar_name == "julian":
        return 366 if year % 4 == 0 else 365
    return 366 if calendar.isleap(year) else 365


# St_Pierre_Adaptation
def match_humidity(data, template, variable, missing):
    if data is None:
        return xr.full_like(template, np.nan, dtype="float64").rename(variable)
    if data.time.dt.calendar != template.time.dt.calendar:
        raise ValueError(f"{variable}: humidity and temperature calendars differ")
    for coord in ("lat", "lon"):
        if not data[coord].equals(template[coord]):
            raise ValueError(f"{variable}: {coord} grid differs from temperature")
    missing_days = len(template.indexes["time"].difference(data.indexes["time"]))
    if missing_days:
        missing.append(f"{variable}: {missing_days} dates absent in humidity segment")
    return data.reindex(time=template.time)


# St_Pierre_Adaptation
def calculate_thi(temperature_c, rh_percent):
    return (1.8 * temperature_c + 32.0) - (0.55 - 0.0055 * rh_percent) * (
        1.8 * temperature_c - 26.0
    )


# Behrer_et_al_2021
def calculate_behrer_et_al(inputs):
    tmax_f = to_fahrenheit(inputs["tasmax"])
    result = xr.Dataset(
        {
            "tmax_days_80_85F": annual_day_count((tmax_f >= 80.0) & (tmax_f < 85.0)),
            "tmax_days_85_90F": annual_day_count((tmax_f >= 85.0) & (tmax_f < 90.0)),
            "tmax_days_ge90F": annual_day_count(tmax_f >= 90.0),
        }
    )
    result["tmax_days_80_85F"].attrs.update(
        units="days",
        frequency="annual",
        long_name="annual number of days with daily maximum temperature from 80 to less than 85 degrees Fahrenheit",
        lower_threshold_fahrenheit=80.0,
        upper_threshold_fahrenheit=85.0,
        lower_threshold_inclusive="yes",
        upper_threshold_inclusive="no",
        temperature_statistic="daily maximum temperature",
    )
    result["tmax_days_85_90F"].attrs.update(
        units="days",
        frequency="annual",
        long_name="annual number of days with daily maximum temperature from 85 to less than 90 degrees Fahrenheit",
        lower_threshold_fahrenheit=85.0,
        upper_threshold_fahrenheit=90.0,
        lower_threshold_inclusive="yes",
        upper_threshold_inclusive="no",
        temperature_statistic="daily maximum temperature",
    )
    result["tmax_days_ge90F"].attrs.update(
        units="days",
        frequency="annual",
        long_name="annual number of days with daily maximum temperature at or above 90 degrees Fahrenheit",
        lower_threshold_fahrenheit=90.0,
        lower_threshold_inclusive="yes",
        temperature_statistic="daily maximum temperature",
    )
    result.attrs.update(
        temporal_resolution="annual",
        temperature_units="degrees Fahrenheit",
        temperature_statistic="daily maximum temperature",
    )
    result = aggregate_to_illinois_counties(dataset=result, counties=counties)
    result.attrs.update(
        spatial_resolution="Illinois county",
        indicator_interpretation="county-area-weighted average annual number of days",
        weighting="grid-cell area correction only; no LandScan, population, or crop weighting",
    )
    return result


BURKE_SEASON_START = "03-01"

BURKE_SEASON_END = "08-31"


# Burke_Emerick_2016
def calculate_burke_emerick(inputs):
    """
    Calculate Burke and Emerick indicators and aggregate them
    to Illinois counties.

    Output dimensions:
        year × county
    """
    required_variables = {"tasmin", "tasmax", "pr"}
    missing_variables = required_variables - set(inputs)
    if missing_variables:
        raise KeyError(
            f"Missing required Burke and Emerick inputs: {sorted(missing_variables)}"
        )
    original_time_sizes = {
        "tasmin": inputs["tasmin"].sizes["time"],
        "tasmax": inputs["tasmax"].sizes["time"],
        "pr": inputs["pr"].sizes["time"],
    }
    tasmin_c, tasmax_c, precipitation_in = xr.align(
        inputs["tasmin"], inputs["tasmax"], inputs["pr"], join="inner", copy=False
    )
    aligned_time_size = tasmin_c.sizes["time"]
    if aligned_time_size == 0:
        raise ValueError(
            "No shared dates were found among tasmin, tasmax, and precipitation."
        )
    removed_dates = {
        variable_name: original_size - aligned_time_size
        for variable_name, original_size in original_time_sizes.items()
    }
    if any((count > 0 for count in removed_dates.values())):
        print(
            f"Time alignment retained shared dates only. Removed dates: {removed_dates}"
        )
    if not (
        tasmin_c.indexes["time"].equals(tasmax_c.indexes["time"])
        and tasmin_c.indexes["time"].equals(precipitation_in.indexes["time"])
    ):
        raise ValueError("Time coordinates remain inconsistent after inner alignment.")
    precipitation_cm = (precipitation_in * 2.54).rename("daily_precipitation_cm")
    precipitation_cm.attrs.update(
        units="cm day-1",
        long_name="daily precipitation",
        conversion="converted from inches using 1 inch = 2.54 cm",
    )
    tmin_c = select_growing_season(tasmin_c, BURKE_SEASON_START, BURKE_SEASON_END)
    tmax_c = select_growing_season(tasmax_c, BURKE_SEASON_START, BURKE_SEASON_END)
    precip_cm = select_growing_season(
        precipitation_cm, BURKE_SEASON_START, BURKE_SEASON_END
    )
    if tmin_c.sizes["time"] == 0:
        raise ValueError("No March-August dates remained after time alignment.")
    tmin_c, tmax_c, precip_cm = xr.align(
        tmin_c, tmax_c, precip_cm, join="exact", copy=False
    )
    dd_0_29 = bounded_degree_days(
        tmin_c=tmin_c, tmax_c=tmax_c, lower_c=0.0, upper_c=29.0
    )
    dd_above_29 = degree_days_above_threshold(tmin_c, tmax_c, threshold_c=29.0)
    dd_0_28 = bounded_degree_days(
        tmin_c=tmin_c, tmax_c=tmax_c, lower_c=0.0, upper_c=28.0
    )
    dd_above_28 = degree_days_above_threshold(tmin_c, tmax_c, threshold_c=28.0)
    result = xr.Dataset(
        {
            "degree_days_0_29C": annual_sum(dd_0_29),
            "degree_days_above_29C": annual_sum(dd_above_29),
            "degree_days_0_28C": annual_sum(dd_0_28),
            "degree_days_above_28C": annual_sum(dd_above_28),
            "growing_season_precipitation_cm": annual_sum(precip_cm),
        }
    )
    degree_day_metadata = {
        "degree_days_0_29C": "March-August sinusoidal degree days between 0 and 29 degrees Celsius",
        "degree_days_above_29C": "March-August sinusoidal degree days above 29 degrees Celsius",
        "degree_days_0_28C": "March-August sinusoidal degree days between 0 and 28 degrees Celsius",
        "degree_days_above_28C": "March-August sinusoidal degree days above 28 degrees Celsius",
    }
    for variable_name, long_name in degree_day_metadata.items():
        result[variable_name].attrs.update(
            units="degree_Celsius day",
            long_name=long_name,
            temporal_aggregation="sum from March 1 through August 31",
            temperature_method="sinusoidal daily temperature interpolation",
        )
    result["growing_season_precipitation_cm"].attrs.update(
        units="cm",
        long_name="March-August total precipitation",
        temporal_aggregation="sum of daily precipitation from March 1 through August 31",
    )
    result.attrs.update(
        paper="Burke & Emerick (2016)",
        temporal_resolution="annual",
        growing_season_start=BURKE_SEASON_START,
        growing_season_end=BURKE_SEASON_END,
        temperature_method="sinusoidal daily temperature interpolation",
        precipitation_input_conversion="daily precipitation converted from inches to centimeters using 1 inch = 2.54 cm",
        time_alignment="shared dates among tasmin, tasmax, and precipitation",
    )
    result = aggregate_to_illinois_counties(dataset=result, counties=counties)
    county_precipitation_cm = result["growing_season_precipitation_cm"]
    result["precipitation_up_to_42cm"] = county_precipitation_cm.clip(min=0.0, max=42.0)
    result["precipitation_exceeding_42cm"] = (county_precipitation_cm - 42.0).clip(
        min=0.0
    )
    result["precipitation_up_to_50cm"] = county_precipitation_cm.clip(min=0.0, max=50.0)
    result["precipitation_exceeding_50cm"] = (county_precipitation_cm - 50.0).clip(
        min=0.0
    )
    precipitation_metadata = {
        "precipitation_up_to_42cm": {
            "long_name": "county growing-season precipitation up to 42 centimeters",
            "calculation": "minimum(P, 42)",
            "threshold_cm": 42.0,
        },
        "precipitation_exceeding_42cm": {
            "long_name": "county growing-season precipitation exceeding 42 centimeters",
            "calculation": "maximum(P - 42, 0)",
            "threshold_cm": 42.0,
        },
        "precipitation_up_to_50cm": {
            "long_name": "county growing-season precipitation up to 50 centimeters",
            "calculation": "minimum(P, 50)",
            "threshold_cm": 50.0,
        },
        "precipitation_exceeding_50cm": {
            "long_name": "county growing-season precipitation exceeding 50 centimeters",
            "calculation": "maximum(P - 50, 0)",
            "threshold_cm": 50.0,
        },
    }
    for variable_name, metadata in precipitation_metadata.items():
        result[variable_name].attrs.update(
            units="cm",
            long_name=metadata["long_name"],
            calculation=metadata["calculation"],
            threshold_cm=metadata["threshold_cm"],
            threshold_application="applied to county-average March-August precipitation after spatial aggregation",
        )
    result.attrs.update(
        spatial_resolution="Illinois county",
        precipitation_thresholds="42 cm and 50 cm",
        precipitation_threshold_order="county-average growing-season precipitation calculated first; threshold transformations applied second",
        weighting="cosine-latitude grid-cell area correction only; no LandScan, population, or crop weighting",
    )
    return result


# Carleton_2022
def calculate_carleton(inputs):
    """
    Calculate annual Carleton et al. weather indicators at each
    LOCA2 grid cell and aggregate them to Illinois counties.

    Output dimensions:
        year × county
    """
    required_variables = {"tasmin", "tasmax", "pr"}
    missing_variables = required_variables - set(inputs)
    if missing_variables:
        raise KeyError(
            f"Missing required Carleton input variables: {sorted(missing_variables)}"
        )
    original_time_sizes = {
        "tasmin": inputs["tasmin"].sizes["time"],
        "tasmax": inputs["tasmax"].sizes["time"],
        "pr": inputs["pr"].sizes["time"],
    }
    tasmin_c, tasmax_c, precipitation_in = xr.align(
        inputs["tasmin"], inputs["tasmax"], inputs["pr"], join="inner", copy=False
    )
    aligned_time_size = tasmin_c.sizes["time"]
    if aligned_time_size == 0:
        raise ValueError(
            "No shared dates were found among tasmin, tasmax, and precipitation."
        )
    removed_dates = {
        variable_name: original_size - aligned_time_size
        for variable_name, original_size in original_time_sizes.items()
    }
    if any((count > 0 for count in removed_dates.values())):
        print(
            f"Time alignment retained shared dates only. Removed dates: {removed_dates}"
        )
    if not (
        tasmin_c.indexes["time"].equals(tasmax_c.indexes["time"])
        and tasmin_c.indexes["time"].equals(precipitation_in.indexes["time"])
    ):
        raise ValueError("Time indexes remain inconsistent after alignment.")
    tmean_c = daily_mean_temperature(tasmin_c, tasmax_c)
    tmean_c = tmean_c.astype("float64").rename("daily_mean_temperature_c")
    tmean_c.attrs.update(
        units="degree_Celsius",
        long_name="daily mean temperature",
        daily_calculation="(tasmin + tasmax) / 2",
    )
    precipitation_in = precipitation_in.rename("daily_precipitation")
    precipitation_units = (
        str(precipitation_in.attrs.get("units", "")).strip().lower().replace("−", "-")
    )
    accepted_precipitation_units = {
        "inch",
        "inches",
        "in",
        "inch/day",
        "inches/day",
        "in/day",
        "inch day-1",
        "inches day-1",
        "in day-1",
        "inch d-1",
        "inches d-1",
        "in d-1",
    }
    if precipitation_units not in accepted_precipitation_units:
        raise ValueError(
            f"Carleton precipitation must represent daily precipitation in inches. Found units: {precipitation_in.attrs.get('units')!r}"
        )
    precipitation_in.attrs.update(units="inch day-1", long_name="daily precipitation")
    variables = {
        "annual_sum_temperature": annual_sum(tmean_c),
        "annual_sum_temperature_squared": annual_sum(tmean_c**2),
        "annual_sum_temperature_cubed": annual_sum(tmean_c**3),
        "annual_sum_temperature_fourth_power": annual_sum(tmean_c**4),
        "annual_precipitation": annual_sum(precipitation_in),
        "annual_sum_precipitation_squared": annual_sum(precipitation_in**2),
    }
    result = xr.Dataset(variables)
    result["annual_sum_temperature"].attrs.update(
        units="degree_Celsius day",
        long_name="annual sum of daily mean temperature",
        formula="sum(T)",
        temperature_statistic="daily mean temperature calculated as (tasmin + tasmax) / 2",
    )
    result["annual_sum_temperature_squared"].attrs.update(
        units="degree_Celsius^2 day",
        long_name="annual sum of squared daily mean temperature",
        formula="sum(T^2)",
    )
    result["annual_sum_temperature_cubed"].attrs.update(
        units="degree_Celsius^3 day",
        long_name="annual sum of cubed daily mean temperature",
        formula="sum(T^3)",
    )
    result["annual_sum_temperature_fourth_power"].attrs.update(
        units="degree_Celsius^4 day",
        long_name="annual sum of daily mean temperature raised to the fourth power",
        formula="sum(T^4)",
    )
    result["annual_precipitation"].attrs.update(
        units="inch",
        long_name="annual total precipitation",
        formula="sum(P)",
        temporal_aggregation="sum of daily precipitation",
    )
    result["annual_sum_precipitation_squared"].attrs.update(
        units="inch^2",
        long_name="annual sum of squared daily precipitation",
        formula="sum(P^2)",
        calculation_note="daily precipitation is squared before annual summation; this is not the square of annual precipitation",
    )
    result.attrs.update(
        paper="Carleton et al. (2022)",
        temporal_resolution="annual",
        temperature_units="degrees Celsius",
        precipitation_units="inches",
        temperature_statistic="daily mean calculated as (tasmin + tasmax) / 2",
        indicators="annual sums of T, T^2, T^3, T^4, P, and P^2",
        time_alignment="shared dates among tasmin, tasmax, and precipitation",
    )
    result = aggregate_to_illinois_counties(dataset=result, counties=counties)
    result.attrs.update(
        spatial_resolution="Illinois county",
        weighting="grid-cell area correction only; no LandScan, population, or crop weighting",
    )
    return result


# Deschenes_Greenstone_2011
def calculate_deschenes_greenstone(inputs):
    tmean_c = daily_mean_temperature(inputs["tasmin"], inputs["tasmax"])
    tmean_f = to_fahrenheit(tmean_c)
    edges_f = [-np.inf, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, np.inf]
    labels = [
        "tmean_days_lt10F",
        "tmean_days_10_20F",
        "tmean_days_20_30F",
        "tmean_days_30_40F",
        "tmean_days_40_50F",
        "tmean_days_50_60F",
        "tmean_days_60_70F",
        "tmean_days_70_80F",
        "tmean_days_80_90F",
        "tmean_days_ge90F",
    ]
    variables = annual_temperature_bin_counts(
        temperature=tmean_f, edges=edges_f, labels=labels
    )
    variables["annual_precipitation"] = annual_sum(inputs["pr"]).rename(
        "annual_precipitation"
    )
    result = xr.Dataset(variables)
    for variable in labels:
        result[variable].attrs.update(
            units="days",
            frequency="annual",
            temperature_statistic="daily mean temperature calculated as (tasmin + tasmax) / 2",
        )
    result["annual_precipitation"].attrs.update(
        units="inch",
        long_name="annual total precipitation",
        temporal_aggregation="sum of daily precipitation",
    )
    result.attrs.update(
        reference_temperature_bin="50 to less than 60 degrees Fahrenheit"
    )
    result = aggregate_to_illinois_counties(dataset=result, counties=counties)
    annual_precipitation = result["annual_precipitation"]
    precip_conditions = {
        "precip_category_lt10in": annual_precipitation < 10.0,
        "precip_category_10_15in": (annual_precipitation >= 10.0)
        & (annual_precipitation < 15.0),
        "precip_category_15_20in": (annual_precipitation >= 15.0)
        & (annual_precipitation < 20.0),
        "precip_category_20_25in": (annual_precipitation >= 20.0)
        & (annual_precipitation < 25.0),
        "precip_category_25_30in": (annual_precipitation >= 25.0)
        & (annual_precipitation < 30.0),
        "precip_category_30_35in": (annual_precipitation >= 30.0)
        & (annual_precipitation < 35.0),
        "precip_category_35_40in": (annual_precipitation >= 35.0)
        & (annual_precipitation < 40.0),
        "precip_category_40_45in": (annual_precipitation >= 40.0)
        & (annual_precipitation < 45.0),
        "precip_category_45_50in": (annual_precipitation >= 45.0)
        & (annual_precipitation < 50.0),
        "precip_category_50_55in": (annual_precipitation >= 50.0)
        & (annual_precipitation < 55.0),
        "precip_category_55_60in": (annual_precipitation >= 55.0)
        & (annual_precipitation <= 60.0),
        "precip_category_gt60in": annual_precipitation > 60.0,
    }
    for variable_name, condition in precip_conditions.items():
        category = xr.where(
            annual_precipitation.notnull(), condition.astype("int8"), np.nan
        )
        category.attrs.update(
            units="1",
            frequency="annual",
            coding="1 if county-average annual precipitation is within this category; otherwise 0",
            precipitation_statistic="county-average annual total precipitation",
        )
        result[variable_name] = category
    result.attrs.update(
        spatial_resolution="Illinois county",
        precipitation_category_assignment="categories assigned after county aggregation using county-average annual precipitation",
    )
    return result


HULTGREN_SEASON_START = "03-01"

HULTGREN_SEASON_END = "08-31"


# Hultgren_2025
def calculate_hultgren(inputs):
    """
    Calculate Hultgren et al. indicators and aggregate them
    to Illinois counties.

    Output dimensions:
        year × county
    """
    required_variables = {"tasmin", "tasmax", "pr"}
    missing_variables = required_variables - set(inputs)
    if missing_variables:
        raise KeyError(
            f"Missing required Hultgren input variables: {sorted(missing_variables)}"
        )
    original_time_sizes = {
        "tasmin": inputs["tasmin"].sizes["time"],
        "tasmax": inputs["tasmax"].sizes["time"],
        "pr": inputs["pr"].sizes["time"],
    }
    tasmin_c, tasmax_c, precipitation_in = xr.align(
        inputs["tasmin"], inputs["tasmax"], inputs["pr"], join="inner", copy=False
    )
    aligned_time_size = tasmin_c.sizes["time"]
    if aligned_time_size == 0:
        raise ValueError(
            "No shared dates were found among tasmin, tasmax, and precipitation."
        )
    removed_dates = {
        variable_name: original_size - aligned_time_size
        for variable_name, original_size in original_time_sizes.items()
    }
    if any((count > 0 for count in removed_dates.values())):
        print(
            f"Time alignment retained shared dates only. Removed dates: {removed_dates}"
        )
    tmin_c = select_growing_season(tasmin_c, HULTGREN_SEASON_START, HULTGREN_SEASON_END)
    tmax_c = select_growing_season(tasmax_c, HULTGREN_SEASON_START, HULTGREN_SEASON_END)
    precip_inches = select_growing_season(
        precipitation_in, HULTGREN_SEASON_START, HULTGREN_SEASON_END
    )
    if tmin_c.sizes["time"] == 0:
        raise ValueError("No March-August dates remained after alignment.")
    tmin_c, tmax_c, precip_inches = xr.align(
        tmin_c, tmax_c, precip_inches, join="exact", copy=False
    )
    daily_gdd_8_31 = bounded_degree_days(
        tmin_c=tmin_c, tmax_c=tmax_c, lower_c=8.0, upper_c=31.0
    )
    daily_kdd_31 = degree_days_above_threshold(tmin_c, tmax_c, threshold_c=31.0)
    month = precip_inches.time.dt.month
    corn_phase_1 = precip_inches.where(month == 3, drop=True)
    corn_phase_2 = precip_inches.where(month.isin([4, 5, 6]), drop=True)
    corn_phase_3 = precip_inches.where(month.isin([7, 8]), drop=True)
    soybean_phase_1 = precip_inches.where(month == 3, drop=True)
    soybean_phase_2 = precip_inches.where(month == 4, drop=True)
    soybean_phase_3 = precip_inches.where(month.isin([5, 6]), drop=True)
    soybean_phase_4 = precip_inches.where(month.isin([7, 8]), drop=True)
    variables = {
        "gdd_8_31C": annual_sum(daily_gdd_8_31),
        "kdd_ge31C": annual_sum(daily_kdd_31),
        "growing_season_precipitation": annual_sum(precip_inches),
        "corn_precip_phase1": annual_sum(corn_phase_1),
        "corn_precip_phase2": annual_sum(corn_phase_2),
        "corn_precip_phase3": annual_sum(corn_phase_3),
        "soybean_precip_phase1": annual_sum(soybean_phase_1),
        "soybean_precip_phase2": annual_sum(soybean_phase_2),
        "soybean_precip_phase3": annual_sum(soybean_phase_3),
        "soybean_precip_phase4": annual_sum(soybean_phase_4),
    }
    result = xr.Dataset(variables)
    result["gdd_8_31C"].attrs.update(
        units="degree_Celsius day",
        long_name="March-August sinusoidal degree days between 8 and 31 degrees Celsius",
        temporal_aggregation="annual sum from March 1 through August 31",
        lower_threshold_celsius=8.0,
        upper_threshold_celsius=31.0,
    )
    result["kdd_ge31C"].attrs.update(
        units="degree_Celsius day",
        long_name="March-August sinusoidal degree days above 31 degrees Celsius",
        temporal_aggregation="annual sum from March 1 through August 31",
        threshold_celsius=31.0,
    )
    result["growing_season_precipitation"].attrs.update(
        units="inch",
        long_name="March-August total precipitation",
        temporal_aggregation="sum of daily precipitation from March 1 through August 31",
    )
    precipitation_phase_names = [
        "corn_precip_phase1",
        "corn_precip_phase2",
        "corn_precip_phase3",
        "soybean_precip_phase1",
        "soybean_precip_phase2",
        "soybean_precip_phase3",
        "soybean_precip_phase4",
    ]
    phase_descriptions = {
        "corn_precip_phase1": "March total precipitation",
        "corn_precip_phase2": "April-June total precipitation",
        "corn_precip_phase3": "July-August total precipitation",
        "soybean_precip_phase1": "March total precipitation",
        "soybean_precip_phase2": "April total precipitation",
        "soybean_precip_phase3": "May-June total precipitation",
        "soybean_precip_phase4": "July-August total precipitation",
    }
    for variable_name in precipitation_phase_names:
        result[variable_name].attrs.update(
            units="inch",
            long_name=phase_descriptions[variable_name],
            temporal_aggregation="sum of daily precipitation",
        )
    result.attrs.update(
        paper="Hultgren et al. (2025)",
        temporal_resolution="annual",
        growing_season_start=HULTGREN_SEASON_START,
        growing_season_end=HULTGREN_SEASON_END,
        gdd_lower_threshold_celsius=8.0,
        gdd_upper_threshold_celsius=31.0,
        kdd_threshold_celsius=31.0,
        temperature_method="sinusoidal daily temperature interpolation",
        time_alignment="shared dates among tasmin, tasmax, and precipitation",
        crop_temperature_note="Corn and soybean use the same March-August GDD and KDD indicators.",
    )
    result = aggregate_to_illinois_counties(dataset=result, counties=counties)
    for variable_name in precipitation_phase_names:
        squared_name = f"{variable_name}_squared"
        result[squared_name] = result[variable_name] ** 2
        result[squared_name].attrs.update(
            units="inch^2",
            long_name=f"square of county-level {phase_descriptions[variable_name].lower()}",
            formula=f"{variable_name}^2",
            calculation_order="phase precipitation aggregated to the county first and squared second",
        )
    result.attrs.update(
        spatial_resolution="Illinois county",
        weighting="cosine-latitude grid-cell area correction only; no crop, population, or LandScan weighting",
        squared_precipitation_calculation="county phase precipitation is calculated first and squared second",
    )
    return result


# Manderson_Considine_2025
def humidity_on_temperature_dates(data, template):
    units = str(data.attrs.get("units", "")).strip().lower()
    if units not in {"%", "percent", "percentage"}:
        raise ValueError(f"{data.name}: expected percent units, found {units!r}")
    # Ignore clock-hour differences, but preserve the source calendar dates.
    dates = data.time.dt.strftime("%Y-%m-%d").values
    if len(np.unique(dates)) != len(dates):
        raise ValueError(f"{data.name}: duplicate humidity calendar dates")
    for dim in ("lat", "lon"):
        np.testing.assert_array_equal(data[dim].values, template[dim].values)
    wanted = template.time.dt.strftime("%Y-%m-%d").values
    aligned = data.assign_coords(time=dates).reindex(time=wanted)
    return aligned.assign_coords(time=template.time)


# Manderson_Considine_2025
def calculate_manderson_considine(inputs):
    """
    Calculate monthly Manderson and Considine indicators and
    aggregate the results to Illinois counties.
    """
    tmin, tmax = xr.align(inputs["tasmin"], inputs["tasmax"], join="exact")
    tmean_c = daily_mean_temperature(tmin, tmax)
    tmean_f = to_fahrenheit(tmean_c)
    edges_f = [-np.inf, 15.0, 25.0, 35.0, 45.0, 55.0, 65.0, 75.0, 85.0, np.inf]
    labels = [
        "tmean_days_lt15F",
        "tmean_days_15_25F",
        "tmean_days_25_35F",
        "tmean_days_35_45F",
        "tmean_days_45_55F",
        "tmean_days_55_65F",
        "tmean_days_65_75F",
        "tmean_days_75_85F",
        "tmean_days_ge85F",
    ]
    variables = monthly_temperature_bin_counts(
        temperature=tmean_f, edges=edges_f, labels=labels
    )
    variables["monthly_precipitation"] = monthly_sum(inputs["pr"])
    # Start with an all-NaN field on the temperature grid and monthly calendar.
    rh_monthly = xr.full_like(variables[labels[0]], np.nan, dtype="float64")
    humidity_status = inputs.get("_humidity_status", "not available")
    if "hursmin" in inputs and "hursmax" in inputs:
        try:
            rh_min = humidity_on_temperature_dates(inputs["hursmin"], tmean_c)
            rh_max = humidity_on_temperature_dates(inputs["hursmax"], tmean_c)
            valid = (
                np.isfinite(rh_min)
                & np.isfinite(rh_max)
                & (rh_min >= 0)
                & (rh_max <= 100)
                & (rh_min <= rh_max)
            )
            daily_rh = (0.5 * (rh_min + rh_max)).where(valid)
            # Explicit skipna=False: missing humidity days invalidate that month.
            rh_parts = []
            for month in range(1, 13):
                selected = daily_rh.where(daily_rh.time.dt.month == month, drop=True)
                rh_parts.append(
                    selected.groupby("time.year")
                    .mean("time", skipna=False)
                    .expand_dims(month=[month])
                )
            rh_monthly = xr.concat(rh_parts, dim="month", join="exact").load()
            humidity_status = (
                "available; missing or invalid daily values propagate to monthly NaN"
            )
        except Exception as exc:
            humidity_status = f"humidity unavailable: {type(exc).__name__}: {exc}"
            print(humidity_status)
    variables["monthly_mean_relative_humidity"] = rh_monthly
    result = xr.Dataset(variables)
    for variable in labels:
        result[variable].attrs.update(
            units="days",
            frequency="monthly",
            temperature_statistic="daily mean temperature calculated as (tasmin + tasmax) / 2",
        )
    result["monthly_precipitation"].attrs.update(
        units="inch",
        long_name="monthly total precipitation",
        temporal_aggregation="sum of daily precipitation",
    )
    result["monthly_mean_relative_humidity"].attrs.update(
        units="percent",
        long_name="monthly mean relative humidity",
        daily_calculation="(rel_humid_min + rel_humid_max) / 2",
        temporal_aggregation="mean of daily mean relative humidity",
    )
    result.attrs.update(
        reference_temperature_bin="55 to less than 65 degrees Fahrenheit",
        relative_humidity_file_directories="hursmin and hursmax",
        relative_humidity_internal_variables="rel_humid_min and rel_humid_max",
        relative_humidity_statistic="monthly mean of daily average relative humidity",
    )
    result = aggregate_to_illinois_counties(dataset=result, counties=counties)
    result.attrs["humidity_status"] = humidity_status
    result.attrs["humidity_missing_policy"] = (
        "NaN; no imputation; temperature and precipitation retained"
    )
    return result


BIN_SPECS = (
    [("tmax_days_lt0F", -np.inf, 0.0)]
    + [
        (f"tmax_days_{lo}_{lo + 10}F", float(lo), float(lo + 10))
        for lo in range(0, 90, 10)
    ]
    + [("tmax_days_90_95F", 90.0, 95.0), ("tmax_days_ge95F", 95.0, np.inf)]
)

PRECIP_NAME = "annual_mean_daily_precipitation_tenths_inch"

REQUESTED_VARIABLES = [name for name, _, _ in BIN_SPECS] + [PRECIP_NAME]


# Park_2016
def select_complete_years(data, years):
    data = data.where(
        data.time.dt.year.isin(years),
        drop=True,
    ).sortby("time")

    dates = np.asarray(data.time.dt.strftime("%Y-%m-%d").values)

    unique_dates, first_indices, counts = np.unique(
        dates,
        return_index=True,
        return_counts=True,
    )

    duplicate_dates = unique_dates[counts > 1]

    if duplicate_dates.size:
        print(
            f"{data.name}: checking "
            f"{duplicate_dates.size} duplicated calendar dates."
        )

        for duplicate_day in duplicate_dates:
            positions = np.flatnonzero(dates == duplicate_day)

            reference = data.isel(
                time=int(positions[0]),
                drop=True,
            )

            for position in positions[1:]:
                candidate = data.isel(
                    time=int(position),
                    drop=True,
                )

                # Require exact agreement, treating paired NaNs as equal.
                matches = (
                    (reference == candidate) | (reference.isnull() & candidate.isnull())
                ).all()

                if not bool(matches.compute().item()):
                    raise ValueError(
                        f"{data.name}: conflicting records for {duplicate_day}. "
                        "Inspect the source files before choosing a record."
                    )

        removed = len(dates) - len(unique_dates)

        data = data.isel(time=np.sort(first_indices))

        print(
            f"{data.name}: removed {removed} matching duplicate "
            "records; retained one record per calendar date."
        )

    calendar_name = data.time.dt.calendar
    observed_years = data.time.dt.year.values

    for year in years:
        year = int(year)

        if calendar_name == "360_day":
            expected = 360
        elif calendar_name in ("noleap", "365_day"):
            expected = 365
        elif calendar_name in ("all_leap", "366_day"):
            expected = 366
        elif calendar_name == "julian":
            expected = 366 if year % 4 == 0 else 365
        else:
            expected = 366 if calendar.isleap(year) else 365

        count = int(np.count_nonzero(observed_years == year))

        if count != expected:
            raise ValueError(
                f"{data.name}: year {year} has "
                f"{count}/{expected} unique daily records."
            )

    return data


# Park_2016
def calculate_park_additions(inputs, years, missing):
    variables = {}
    temperature_names = {name for name, _, _ in BIN_SPECS}
    if temperature_names.intersection(missing):
        tmax = to_fahrenheit(select_complete_years(inputs["tasmax"], years))
        # A missing daily temperature invalidates the grid-cell annual count.
        valid = np.isfinite(tmax).groupby("time.year").all("time")
        for name, lower, upper in BIN_SPECS:
            if name not in missing:
                continue
            count = ((tmax >= lower) & (tmax < upper)).groupby("time.year").sum("time")
            variables[name] = count.where(valid)
            variables[name].attrs.update(
                units="days",
                frequency="annual",
                temperature_statistic="daily maximum temperature",
                long_name=f"annual days with {lower:g} <= Tmax < {upper:g} degrees Fahrenheit",
                spatial_interpretation="county-area-weighted average of grid-cell day counts",
            )
            if np.isfinite(lower):
                variables[name].attrs["lower_threshold_fahrenheit"] = lower
            if np.isfinite(upper):
                variables[name].attrs["upper_threshold_fahrenheit"] = upper

    if PRECIP_NAME in missing:
        pr = select_complete_years(inputs["pr"], years)
        units = str(pr.attrs.get("units", "")).strip().lower().replace("−", "-")
        accepted = {
            "inch",
            "inches",
            "in",
            "inch/day",
            "inches/day",
            "in/day",
            "inch day-1",
            "inches day-1",
            "in day-1",
            "inch d-1",
            "inches d-1",
            "in d-1",
        }
        if units not in accepted:
            raise ValueError(f"Expected daily precipitation in inches; found {units!r}")
        variables[PRECIP_NAME] = (
            pr.where(np.isfinite(pr)).groupby("time.year").mean("time", skipna=False)
            * 10.0
        )
        variables[PRECIP_NAME].attrs.update(
            units="0.1 inch day-1",
            frequency="annual",
            long_name="annual mean daily precipitation in tenths of an inch per day",
            calculation="10 * mean(daily precipitation in inches) over each calendar year",
        )
    # All inputs passed the exact grid check. Compute the county mask once for all bins.
    return aggregate_to_illinois_counties(xr.Dataset(variables), counties=counties)


# Park_et_al_2020_Test_Year
def daily_files(folder):
    excluded = ("monthly", "yearly", "annual", "seasonal", "county_avg")
    return [
        p
        for p in sorted(folder.glob("*.nc"))
        if not any(tag in p.name.lower() for tag in excluded)
    ]


# Park_et_al_2020_Test_Year
def nth_weekday(year, month, weekday, occurrence):
    first = date(year, month, 1)
    return first + timedelta(
        days=(weekday - first.weekday()) % 7 + 7 * (occurrence - 1)
    )


# Park_et_al_2020_Test_Year
def observed(day):
    if day.weekday() == 5:
        return day - timedelta(days=1)
    if day.weekday() == 6:
        return day + timedelta(days=1)
    return day


# Park_et_al_2020_Test_Year
def holiday_dates(year):
    last_may = date(year, 5, 31)
    return {
        observed(date(year, 1, 1)): "New Year's Day",
        nth_weekday(year, 1, 0, 3): "MLK Day",
        nth_weekday(year, 2, 0, 3): "Presidents' Day",
        last_may - timedelta(days=last_may.weekday()): "Memorial Day",
        nth_weekday(year, 9, 0, 1): "Labor Day",
        nth_weekday(year, 10, 0, 2): "Columbus Day",
        observed(date(year, 11, 11)): "Veterans Day",
        nth_weekday(year, 11, 3, 4): "Thanksgiving",
        observed(date(year, 12, 25)): "Christmas",
    }


# Park_et_al_2020_Test_Year
def date_audit(year):
    start, end = date(year - 1, 10, 22), date(year, 10, 14)
    # Adjacent holiday years capture New Year's Day observed December 31.
    holidays = {}
    for holiday_year in range(year - 2, year + 2):
        holidays.update(holiday_dates(holiday_year))
    rows = []
    for offset in range((end - start).days + 1):
        day = start + timedelta(days=offset)
        school_season = (
            day.month >= 9 or day.month <= 5 or (day.month == 6 and day.day <= 15)
        )
        weekend = day.weekday() >= 5
        holiday = holidays.get(day, "")
        rows.append(
            {
                "test_year": year,
                "date": day.isoformat(),
                "weekday": day.strftime("%A"),
                "school_season": school_season,
                "weekend": weekend,
                "holiday": holiday,
                "included": school_season and not weekend and not holiday,
            }
        )
    return pd.DataFrame(rows)


# Park_et_al_2020_Test_Year
def expected_dates(year, calendar_name):
    if calendar_name not in {"standard", "gregorian", "proleptic_gregorian"}:
        raise ValueError(
            f"Weekday/holiday filter requires Gregorian dates; found {calendar_name}"
        )
    audit = date_audit(year)
    return audit.loc[audit["included"], "date"].tolist()


# Park_et_al_2020_Test_Year
def create_table(model, member, scenario, tasmax, year):
    tables = []
    FIRST_YEAR = LAST_YEAR = year
    calendar_name = tasmax.time.dt.calendar
    for year in range(FIRST_YEAR, LAST_YEAR + 1):
        expected = expected_dates(year, calendar_name)
        dates = tasmax.time.dt.strftime("%Y-%m-%d")
        block = tasmax.sel(time=dates.isin(expected))
        actual = block.time.dt.strftime("%Y-%m-%d").values.tolist()
        if actual != expected:
            missing = sorted(set(expected) - set(actual))
            raise ValueError(
                f"Test year {year}: incomplete dates; missing {len(missing)}, examples {missing[:5]}"
            )
        block = block.load()
        if bool(((block < -100) | (block > 70) | np.isinf(block)).any().item()):
            raise ValueError(
                f"Test year {year}: invalid Celsius temperature range or infinity"
            )
        grid = xr.Dataset(
            {
                "tasmax_c": block,
                "valid_area_fraction": np.isfinite(block).astype("float64"),
            }
        )
        daily = common.aggregate_to_illinois_counties(
            dataset=grid, counties=counties
        ).load()
        if daily.sizes.get("county") != 102:
            raise ValueError("County aggregation did not return 102 counties")
        annual = xr.Dataset(
            {
                "test_year_mean_tasmax_c": daily.tasmax_c.mean("time", skipna=False),
                "valid_days": np.isfinite(daily.tasmax_c).sum("time"),
                "mean_valid_area_fraction": daily.valid_area_fraction.mean(
                    "time", skipna=False
                ),
                "min_valid_area_fraction": daily.valid_area_fraction.min(
                    "time", skipna=False
                ),
            }
        )
        if "county_id" not in annual.coords or "county_name" not in annual.coords:
            raise ValueError(
                "Shared aggregator must preserve county_id and county_name"
            )
        table = annual.to_dataframe().reset_index()
        table["county_id"] = table["county_id"].astype(str).str.zfill(5)
        table["test_year"] = year
        table["expected_days"] = len(expected)
        table["calendar"] = calendar_name
        table["model"], table["member"], table["scenario"] = model, member, scenario
        tables.append(table)
        if year == FIRST_YEAR or year % 10 == 0:
            print(f"{model}/{member}/{scenario}: test year {year}", flush=True)
    table = pd.concat(tables, ignore_index=True)
    columns = [
        "model",
        "member",
        "scenario",
        "county_id",
        "county_name",
        "test_year",
        "test_year_mean_tasmax_c",
        "expected_days",
        "valid_days",
        "mean_valid_area_fraction",
        "min_valid_area_fraction",
        "calendar",
    ]
    table = (
        table[columns].sort_values(["test_year", "county_id"]).reset_index(drop=True)
    )
    if len(table) != 102 * (LAST_YEAR - FIRST_YEAR + 1):
        raise ValueError("Unexpected output row count")
    if table.duplicated(["test_year", "county_id"]).any():
        raise ValueError("Duplicate county-test-year rows")
    if not np.isfinite(table.test_year_mean_tasmax_c).any():
        raise ValueError("All test-year temperatures are missing; output not written")
    return table


PAPERS = {
    "behrer": (
        "Behrer, Park, Wagner, Golja & Keith (2021)",
        ("tasmax",),
        calculate_behrer_et_al,
    ),
    "burke": (
        "Burke & Emerick (2016)",
        ("tasmin", "tasmax", "pr"),
        calculate_burke_emerick,
    ),
    "carleton": (
        "Carleton et al. (2022)",
        ("tasmin", "tasmax", "pr"),
        calculate_carleton,
    ),
    "deschenes": (
        "Deschênes & Greenstone (2011)",
        ("tasmin", "tasmax", "pr"),
        calculate_deschenes_greenstone,
    ),
    "hultgren": (
        "Hultgren et al. (2025)",
        ("tasmin", "tasmax", "pr"),
        calculate_hultgren,
    ),
    "manderson": (
        "Manderson & Considine (2025)",
        ("tasmin", "tasmax", "pr"),
        calculate_manderson_considine,
    ),
    "park": ("Park (2016)", ("tasmax", "pr"), calculate_park_additions),
}

ALIASES["pr"] = ("pr", "precip", "precipitation")
BIN_SPECS.append(("tmax_days_ge90F", 90.0, np.inf))
REQUESTED_VARIABLES.append("tmax_days_ge90F")
YEARS = list(range(1950, 1985))
TAG = "historical_1950_1984"
NAMES = {k: v[0] for k, v in PAPERS.items()}
NAMES.update(
    park2020="Park et al. (2020)",
    thi="St Pierre (2003)",
    adaptation="St Pierre (2003)/Adaptation",
    wobus="Wobus et al. (2021)",
)
NEED = {k: set(v[1]) for k, v in PAPERS.items()}
NEED.update(
    park2020={"tasmax"}, thi={"tasmin", "tasmax"}, adaptation={"tasmin", "tasmax"}
)


def livestock(x):
    low, high = x["tasmin"], x["tasmax"]
    a, b = x["hursmin"], x["hursmax"]
    if bool((low > high).any()) or any(
        bool(((t < -100) | (t > 70)).any()) for t in (low, high)
    ):
        raise ValueError("Invalid temperature extremes")
    if any(bool(((r < 0) | (r > 100)).any()) for r in (a, b)):
        raise ValueError("Humidity outside 0–100 percent")
    grid = xr.Dataset(
        {
            "THI_max": calculate_thi(high, a.where(~(a > b))),
            "THI_min": calculate_thi(low, b.where(~(a > b))),
        }
    )
    for name in ("THI_max", "THI_min"):
        grid[name].attrs = {"units": "1", "display_units": "THI points"}
        grid[name + "_valid_area_fraction"] = np.isfinite(grid[name]).astype(float)
        grid[name + "_valid_area_fraction"].attrs = {"units": "1"}
    for v, p in [
        ("tasmax", "THI_max"),
        ("hursmin", "THI_max"),
        ("tasmin", "THI_min"),
        ("hursmax", "THI_min"),
    ]:
        grid[v] = x[v].where(np.isfinite(grid[p]))
        grid[v].attrs = {
            "units": "%" if v.startswith("hurs") else "degree_Celsius",
            "validity_mask": p,
        }
    ds = (
        aggregate_to_illinois_counties(grid, counties=counties)
        .transpose("time", "county")
        .load()
    )
    return {
        "thi": ds[[v for v in ds if v.startswith("THI")]],
        "adaptation": ds[["tasmax", "tasmin", "hursmin", "hursmax"]],
    }


def pack(k, parts):
    if k == "park2020":
        table = pd.concat(parts, ignore_index=True)
        if table.duplicated(["test_year", "county_id"]).any():
            raise ValueError("Duplicate test years")
        return table
    daily = k in ("thi", "adaptation")
    ds = xr.concat(
        parts, dim="time" if daily else "year", join="exact", combine_attrs="override"
    )
    if ds.sizes.get("county") != 102 or len(set(ds.county_id.values)) != 102:
        raise ValueError("County coverage")
    if daily:
        ds["calendar_year"] = ds.time.dt.year.astype("int16")
        ds["period_membership"] = (
            ("period", "time"),
            np.ones((1, ds.sizes["time"]), dtype="int8"),
        )
        ds = ds.assign_coords(period=[TAG])
        if not ds.indexes["time"].is_unique or set(ds.calendar_year.values) != set(
            YEARS
        ):
            raise ValueError("Daily coverage")
        for v in (["THI_max", "THI_min"] if k == "thi" else list(parts[0].data_vars)):
            missing = int(ds[v].isnull().sum())
            if missing:
                print("MISSING county-days", k, v, missing)
            ds[v].attrs["missing_county_days"] = missing
            if missing == ds[v].size:
                raise ValueError(f"{v} entirely missing")
    else:
        np.testing.assert_array_equal(ds.year.values, YEARS)
        ds = (
            ds.rename(year="year_index")
            .assign_coords(year_index=np.arange(1, 36))
            .expand_dims(period=[TAG])
        )
        ds["calendar_year"] = (
            ("period", "year_index"),
            np.array([YEARS], dtype="int16"),
        )
        if k == "manderson":
            ds.attrs["humidity_status"] = (
                "Missing or invalid humidity propagates to monthly NaN"
            )
            ds.attrs["missing_humidity_count"] = int(
                ds.monthly_mean_relative_humidity.isnull().sum()
            )
    return ds


def publish(path, k, data, m, r):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, suffix=".part", delete=False
    ) as f:
        tmp = Path(f.name)
    try:
        if k == "park2020":
            data.to_csv(tmp, index=False)
            if len(pd.read_csv(tmp)) != len(data):
                raise ValueError("CSV readback failed")
        else:
            data.attrs.update(
                paper=NAMES[k],
                model=m,
                member=r,
                scenario="historical",
                periods="1950-1984",
            )
            for v in data.variables:
                data[v].encoding = {}
            data.to_netcdf(
                tmp,
                engine="netcdf4",
                encoding={v: dict(zlib=True, complevel=4) for v in data.data_vars},
            )
            with xr.open_dataset(tmp, engine="netcdf4", decode_timedelta=False) as test:
                if dict(test.sizes) != dict(data.sizes):
                    raise ValueError("Readback dimensions")
                for v in data.variables:
                    np.testing.assert_array_equal(
                        test[v].values, data[v].values, err_msg=v
                    )
        os.replace(tmp, path)
        print("WROTE", path, flush=True)
    finally:
        if tmp.exists():
            tmp.unlink()


def illinois(m, r, paths):
    remaining = set(paths)
    parts = {k: [] for k in paths}
    warnings = []
    failed = []
    with ExitStack() as stack:
        raw = {}
        needed = set.union(*(NEED[k] for k in remaining))
        if remaining & {"thi", "adaptation", "manderson"}:
            needed.update(["hursmin", "hursmax"])
        for v in sorted(needed):
            try:
                raw[v] = open_experiment(
                    stack,
                    v,
                    m,
                    r,
                    "historical",
                    1949 if v == "tasmax" and "park2020" in paths else 1950,
                    1984,
                    [],
                    warnings,
                )
            except Exception as exc:
                print("SOURCE ERROR", m, r, v, exc)
                if v.startswith("hurs"):
                    failed.append(v)
        previous = None
        if "park2020" in remaining and "tasmax" in raw:
            t = raw["tasmax"]
            previous = t.sel(time=t.time.dt.year == 1949).load()
        for y in YEARS:
            if not remaining:
                break
            print("PROCESSING", m, r, y, flush=True)
            x = {}
            for v, t in raw.items():
                if t is None:
                    continue
                try:
                    block = t.sel(time=t.time.dt.year == y).load()
                    if not v.startswith("hurs") and block.sizes[
                        "time"
                    ] != expected_days(y, t.time.dt.calendar):
                        raise ValueError("Incomplete daily coverage")
                    x[v] = block
                except Exception as exc:
                    print("INPUT ERROR", y, v, exc)
            daily = None
            for k in sorted(remaining):
                try:
                    sub = {v: x[v] for v in NEED[k]}
                    xr.align(*sub.values(), join="exact", copy=False)
                    if k in ("manderson", "thi", "adaptation"):
                        for v in ["hursmin", "hursmax"]:
                            sub[v] = match_humidity(
                                x.get(v), sub["tasmin"], v, warnings
                            )
                    if k == "park2020":
                        t = xr.concat([previous, x["tasmax"]], dim="time", join="exact")
                        if y == 1950 and not set(
                            expected_dates(y, t.time.dt.calendar)
                        ).issubset(set(t.time.dt.strftime("%Y-%m-%d").values)):
                            warnings.append(
                                "Park 2020 test year 1950 omitted: missing required 1949 school days"
                            )
                            print(warnings[-1])
                            continue
                        part = create_table(m, r, "historical", t, y)
                    elif k in ("thi", "adaptation"):
                        if daily is None:
                            daily = livestock(sub)
                        part = daily[k]
                    else:
                        fn = PAPERS[k][2]
                        part = (
                            fn(sub, [y], REQUESTED_VARIABLES)
                            if k == "park"
                            else fn(sub)
                        ).load()
                        if (
                            k == "manderson"
                            and "humidity unavailable:"
                            in part.attrs.get("humidity_status", "")
                        ):
                            raise ValueError(part.attrs["humidity_status"])
                    parts[k].append(part)
                except Exception:
                    print("FAILED", k, m, r, y, flush=True)
                    traceback.print_exc()
                    remaining.remove(k)
                    failed.append(k)
            previous = x.get("tasmax")
    for msg in sorted(set(warnings)):
        print("WARNING", msg)
    for k in sorted(remaining):
        try:
            out = pack(k, parts[k])
            if k in ("thi", "adaptation", "manderson"):
                out.attrs["input_notes"] = json.dumps(sorted(set(warnings)))
            publish(paths[k], k, out, m, r)
        except Exception:
            traceback.print_exc()
            failed.append(k)
    return failed


INPUT_ROOT = Path("/data/keeling/a/tahsina2/b/Climate_Impact/Data/LOCA2_Illinois")
counties = None


def wobus(root, m, r):
    """Use pre-masked monthly CONUS means only. Prefer the existing matched baseline."""
    base = "baseline_1986_2005_temperature"
    absolute = "conus_annual_mean_temperature"
    ref = []
    for file in (INPUT_ROOT / NAMES["wobus"]).glob(f"*{m}_{r}_*.nc"):
        with xr.open_dataset(file, decode_timedelta=False) as d:
            if d.attrs.get("model", m) != m or d.attrs.get("member", r) != r:
                continue
            if base in d:
                ref.append(float(d[base].values.item()))
    if ref and (
        not np.allclose(ref, ref[0], rtol=0, atol=1e-5) or not np.isfinite(ref[0])
    ):
        raise ValueError("Inconsistent Wobus baselines")
    wanted = YEARS + ([] if ref else list(range(1986, 2006)))
    with ExitStack() as stack:
        series = []
        for v in ("tasmin", "tasmax"):
            folder = root / v / "historical" / m / r
            files = [
                f
                for f in sorted(folder.glob("*.nc"))
                if not any(
                    tag in f.name.lower() for tag in ("annual", "yearly", "county_avg")
                )
            ]
            monthly = [f for f in files if "monthly" in f.name.lower()]
            chunks = []
            for f in monthly or files:
                ds = stack.enter_context(
                    xr.open_dataset(f, chunks={"time": 1}, decode_timedelta=False)
                )
                name = next((a for a in (v, v + "_tavg") if a in ds), None)
                if name is None:
                    raise ValueError(f"No {v} in {f}")
                a = ds[name]
                a = a.rename(
                    {
                        n: k
                        for n, k in [("latitude", "lat"), ("longitude", "lon")]
                        if n in a.dims
                    }
                )
                a = a.sel(time=a.time.dt.year.isin(wanted))
                if a.sizes["time"] == 0:
                    continue
                if set(a.dims) != {"time", "lat", "lon"}:
                    raise ValueError(f"Unexpected CONUS grid {f}")
                chunks.append(convert_source(a, v))
            if not chunks:
                raise FileNotFoundError(
                    f"No applicable masked monthly files in {folder}"
                )
            a = xr.concat(chunks, dim="time", join="exact").sortby("time")
            if a.time.dt.strftime("%Y-%m").values.tolist() != [
                f"{year}-{month:02}" for year in wanted for month in range(1, 13)
            ]:
                raise ValueError(
                    f"{folder}: require one monthly record per month for 1950–1984"
                    + (" and 1986–2005" if not ref else "")
                )
            series.append(a)
        lo, hi = xr.align(*series, join="exact", copy=False)
        temp = (lo + hi) * 0.5
        first = temp.isel(time=0).load()
        if not bool(first.isnull().any()) or not bool(first.notnull().any()):
            raise ValueError(
                "Expected pre-masked CONUS inputs with missing cells outside the boundary"
            )
        monthly = (
            temp.weighted(np.cos(np.deg2rad(temp.lat)))
            .mean(("lat", "lon"), skipna=True)
            .load()
        )
        weights = monthly.time.dt.days_in_month
        annual = (monthly * weights).groupby("time.year").sum(
            skipna=False
        ) / weights.groupby("time.year").sum()
        if not np.isfinite(annual.values).all():
            raise ValueError("Missing CONUS annual value")
        baseline = (
            ref[0] if ref else float(annual.sel(year=slice(1986, 2005)).mean().item())
        )
        t = annual.sel(year=YEARS).rename(year="calendar_year")
        result = xr.Dataset(
            {
                absolute: t,
                base: baseline,
                "conus_warming_relative_to_1986_2005": t - baseline,
            }
        )
        for name in result:
            result[name].attrs["units"] = "degree_Celsius"
        result.attrs.update(
            baseline_period="1986-2005",
            baseline_source="existing Wobus output" if ref else "monthly CONUS files",
            spatial_resolution="CONUS",
        )
        return result


def discover(root):
    return sorted(
        {
            (p.parent.name, p.name)
            for v in ["tasmax", "tasmin"]
            for p in (root / v / "historical").glob("*/*")
            if p.is_dir() and any(p.glob("*.nc"))
        }
    )


def main():
    global INPUT_ROOT, counties
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=INPUT_ROOT)
    ap.add_argument(
        "--conus-root",
        type=Path,
        help="Pre-masked monthly CONUS root, default sibling LOCA2_CONUS",
    )
    ap.add_argument("--papers", nargs="+", choices=list(NAMES), default=list(NAMES))
    ap.add_argument("--limit", type=int, help="First N historical members per domain")
    ap.add_argument("--list", action="store_true")
    ap.add_argument(
        "--overwrite", action="store_true", help="Replace extension files only"
    )
    ap.add_argument("--model")
    ap.add_argument("--member")
    args = ap.parse_args()
    if args.limit is not None and args.limit < 1:
        ap.error("limit must be positive")
    INPUT_ROOT = args.root
    out = INPUT_ROOT / "Historical_1950_1984"
    conus = args.conus_root or INPUT_ROOT.parent / "LOCA2_CONUS"
    requested = set(args.papers)
    workers = int(os.getenv("SLURM_CPUS_PER_TASK", "1"))
    dask.config.set(scheduler="threads", num_workers=workers)
    count = int(os.getenv("SLURM_ARRAY_TASK_COUNT", "1"))
    index = int(os.getenv("SLURM_ARRAY_TASK_ID", "0")) - int(
        os.getenv("SLURM_ARRAY_TASK_MIN", "0")
    )
    if int(os.getenv("SLURM_ARRAY_TASK_STEP", "1")) != 1:
        ap.error("Use contiguous array indices")
    failed = []
    print("Historical extension", out, "shard", index + 1, "of", count)
    for domain, root, keys in [
        ("Illinois", INPUT_ROOT, requested - {"wobus"}),
        ("CONUS", conus, requested & {"wobus"}),
    ]:
        if not keys:
            continue
        jobs = [
            (m, r)
            for m, r in discover(root)
            if (not args.model or args.model == m)
            and (not args.member or args.member == r)
        ][: args.limit]
        print(domain, root, len(jobs), "members")
        if not jobs:
            print("NO INPUTS", root)
            failed.append(domain)
            continue
        if args.list:
            for m, r in jobs:
                print(domain, m, r)
            continue
        for m, r in jobs[index::count]:
            paths = {}
            for k in sorted(keys):
                ext = ".csv" if k == "park2020" else ".nc"
                path = out / NAMES[k] / f"{k}__{m}_{r}_{TAG}{ext}"
                if path.exists() and not args.overwrite:
                    print("SKIPPED existing", path)
                else:
                    paths[k] = path
            if not paths:
                continue
            try:
                if domain == "CONUS":
                    publish(paths["wobus"], "wobus", wobus(root, m, r), m, r)
                else:
                    if counties is None:
                        counties = common.load_counties()
                    problems = illinois(m, r, paths)
                    failed.extend((m, r, k) for k in problems)
            except Exception:
                traceback.print_exc()
                failed.append((domain, m, r))
    print("Failures:", len(failed), failed, flush=True)
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
