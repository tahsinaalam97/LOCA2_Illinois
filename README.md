# LOCA2 Illinois Climate Indicators

Python scripts and Jupyter notebooks for downloading LOCA2 climate
projections and calculating weather indicators for climate-impact
applications in Illinois.

The repository includes paper-specific indicators for 102 Illinois
counties and a separate CONUS-average temperature workflow.

These workflows include project-specific adaptations. They should not
be interpreted as exact reproductions of every original paper.
Consult each workflow’s README for its variables, units, date filters,
aggregation methods, and limitations.

## Data sources

LOCA2 statistically downscaled CMIP6 projections:

https://loca.ucsd.edu/loca-version-2-for-north-america-ca-jan-2023/

Relative-humidity documentation:

https://loca.ucsd.edu/humidity-downscaling-for-cmip6/

The Illinois workflows use daily minimum temperature, maximum
temperature, precipitation, and, where required, minimum and maximum
relative humidity on the native LOCA2 grid, approximately 1/16°.

The project uses historical simulations and future scenarios:

- SSP2-4.5 (`ssp245`)
- SSP3-7.0 (`ssp370`)

Historical simulations extend through 2014. Scenario simulations begin
in 2015.

Each model-member-scenario combination is processed separately.
Availability differs across variables, models, members, and scenarios.
Humidity coverage is more limited than temperature coverage.

## Repository components

- `download_loca2_il.py`: Illinois data download and processing.
- `download_loca2_il.slurm`: Slurm submission script for the downloader.
- `Processed File Exploration and Verification.ipynb`: inspection of
  downloaded and processed data.
- `loca2_common.py`: shared functions used by the paper notebooks.
- Paper-specific notebooks: indicator calculation and output generation.
- CONUS downloader and Wobus notebook: monthly temperature preparation
  and annual CONUS temperature calculation.
- `St_Pierre.py` and `St_Pierre.slurm`: daily temperature-humidity index
  calculation and batch execution.
- `Park_et_al_2020_Test_Year.ipynb`: county temperature calculation for
  the revised student learning loss request.
- Paper-specific README files: output definitions and processing caveats.

Keep `loca2_common.py` accessible to the notebooks, for example in the
same directory.

## Paper workflows

| Paper or application | Main indicators | Temporal aggregation |
|---|---|---|
| Deschênes & Greenstone (2011) | Daily mean temperature-bin counts; precipitation totals and categories | Annual |
| Burke & Emerick (2016) | Degree days using 29°C and alternative 28°C thresholds; precipitation terms using 42 cm and 50 cm thresholds | March–August, summarized annually |
| Park (2016) | Daily maximum temperature-bin counts, including the expanded bins requested for this project; mean daily precipitation | Annual |
| Park et al. (2020) | Mean daily maximum temperature on selected school days within each test-year window | One value per test year |
| Behrer et al. (2021) | Daily maximum temperature counts for 80–<85°F, 85–<90°F, and ≥90°F | Annual |
| Carleton et al. (2022) | Annual sums of daily T, T², T³, T⁴, P, and P² | Annual |
| Hultgren et al. (2025) | GDD between 8°C and 31°C; KDD above 31°C; crop-phase precipitation and squared precipitation | March–August, summarized annually |
| Manderson & Considine (2025) | Daily mean temperature-bin counts, precipitation, and mean relative humidity where available | Monthly |
| St Pierre (2003) | Daily maximum and minimum temperature-humidity index and spatial coverage diagnostics | Daily |
| Wobus et al. (2021) and infrastructure applications | Absolute annual CONUS-average temperature and warming relative to the configured baseline | Annual |

### Expanded Park 2016 indicators

The expanded temperature bins count days with daily maximum temperature
in the following ranges:

- Below 0°F
- 0–<10°F
- 10–<20°F
- 20–<30°F
- 30–<40°F
- 40–<50°F
- 50–<60°F
- 60–<70°F
- 70–<80°F
- 80–<90°F
- 90–<95°F
- ≥95°F

Existing broader or overlapping indicators may also remain in updated
files. For example, ≥90°F overlaps the 90–<95°F and ≥95°F bins.
Use only mutually exclusive bins when checking the total number of
days in a year.

The precipitation indicator is the annual mean of daily precipitation,
expressed in tenths of an inch per day.

### Humidity-dependent workflows

Relative humidity is used by the Manderson & Considine and St Pierre
workflows.

For Manderson & Considine, missing humidity inputs are represented by
NaN in humidity-related variables while available temperature and
precipitation indicators can still be calculated.

For St Pierre, both temperature and humidity are needed to calculate
THI. Missing humidity can therefore produce missing THI values,
including entirely NaN output files.

The original Manderson delivery contained 125 runs: 55 under SSP2-4.5
and 70 under SSP3-7.0. The expanded workflow permits additional
temperature-supported runs without requiring humidity availability.
Determine current coverage from the output inventory rather than
assuming the original delivery count still applies.

## Units and calculations

Check input units before calculation.

- Source temperatures in Kelvin must be converted to Celsius by
  subtracting 273.15.
- Degree-day thresholds use degrees Celsius.
- Temperature-bin indicators and Carleton temperature powers use
  degrees Fahrenheit.
- Most precipitation indicators use inches.
- Burke & Emerick precipitation indicators use centimeters.
- The expanded Park (2016) precipitation mean uses tenths of an inch
  per day.
- Relative humidity uses percent, not a fraction from 0 to 1.
- Degree-day indicators have units of °C-days.
- Temperature-bin counts have units of days.
- Park et al. (2020) and CONUS absolute temperatures use degrees Celsius.
- THI is an index, not a temperature in degrees Celsius.

Daily mean temperature is estimated as:

    Tmean = (Tmin + Tmax) / 2

Degree days use a sinusoidal approximation between daily minimum and
maximum temperature. Exposure above a threshold integrates temperature
excess over the portion of the day above that threshold.

The agricultural workflows use March 1 through August 31 as a
project-specific growing season. Crop precipitation phases are defined
explicitly in each notebook.

## County aggregation

The county workflows produce indicators for 102 Illinois counties using
grid-area correction weights.

No population, student, LandScan, or crop-area weights are applied.

Cosine-latitude weighting accounts for variation in grid-cell area on a
regular latitude–longitude grid. County values represent spatial
averages, not sums across grid cells.

Consequently, county-average temperature-bin day counts may be
fractional.

The aggregation implementation defines county membership and
missing-value handling. Review it when interpreting grid cells near
county boundaries or counties with incomplete spatial coverage.

### Order of operations

Nonlinear transformations depend on when county aggregation occurs:

- Degree days and temperature-bin counts are calculated at grid cells
  before county averaging.
- Carleton daily powers are calculated before annual summation and
  county averaging.
- Hultgren precipitation-phase totals are averaged to counties before
  being squared.
- Burke & Emerick precipitation thresholds are applied to
  county-average growing-season precipitation.
- Park et al. (2020) daily county temperatures are calculated before
  averaging over selected school days.
- St Pierre THI is calculated at grid cells before county averaging.

For example, Carleton `sum(T²)` is the annual sum of squared daily
temperature, not the square of the annual temperature sum.
Likewise, `sum(P²)` is the sum of squared daily precipitation, not the
square of annual precipitation.

## Time periods and output structure

The standard Illinois analysis windows are:

| Period | Years |
|---|---|
| Historical | 1985–2014 |
| Near-term | 2015–2044 |
| Mid-century | 2035–2064 |
| Late-century | 2065–2094 |

The near-term and mid-century windows overlap intentionally. Do not
treat repeated years in these windows as independent observations.

Most paper workflows produce NetCDF files, with separate files for
each processed model-member-scenario combination.

Depending on the workflow, dimensions can include:

- `year`, `county`
- `period`, `year_index`, `county`
- `period`, `year_index`, `month`, `county`
- `time`, `county`
- `calendar_year` for CONUS annual series

Use `calendar_year`, when present, to map `year_index` to actual years.

The revised Park et al. (2020) workflow produces CSV files with one row
per county and test year.

Existing outputs are retained when `overwrite=False`. Skipped files
are not automatically updated or revalidated after code changes.

## Park et al 2020 student learning workflow

This workflow produces absolute mean daily maximum temperature for
each Illinois county and test year from 1985 through 2094.

For test year Y, the inclusive outer window is:

    October 22 of Y−1 through October 14 of Y

Within that window:

1. Retain only dates between September 1 and June 15.
2. Exclude Saturdays and Sundays.
3. Exclude the nine specified holidays:
   Labor Day, Columbus Day, Veterans Day, Thanksgiving, Christmas,
   New Year’s Day, MLK Day, Presidents’ Day, and Memorial Day.

October 15–21 is excluded from every test year.

For example, test year 2015 includes selected school days from:

- October 22, 2014 through June 15, 2015
- September 1, 2015 through October 14, 2015

Fixed-date holidays falling on Saturday are observed on Friday;
those falling on Sunday are observed on Monday. Adjacent-year holiday
checks include New Year’s Day observed on December 31.

The notebook applies the same holiday rules throughout 1985–2094,
including MLK Day in 1985. These are implementation conventions,
not reconstructed historical or future school calendars. No additional
school breaks or local closures are removed.

Only Gregorian-compatible calendars are accepted for weekday filtering.

### Park 2020 outputs

Output filenames use:

    Park_et_al_2020_test_year__MODEL_MEMBER_SCENARIO.csv

This prefix distinguishes the revised files from the earlier
August 20–June 15 school-year outputs.

The principal fields are:

| Field | Description |
|---|---|
| `model`, `member`, `scenario` | Climate-run identifiers |
| `county_id`, `county_name` | Illinois county FIPS and name |
| `test_year` | Labeled year, 1985–2094 |
| `test_year_mean_tasmax_c` | Mean daily maximum temperature on selected days, °C |
| `expected_days` | Number of dates required by the filters |
| `valid_days` | Number of finite daily county temperatures |
| `mean_valid_area_fraction` | Mean daily fraction of county grid area with valid temperature |
| `min_valid_area_fraction` | Minimum daily fraction of county grid area with valid temperature |
| `calendar` | Source-calendar name |

Each completed file contains 11,220 rows: 110 years × 102 counties.
Read `county_id` as text to preserve the five-digit identifier.

Test year 1985 requires historical input from 1984. Test year 2015
combines historical 2014 with scenario 2015.

Missing selected dates fail the run. A missing selected daily county
mean produces a NaN test-year mean for that county. Entirely NaN
output runs are rejected.

No baseline, anomaly, or four-year moving-average calculation is
included. These can be derived downstream from the annual series.

## St Pierre temperature humidity workflow

The implementation uses temperature in Celsius and relative humidity
in percent:

    THI(T, RH) = (1.8*T + 32)
                 - (0.55 - 0.0055*RH)*(1.8*T - 26)

The daily indices are calculated as:

    THImax = THI(Tmax, RHmin)
    THImin = THI(Tmin, RHmax)

These are estimates from daily extrema, not extrema derived from
simultaneous hourly temperature and humidity observations.

Where RHmin exceeds RHmax, the implementation masks both humidity
values at the affected grid-cell day. It does not swap the values or
modify the source files.

County aggregation uses remaining valid grid cells. Coverage
diagnostics should be reviewed because the contributing area can
change between days.

Entirely NaN THI outputs can be much smaller than populated files
because of NetCDF compression. File size alone is not a completeness
check. Inspect the variables, missing-input metadata, and valid-area
fractions.

## CONUS temperature workflow

This workflow uses the contiguous United States rather than Illinois.

Monthly gridded minimum and maximum temperature are downloaded from
the LOCA2 North American archive. Source variables such as
`tasmin_tavg` and `tasmax_tavg` are standardized to `tasmin` and `tasmax`.

The downloader retains grid cells whose centers fall inside the
48 contiguous states and Washington, DC. Cells outside the mask are
set to missing. No regridding is performed.

Monthly files are used because downloading and storing the full daily
CONUS ensemble was impractical for this project.

Annual temperature is derived using:

1. Conversion of source temperature to Celsius.
2. Mean temperature estimated as `(Tmin + Tmax) / 2`.
3. Cosine-latitude weighting to calculate a CONUS monthly mean.
4. Month-length weighting to calculate the annual mean.

Month lengths follow the source calendar. Complete monthly coverage
is required.

This is a temperature estimate derived from Tmin and Tmax, not an
independently downscaled `tas` variable. Monthly inputs support annual
means but cannot reconstruct daily extremes or threshold exposure.

### CONUS baselines

The annual series covers 1985–2094.

The original Wobus request used a 2001–2020 reference period.
For LOCA2, that period combines historical simulations for 2001–2014
with scenario projections for 2015–2020. Its baseline can therefore
differ between scenarios for the same model and member.

The revised infrastructure request uses 1986–2005, which is entirely
within the historical simulation period. The revised output
configuration replaces the 2001–2020 baseline and warming variables
with corresponding 1986–2005 variables.

Warming is calculated separately for each run:

    Warming(year) = Annual CONUS temperature(year)
                    - Mean annual CONUS temperature(1986–2005)

Check the variables and baseline metadata in each file before use.
Older files may retain the previous baseline or contain only absolute
temperature.

Earlier CONUS processing exposed a unit-labeling issue in which Kelvin
values could be labeled as Celsius. Confirm that the numerical
conversion was applied. Changing the units attribute alone does not
convert temperature.

## Setup and execution

The scripts were developed for the University of Illinois
Urbana-Champaign Keeling HPC system:

https://atmsillinois.github.io/

Before running:

1. Install the dependencies required by the selected workflow.
2. Configure input, output, and boundary-file paths.
3. Make the shared Python module accessible.
4. Download the required climate data.
5. Run notebook cells in order, starting with imports and settings,
   or submit the corresponding Python workflow through Slurm.
6. Inspect output files and failure logs.

Common dependencies include:

- NumPy
- pandas
- xarray
- Dask
- netCDF4
- cftime
- GeoPandas
- Shapely
- regionmask, where used
- requests
- Beautiful Soup
- tqdm
- Matplotlib

Slurm scripts contain environment paths, resource requests, and log
locations specific to Keeling. Adapt these settings for another system.
Create log directories before submitting a job.

## Validation and interpretation

Before using outputs:

- Confirm numerical temperature values and units, including
  Kelvin-to-Celsius conversion.
- Check calendars, time coverage, and missing or duplicate dates.
- Confirm county identifiers and spatial coverage.
- Review failed, skipped, and entirely NaN runs.
- Check humidity availability for humidity-dependent indicators.
- Verify nonlinear transformation and aggregation order.
- Confirm baseline periods and historical-scenario transitions.
- Record the processing configuration and code version.

Select the intended daily source files explicitly. Monthly or yearly
summary files may coexist with daily files in source directories.
Including these summaries can create duplicate calendar dates with
conflicting values.

An inner time alignment retains shared timestamps but can remove
dates. Annual sums over the retained dates are not necessarily
complete-year totals. Missing-date checks remain necessary even when
summation uses `skipna=False`.

Some NetCDF readers interpret variables with `units="days"` as
timedeltas. If numeric day counts are intended, inspect the decoded
dtype and consider opening the file with:

```python
ds = xr.open_dataset(path, decode_timedelta=False)
```

Model-member-scenario counts describe runs, not distinct models or
unique members. Report these quantities separately and document
scenario imbalance.

Storage requirements depend on the selected models, members, scenarios,
variables, temporal resolution, and retained intermediate files.

## References and attribution

Use the LOCA2 documentation for dataset references and version
information:

https://loca.ucsd.edu/loca-version-2-for-north-america-ca-jan-2023/

For humidity inputs and processing information:

https://loca.ucsd.edu/humidity-downscaling-for-cmip6/

For scientific applications, cite the original paper associated with
each indicator. Document project-specific changes to seasons,
thresholds, date filters, holiday conventions, units, weighting,
baselines, and aggregation procedures.

The paper-specific notebooks, scripts, request spreadsheets, and
README files document the implemented configurations. They do not
establish exact replication of the original studies.

Maintainer: Tahsina Alam
