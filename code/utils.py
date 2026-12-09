import itertools
import os

import numpy as np
import pandas as pd
import warnings

import requests
import teotil3 as teo
from urllib3.exceptions import InsecureRequestWarning


def double_mad_from_median(data, thresh=3.5):
    """Simple test for outliers in 1D data. Based on the standard MAD approach, but
    modified slightly to allow for skewed datasets. See the example in R here:
    http://eurekastatistics.com/using-the-median-absolute-deviation-to-find-outliers/
    (especially the section "Unsymmetric Distributions and the Double MAD". The
    Python code is based on this post

        https://stackoverflow.com/a/29222992/505698

    See also here

        https://stackoverflow.com/a/22357811/505698

    Args
        data:   Array-like. 1D array of values.
        thresh: Float. Default 3.5. Larger values detect fewer outliers. See the
                section entitled "Z-Scores and Modified Z-Scores" here
                https://www.itl.nist.gov/div898/handbook/eda/section3/eda35h.htm
    Returns
        Array of Bools where ones indicate outliers.
    """
    m = np.nanmedian(data)
    abs_dev = np.abs(data - m)
    left_mad = np.median(abs_dev[data <= m])
    right_mad = np.median(abs_dev[data >= m])

    # Replace zero MAD values with a small positive number
    left_mad = left_mad if left_mad != 0 else 1e-6
    right_mad = right_mad if right_mad != 0 else 1e-6

    data_mad = left_mad * np.ones(len(data))
    data_mad[data > m] = right_mad
    modified_z_score = 0.6745 * abs_dev / data_mad
    modified_z_score[data == m] = 0

    return modified_z_score > thresh


def read_raw_agri_scen_data(year, scen, data_fold):
    """Modified from teo.preprocessing.read_raw_agri_data.

    Reads the raw agricultural data for the specified scenario from a
    NIBIO template. Templates must be named "Leveranse_{year}.xlsx" and
    have a worksheet named 'scen'. The loss type is assumed to be 'annual'.

    Args
        year: Int. Year of interest.
        scen: Str. Scenario of interest. Also name of worksheet to read in
            the Excel file.
        data_fold: Str. Path to folder containing templates.

    Returns
        Dataframe of agricultural data.

    Raises
        ValueError if estimated losses are nagative.
        ValueError if column names cannot be parsed correctly.
    """
    pars = ["totn", "din", "ton", "totp", "tdp", "tpp", "ss", "toc"]
    srcs = ["agriculture", "agriculture_background"]
    valid_cols = ["regine"] + [
        f"{src}_{par}_kg" for src, par in itertools.product(srcs, pars)
    ]
    xl_path = os.path.join(data_fold, f"Leveranse_{year}.xlsx")
    df = pd.read_excel(xl_path, sheet_name=scen, header=[0, 1])
    df.columns = df.columns.map("_".join).str.replace(" ", "")
    names_dict = teo.preprocessing.get_agri_names_dict("annual")
    df.rename(columns=names_dict, inplace=True)
    teo.preprocessing.convert_agri_units(df)
    teo.preprocessing.calculate_derived_agri_parameters(df)

    if (numeric_cols := df.select_dtypes(include=np.number)).lt(0).any().any():
        raise ValueError(
            f"The template for {year} contains negative losses for {numeric_cols.columns.tolist()}."
        )

    if set(valid_cols) != set(df.columns):
        raise ValueError("Template contains invalid columns.")

    df = df[valid_cols]
    df.columns = [
        col.replace("agriculture_background", "agriculture-background")
        for col in df.columns
    ]

    return df


def get_data_from_vannnett(wb_id, quality_element):
    """
    Fetches water quality data from the vann-nett service.

    Parameters
        wb_id: Str. The waterbody ID.
        quality_element: Str. The quality element to fetch. Must be one of ['ecological',
            'rbsp', 'swchemical'].

    Returns
        DataFrame of water quality data (if available) or None.
    """
    valid_elements = ["ecological", "rbsp", "swchemical"]
    if quality_element.lower() not in valid_elements:
        raise ValueError(
            "'quality_element' must be one of ['ecological', 'rbsp', 'swchemical']."
        )

    element_dict = {
        "ecological": "ecological",
        "rbsp": "RBSP",
        "swchemical": "swChemical",
    }
    quality_element = element_dict[quality_element.lower()]

    url = f"https://vann-nett.no/service/waterbodies/{wb_id}/qualityElements/{quality_element}"
    # Vann-nett currently gives an SSL error, so certificate verification is
    # disabled for this request only (not globally)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InsecureRequestWarning)
        response = requests.get(url, verify=False)
    if response.status_code != 200:
        response.raise_for_status()
    data = response.json()

    par_map = {
        "qualityElementType.parentId": "category",
        "qualityElementType.id": "element",
        "parameterType.text": "parameter",
        "status.text": "status",
        "eqr": "eqr",
        "neqr": "neqr",
        "value": "value",
        "threshold.refValue": "reference_value",
        "threshold.unit": "unit",
        "threshold.statusLimits": "status_limits",
        "yearFrom": "year_from",
        "yearTo": "year_to",
        "sampleCount": "sample_count",
        "otherSource": "source",
        "dataQuality.text": "data_quality",
    }
    par_cols = par_map.keys()
    df_list = []
    cat_data = pd.json_normalize(data)
    for cat_row in cat_data.itertuples():
        ele_data = pd.json_normalize(cat_row.qualityElements)
        for ele_row in ele_data.itertuples():
            par_df = pd.json_normalize(ele_row.parameters)
            if not par_df.empty:
                par_df = par_df[par_cols].rename(columns=par_map)
                par_df = par_df.dropna(axis="columns", how="all")
                df_list.append(par_df)

    if len(df_list) > 0:
        df = pd.concat(df_list, ignore_index=True)
        for col in par_map.values():
            if col not in df.columns:
                df[col] = np.nan
        df["waterbody_id"] = wb_id
        df = df[["waterbody_id"] + list(par_map.values())]
        return df
    else:
        return None


def get_wfd_class(boundary_str, value):
    """
    Determines the class name based on the given value and boundary string.

    Args
        boundary_str: Str. A semi-colon separated string defining class boundaries.
                      Example: "475.0;650.0;1075.0;1775.0"
        value: Float. The value to be classified.

    Returns
        Str. The class name corresponding to the given value. One of
        'High', 'Good', 'Moderate', 'Poor' or 'Bad'.
    """
    # Split the boundary string into a list of float values
    boundaries = list(map(float, boundary_str.split(";")))

    # Define the class names based on the boundaries
    class_names = ["High", "Good", "Moderate", "Poor", "Bad"]

    # Determine the class name based on the value
    if value < boundaries[0]:
        return class_names[0]
    elif boundaries[0] <= value < boundaries[1]:
        return class_names[1]
    elif boundaries[1] <= value < boundaries[2]:
        return class_names[2]
    elif boundaries[2] <= value < boundaries[3]:
        return class_names[3]
    else:
        return class_names[4]


# Aggregation of TEOTIL3 sources into the categories used for reporting
SOURCE_GROUPS = {
    "agriculture": "Jordbruk",
    "aquaculture": "Akvakultur",
    "industry": "Industri",
    "large-wastewater": "Kommunale-avløp",
    "spredt": "Spredt-avløp",
    "urban": "Bebygd",
    "agriculture-background": "Bakgrunn",
    "upland": "Bakgrunn",
    "wood": "Bakgrunn",
    "lake": "Bakgrunn",
    "glacier": "Bakgrunn",  # Only contributes SS
}

# Plotting order and colours for the reporting categories
SOURCE_GROUP_ORDER = [
    "Jordbruk",
    "Akvakultur",
    "Industri",
    "Kommunale-avløp",
    "Spredt-avløp",
    "Bebygd",
    "Bakgrunn",
]
SOURCE_GROUP_COLOURS = {
    "Akvakultur": "royalblue",
    "Jordbruk": "sienna",
    "Kommunale-avløp": "red",
    "Spredt-avløp": "orange",
    "Industri": "darkgrey",
    "Bebygd": "gold",
    "Bakgrunn": "limegreen",
}


def aggregate_sources_by_group(df, par, unit="kg"):
    """Sum source contributions for one parameter into the reporting categories
    defined in SOURCE_GROUPS.

    Args
        df: Dataframe with columns named '{source}_{par}_{unit}' (e.g.
            'agriculture-background_totn_kg'). Any prefixes such as 'accum_'
            must already have been removed.
        par: Str. Parameter of interest, e.g. 'totn'.
        unit: Str. Default 'kg'. Unit suffix of the columns.

    Returns
        Dataframe with the same index as 'df' and one column for each category
        in SOURCE_GROUP_ORDER.

    Raises
        ValueError if 'df' contains sources not assigned to a category.
    """
    par_cols = [col for col in df.columns if col.endswith(f"_{par}_{unit}")]
    srcs = [col.split("_", 1)[0] for col in par_cols]
    unknown = set(srcs) - set(SOURCE_GROUPS)
    if unknown:
        raise ValueError(f"Sources not assigned to a category: {unknown}.")
    groups = [SOURCE_GROUPS[src] for src in srcs]
    grp_df = df[par_cols].T.groupby(groups).sum().T

    return grp_df.reindex(columns=SOURCE_GROUP_ORDER, fill_value=0)


def get_source_group_order(df, aqu_prefix="aquaculture_"):
    """Return the plotting order for the reporting categories, dropping
    'Akvakultur' if all aquaculture columns in 'df' are zero.

    Args
        df: Dataframe of model results to check.
        aqu_prefix: Str. Prefix identifying aquaculture columns, e.g.
            'aquaculture_' or 'accum_aquaculture_'.

    Returns
        List of category names.
    """
    aqu_cols = [col for col in df.columns if col.startswith(aqu_prefix)]
    if (df[aqu_cols].fillna(0) == 0).all().all():
        print("Aquaculture inputs are zero everywhere. 'Akvakultur' is not shown in the plots.")
        return [grp for grp in SOURCE_GROUP_ORDER if grp != "Akvakultur"]

    return list(SOURCE_GROUP_ORDER)
