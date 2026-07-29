#!/usr/bin/env python3
"""
E-COMMERCE DATA QUALITY ANALYSIS
================================

Purpose
-------
This script performs a practical data-quality assessment of an e-commerce
transaction dataset. It is designed to support an academic Data Quality
Management (DQM) capability assessment.

The analysis focuses on four core data-quality dimensions:

    1. Completeness
    2. Uniqueness
    3. Validity
    4. Consistency

The script also investigates:

    - Missing CustomerID values
    - Missing product descriptions
    - Exact duplicate records
    - Potential business-key duplicates
    - Negative quantities
    - Non-positive unit prices
    - Product codes with multiple descriptions
    - Missing CustomerID patterns by country
    - Missing CustomerID patterns over time
    - Quantity outliers
    - UnitPrice outliers
    - A dimension-level data-quality scorecard
    - A consolidated data-quality issue log

The output files are saved in the "reports" directory.

Expected Dataset
----------------
The script is designed for the Online Retail / E-commerce dataset with
the following columns:

    InvoiceNo
    StockCode
    Description
    Quantity
    InvoiceDate
    UnitPrice
    CustomerID
    Country

The input file should be located at:

    data/raw/data.csv

The script automatically attempts several common character encodings.

Author
------
Data Quality and Data Wrangling Assignment

Version
-------
2.0
"""


# ============================================================================
# IMPORTS
# ============================================================================

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================================
# PROJECT PATH CONFIGURATION
# ============================================================================

# Determine the directory containing this Python script.
# Using __file__ makes the project independent of the current working
# directory used by Spyder, VS Code, Jupyter, or the terminal.
BASE_DIR = Path(__file__).resolve().parent

# Location of the raw input dataset.
DATA_PATH = (
    BASE_DIR
    / "data"
    / "raw"
    / "data.csv"
)

# Directory for all generated analysis outputs.
OUTPUT_DIR = (
    BASE_DIR
    / "reports"
)


# ============================================================================
# EXPECTED DATASET SCHEMA
# ============================================================================

EXPECTED_COLUMNS = [
    "InvoiceNo",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "CustomerID",
    "Country",
]


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def ensure_output_directory():
    """
    Create the output directory if it does not already exist.

    Returns
    -------
    pathlib.Path
        The path to the output directory.
    """

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    return OUTPUT_DIR


def load_dataset(path: Path) -> pd.DataFrame:
    """
    Load the CSV dataset and validate its schema.

    The function attempts multiple common character encodings because
    real-world CSV files may not use UTF-8.

    Parameters
    ----------
    path : pathlib.Path
        Path to the input CSV file.

    Returns
    -------
    pandas.DataFrame
        Loaded and validated dataset.

    Raises
    ------
    FileNotFoundError
        If the input file does not exist.

    ValueError
        If required columns are missing.

    UnicodeDecodeError
        If none of the supported encodings can decode the file.
    """

    # ------------------------------------------------------------------------
    # Check that the dataset exists.
    # ------------------------------------------------------------------------

    if not path.exists():

        raise FileNotFoundError(
            "\nDATASET NOT FOUND\n"
            "=================\n"
            f"Expected location:\n{path.resolve()}\n\n"
            "Please place the dataset at:\n"
            f"{path.resolve()}\n"
        )

    print(
        f"\nDataset found at:\n{path.resolve()}"
    )

    # ------------------------------------------------------------------------
    # Try common character encodings.
    # ------------------------------------------------------------------------

    encodings_to_try = [
        "utf-8",
        "utf-8-sig",
        "cp1252",
        "latin1",
    ]

    df = None
    successful_encoding = None

    for encoding in encodings_to_try:

        try:

            print(
                f"Attempting encoding: {encoding}"
            )

            df = pd.read_csv(
                path,
                encoding=encoding,
            )

            successful_encoding = encoding

            print(
                f"Successfully loaded using: "
                f"{encoding}"
            )

            break

        except UnicodeDecodeError:

            print(
                f"Encoding {encoding} failed."
            )

    if df is None:

        raise UnicodeDecodeError(
            "unknown",
            b"",
            0,
            1,
            (
                "The dataset could not be decoded using "
                "utf-8, utf-8-sig, cp1252, or latin1."
            ),
        )

    # ------------------------------------------------------------------------
    # Validate schema.
    # ------------------------------------------------------------------------

    missing_columns = [
        column
        for column in EXPECTED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            "\nDATASET SCHEMA ERROR\n"
            "====================\n"
            "Missing required columns:\n"
            + "\n".join(
                f"- {column}"
                for column in missing_columns
            )
        )

    print(
        f"\nLoaded {len(df):,} records."
    )

    print(
        f"Detected {len(df.columns)} columns."
    )

    print(
        f"Detected encoding: {successful_encoding}"
    )

    return df


def prepare_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepare a working copy of the dataset for analysis.

    The original dataset is not modified.

    Parameters
    ----------
    df : pandas.DataFrame
        Raw input dataset.

    Returns
    -------
    pandas.DataFrame
        Prepared analysis dataset.
    """

    data = df.copy()

    # ------------------------------------------------------------------------
    # Convert InvoiceDate to datetime.
    # ------------------------------------------------------------------------

    data["InvoiceDate"] = pd.to_datetime(
        data["InvoiceDate"],
        errors="coerce",
    )

    # ------------------------------------------------------------------------
    # Create a numeric CustomerID representation.
    # ------------------------------------------------------------------------

    data["CustomerID_numeric"] = pd.to_numeric(
        data["CustomerID"],
        errors="coerce",
    )

    # ------------------------------------------------------------------------
    # Create a calculated transaction value.
    # ------------------------------------------------------------------------

    data["TransactionValue"] = (
        data["Quantity"]
        * data["UnitPrice"]
    )

    # ------------------------------------------------------------------------
    # Create year-month field for temporal analysis.
    # ------------------------------------------------------------------------

    data["YearMonth"] = (
        data["InvoiceDate"]
        .dt.to_period("M")
        .astype(str)
    )

    return data


# ============================================================================
# COMPLETENESS ANALYSIS
# ============================================================================

def analyse_completeness(df: pd.DataFrame) -> pd.DataFrame:
    """
    Analyse missing values across all dataset columns.

    Parameters
    ----------
    df : pandas.DataFrame
        Dataset to analyse.

    Returns
    -------
    pandas.DataFrame
        Completeness statistics by column.
    """

    total_records = len(df)

    results = []

    for column in df.columns:

        missing_count = df[column].isna().sum()

        missing_percentage = (
            missing_count
            / total_records
            * 100
        )

        complete_count = (
            total_records
            - missing_count
        )

        completeness_percentage = (
            complete_count
            / total_records
            * 100
        )

        results.append(
            {
                "Column": column,
                "Total Records": total_records,
                "Missing Records": missing_count,
                "Missing Percentage": round(
                    missing_percentage,
                    2,
                ),
                "Complete Records": complete_count,
                "Completeness Percentage": round(
                    completeness_percentage,
                    2,
                ),
            }
        )

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_DIR
        / "completeness_analysis.csv",
        index=False,
    )

    return results_df


def analyse_customerid_missingness(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Analyse patterns of missing CustomerID values.

    Two analyses are produced:

        1. Missing CustomerID by country.
        2. Missing CustomerID by month.

    Parameters
    ----------
    df : pandas.DataFrame
        Prepared dataset.

    Returns
    -------
    tuple
        Country-level and monthly missingness DataFrames.
    """

    # ------------------------------------------------------------------------
    # Create a Boolean indicator for missing CustomerID.
    # ------------------------------------------------------------------------

    data = df.copy()

    data["CustomerID_Missing"] = (
        data["CustomerID_numeric"].isna()
    )

    # ------------------------------------------------------------------------
    # Analyse missing CustomerID by country.
    # ------------------------------------------------------------------------

    country_analysis = (
        data
        .groupby("Country")
        .agg(
            Total_Records=(
                "CustomerID_Missing",
                "size",
            ),
            Missing_CustomerID=(
                "CustomerID_Missing",
                "sum",
            ),
        )
        .reset_index()
    )

    country_analysis[
        "Missing_CustomerID_Percentage"
    ] = (
        country_analysis["Missing_CustomerID"]
        / country_analysis["Total_Records"]
        * 100
    ).round(2)

    country_analysis = (
        country_analysis
        .sort_values(
            "Missing_CustomerID_Percentage",
            ascending=False,
        )
    )

    country_analysis.to_csv(
        OUTPUT_DIR
        / "missing_customerid_by_country.csv",
        index=False,
    )

    # ------------------------------------------------------------------------
    # Analyse missing CustomerID by month.
    # ------------------------------------------------------------------------

    monthly_analysis = (
        data
        .groupby("YearMonth")
        .agg(
            Total_Records=(
                "CustomerID_Missing",
                "size",
            ),
            Missing_CustomerID=(
                "CustomerID_Missing",
                "sum",
            ),
        )
        .reset_index()
    )

    monthly_analysis[
        "Missing_CustomerID_Percentage"
    ] = (
        monthly_analysis["Missing_CustomerID"]
        / monthly_analysis["Total_Records"]
        * 100
    ).round(2)

    monthly_analysis.to_csv(
        OUTPUT_DIR
        / "missing_customerid_by_month.csv",
        index=False,
    )

    return (
        country_analysis,
        monthly_analysis,
    )


# ============================================================================
# UNIQUENESS ANALYSIS
# ============================================================================

def analyse_uniqueness(
    df: pd.DataFrame,
) -> dict:
    """
    Analyse exact duplicate records and potential business-key duplicates.

    Exact duplicates are identified using all original dataset columns.

    Potential transaction duplicates are investigated using:

        InvoiceNo
        StockCode
        InvoiceDate
        Quantity
        UnitPrice

    This does not prove that records are duplicate business events.
    It identifies records requiring further investigation.

    Parameters
    ----------
    df : pandas.DataFrame
        Prepared dataset.

    Returns
    -------
    dict
        Dictionary containing uniqueness statistics and duplicate records.
    """

    original_columns = [
        column
        for column in EXPECTED_COLUMNS
        if column in df.columns
    ]

    # ------------------------------------------------------------------------
    # Exact duplicate rows.
    # ------------------------------------------------------------------------

    exact_duplicate_mask = (
        df[original_columns]
        .duplicated(
            keep=False,
        )
    )

    exact_duplicate_count = (
        df[original_columns]
        .duplicated()
        .sum()
    )

    exact_duplicate_percentage = (
        exact_duplicate_count
        / len(df)
        * 100
    )

    exact_duplicates = (
        df.loc[
            exact_duplicate_mask,
            original_columns,
        ]
        .sort_values(
            original_columns
        )
    )

    exact_duplicates.to_csv(
        OUTPUT_DIR
        / "exact_duplicate_records.csv",
        index=False,
    )

    # ------------------------------------------------------------------------
    # Potential business-key duplicates.
    # ------------------------------------------------------------------------

    business_key = [
        "InvoiceNo",
        "StockCode",
        "InvoiceDate",
        "Quantity",
        "UnitPrice",
    ]

    business_key_duplicate_mask = (
        df[business_key]
        .duplicated(
            keep=False,
        )
    )

    business_key_duplicate_count = (
        df[business_key]
        .duplicated()
        .sum()
    )

    business_key_duplicates = (
        df.loc[
            business_key_duplicate_mask,
            EXPECTED_COLUMNS,
        ]
        .sort_values(
            business_key
        )
    )

    business_key_duplicates.to_csv(
        OUTPUT_DIR
        / "potential_business_key_duplicates.csv",
        index=False,
    )

    statistics = {
        "Exact duplicate rows": int(
            exact_duplicate_count
        ),
        "Exact duplicate percentage": round(
            exact_duplicate_percentage,
            2,
        ),
        "Potential business-key duplicate rows": int(
            business_key_duplicate_count
        ),
        "Potential business-key duplicate percentage": round(
            business_key_duplicate_count
            / len(df)
            * 100,
            2,
        ),
    }

    return statistics


# ============================================================================
# VALIDITY ANALYSIS
# ============================================================================

def analyse_validity(
    df: pd.DataFrame,
) -> dict:
    """
    Analyse potential validity issues.

    The following conditions are assessed:

        - Negative Quantity
        - Zero Quantity
        - UnitPrice <= 0
        - Invalid InvoiceDate
        - Missing StockCode
        - Missing InvoiceNo

    Important
    ---------
    Negative quantities and zero prices are treated as anomalies requiring
    business interpretation. They are not automatically classified as errors.

    Parameters
    ----------
    df : pandas.DataFrame
        Prepared dataset.

    Returns
    -------
    dict
        Validity statistics.
    """

    negative_quantity = (
        df["Quantity"] < 0
    )

    zero_quantity = (
        df["Quantity"] == 0
    )

    non_positive_price = (
        df["UnitPrice"] <= 0
    )

    invalid_invoice_date = (
        df["InvoiceDate"].isna()
    )

    missing_stock_code = (
        df["StockCode"].isna()
    )

    missing_invoice_no = (
        df["InvoiceNo"].isna()
    )

    # ------------------------------------------------------------------------
    # Save validity exceptions.
    # ------------------------------------------------------------------------

    validity_issues = df.loc[
        (
            negative_quantity
            | zero_quantity
            | non_positive_price
            | invalid_invoice_date
            | missing_stock_code
            | missing_invoice_no
        ),
        EXPECTED_COLUMNS,
    ].copy()

    validity_issues.to_csv(
        OUTPUT_DIR
        / "validity_issue_records.csv",
        index=False,
    )

    # ------------------------------------------------------------------------
    # Return summary statistics.
    # ------------------------------------------------------------------------

    results = {
        "Negative Quantity": int(
            negative_quantity.sum()
        ),
        "Zero Quantity": int(
            zero_quantity.sum()
        ),
        "UnitPrice <= 0": int(
            non_positive_price.sum()
        ),
        "Invalid InvoiceDate": int(
            invalid_invoice_date.sum()
        ),
        "Missing StockCode": int(
            missing_stock_code.sum()
        ),
        "Missing InvoiceNo": int(
            missing_invoice_no.sum()
        ),
    }

    return results


# ============================================================================
# CONSISTENCY ANALYSIS
# ============================================================================

def analyse_product_description_consistency(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Identify StockCodes associated with multiple descriptions.

    This analysis is used to investigate potential product master-data
    inconsistencies.

    Parameters
    ----------
    df : pandas.DataFrame
        Prepared dataset.

    Returns
    -------
    pandas.DataFrame
        Product codes with multiple descriptions.
    """

    product_description_analysis = (
        df
        .groupby("StockCode")
        .agg(
            Description_Count=(
                "Description",
                "nunique",
            ),
            Total_Transactions=(
                "StockCode",
                "size",
            ),
        )
        .reset_index()
    )

    inconsistent_products = (
        product_description_analysis[
            product_description_analysis[
                "Description_Count"
            ]
            > 1
        ]
        .sort_values(
            "Description_Count",
            ascending=False,
        )
    )

    # ------------------------------------------------------------------------
    # Add the actual descriptions for investigation.
    # ------------------------------------------------------------------------

    description_lookup = (
        df
        .groupby("StockCode")[
            "Description"
        ]
        .apply(
            lambda values:
            " | ".join(
                sorted(
                    {
                        str(value).strip()
                        for value in values.dropna()
                    }
                )
            )
        )
        .reset_index(
            name="Descriptions"
        )
    )

    inconsistent_products = (
        inconsistent_products
        .merge(
            description_lookup,
            on="StockCode",
            how="left",
        )
    )

    inconsistent_products.to_csv(
        OUTPUT_DIR
        / "inconsistent_product_descriptions.csv",
        index=False,
    )

    return inconsistent_products


# ============================================================================
# OUTLIER ANALYSIS
# ============================================================================

def identify_iqr_outliers(
    series: pd.Series,
) -> pd.Series:
    """
    Identify outliers using the Interquartile Range (IQR) method.

    Values below Q1 - 1.5*IQR or above Q3 + 1.5*IQR are flagged.

    Parameters
    ----------
    series : pandas.Series
        Numeric series.

    Returns
    -------
    pandas.Series
        Boolean mask indicating outliers.
    """

    q1 = series.quantile(0.25)

    q3 = series.quantile(0.75)

    iqr = q3 - q1

    lower_bound = (
        q1
        - 1.5 * iqr
    )

    upper_bound = (
        q3
        + 1.5 * iqr
    )

    return (
        (series < lower_bound)
        | (series > upper_bound)
    )


def analyse_outliers(
    df: pd.DataFrame,
) -> dict:
    """
    Analyse statistical outliers in Quantity and UnitPrice.

    Outliers are not automatically considered errors. They are flagged for
    investigation because extreme values may represent legitimate business
    events or data-entry problems.

    Parameters
    ----------
    df : pandas.DataFrame
        Prepared dataset.

    Returns
    -------
    dict
        Outlier statistics.
    """

    quantity_outliers = identify_iqr_outliers(
        df["Quantity"]
    )

    price_outliers = identify_iqr_outliers(
        df["UnitPrice"]
    )

    quantity_outlier_records = df.loc[
        quantity_outliers,
        EXPECTED_COLUMNS,
    ]

    price_outlier_records = df.loc[
        price_outliers,
        EXPECTED_COLUMNS,
    ]

    quantity_outlier_records.to_csv(
        OUTPUT_DIR
        / "quantity_outliers.csv",
        index=False,
    )

    price_outlier_records.to_csv(
        OUTPUT_DIR
        / "unitprice_outliers.csv",
        index=False,
    )

    return {
        "Quantity outliers": int(
            quantity_outliers.sum()
        ),
        "UnitPrice outliers": int(
            price_outliers.sum()
        ),
    }


# ============================================================================
# DATA-QUALITY SCORECARD
# ============================================================================

def calculate_quality_scorecard(
    df: pd.DataFrame,
    completeness_df: pd.DataFrame,
    uniqueness_stats: dict,
    validity_stats: dict,
    inconsistent_products: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate a simplified data-quality scorecard.

    The scorecard provides an indicative assessment of four dimensions:

        Completeness
        Uniqueness
        Validity
        Consistency

    Important
    ---------
    This score is a practical analytical indicator developed for this
    assignment. It is not presented as an internationally standardised
    data-quality metric.

    Parameters
    ----------
    df : pandas.DataFrame
        Prepared dataset.

    completeness_df : pandas.DataFrame
        Completeness results.

    uniqueness_stats : dict
        Uniqueness results.

    validity_stats : dict
        Validity results.

    inconsistent_products : pandas.DataFrame
        Product consistency results.

    Returns
    -------
    pandas.DataFrame
        Dimension-level quality scorecard.
    """

    total_records = len(df)

    # ------------------------------------------------------------------------
    # Completeness score.
    #
    # Calculate the average completeness across the original eight columns.
    # ------------------------------------------------------------------------

    original_completeness = completeness_df[
        completeness_df["Column"].isin(
            EXPECTED_COLUMNS
        )
    ]

    completeness_score = (
        original_completeness[
            "Completeness Percentage"
        ]
        .mean()
    )

    # ------------------------------------------------------------------------
    # Uniqueness score.
    #
    # Exact duplicate percentage is used as the main indicator.
    # ------------------------------------------------------------------------

    exact_duplicate_percentage = (
        uniqueness_stats[
            "Exact duplicate percentage"
        ]
    )

    uniqueness_score = max(
        0,
        100
        - exact_duplicate_percentage,
    )

    # ------------------------------------------------------------------------
    # Validity score.
    #
    # Count records affected by the primary validity rules.
    # ------------------------------------------------------------------------

    validity_issue_count = (
        validity_stats[
            "Negative Quantity"
        ]
        + validity_stats[
            "UnitPrice <= 0"
        ]
    )

    validity_issue_percentage = (
        validity_issue_count
        / total_records
        * 100
    )

    validity_score = max(
        0,
        100
        - validity_issue_percentage,
    )

    # ------------------------------------------------------------------------
    # Consistency score.
    #
    # Count StockCodes with multiple descriptions relative to total unique
    # StockCodes.
    # ------------------------------------------------------------------------

    unique_stockcodes = (
        df["StockCode"]
        .nunique()
    )

    inconsistent_stockcode_count = len(
        inconsistent_products
    )

    if unique_stockcodes > 0:

        inconsistent_percentage = (
            inconsistent_stockcode_count
            / unique_stockcodes
            * 100
        )

    else:

        inconsistent_percentage = 0

    consistency_score = max(
        0,
        100
        - inconsistent_percentage,
    )

    # ------------------------------------------------------------------------
    # Create scorecard.
    # ------------------------------------------------------------------------

    scorecard = pd.DataFrame(
        [
            {
                "Dimension": "Completeness",
                "Score": round(
                    completeness_score,
                    2,
                ),
                "Primary Indicator": (
                    "Average completeness across "
                    "core dataset columns"
                ),
            },
            {
                "Dimension": "Uniqueness",
                "Score": round(
                    uniqueness_score,
                    2,
                ),
                "Primary Indicator": (
                    "Exact duplicate records"
                ),
            },
            {
                "Dimension": "Validity",
                "Score": round(
                    validity_score,
                    2,
                ),
                "Primary Indicator": (
                    "Negative quantities and "
                    "non-positive prices"
                ),
            },
            {
                "Dimension": "Consistency",
                "Score": round(
                    consistency_score,
                    2,
                ),
                "Primary Indicator": (
                    "StockCodes with multiple descriptions"
                ),
            },
        ]
    )

    # ------------------------------------------------------------------------
    # Calculate overall score.
    # ------------------------------------------------------------------------

    overall_score = (
        scorecard["Score"]
        .mean()
    )

    overall_row = pd.DataFrame(
        [
            {
                "Dimension": "Overall",
                "Score": round(
                    overall_score,
                    2,
                ),
                "Primary Indicator": (
                    "Unweighted average of four "
                    "data-quality dimensions"
                ),
            }
        ]
    )

    scorecard = pd.concat(
        [
            scorecard,
            overall_row,
        ],
        ignore_index=True,
    )

    scorecard.to_csv(
        OUTPUT_DIR
        / "data_quality_scorecard.csv",
        index=False,
    )

    return scorecard


# ============================================================================
# CONSOLIDATED DATA-QUALITY ISSUE LOG
# ============================================================================

def create_issue_log(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create a consolidated data-quality issue log.

    The issue log provides a structured overview of detected problems and
    their potential organisational significance.

    Parameters
    ----------
    df : pandas.DataFrame
        Prepared dataset.

    Returns
    -------
    pandas.DataFrame
        Consolidated issue log.
    """

    total_records = len(df)

    issues = []

    # ------------------------------------------------------------------------
    # Missing CustomerID.
    # ------------------------------------------------------------------------

    missing_customerid = (
        df["CustomerID_numeric"]
        .isna()
        .sum()
    )

    issues.append(
        {
            "Dimension": "Completeness",
            "Issue": "Missing CustomerID",
            "Affected Records": int(
                missing_customerid
            ),
            "Percentage of Records": round(
                missing_customerid
                / total_records
                * 100,
                2,
            ),
            "Potential Business Impact": (
                "Limits customer-level analytics, "
                "segmentation and customer relationship "
                "management."
            ),
            "Recommended Action": (
                "Investigate whether missing identifiers "
                "represent legitimate anonymous purchases "
                "or failures in customer-data integration."
            ),
        }
    )

    # ------------------------------------------------------------------------
    # Missing Description.
    # ------------------------------------------------------------------------

    missing_description = (
        df["Description"]
        .isna()
        .sum()
    )

    issues.append(
        {
            "Dimension": "Completeness",
            "Issue": "Missing Description",
            "Affected Records": int(
                missing_description
            ),
            "Percentage of Records": round(
                missing_description
                / total_records
                * 100,
                2,
            ),
            "Potential Business Impact": (
                "Reduces product interpretability and "
                "may affect reporting and analysis."
            ),
            "Recommended Action": (
                "Reference a governed Product Master and "
                "validate product descriptions during ingestion."
            ),
        }
    )

    # ------------------------------------------------------------------------
    # Exact duplicates.
    # ------------------------------------------------------------------------

    exact_duplicates = (
        df[EXPECTED_COLUMNS]
        .duplicated()
        .sum()
    )

    issues.append(
        {
            "Dimension": "Uniqueness",
            "Issue": "Exact duplicate records",
            "Affected Records": int(
                exact_duplicates
            ),
            "Percentage of Records": round(
                exact_duplicates
                / total_records
                * 100,
                2,
            ),
            "Potential Business Impact": (
                "May result in double counting and "
                "incorrect transaction-level reporting."
            ),
            "Recommended Action": (
                "Introduce business-key validation, "
                "duplicate detection and data lineage."
            ),
        }
    )

    # ------------------------------------------------------------------------
    # Negative quantities.
    # ------------------------------------------------------------------------

    negative_quantity = (
        df["Quantity"] < 0
    ).sum()

    issues.append(
        {
            "Dimension": "Validity",
            "Issue": "Negative Quantity",
            "Affected Records": int(
                negative_quantity
            ),
            "Percentage of Records": round(
                negative_quantity
                / total_records
                * 100,
                2,
            ),
            "Potential Business Impact": (
                "May represent returns, cancellations, "
                "corrections or erroneous transactions."
            ),
            "Recommended Action": (
                "Introduce an explicit TransactionType "
                "and business rules for returns and cancellations."
            ),
        }
    )

    # ------------------------------------------------------------------------
    # Non-positive prices.
    # ------------------------------------------------------------------------

    non_positive_price = (
        df["UnitPrice"] <= 0
    ).sum()

    issues.append(
        {
            "Dimension": "Validity",
            "Issue": "UnitPrice <= 0",
            "Affected Records": int(
                non_positive_price
            ),
            "Percentage of Records": round(
                non_positive_price
                / total_records
                * 100,
                2,
            ),
            "Potential Business Impact": (
                "May affect revenue calculations and "
                "financial reporting."
            ),
            "Recommended Action": (
                "Validate zero and negative prices against "
                "legitimate promotions, samples and corrections."
            ),
        }
    )

    # ------------------------------------------------------------------------
    # Product description inconsistencies.
    # ------------------------------------------------------------------------

    product_description_counts = (
        df
        .groupby("StockCode")[
            "Description"
        ]
        .nunique()
    )

    inconsistent_products = (
        product_description_counts > 1
    ).sum()

    issues.append(
        {
            "Dimension": "Consistency",
            "Issue": (
                "StockCodes with multiple descriptions"
            ),
            "Affected Records": int(
                inconsistent_products
            ),
            "Percentage of Records": round(
                inconsistent_products
                / df["StockCode"].nunique()
                * 100,
                2,
            ),
            "Potential Business Impact": (
                "Indicates potential product master-data "
                "inconsistency and may affect reporting."
            ),
            "Recommended Action": (
                "Establish a governed Product Master with "
                "standardised product identifiers and descriptions."
            ),
        }
    )

    issue_log = pd.DataFrame(
        issues
    )

    issue_log.to_csv(
        OUTPUT_DIR
        / "data_quality_issue_log.csv",
        index=False,
    )

    return issue_log


# ============================================================================
# VISUALISATIONS
# ============================================================================

def create_visualisations(
    completeness_df: pd.DataFrame,
    scorecard: pd.DataFrame,
    country_analysis: pd.DataFrame,
    monthly_analysis: pd.DataFrame,
    inconsistent_products: pd.DataFrame,
):
    """
    Create charts for inclusion in the academic report.

    Charts generated:

        1. Completeness by column
        2. Data-quality scorecard
        3. Missing CustomerID by country
        4. Missing CustomerID over time
        5. Product-description inconsistencies

    Parameters
    ----------
    completeness_df : pandas.DataFrame
        Completeness analysis.

    scorecard : pandas.DataFrame
        Quality scorecard.

    country_analysis : pandas.DataFrame
        Missing CustomerID by country.

    monthly_analysis : pandas.DataFrame
        Missing CustomerID by month.

    inconsistent_products : pandas.DataFrame
        Product consistency results.
    """

    # ------------------------------------------------------------------------
    # Chart 1: Completeness by column.
    # ------------------------------------------------------------------------

    core_completeness = completeness_df[
        completeness_df["Column"].isin(
            EXPECTED_COLUMNS
        )
    ]

    plt.figure(
        figsize=(10, 6)
    )

    plt.bar(
        core_completeness["Column"],
        core_completeness[
            "Completeness Percentage"
        ],
    )

    plt.title(
        "Completeness by Dataset Column"
    )

    plt.xlabel(
        "Column"
    )

    plt.ylabel(
        "Completeness (%)"
    )

    plt.xticks(
        rotation=45,
        ha="right",
    )

    plt.ylim(
        0,
        100,
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR
        / "01_completeness_by_column.png",
        dpi=300,
    )

    plt.close()

    # ------------------------------------------------------------------------
    # Chart 2: Data-quality scorecard.
    # ------------------------------------------------------------------------

    scorecard_dimensions = scorecard[
        scorecard["Dimension"] != "Overall"
    ]

    plt.figure(
        figsize=(8, 6)
    )

    plt.bar(
        scorecard_dimensions["Dimension"],
        scorecard_dimensions["Score"],
    )

    plt.title(
        "Data-Quality Dimension Scorecard"
    )

    plt.xlabel(
        "Data-Quality Dimension"
    )

    plt.ylabel(
        "Score (%)"
    )

    plt.ylim(
        0,
        100,
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR
        / "02_data_quality_scorecard.png",
        dpi=300,
    )

    plt.close()

    # ------------------------------------------------------------------------
    # Chart 3: Missing CustomerID by country.
    #
    # Only the ten countries with the highest missingness percentages are
    # displayed to keep the chart readable.
    # ------------------------------------------------------------------------

    top_countries = (
        country_analysis
        .head(10)
        .sort_values(
            "Missing_CustomerID_Percentage"
        )
    )

    plt.figure(
        figsize=(10, 6)
    )

    plt.barh(
        top_countries["Country"],
        top_countries[
            "Missing_CustomerID_Percentage"
        ],
    )

    plt.title(
        "Countries with Highest CustomerID Missingness"
    )

    plt.xlabel(
        "Missing CustomerID (%)"
    )

    plt.ylabel(
        "Country"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR
        / "03_missing_customerid_by_country.png",
        dpi=300,
    )

    plt.close()

    # ------------------------------------------------------------------------
    # Chart 4: Missing CustomerID over time.
    # ------------------------------------------------------------------------

    plt.figure(
        figsize=(10, 6)
    )

    plt.plot(
        monthly_analysis["YearMonth"],
        monthly_analysis[
            "Missing_CustomerID_Percentage"
        ],
        marker="o",
    )

    plt.title(
        "CustomerID Missingness Over Time"
    )

    plt.xlabel(
        "Month"
    )

    plt.ylabel(
        "Missing CustomerID (%)"
    )

    plt.xticks(
        rotation=45,
        ha="right",
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR
        / "04_missing_customerid_over_time.png",
        dpi=300,
    )

    plt.close()

    # ------------------------------------------------------------------------
    # Chart 5: Product description inconsistency.
    # ------------------------------------------------------------------------

    top_inconsistent_products = (
        inconsistent_products
        .head(10)
        .sort_values(
            "Description_Count"
        )
    )

    plt.figure(
        figsize=(10, 6)
    )

    plt.barh(
        top_inconsistent_products[
            "StockCode"
        ].astype(str),
        top_inconsistent_products[
            "Description_Count"
        ],
    )

    plt.title(
        "StockCodes with Multiple Product Descriptions"
    )

    plt.xlabel(
        "Number of Unique Descriptions"
    )

    plt.ylabel(
        "StockCode"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR
        / "05_product_description_inconsistency.png",
        dpi=300,
    )

    plt.close()


# ============================================================================
# PRINT SUMMARY
# ============================================================================

def print_summary(
    df: pd.DataFrame,
    completeness_df: pd.DataFrame,
    uniqueness_stats: dict,
    validity_stats: dict,
    inconsistent_products: pd.DataFrame,
    scorecard: pd.DataFrame,
):
    """
    Print a concise summary of the main analysis findings.

    Parameters
    ----------
    df : pandas.DataFrame
        Prepared dataset.

    completeness_df : pandas.DataFrame
        Completeness results.

    uniqueness_stats : dict
        Uniqueness results.

    validity_stats : dict
        Validity results.

    inconsistent_products : pandas.DataFrame
        Consistency results.

    scorecard : pandas.DataFrame
        Data-quality scorecard.
    """

    print(
        "\n"
        + "=" * 72
    )

    print(
        "E-COMMERCE DATA QUALITY ANALYSIS"
    )

    print(
        "=" * 72
    )

    print(
        f"\nTotal records: "
        f"{len(df):,}"
    )

    print(
        f"Total columns: "
        f"{len(EXPECTED_COLUMNS)}"
    )

    print(
        "\nKEY FINDINGS"
    )

    print(
        "-" * 72
    )

    # ------------------------------------------------------------------------
    # Completeness findings.
    # ------------------------------------------------------------------------

    missing_customerid = (
        df["CustomerID_numeric"]
        .isna()
        .sum()
    )

    missing_description = (
        df["Description"]
        .isna()
        .sum()
    )

    print(
        f"Missing CustomerID: "
        f"{missing_customerid:,} "
        f"("
        f"{missing_customerid / len(df) * 100:.2f}%"
        f")"
    )

    print(
        f"Missing Description: "
        f"{missing_description:,} "
        f"("
        f"{missing_description / len(df) * 100:.2f}%"
        f")"
    )

    # ------------------------------------------------------------------------
    # Uniqueness findings.
    # ------------------------------------------------------------------------

    print(
        f"Exact duplicate rows: "
        f"{uniqueness_stats['Exact duplicate rows']:,}"
    )

    print(
        f"Potential business-key duplicates: "
        f"{uniqueness_stats['Potential business-key duplicate rows']:,}"
    )

    # ------------------------------------------------------------------------
    # Validity findings.
    # ------------------------------------------------------------------------

    print(
        f"Negative Quantity records: "
        f"{validity_stats['Negative Quantity']:,}"
    )

    print(
        f"Zero Quantity records: "
        f"{validity_stats['Zero Quantity']:,}"
    )

    print(
        f"UnitPrice <= 0 records: "
        f"{validity_stats['UnitPrice <= 0']:,}"
    )

    # ------------------------------------------------------------------------
    # Consistency findings.
    # ------------------------------------------------------------------------

    print(
        f"StockCodes with multiple descriptions: "
        f"{len(inconsistent_products):,}"
    )

    # ------------------------------------------------------------------------
    # Scorecard.
    # ------------------------------------------------------------------------

    print(
        "\nDATA-QUALITY SCORECARD"
    )

    print(
        "-" * 72
    )

    for _, row in scorecard.iterrows():

        print(
            f"{row['Dimension']}: "
            f"{row['Score']:.2f}%"
        )

    print(
        "\nAnalysis complete."
    )

    print(
        f"Results written to:\n"
        f"{OUTPUT_DIR.resolve()}"
    )


# ============================================================================
# MAIN FUNCTION
# ============================================================================

def main():
    """
    Execute the complete data-quality analysis workflow.

    Workflow
    --------
    1. Create output directory.
    2. Load raw dataset.
    3. Prepare dataset.
    4. Analyse completeness.
    5. Analyse CustomerID missingness.
    6. Analyse uniqueness.
    7. Analyse validity.
    8. Analyse consistency.
    9. Analyse outliers.
    10. Calculate quality scorecard.
    11. Create consolidated issue log.
    12. Generate visualisations.
    13. Print summary.
    """

    # ------------------------------------------------------------------------
    # STEP 1: CREATE OUTPUT DIRECTORY
    # ------------------------------------------------------------------------

    ensure_output_directory()

    # ------------------------------------------------------------------------
    # STEP 2: LOAD DATASET
    # ------------------------------------------------------------------------

    df = load_dataset(
        DATA_PATH
    )

    # ------------------------------------------------------------------------
    # STEP 3: PREPARE DATASET
    # ------------------------------------------------------------------------

    data = prepare_dataset(
        df
    )

    # ------------------------------------------------------------------------
    # STEP 4: COMPLETENESS ANALYSIS
    # ------------------------------------------------------------------------

    completeness_df = (
        analyse_completeness(
            data
        )
    )

    (
        country_analysis,
        monthly_analysis,
    ) = analyse_customerid_missingness(
        data
    )

    # ------------------------------------------------------------------------
    # STEP 5: UNIQUENESS ANALYSIS
    # ------------------------------------------------------------------------

    uniqueness_stats = (
        analyse_uniqueness(
            data
        )
    )

    # ------------------------------------------------------------------------
    # STEP 6: VALIDITY ANALYSIS
    # ------------------------------------------------------------------------

    validity_stats = (
        analyse_validity(
            data
        )
    )

    # ------------------------------------------------------------------------
    # STEP 7: CONSISTENCY ANALYSIS
    # ------------------------------------------------------------------------

    inconsistent_products = (
        analyse_product_description_consistency(
            data
        )
    )

    # ------------------------------------------------------------------------
    # STEP 8: OUTLIER ANALYSIS
    # ------------------------------------------------------------------------

    outlier_stats = (
        analyse_outliers(
            data
        )
    )

    # ------------------------------------------------------------------------
    # STEP 9: QUALITY SCORECARD
    # ------------------------------------------------------------------------

    scorecard = (
        calculate_quality_scorecard(
            data,
            completeness_df,
            uniqueness_stats,
            validity_stats,
            inconsistent_products,
        )
    )

    # ------------------------------------------------------------------------
    # STEP 10: CONSOLIDATED ISSUE LOG
    # ------------------------------------------------------------------------

    issue_log = (
        create_issue_log(
            data
        )
    )

    # ------------------------------------------------------------------------
    # STEP 11: VISUALISATIONS
    # ------------------------------------------------------------------------

    create_visualisations(
        completeness_df,
        scorecard,
        country_analysis,
        monthly_analysis,
        inconsistent_products,
    )

    # ------------------------------------------------------------------------
    # STEP 12: SAVE OUTLIER SUMMARY
    # ------------------------------------------------------------------------

    outlier_summary = pd.DataFrame(
        [
            {
                "Metric": "Quantity outliers",
                "Records": outlier_stats[
                    "Quantity outliers"
                ],
            },
            {
                "Metric": "UnitPrice outliers",
                "Records": outlier_stats[
                    "UnitPrice outliers"
                ],
            },
        ]
    )

    outlier_summary.to_csv(
        OUTPUT_DIR
        / "outlier_summary.csv",
        index=False,
    )

    # ------------------------------------------------------------------------
    # STEP 13: PRINT FINAL SUMMARY
    # ------------------------------------------------------------------------

    print_summary(
        data,
        completeness_df,
        uniqueness_stats,
        validity_stats,
        inconsistent_products,
        scorecard,
    )


# ============================================================================
# SCRIPT ENTRY POINT
# ============================================================================

if __name__ == "__main__":

    main()


