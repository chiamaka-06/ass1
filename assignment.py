"""
Statistics and Trends Assignment
This script performs preprocessing, visualization,
and statistical analysis on a dataset.
"""

from corner import corner
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as ss
import seaborn as sns


def plot_relational_plot(df):
    """
    Creates a relational scatter plot between
    price and rating (or first two numeric columns).
    Saves output as relational_plot.png.
    """
    numeric_cols = df.select_dtypes(include=np.number).columns

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.scatterplot(
        data=df,
        x=numeric_cols[0],
        y=numeric_cols[1],
        ax=ax
    )

    ax.set_title("Relational Plot (Scatter)")
    ax.set_xlabel(numeric_cols[0])
    ax.set_ylabel(numeric_cols[1])

    plt.tight_layout()
    plt.savefig('relational_plot.png')
    plt.close()
    return


def plot_categorical_plot(df):
    """
    Creates a categorical bar plot using the
    first categorical column.
    Saves output as categorical_plot.png.
    """
    categorical_cols = df.select_dtypes(include='object').columns

    fig, ax = plt.subplots(figsize=(10, 6))

    counts = df[categorical_cols[0]].value_counts()

    sns.barplot(
        x=counts.index,
        y=counts.values,
        ax=ax
    )

    ax.set_title("Categorical Plot (Bar)")
    ax.set_xlabel("Category")
    ax.set_ylabel("Count")
    ax.tick_params(axis='x', rotation=45)

    plt.tight_layout()
    plt.savefig('categorical_plot.png')
    plt.close()
    return


def plot_statistical_plot(df):
    """
    Creates a statistical pair plot of numeric features.
    Saves output as statistical_plot.png.
    """
    numeric_df = df.select_dtypes(include=np.number)

    pair_plot = sns.pairplot(numeric_df)
    pair_plot.fig.suptitle("Statistical Plot (Pair Plot)", y=1.02)

    pair_plot.savefig('statistical_plot.png')
    plt.close()
    return


def statistical_analysis(df, col: str):
    """
    Computes the four statistical moments:
    Mean, Standard Deviation, Skewness,
    and Excess Kurtosis for a given column.
    """
    mean = df[col].mean()
    stddev = df[col].std()
    skew = ss.skew(df[col])
    excess_kurtosis = ss.kurtosis(df[col])

    return mean, stddev, skew, excess_kurtosis


def preprocessing(df):
    """
    Preprocesses dataset:
    - Displays summary statistics
    - Removes missing values
    - Keeps numeric consistency
    - Displays correlation matrix
    """
    print("Dataset Head:")
    print(df.head())

    print("\nDataset Description:")
    print(df.describe())

    print("\nCorrelation Matrix:")
    print(df.corr(numeric_only=True))

    df = df.dropna()

    return df


def writing(moments, col):
    """
    Prints interpretation of statistical moments.
    """
    print(f'For the attribute {col}:')
    print(
        f'Mean = {moments[0]:.2f}, '
        f'Standard Deviation = {moments[1]:.2f}, '
        f'Skewness = {moments[2]:.2f}, and '
        f'Excess Kurtosis = {moments[3]:.2f}.'
    )

    if moments[2] > 0:
        skew_text = "right skewed"
    elif moments[2] < 0:
        skew_text = "left skewed"
    else:
        skew_text = "not skewed"

    if moments[3] > 0:
        kurt_text = "leptokurtic"
    elif moments[3] < 0:
        kurt_text = "platykurtic"
    else:
        kurt_text = "mesokurtic"

    print(f'The data was {skew_text} and {kurt_text}.')
    return


def main():
    """
    Main execution function.
    """
    df = pd.read_csv('data.csv')

    df = preprocessing(df)

    # Choose first numeric column automatically
    col = df.select_dtypes(include=np.number).columns[0]

    plot_relational_plot(df)
    plot_statistical_plot(df)
    plot_categorical_plot(df)

    moments = statistical_analysis(df, col)

    writing(moments, col)
    return


if __name__ == '__main__':
    main()