import pandas as pd
import numpy as np
import re



file_path = "fifa21 raw data v2.csv"
df = pd.read_csv(file_path)

print("Initial Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())



#STANDARDIZE COLUMN NAMES

def clean_column_names(df):
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_")
        .str.replace(r"[^\w]", "", regex=True)
    )
    return df


df = clean_column_names(df)

print("\nCleaned Columns:")
print(df.columns)


#STRUCTURAL INSPECTION

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:", df.duplicated().sum())


#HANDLE MISSING VALUES


# Calculate missing percentage
missing_percent = df.isnull().mean() * 100
print("\nMissing Percentage:")
print(missing_percent.sort_values(ascending=False))

# Drop columns with more than 50% missing values
df = df.loc[:, missing_percent < 50]


numeric_cols = df.select_dtypes(include=np.number).columns
categorical_cols = df.select_dtypes(exclude=np.number).columns


for col in numeric_cols:
    df[col].fillna(df[col].median(), inplace=True)


for col in categorical_cols:
    if df[col].mode().empty:
        df[col].fillna("Unknown", inplace=True)
    else:
        df[col].fillna(df[col].mode()[0], inplace=True)


# REMOVE DUPLICATES


df = df.drop_duplicates()
print("\nShape after removing duplicates:", df.shape)


#FIX DATA TYPES


# Attempt numeric conversion
for col in df.columns:
    try:
        df[col] = pd.to_numeric(df[col])
    except:
        pass

# Attempt date conversion (if column contains 'date')
for col in df.columns:
    if "date" in col:
        df[col] = pd.to_datetime(df[col], errors='coerce')


#CLEAN TEXT COLUMNS


def clean_text(text):
    if isinstance(text, str):
        text = text.strip()
        text = text.lower()
        text = re.sub(r"[^\w\s]", "", text)
    return text


for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].apply(clean_text)



#HANDLE OUTLIERS (IQR METHOD)


def cap_outliers(df, column):
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    df[column] = np.where(df[column] < lower, lower,
                          np.where(df[column] > upper, upper, df[column]))
    return df


for col in numeric_cols:
    df = cap_outliers(df, col)


print("\nFinal Shape:", df.shape)
print("\nRemaining Missing Values:")
print(df.isnull().sum().sum())

print("\nFinal Data Types:")
print(df.dtypes)


df.to_csv("cleaned_dataset.csv", index=False)

print("\nData cleaning completed successfully!")