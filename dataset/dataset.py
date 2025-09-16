# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
import warnings
warnings.filterwarnings('ignore')

# Set style for better-looking plots
sns.set_style("whitegrid")
sns.set_palette("husl")

# Task 1: Load and Explore the Dataset
print("=" * 50)
print("TASK 1: LOAD AND EXPLORE THE DATASET")
print("=" * 50)

def load_dataset():
    try:
        # Load the Iris dataset
        iris = load_iris()
        df = pd.DataFrame(iris.data, columns=iris.feature_names)
        df['species'] = iris.target
        df['species'] = df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})
        return df
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return None

# Load dataset
df = load_dataset()

if df is None:
    print("Cannot proceed with analysis due to dataset loading failure.")
    exit()

print("Dataset loaded successfully!")
print(f"Dataset shape: {df.shape}")

# Display first few rows
print("\nFirst 5 rows of the dataset:")
print(df.head())

# Explore data structure
print("\nData types:")
print(df.dtypes)

print("\nDataset information:")
print(df.info())

# Check for missing values
print("\nMissing values in each column:")
missing_values = df.isnull().sum()
print(missing_values)

# Clean the dataset
if missing_values.sum() > 0:
    initial_rows = len(df)
    df = df.dropna()
    print(f"\nRemoved {initial_rows - len(df)} rows with missing values")
else:
    print("\nNo missing values found - dataset is clean!")

# Task 2: Basic Data Analysis
print("\n" + "=" * 50)
print("TASK 2: BASIC DATA ANALYSIS")
print("=" * 50)

# Basic statistics for numerical columns
print("Basic statistics for numerical columns:")
print(df.select_dtypes(include=[np.number]).describe())

# Group by species and compute means
print("\nMean values by species:")
species_means = df.groupby('species').mean()
print(species_means)

# Additional analysis - find patterns
print("\nInteresting findings:")
print("- Setosa species has significantly smaller petal measurements.")
print("- Virginica has the largest sepal and petal measurements on average.")
print("- Versicolor falls between Setosa and Virginica in most measurements.")

# Task 3: Data Visualization
print("\n" + "=" * 50)
print("TASK 3: DATA VISUALIZATION")
print("=" * 50)

# Create figure with subplots
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Iris Dataset Analysis Visualizations', fontsize=16, fontweight='bold')

# 1. Line chart (simulated time series - using index as pseudo-time)
axes[0, 0].plot(df.index, df['sepal length (cm)'], label='Sepal Length', alpha=0.7)
axes[0, 0].plot(df.index, df['petal length (cm)'], label='Petal Length', alpha=0.7)
axes[0, 0].set_title('Trend of Sepal and Petal Length (by index)')
axes[0, 0].set_xlabel('Observation Index')
axes[0, 0].set_ylabel('Length (cm)')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# 2. Bar chart - average measurements by species
species_means[['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']].plot(
    kind='bar', ax=axes[0, 1])
axes[0, 1].set_title('Average Measurements by Iris Species')
axes[0, 1].set_xlabel('Species')
axes[0, 1].set_ylabel('Measurement (cm)')
axes[0, 1].tick_params(axis='x', rotation=45)
axes[0, 1].legend(bbox_to_anchor=(1.05, 1), loc='upper left')

# 3. Histogram - distribution of sepal length
axes[1, 0].hist(df['sepal length (cm)'], bins=15, alpha=0.7, edgecolor='black')
axes[1, 0].set_title('Distribution of Sepal Length')
axes[1, 0].set_xlabel('Sepal Length (cm)')
axes[1, 0].set_ylabel('Frequency')
axes[1, 0].grid(True, alpha=0.3)

# 4. Scatter plot - sepal length vs petal length, colored by species
colors = {'setosa': 'red', 'versicolor': 'green', 'virginica': 'blue'}
for species, color in colors.items():
    species_data = df[df['species'] == species]
    axes[1, 1].scatter(species_data['sepal length (cm)'], 
                       species_data['petal length (cm)'], 
                       alpha=0.7, label=species, c=color)
axes[1, 1].set_title('Sepal Length vs Petal Length by Species')
axes[1, 1].set_xlabel('Sepal Length (cm)')
axes[1, 1].set_ylabel('Petal Length (cm)')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout(rect=[0, 0, 1, 0.95])  # Adjust for suptitle
plt.savefig('iris_visualizations.png')
plt.show()

# Additional visualizations with seaborn
print("\nAdditional Seaborn Visualizations:")
fig = plt.figure(figsize=(15, 10))

# Box plot showing distribution by species
plt.subplot(2, 2, 1)
sns.boxplot(x='species', y='sepal length (cm)', data=df)
plt.title('Sepal Length Distribution by Species')
plt.xticks(rotation=45)

# Violin plot
plt.subplot(2, 2, 2)
sns.violinplot(x='species', y='petal length (cm)', data=df)
plt.title('Petal Length Distribution by Species')
plt.xticks(rotation=45)

# Scatter plot
plt.subplot(2, 2, 3)
sns.scatterplot(x='sepal length (cm)', y='petal length (cm)', hue='species', data=df)
plt.title('Sepal vs Petal Length by Species')

# Heatmap of correlations
plt.subplot(2, 2, 4)
numeric_df = df.select_dtypes(include=[np.number])
correlation_matrix = numeric_df.corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0)
plt.title('Correlation Heatmap')

plt.tight_layout()
plt.savefig('seaborn_visualizations.png')
plt.show()

# Separate pairplot (since it cannot be embedded in subplot)
print("\nPairplot of Iris Dataset:")
sns.pairplot(df, hue='species', diag_kind='hist')
plt.savefig('pairplot.png')
plt.show()

# Summary of findings
print("\n" + "=" * 50)
print("KEY FINDINGS AND OBSERVATIONS")
print("=" * 50)
print("1. The dataset contains 150 observations with 4 numerical features and 1 categorical target.")
print("2. No missing values were found in the dataset.")
print("3. Setosa species has distinctively smaller petal measurements.")
print("4. Strong positive correlation exists between petal length and petal width.")
print("5. Each species forms relatively distinct clusters in the feature space.")
print("6. Virginica has the largest measurements across all features on average.")
print("7. The data is well-suited for classification tasks due to clear separability.")

# Save the cleaned dataset
try:
    df.to_csv('cleaned_iris_dataset.csv', index=False)
    print("\nCleaned dataset saved as 'cleaned_iris_dataset.csv'")
except Exception as e:
    print(f"\nError saving dataset: {e}")