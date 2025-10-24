import matplotlib.pyplot as plt  # matplotlib for plotting
import seaborn as sns  # seaborn for higher-level plotting
import pandas as pd  # pandas for DataFrame operations
import numpy as np  # numpy for numeric ops
from sklearn.ensemble import RandomForestClassifier  # used for feature importance

# set a clean seaborn style once for consistent look
sns.set(style="whitegrid")  # clean style for all plots

def plot_confusion_matrix(cm, algo_name="Model"):
    """Plot a confusion matrix heatmap using seaborn."""
    plt.figure(figsize=(5, 4))  # create a figure of given size
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")  # heatmap with annotation
    plt.title(f"Confusion Matrix - {algo_name}")  # set title
    plt.xlabel("Predicted")  # x-axis label
    plt.ylabel("Actual")  # y-axis label
    plt.tight_layout()  # adjust layout
    plt.show()  # display the plot

def plot_kmeans_clusters(df, x_col, y_col, labels):
    """Plot KMeans clusters using two numeric columns from the dataframe."""
    plt.figure(figsize=(6, 5))  # set figure size
    # scatter plot with hue based on cluster labels
    sns.scatterplot(x=df[x_col], y=df[y_col], hue=labels,
                    palette=sns.color_palette("Set2", np.unique(labels).size), legend='full')
    plt.title("K-Means Clusters")  # title
    plt.tight_layout()  # adjust layout
    plt.show()  # show plot

def plot_model_comparison(df_results):
    """Plot bar chart comparing model accuracies."""
    plt.figure(figsize=(7, 5))  # figure size
    sns.barplot(x="Model", y="Accuracy", data=df_results, palette="viridis")  # barplot
    plt.title("Model Accuracy Comparison")  # title
    plt.ylabel("Accuracy")  # y-axis label
    plt.ylim(0, 1)  # set y-limits between 0 and 1
    plt.tight_layout()  # layout adjust
    plt.show()  # display

def plot_correlation_heatmap(df):
    """Plot correlation heatmap for numeric features in dataframe."""
    plt.figure(figsize=(10, 8))  # figure size
    sns.heatmap(df.corr(), cmap="coolwarm", annot=True, fmt=".2f")  # correlation heatmap
    plt.title("Feature Correlation Heatmap")  # title
    plt.tight_layout()  # layout adjust
    plt.show()  # show plot

def plot_pairplot(df):
    """Plot pairplot (scatter matrix) for the dataframe."""
    sns.pairplot(df, diag_kind='kde', plot_kws={'alpha': 0.5})  # pairplot with KDE on diagonal
    plt.suptitle("Feature Pair Relationships", y=1.02)  # suptitle for pairplot
    plt.show()  # show

def plot_target_distribution(df, target_col):
    """Plot countplot showing distribution of target values."""
    plt.figure(figsize=(6, 4))  # figure size
    sns.countplot(x=target_col, data=df, palette="Set2")  # countplot
    plt.title(f"Target Column Distribution: {target_col}")  # title
    plt.tight_layout()  # layout adjust
    plt.show()  # show

def plot_age_vs_cholesterol(df):
    """Plot age vs cholesterol scatter if both columns exist."""
    if 'age' in df.columns and 'chol' in df.columns:
        plt.figure(figsize=(6, 4))  # figure size
        sns.scatterplot(x='age', y='chol', data=df, alpha=0.6)  # scatter with alpha
        plt.title("Age vs Cholesterol")  # title
        plt.tight_layout()  # layout adjust
        plt.show()  # show
    else:
        print("Columns 'age' and 'chol' not found in dataset.")  # fallback message

def plot_gender_vs_target(df, gender_col='sex', target_col='target'):
    """Plot counts of target by gender if columns exist."""
    if gender_col in df.columns and target_col in df.columns:
        plt.figure(figsize=(6, 4))  # figure size
        sns.countplot(x=gender_col, hue=target_col, data=df,
                      palette=sns.color_palette("coolwarm", len(df[target_col].unique())))  # countplot with hue
        plt.title("Gender vs Heart Disease Count")  # title
        plt.tight_layout()  # layout adjust
        plt.show()  # show
    else:
        print("Columns not found for gender vs target.")  # fallback message

def plot_feature_importance(df, target_col):
    """Train a RandomForest to compute top 10 feature importances and plot them."""
    # features are all columns except the target
    X = df.drop(columns=[target_col])
    y = df[target_col]
    # convert categorical features to dummies
    X = pd.get_dummies(X, drop_first=True)
    # initialize RandomForestClassifier for importance estimation
    model = RandomForestClassifier(random_state=42)
    # fit the model
    model.fit(X, y)
    # build a pandas Series of importances indexed by feature names
    importances = pd.Series(model.feature_importances_, index=X.columns)
    # sort and pick top 10 features
    importances = importances.sort_values(ascending=False).head(10)
    # plot barplot of importances
    plt.figure(figsize=(8, 5))  # figure size
    sns.barplot(x=importances.values, y=importances.index, palette=sns.color_palette("Blues_r", len(importances)))
    plt.title("Top 10 Feature Importances (Random Forest)")  # title
    plt.xlabel("Importance Score")  # x-axis label
    plt.tight_layout()  # layout adjust
    plt.show()  # show plot
