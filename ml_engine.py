import numpy as np  # numerical operations
import pandas as pd  # data manipulation
from sklearn.model_selection import train_test_split  # splitting dataset
from sklearn.preprocessing import StandardScaler  # feature scaling
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    mean_squared_error,
    r2_score
)
from sklearn.linear_model import LinearRegression, LogisticRegression  # regression and logistic
from sklearn.neighbors import KNeighborsClassifier  # KNN classifier
from sklearn.tree import DecisionTreeClassifier  # decision tree classifier
from sklearn.ensemble import RandomForestClassifier  # random forest classifier
from sklearn.svm import SVC  # support vector classifier
from sklearn.cluster import KMeans  # KMeans clustering
import warnings  # warnings control

# suppress harmless warnings to keep output clean
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


def preprocess_data(df, target_col):
    """Split data into X, y and scale numeric features."""
    # create feature matrix by dropping the target column
    X = df.drop(columns=[target_col])
    # create target vector
    y = df[target_col]
    # convert categorical columns to dummy variables
    X = pd.get_dummies(X, drop_first=True)
    # initialize a StandardScaler
    scaler = StandardScaler()
    # fit and transform the features to scaled numpy array
    X_scaled = scaler.fit_transform(X)
    # return scaled features, target series, and scaler instance
    return X_scaled, y, scaler


def run_linear_regression(df, target_col):
    """Train and evaluate a linear regression model; return rmse and r2."""
    # preprocess data and get scaled features
    X_scaled, y, _ = preprocess_data(df, target_col)
    # split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )
    # initialize LinearRegression model
    model = LinearRegression()
    # fit model on training data
    model.fit(X_train, y_train)
    # predict on test data
    y_pred = model.predict(X_test)
    # compute root mean squared error
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    # compute R^2 score
    r2 = r2_score(y_test, y_pred)
    # return results in a dictionary
    return {"model": model, "rmse": rmse, "r2": r2}


def run_logistic_regression(df, target_col):
    """Train logistic regression and return accuracy, confusion matrix and report."""
    # preprocess and scale
    X_scaled, y, _ = preprocess_data(df, target_col)
    # split while stratifying by target for balanced classes
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    # initialize logistic regression with higher max_iter
    model = LogisticRegression(max_iter=1000)
    # fit model
    model.fit(X_train, y_train)
    # predict on test set
    y_pred = model.predict(X_test)
    # compute accuracy
    acc = accuracy_score(y_test, y_pred)
    # compute confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    # produce classification report as a dictionary (zero_division handled)
    cr = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    # return dictionary of results
    return {
        "model": model,
        "accuracy": acc,
        "confusion_matrix": cm,
        "report": cr,
        "X_test": X_test,
        "y_test": y_test,
    }


def run_knn(df, target_col, n_neighbors=5):
    """Train KNN classifier and return accuracy and confusion matrix."""
    # preprocess and scale
    X_scaled, y, _ = preprocess_data(df, target_col)
    # stratified split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    # initialize KNeighborsClassifier
    model = KNeighborsClassifier(n_neighbors=n_neighbors)
    # fit model
    model.fit(X_train, y_train)
    # predict
    y_pred = model.predict(X_test)
    # compute accuracy
    acc = accuracy_score(y_test, y_pred)
    # compute confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    # return results
    return {
        "model": model,
        "accuracy": acc,
        "confusion_matrix": cm,
        "X_test": X_test,
        "y_test": y_test,
    }


def run_decision_tree(df, target_col):
    """Train Decision Tree classifier and return accuracy and confusion matrix."""
    # preprocess and scale
    X_scaled, y, _ = preprocess_data(df, target_col)
    # stratified split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    # initialize DecisionTreeClassifier
    model = DecisionTreeClassifier(random_state=42)
    # fit model
    model.fit(X_train, y_train)
    # predict
    y_pred = model.predict(X_test)
    # compute accuracy
    acc = accuracy_score(y_test, y_pred)
    # confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    # return results
    return {
        "model": model,
        "accuracy": acc,
        "confusion_matrix": cm,
        "X_test": X_test,
        "y_test": y_test,
    }


def run_random_forest(df, target_col, n_estimators=100):
    """Train Random Forest classifier and return accuracy and confusion matrix."""
    # preprocess and scale
    X_scaled, y, _ = preprocess_data(df, target_col)
    # stratified split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    # initialize RandomForestClassifier
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=42)
    # fit model
    model.fit(X_train, y_train)
    # predict
    y_pred = model.predict(X_test)
    # compute accuracy
    acc = accuracy_score(y_test, y_pred)
    # confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    # return results
    return {
        "model": model,
        "accuracy": acc,
        "confusion_matrix": cm,
        "X_test": X_test,
        "y_test": y_test,
    }


def run_svm(df, target_col):
    """Train SVM classifier and return accuracy and confusion matrix."""
    # preprocess and scale
    X_scaled, y, _ = preprocess_data(df, target_col)
    # stratified split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    # initialize SVC with probability=True to allow probability estimates (if needed)
    model = SVC(kernel="rbf", probability=True)
    # fit model
    model.fit(X_train, y_train)
    # predict
    y_pred = model.predict(X_test)
    # compute accuracy
    acc = accuracy_score(y_test, y_pred)
    # confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    # return results
    return {
        "model": model,
        "accuracy": acc,
        "confusion_matrix": cm,
        "X_test": X_test,
        "y_test": y_test,
    }


def run_kmeans(df, n_clusters=2):
    """Run KMeans clustering on the dataframe (all columns used as features)."""
    # convert categorical to dummies
    X = pd.get_dummies(df, drop_first=True)
    # scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    # initialize KMeans with explicit n_init to avoid future warnings
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    # fit-predict returns cluster labels
    labels = model.fit_predict(X_scaled)
    # create a copy of original df and add cluster labels
    df_result = df.copy()
    df_result["Cluster"] = labels
    # return relevant results including labels and centers
    return {
        "model": model,
        "cluster_centers": model.cluster_centers_,
        "labels": labels,
        "result_df": df_result,
    }


def compare_all_models(df, target_col):
    """Train several classification models and return a DataFrame with accuracies."""
    # preprocess and scale
    X_scaled, y, _ = preprocess_data(df, target_col)
    # stratified split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    # dictionary of models to compare
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "KNN": KNeighborsClassifier(),
        "Decision Tree": DecisionTreeClassifier(),
        "Random Forest": RandomForestClassifier(),
        "SVM": SVC(kernel="rbf"),
    }
    results = []  # list to collect model results
    # iterate through models, fit and evaluate
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        results.append({"Model": name, "Accuracy": round(acc, 3)})
    # convert list of results to pandas DataFrame and return
    df_results = pd.DataFrame(results)
    return df_results
