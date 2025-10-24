# main.py (UPDATED GUI layout, Treeview append behavior, theme colors)
# Each line has a short English comment as requested.

import tkinter as tk  # import tkinter main module
from tkinter import filedialog, messagebox, ttk  # import filedialog, messagebox and themed widgets
import pandas as pd  # pandas for CSV reading
from datetime import datetime  # timestamp for results

# import ML functions from ml_engine module
from ml_engine import (
    run_linear_regression,
    run_logistic_regression,
    run_knn,
    run_decision_tree,
    run_random_forest,
    run_svm,
    run_kmeans,
    compare_all_models
)

# import plotting functions from viz module
from viz import (
    plot_confusion_matrix,
    plot_kmeans_clusters,
    plot_model_comparison,
    plot_correlation_heatmap,
    plot_target_distribution,
    plot_feature_importance,
    plot_gender_vs_target,
    plot_age_vs_cholesterol
)

# Create main application window
root = tk.Tk()  # initialize main Tk window
root.title("Heart Disease Prediction Tool")  # set window title
root.state('zoomed') 

# Theme colors (blue, white, light blue) as requested
BG_COLOR = "#e6f0ff"  # very light blue background
FRAME_BG = "#ffffff"  # white for frames
ACCENT = "#2b66c3"  # deep blue accent for buttons/labels
BTN_HOVER = "#1f4fa3"  # darker blue for hover state (if used)

# apply background color to root
root.configure(bg=BG_COLOR)  # set root background color

# initialize dataset variable
df = None  # will hold the pandas DataFrame once CSV is loaded

# Header Banner 
header = tk.Label(root, text="Disease Prediction Tool",
                  bg=ACCENT, fg="white", font=("Arial", 18, "bold"), pady=10)
header.pack(fill="x")


# Helper UI styling
style = ttk.Style()  # create ttk style object
style.theme_use('clam')  # use clam theme for more styling control
# configure Treeview heading style to match theme
style.configure("Treeview.Heading", font=("Arial", 10, "bold"), background=ACCENT, foreground="white")
style.configure("Treeview", font=("Consolas", 10), background="white", fieldbackground="white")
# configure Combobox style font
style.configure("TCombobox", fieldbackground="white", background="white", padding=5)

# Upload CSV 
def load_csv():
    """Open file dialog to load CSV and update UI when file is loaded."""
    global df  # use global df variable
    # show file dialog limited to csv files
    file_path = filedialog.askopenfilename(filetypes=[("CSV Files", "*.csv")])
    if file_path:
        try:
            # read csv into pandas DataFrame
            df = pd.read_csv(file_path)
            # show success message with shape info
            messagebox.showinfo("File Loaded", f"Dataset Loaded Successfully!\nShape: {df.shape}")
            # update label to show selected file path (shortened)
            lbl_file.config(text=file_path)
            # update target dropdown options based on dataframe columns
            update_target_dropdown()
            # enable controls after loading
            cmb_algo.config(state="readonly")
            cmb_target.config(state="readonly")
            btn_train.config(state="normal")
            btn_graph.config(state="normal")
            btn_compare.config(state="normal")
            btn_insights.config(state="normal")
        except Exception as e:
            # show error if reading fails
            messagebox.showerror("Error loading CSV", str(e))

# Update Target Dropdown 
def update_target_dropdown():
    """Populate the target combobox with dataframe columns."""
    if df is not None:
        columns = list(df.columns)  # list of column names
        cmb_target['values'] = columns  # set combobox values
        if columns:
            cmb_target.current(0)  # default to first column

# format confusion matrix 
def format_confusion_matrix(cm):
    """Convert confusion matrix numpy array into a neat string."""
    try:
        rows = []
        for r in cm:
            rows.append("  ".join(str(int(x)) for x in r))
        return "\n".join(rows)
    except Exception:
        return str(cm)

# Train Selected Algorithm
def train_model():
    """Train the selected algorithm on loaded dataframe and append results to Treeview."""
    if df is None:
        messagebox.showwarning("Error", "Please upload a dataset first!")
        return

    target_col = cmb_target.get()  # get selected target column
    algo = cmb_algo.get()  # get selected algorithm

    if not target_col or not algo:
        messagebox.showwarning("Error", "Please select target column and algorithm!")
        return

    try:
        # prepare a timestamp for this result entry
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        metrics_str = ""  # will hold a summary string of metrics to show in Treeview

        # handle Linear Regression separately (regression metrics)
        if algo == "Linear Regression":
            # check target numeric type to avoid failure
            if not pd.api.types.is_numeric_dtype(df[target_col]):
                messagebox.showerror("Error", "Target column must be numeric for Linear Regression.")
                return
            result = run_linear_regression(df, target_col)  # run linear regression
            metrics_str = f"RMSE: {result['rmse']:.3f} | R2: {result['r2']:.3f}"
            # also display model info in text output area
            txt_output.insert(tk.END, f"{ts} | Linear Regression -> {metrics_str}\n\n")

        # classification models producing accuracy and confusion matrix
        elif algo == "Logistic Regression":
            result = run_logistic_regression(df, target_col)
            cm_str = format_confusion_matrix(result.get('confusion_matrix'))
            metrics_str = f"Acc: {result['accuracy']:.3f} | CM:\n{cm_str}"
            txt_output.insert(tk.END, f"{ts} | Logistic Regression -> Accuracy: {result['accuracy']:.3f}\nConfusion Matrix:\n{cm_str}\n\n")

        elif algo == "KNN":
            result = run_knn(df, target_col)
            cm_str = format_confusion_matrix(result.get('confusion_matrix'))
            metrics_str = f"Acc: {result['accuracy']:.3f} | CM:\n{cm_str}"
            txt_output.insert(tk.END, f"{ts} | KNN -> Accuracy: {result['accuracy']:.3f}\nConfusion Matrix:\n{cm_str}\n\n")

        elif algo == "Decision Tree":
            result = run_decision_tree(df, target_col)
            cm_str = format_confusion_matrix(result.get('confusion_matrix'))
            metrics_str = f"Acc: {result['accuracy']:.3f} | CM:\n{cm_str}"
            txt_output.insert(tk.END, f"{ts} | Decision Tree -> Accuracy: {result['accuracy']:.3f}\nConfusion Matrix:\n{cm_str}\n\n")

        elif algo == "Random Forest":
            result = run_random_forest(df, target_col)
            cm_str = format_confusion_matrix(result.get('confusion_matrix'))
            metrics_str = f"Acc: {result['accuracy']:.3f} | CM:\n{cm_str}"
            txt_output.insert(tk.END, f"{ts} | Random Forest -> Accuracy: {result['accuracy']:.3f}\nConfusion Matrix:\n{cm_str}\n\n")

        elif algo == "SVM":
            result = run_svm(df, target_col)
            cm_str = format_confusion_matrix(result.get('confusion_matrix'))
            metrics_str = f"Acc: {result['accuracy']:.3f} | CM:\n{cm_str}"
            txt_output.insert(tk.END, f"{ts} | SVM -> Accuracy: {result['accuracy']:.3f}\nConfusion Matrix:\n{cm_str}\n\n")

        elif algo == "K-Means":
            # k-means doesn't use target column; clustering only
            result = run_kmeans(df)
            centers = result.get('cluster_centers')
            labels = result.get('labels')
            metrics_str = f"Clusters: {len(centers)} | Sample labels: {labels[:10].tolist() if hasattr(labels, 'tolist') else labels[:10]}"
            txt_output.insert(tk.END, f"{ts} | K-Means -> {metrics_str}\n\n")

        else:
            messagebox.showinfo("Note", "Invalid algorithm selected.")
            return

        # Insert a new row into the Treeview without clearing previous rows (append behavior)
        tree.insert("", "end", values=(ts, algo, metrics_str))

        # ensure the Treeview scrolls to the newly inserted item
        children = tree.get_children()
        if children:
            tree.see(children[-1])

    except Exception as e:
        # catch and show any runtime exceptions
        messagebox.showerror("Error", str(e))


# Show Graph 
def show_graph():
    """Plot appropriate graph depending on selected algorithm."""
    if df is None:
        messagebox.showwarning("Error", "Please upload dataset first!")
        return

    algo = cmb_algo.get()  # get selected algorithm
    target_col = cmb_target.get()  # get selected target column

    # for classification models that produce confusion matrix
    if algo in ["Logistic Regression", "KNN", "Decision Tree", "Random Forest", "SVM"]:
        algo_funcs = {
            "Logistic Regression": run_logistic_regression,
            "KNN": run_knn,
            "Decision Tree": run_decision_tree,
            "Random Forest": run_random_forest,
            "SVM": run_svm
        }
        try:
            # run the chosen algorithm to get confusion matrix
            result = algo_funcs[algo](df, target_col)
            cm = result.get('confusion_matrix', None)
            if cm is not None:
                plot_confusion_matrix(cm, algo)  # plot confusion matrix
            else:
                messagebox.showinfo("Note", "Confusion matrix not available for this model.")
        except Exception as e:
            messagebox.showerror("Error plotting graph", str(e))

    elif algo == "K-Means":
        try:
            result = run_kmeans(df)
            numeric_cols = df.select_dtypes(include='number').columns.tolist()
            if len(numeric_cols) >= 2:
                plot_kmeans_clusters(df, numeric_cols[0], numeric_cols[1], result['labels'])
            else:
                messagebox.showinfo("Note", "Not enough numeric columns to plot clusters.")
        except Exception as e:
            messagebox.showerror("Error plotting K-Means", str(e))

    else:
        messagebox.showinfo("Note", "Graph not available for this selection.")


#  Compare Models
def compare_models():
    """Compare accuracies for multiple classification models and show results."""
    if df is None:
        messagebox.showwarning("Error", "Please upload dataset first!")
        return
    target_col = cmb_target.get()
    if not target_col:
        messagebox.showwarning("Error", "Please select target column!")
        return

    try:
        # get a DataFrame comparing model accuracies
        result_df = compare_all_models(df, target_col)
        # append a textual summary to the output Text widget
        txt_output.insert(tk.END, f"Model comparison results:\n{result_df.to_string(index=False)}\n\n")
        # plot the bar chart for comparison
        plot_model_comparison(result_df)
    except Exception as e:
        messagebox.showerror("Error", str(e))


# Data Insights Give Multiple Plots
def show_data_insights():
    """Show a set of exploratory plots to gain insights from the dataset."""
    if df is None:
        messagebox.showwarning("Error", "Please upload dataset first!")
        return

    target_col = cmb_target.get()
    if not target_col:
        messagebox.showwarning("Error", "Please select target column!")
        return

    try:
        # call visualization functions one after another
        plot_target_distribution(df, target_col)
        plot_correlation_heatmap(df)
        plot_age_vs_cholesterol(df)
        plot_gender_vs_target(df, gender_col='sex', target_col=target_col)
        plot_feature_importance(df, target_col)
    except Exception as e:
        messagebox.showerror("Error showing insights", str(e))


# GUI COMPONENTS 

# --- MENU BAR ---
menubar = tk.Menu(root)
root.config(menu=menubar)

file_menu = tk.Menu(menubar, tearoff=0)
file_menu.add_command(label="Upload CSV", command=load_csv)
file_menu.add_separator()
file_menu.add_command(label="Exit", command=root.quit)
menubar.add_cascade(label="File", menu=file_menu)

help_menu = tk.Menu(menubar, tearoff=0)
help_menu.add_command(label="About", command=lambda: messagebox.showinfo(
    "About", "Heart Disease Prediction Tool\nVersion 1.0\nDeveloped by <Danish Khatri>"))
menubar.add_cascade(label="Help", menu=help_menu)


# top frame for upload button and file label
frame_top = tk.Frame(root, bg=FRAME_BG, padx=10, pady=10)  # create top frame with padding
frame_top.pack(pady=15, fill="x", padx=20)  # pack with horizontal fill

# Upload CSV button (label changed as requested)
btn_upload = tk.Button(frame_top, text="Upload CSV", command=load_csv, font=("Arial", 12),
                       bg=ACCENT, fg="white", activebackground=BTN_HOVER)  # create upload button
btn_upload.grid(row=0, column=0, padx=10, sticky="w")  # align left inside frame

lbl_file = tk.Label(frame_top, text="No file selected", fg="gray", bg=FRAME_BG)  # label showing selected file
lbl_file.grid(row=0, column=1, padx=10, sticky="w")  # align left

# selection frame for target + algorithm aligned left as requested
frame_select = tk.Frame(root, bg=BG_COLOR, padx=10, pady=10)  # frame with background matching root
frame_select.pack(pady=10, fill="x", padx=20)  # pack with horizontal fill

# Target Column label and combobox aligned left
tk.Label(frame_select, text="Target Column:", font=("Arial", 12), bg=BG_COLOR).grid(row=0, column=0, padx=5, sticky="w")
cmb_target = ttk.Combobox(frame_select, width=25, state="disabled")  # combobox disabled until file loaded
cmb_target.grid(row=0, column=1, padx=10, sticky="w")

# Select Algorithm label and combobox placed after target and left-aligned
tk.Label(frame_select, text="Select Algorithm:", font=("Arial", 12), bg=BG_COLOR).grid(row=0, column=2, padx=20, sticky="w")
cmb_algo = ttk.Combobox(frame_select, width=30, state="disabled", values=[
    "Linear Regression",
    "Logistic Regression",
    "KNN",
    "Decision Tree",
    "Random Forest",
    "SVM",
    "K-Means"
])
cmb_algo.grid(row=0, column=3, padx=10, sticky="w")
cmb_algo.current(1)  # default to Logistic Regression (index 1)

# Buttons frame to hold all 4 buttons horizontally aligned in one row
frame_buttons = tk.Frame(root, bg=BG_COLOR, pady=10)
frame_buttons.pack(pady=5, fill="x", padx=20)

# Train Model button
btn_train = tk.Button(frame_buttons, text="Train Model", bg="#2b66c3", fg="white", font=("Arial", 12),
                      command=train_model, state="disabled")
btn_train.grid(row=0, column=0, padx=8, ipadx=10, sticky="w")

# Show Graph button
btn_graph = tk.Button(frame_buttons, text="Show Graph", bg="#2b66c3", fg="white", font=("Arial", 12),
                      command=show_graph, state="disabled")
btn_graph.grid(row=0, column=1, padx=8, ipadx=10, sticky="w")

# Compare All Models button
btn_compare = tk.Button(frame_buttons, text="Compare All Models", bg="#2b66c3", fg="white", font=("Arial", 12),
                        command=compare_models, state="disabled")
btn_compare.grid(row=0, column=2, padx=8, ipadx=10, sticky="w")

# Show Data Insights button
btn_insights = tk.Button(frame_buttons, text="Show Data Insights", bg="#2b66c3", fg="white", font=("Arial", 12),
                          command=show_data_insights, state="disabled")
btn_insights.grid(row=0, column=3, padx=8, ipadx=10, sticky="w")

# Results label
tk.Label(root, text="Results (appended):", font=("Arial", 14, "bold"), bg=BG_COLOR).pack(pady=(15, 5), anchor="w", padx=20)

# Treeview to show appended results without erasing previous ones
tree_frame = tk.Frame(root, bg=BG_COLOR, padx=10, pady=5)  # frame for treeview
tree_frame.pack(fill="both", expand=False, padx=20)

# define columns: Timestamp, Algorithm, Metrics
cols = ("Timestamp", "Algorithm", "Metrics")
tree = ttk.Treeview(tree_frame, columns=cols, show="headings", height=6)  # create treeview widget
# configure headings
tree.heading("Timestamp", text="Timestamp")
tree.heading("Algorithm", text="Algorithm")
tree.heading("Metrics", text="Metrics")
# set column widths
tree.column("Timestamp", width=160, anchor="w")
tree.column("Algorithm", width=140, anchor="w")
tree.column("Metrics", width=760, anchor="w")
# add vertical scrollbar for treeview
vsb = ttk.Scrollbar(tree_frame, orient="vertical", command=tree.yview)
tree.configure(yscrollcommand=vsb.set)
tree.grid(row=0, column=0, sticky="nsew")
vsb.grid(row=0, column=1, sticky="ns")
# allow frame to expand properly
tree_frame.grid_rowconfigure(0, weight=1)
tree_frame.grid_columnconfigure(0, weight=1)

# Text widget for more detailed textual outputs (keeps appending)
txt_output = tk.Text(root, height=12, width=120, font=("Consolas", 10))
txt_output.pack(pady=10, padx=20, fill="both", expand=False)

# start Tk event loop
root.mainloop()  # start the GUI main loop
