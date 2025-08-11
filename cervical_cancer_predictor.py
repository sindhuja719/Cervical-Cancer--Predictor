from tkinter import *
import pandas as pd
from tkinter import filedialog
import matplotlib.pyplot as plt
from tkinter import ttk
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
import seaborn as sns
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.feature_selection import RFE
import numpy as np

# Initialize main Tkinter window
main = Tk()
main.title("Prediction Of Cervical Cancer Using SMOTE and RFERF")
main.geometry("1300x1200")

# Define global variables
global filename
global features, X, Y, dataset
global X_train, X_test, y_train, y_test, rfe, clf

# Upload function
def upload():
    global filename
    global dataset
    filename = filedialog.askopenfilename(initialdir="Dataset")
    text.delete('1.0', END)
    text.insert(END, filename + " loaded\n")
    dataset = pd.read_csv(filename)
    text.insert(END, 'Dataset size: \n\n')
    text.insert(END, 'Total Rows : ' + str(dataset.shape[0]) + "\n")
    text.insert(END, 'Total Columns : ' + str(dataset.shape[1]) + "\n\n")
    text.insert(END, 'Dataset Samples\n\n')
    text.insert(END, str(dataset.head()) + "\n\n")
    text.update_idletasks()
    label = dataset.groupby('Biopsy').size()
    label.plot(kind="bar", color='skyblue')
    plt.title("Class Distribution (Before SMOTE)")
    plt.xlabel("Biopsy Label")
    plt.ylabel("Count")
    plt.show()

# Preprocessing function
def preprocess():
    global dataset
    text.delete('1.0', END)
    dataset.fillna(0, inplace=True)
    unique, counts = np.unique(dataset['Biopsy'], return_counts=True)
    text.insert(END, "Number of Class labels & its count found in dataset before applying SMOTE\n\n")
    text.insert(END, f"Class Label {unique[0]} found in dataset {counts[0]}\n")
    text.insert(END, f"Class Label {unique[1]} found in dataset {counts[1]}\n")

# SMOTE Balancing function
def smoteBalancing():
    global X_train, X_test, y_train, y_test
    global dataset, X, Y
    text.delete('1.0', END)
    Y = dataset.values[:, dataset.shape[1] - 1]
    dataset.drop(['Biopsy'], axis=1, inplace=True)
    X = dataset.values
    sm = SMOTE(random_state=42)
    X, Y = sm.fit_resample(X, Y)
    unique, counts = np.unique(Y, return_counts=True)
    text.insert(END, "Class label distribution after SMOTE:\n\n")
    text.insert(END, f"Class Label {unique[0]} count: {counts[0]}\n")
    text.insert(END, f"Class Label {unique[1]} count: {counts[1]}\n\n")

# Feature selection using RFE
def featuresSelection():
    global dataset, X, Y, rfe
    global X_train, X_test, y_train, y_test
    text.delete('1.0', END)
    text.insert(END, f"Features before RFE: {X.shape[1]}\n")
    rfe = RFE(estimator=DecisionTreeClassifier(), n_features_to_select=20)
    rfe.fit(X, Y)
    X = rfe.transform(X)
    text.insert(END, f"Features after RFE: {X.shape[1]}\n\n")
    text.insert(END, "Train/test split: 80% / 20%\n\n")
    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2)
    text.insert(END, f"Training records: {X_train.shape[0]}\n")

# Train stacked model
def trainStacked():
    text.delete('1.0', END)
    global X_train, X_test, y_train, y_test, clf
    estimators = [('rf', RandomForestClassifier(n_estimators=10, random_state=42)),
                  ('dt', DecisionTreeClassifier()),
                  ('knn', KNeighborsClassifier(n_neighbors=2))]
    clf = StackingClassifier(estimators=estimators, final_estimator=LogisticRegression())
    clf.fit(X_train, y_train)
    predict = clf.predict(X_test)
    p = precision_score(y_test, predict, average='macro') * 100
    r = recall_score(y_test, predict, average='macro') * 100
    f = f1_score(y_test, predict, average='macro') * 100
    a = accuracy_score(y_test, predict) * 100
    text.insert(END, f'Stacking Ensemble Accuracy: {a:.2f}%\n')
    text.insert(END, f'Precision: {p:.2f}%\n')
    text.insert(END, f'Recall: {r:.2f}%\n')
    text.insert(END, f'F1 Score: {f:.2f}%\n\n')
    text.update_idletasks()

    LABELS = ['Normal', 'Cervical Cancer']
    conf_matrix = confusion_matrix(y_test, predict)
    plt.figure(figsize=(6, 6))
    ax = sns.heatmap(conf_matrix, xticklabels=LABELS, yticklabels=LABELS, annot=True, cmap="Blues", fmt="g")
    ax.set_ylim([0, 2])
    plt.title("Confusion Matrix")
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.show()

# Predict using test file
def predict():
    text.delete('1.0', END)
    global clf, rfe, dataset
    testfile = "cervical_cancer_test_data.3.csv"
    try:
        test_data = pd.read_csv(testfile)
        if 'Biopsy' in test_data.columns:
            test_data.drop(['Biopsy'], axis=1, inplace=True)
        test_data.fillna(0, inplace=True)
        train_cols = dataset.columns
        test_data = test_data[train_cols]
        test_data = rfe.transform(test_data)
        predictions = clf.predict(test_data)
        for i in range(len(predictions)):
            result = "NORMAL" if predictions[i] == 0 else "CERVICAL CANCER"
            text.insert(END, f"TEST #{i+1} → {result}\n\n")
    except Exception as e:
        text.insert(END, f"Prediction error: {e}\n")

# Close function
def close():
    main.destroy()

# ================= UI SETUP =================
main.config(bg='#f0f7ff')

font = ('Helvetica', 16, 'bold')
title = Label(main, text='Prediction Of Cervical Cancer Using SMOTE and RFERF')
title.config(bg='#d6ecfa', fg='#1f3a93', font=font, height=3, width=120)
title.place(x=0, y=5)

font1 = ('Helvetica', 12)
text = Text(main, height=30, width=100, bg="white", fg="#2c3e50", font=font1)
scroll = Scrollbar(text)
text.configure(yscrollcommand=scroll.set)
text.place(x=400, y=100)

button_font = ('Helvetica', 11, 'bold')
button_bg = "#e0e0e0"
button_fg = "black"

uploadButton = Button(main, text="Upload Cervical Cancer Dataset", command=upload, font=button_font, bg=button_bg, fg=button_fg)
uploadButton.place(x=50, y=100)

processButton = Button(main, text="Preprocess Dataset", command=preprocess, font=button_font, bg=button_bg, fg=button_fg)
processButton.place(x=50, y=150)

smoteButton = Button(main, text="Data Balancing using SMOTE", command=smoteBalancing, font=button_font, bg=button_bg, fg=button_fg)
smoteButton.place(x=50, y=200)

featuresButton = Button(main, text="Feature selection using RFERF", command=featuresSelection, font=button_font, bg=button_bg, fg=button_fg)
featuresButton.place(x=50, y=250)

stackedButton = Button(main, text="Train Stacked Ensemble Algorithm", command=trainStacked, font=button_font, bg=button_bg, fg=button_fg)
stackedButton.place(x=50, y=300)

predictButton = Button(main, text="Predict Cancer from Test Data", command=predict, font=button_font, bg=button_bg, fg=button_fg)
predictButton.place(x=50, y=350)

exitButton = Button(main, text="Exit", command=close, font=button_font, bg="#c0392b", fg="black")
exitButton.place(x=50, y=400)

main.mainloop()
