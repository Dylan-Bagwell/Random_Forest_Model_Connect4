'Author: Dylan Bagwell'
'Created: 04/10/2025 '
'Last Modified: 05/01/2025'
'Description: Machine Intelligence using RF Classifer to predict the winner of completed Connect 4 games.'
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import confusion_matrix, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

#https://scikit-learn.org/stable/modules/ensemble.html#forest reference
#https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html#sklearn.ensemble.RandomForestClassifier reference

# dataset
df = pd.read_csv("c4_game_database.csv")

# Drop any rows with missing values
df = df.dropna()

# Define features (columns 1-42) and target (column 43)
x = df.drop(columns=["winner"])  # All columns except 'winner'
y = df["winner"]  # Target column

# Split the data into training and testing sets
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42,shuffle=True)


# Train a Random Forest Classifier
print("\nTraining Random Forest...")
start_time = time.time()
rf_model = RandomForestClassifier(n_estimators = 100, max_depth = None, min_samples_split = 2, random_state = 42,max_features = 0.5)
rf_model.fit(x_train, y_train)
end_time = time.time()
print("Runtime for Random Forest:", end_time - start_time)

# Calculate results of the model along with f1 score and classification report
y_pred = rf_model.predict(x_test)
print("Random Forest Classification Report:\n", classification_report(y_test, y_pred))
f1 = f1_score(y_test, y_pred,average= 'macro')
print("Random Forest F1 Score (Macro):", f1)


# Generate the confusion matrix 
conf_matrix = confusion_matrix(y_test, y_pred, labels=[-1, 0, 1])


# Plot the confusion matrix with weighted shading
fig, ax = plt.subplots(figsize=(8, 6))
im = ax.imshow(conf_matrix, interpolation='nearest', cmap='Blues')  #Use the custom colormap was cmap=cmap took out norm=norm
ax.figure.colorbar(im, ax=ax)  # Adds a colorbar to Graph

# Add labels to Graph
true_labels = ['Player 2', 'Draw', 'Player 1']  # true result labels
predicted_labels = ['Player 2 (Predicted)', 'Draw (Predicted)', 'Player 1 (Predicted)']  # Predicted values labels
ax.set(
    xticks=np.arange(conf_matrix.shape[1]),
    yticks=np.arange(conf_matrix.shape[0]),
    xticklabels=predicted_labels,
    yticklabels=true_labels,
    title="Connect 4 Confusion Matrix",
    ylabel="True Results",
    xlabel="Predicted Results",
)

# Rotate the tick labels and set their alignment
plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

# Values in the confusion matrix 
fmt = 'd'
for i in range(conf_matrix.shape[0]):
    for j in range(conf_matrix.shape[1]):
        ax.text(j, i, format(conf_matrix[i, j], fmt),
                ha="center", va="center",
                color="black")  # Keep text color black for visibility

#Displays the confusion matrix and ensures it fits well in window
plt.tight_layout()
plt.show()