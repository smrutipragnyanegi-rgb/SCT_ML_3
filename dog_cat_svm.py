import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

dataset_path = r"E:\skillcraft internship spn\SCT_ML_3\archive (2)\animals"

X = []
y = []

categories = ["cat", "dog"]

for label, category in enumerate(categories):
    folder_path = os.path.join(dataset_path, category)

    print("Reading:", folder_path)

    for file in os.listdir(folder_path):
        image_path = os.path.join(folder_path, file)

        img = cv2.imread(image_path)

        if img is not None:
            img = cv2.resize(img, (64, 64))
            img = img.flatten()

            X.append(img)
            y.append(label)

X = np.array(X)
y = np.array(y)

print("Total images:", len(X))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training images:", len(X_train))
print("Testing images:", len(X_test))

print("Training SVM model...")

model = SVC(kernel="linear")
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Cat", "Dog"]
    )
)
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Cat", "Dog"]
)

display.plot()
plt.title("Confusion Matrix - Cat vs Dog Classification")
plt.show()
# Predict a new image

image_path = r"C:\Users\priya brata negi\Downloads\cat.png"

img = cv2.imread(image_path)

if img is not None:
    img = cv2.resize(img, (64, 64))
    img = img.flatten()
    img = np.array([img])

    prediction = model.predict(img)

    if prediction[0] == 0:
        print("\nPredicted Class: Cat")
    else:
        print("\nPredicted Class: Dog")
else:
    print("\nImage not found!")
    