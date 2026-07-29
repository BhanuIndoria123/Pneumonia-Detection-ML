# Import Libraries
import os
import cv2
import joblib
import numpy as np
import matplotlib.pyplot as plt


from skimage.feature import hog

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score,confusion_matrix,classification_report)

# Dataset Path
train_path=(r"C:\Users\Bhanu\OneDrive\Pneumonia_Detection\chest_xray\train")

# Create Lists
images=[]
labels=[]

# Load Dataset
for category in ["NORMAL","PNEUMONIA"]:
    folder=os.path.join(train_path,category)

    label= 0 if category =="NORMAL" else 1

    for file in os.listdir(folder):
        img_path=os.path.join(folder,file)
        image=cv2.imread(img_path)

        if image is None:
            continue

        image=cv2.resize(image,(128,128))

        image=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)


        feature=hog(
            image,
            orientations=9,
            pixels_per_cell=(8,8),
            cells_per_block=(2,2),
            visualize=False
        )

        images.append(feature)
        labels.append(label)

# Convert into Array

x=np.array(images)
y=np.array(labels)

print(x.shape)
print(y.shape)

# Train Test Split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42,stratify=y)

# Create Model
model=RandomForestClassifier(
    n_estimators=100,
    random_state=42)

# Train Model
model.fit(x_train,y_train)

# prediction
prediction=model.predict(x_test)

# Accuracy
accuracy=accuracy_score(y_test,prediction)
print("Accuracy",accuracy)

# Classification Report 
print(classification_report(y_test,prediction))

# Confusion Matrix
cm=confusion_matrix(y_test,prediction)
print(cm)

# Save the Model
joblib.dump(model,"pneumonia_model.joblib")
print("Model Saved")

# load model
model=joblib.load("Pnuemonia_model.joblib")
