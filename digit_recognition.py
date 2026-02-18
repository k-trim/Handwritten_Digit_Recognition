from keras.datasets import mnist
import numpy
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

(x_train, y_train), (x_test, y_test) = mnist.load_data()

print(type(x_train))
print(type(y_train))
print(x_train.shape)
print(y_train.shape)

# flatten images, now has 784 features
x_train = x_train.reshape(60000, 784)
x_test = x_test.reshape(10000, 784)




x_train = x_train / 255.0
x_test = x_test / 255.0

svm_model = SVC(
    kernel='rbf',
    C=10,
    gamma='scale'
)

x_train_small = x_train[:25000]
y_train_small = y_train[:25000]
svm_model.fit(x_train_small, y_train_small)

y_pred = svm_model.predict(x_test)

accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

print("\nClassification Report: ")
print(classification_report(y_test, y_pred))