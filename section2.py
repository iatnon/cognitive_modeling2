from re import L
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from sklearn import svm
from sklearn.metrics import accuracy_score


datadf = pd.read_csv('NeuralResponses_S2.txt')
labeldf = pd.read_csv('CategoryVectors.txt')

animatedf = datadf.where(labeldf['Var1'] == 1).dropna()
nonanimatedf= datadf.where(labeldf['Var1'] == 0).dropna()


voxelmean = datadf.mean(axis=0)

TRAINING_SIZE = 22
training_data = pd.concat([animatedf.head(TRAINING_SIZE), nonanimatedf.head(TRAINING_SIZE)])
training_labels = np.array([1]*TRAINING_SIZE + [-1]*TRAINING_SIZE)
testing_data = pd.concat([animatedf.tail(TRAINING_SIZE), nonanimatedf.tail(TRAINING_SIZE)])
testing_labels = np.array([1]*(TRAINING_SIZE) + [-1]*(TRAINING_SIZE))

diffrence = animatedf.head(TRAINING_SIZE).mean(axis=0) - nonanimatedf.head(TRAINING_SIZE).mean(axis=0)

clf = svm.SVC(kernel='linear')
clf.fit(training_data, training_labels)
prediction = clf.predict(testing_data)
print(prediction)
print(testing_labels)

accuracy = accuracy_score(testing_labels, prediction)
print("Accuracy:", accuracy)
# print(testing_data)
# print("Class weights:", clf.class_weight_)
#w = clf.dual_coef_
#print("Weights:", w)

#weights = np.dot(clf.dual_coef_, clf.support_vectors_)
weights = clf.coef_
weights = weights.flatten()

N_VOXELS_TO_PLOT = 20
weights_to_plot = weights[:N_VOXELS_TO_PLOT]
first20_voxels = diffrence[:N_VOXELS_TO_PLOT]



# plt.scatter(weights_to_plot, first20_voxels )

# plt.xlabel('Weights')
# plt.ylabel('Responses')
# plt.title(f'SVM Weights for the First {N_VOXELS_TO_PLOT} Voxels', fontsize=14)
# plt.grid(axis='y', linestyle=':')
# plt.savefig('B2.png')

pearson_corr = np.corrcoef(weights_to_plot, first20_voxels)[0, 1]
print(pearson_corr)