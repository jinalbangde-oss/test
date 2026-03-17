import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier,export_graphviz
from sklearn.metrics import accuracy_score

from sklearn import tree
from IPython.display import SVG,display
from graphviz import Source
import dtreeviz

from sklearn.tree import plot_tree

dataset = pd.read_excel(r"D:\spectrics\me\machine learning\(5) desicion tree\task\Task2_Employee_Performance_500_Rows (1).xlsx")

# print(dataset.head())
# print(dataset.shape)
# print(dataset.describe())
# print(dataset.info())

lb = LabelEncoder()
dataset['department'] = lb.fit_transform(dataset['department'])
# print(dataset['department'])


dataset = dataset.drop('employee_id',axis=1)
print(dataset.columns)


x = dataset.drop('performance_outcome',axis=1)
y = dataset['performance_outcome']
# print(x[0:5])
# print(y[0:5])

# print(dataset.head())

xtrain,xtest,ytrain,ytest = train_test_split(x,y,test_size=0.3,random_state=0)

dt = DecisionTreeClassifier(criterion='gini',max_leaf_nodes=5,random_state=0)
dt.fit(xtrain,ytrain)

ypred = dt.predict(xtest)

# print(ytest[0:5])
# print(ypred[0:5])

acc = accuracy_score(ytest,ypred)*100
# print(acc)

# print(dataset.iloc[-1])

plt.figure(figsize=(8,30))
plot_tree(dt, feature_names=xtrain.columns,class_names=['0','1'],filled=True,rounded=True,fontsize=10)
plt.show()










