import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier,export_graphviz
from sklearn.preprocessing import LabelEncoder
from sklearn import tree
from IPython.display import SVG,display
from graphviz import Source
import dtreeviz
from sklearn.tree import plot_tree

data = pd.read_excel(r"D:\spectrics\me\machine learning\(5) desicion tree\task\Task3_Ecommerce_Purchase_500_Rows.xlsx")

# print(data.head())
# print(data.info())
# print(data.describe())
# print(data.shape)

lb = LabelEncoder()
data['device_type'] = lb.fit_transform(data['device_type'])
data['bounce_rate_segment'] = lb.fit_transform(data['bounce_rate_segment'])
data['traffic_source'] = lb.fit_transform(data['traffic_source'])


x = data.drop('purchase_status',axis=1)
y = data['purchase_status']

# print(x[0:5])
# print(y[0:5])

from sklearn.model_selection import train_test_split
xtrain,xtest,ytrain,ytest = train_test_split(x,y,test_size=0.2,random_state=0)
# print(xtrain[0:5])
# print(ytrain[0:5])

desi = DecisionTreeClassifier(criterion='entropy',random_state=0,max_leaf_nodes=10)
desi.fit(xtrain,ytrain)

ypred = desi.predict(xtest)
# print(ypred[0:5])
# print(ytest[0:5]) 

acc = accuracy_score(ytest,ypred)*100
# print(acc)

plt.figure(figsize=(3,8))
plot_tree(desi,feature_names=xtrain.columns,class_names=['0','1'],filled=True,rounded=True,fontsize=10)
plt.show()









