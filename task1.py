import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_excel(r"D:\spectrics\me\machine learning\(5) desicion tree\task\Task1_Retail_Sales_500_Rows (1).xlsx")

# print(data.head())
# print(data.info())
# print(data.shape)
# print(data.describe())

x = data.drop("sales_next_month", axis=1)
y = data["sales_next_month"]

from sklearn.model_selection import train_test_split
xtrain,xtest,ytrain,ytest = train_test_split(x,y,train_size=0.8,random_state=0)


from sklearn.linear_model import LinearRegression
# regressor = LinearRegression()
# regressor.fit(xtrain,ytrain)

# ypred = regressor.predict(xtest)
# print(ypred[0:5])

# print(ytest[0:5])
# from sklearn.metrics import mean_squared_error,r2_score

# print(mean_squared_error(ypred,ytest))

# print(r2_score(ypred,ytest))

# nms = ypred[0]
# print("next month sale: ", nms)


# from sklearn.tree import DecisionTreeRegressor
# from sklearn.metrics import accuracy_score,r2_score,mean_squared_error
# deci = DecisionTreeRegressor()
# deci.fit(xtrain,ytrain)
# dtpred = deci.predict(xtest)
# print(dtpred[0:5])

# print(ytest[0:5])


# print(mean_squared_error(dtpred,ytest))

# print(r2_score(dtpred,ytest))

# nms = dtpred[0]
# print("next month sale: ",dtpred)

















