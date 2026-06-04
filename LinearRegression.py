import pandas as pd
from Train_test import train_test
import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error


df2= pd.DataFrame({
    "StudyHours":      [2, 3, 4, 5, 6, 7, 8, 9, 10, 10],
    "Attendance":      [60, 65, 70, 75, 80, 85, 90, 92, 95, 98],
    "Assignments":     [1, 2, 2, 3, 3, 4, 4, 5, 5, 6],
    "MockTestScore":   [40, 45, 50, 55, 60, 65, 70, 75, 80, 90],
    "Marks":      [45, 52, 58, 66, 72, 80, 87, 94, 100, 100]
})
# print(df2.columns)
df1 = pd.DataFrame({
    "StudyHours": [1,2,3,4,5,6,7,8,9,10],
    "Marks": [4,6,8,10,12,13,16,18,20,21]
})


class MyLinearRegression:
    def __init__ (self,lr=0.0001,epochs=1000):
        self.lr=lr
        self.epochs=epochs
        self.theta=np.array([])
        self.pred=None
        #self.loss=[]
        self.cost=[]

    # def fit(self, X,y):
    #     self.theta=np.zeros(X.shape[1]+1)
    #     X = X.copy()
    #     X.insert(0, "bias", 1)
    #     cols=X.columns
    #     # X=X.to_numpy()
    #     # y=y.to_numpy()
    #     for _ in range(self.epochs):
    #         self.pred= X @ self.theta
    #         self.cost.append(1/(2*len(y))*(((self.pred - y)**2).sum()))
            
    #         new_theta=[]
            
    #         for i, col in enumerate(cols):
    #             gradient = (1 / len(y)) * (((self.pred - y) * X[col]).sum())
    #             new_weight = self.theta[i] - (self.lr * gradient)
    #             new_theta.append(new_weight)

    #         # gradient = (1 / len(y)) * (X.T @ (self.pred - y))
    #         # self.theta = self.theta - self.lr * gradient
            
    #         self.theta=np.array(new_theta)
        
    def fit(self, X, y):
        X = X.copy()
        X.insert(0, "bias", 1)
        print(X)
        print(y)
        X = X.to_numpy(dtype=float)
        y = y.to_numpy(dtype=float)
        print(X)
        print(y)
        self.theta = np.zeros(X.shape[1])
        
        for _ in range(self.epochs):

            pred = X @ self.theta

            cost = np.mean((pred - y) ** 2) / 2
            self.cost.append(cost)

            gradient = (X.T @ (pred - y)) / len(y)

            self.theta -= self.lr * gradient
            
    def predict(self, X):
        print(X)
        X = X.copy()
        X.insert(0, "bias", 1)

        return X @ self.theta
    
    def mse(self,y_true,y_pred):
        return 1/(len(y_true))*(((y_true - y_pred)**2).sum())
    
    
model=MyLinearRegression()
X=df2.drop(["Marks"],axis=1)

x_train,x_test,y_train,y_test=train_test(X,df2["Marks"],test_size=.2)
# print(x_train,y_train)
model.fit(x_train,y_train)

print(x_test)
y_pred=model.predict(x_test)
print(y_pred)
print(model.cost[:10])
# print(model.loss)
print(model.theta)

print(model.mse(y_test,y_pred))
# # print(mean_squared_error(y_test,y_pred))

# #verify



# model=LinearRegression()

# model.fit(x_train,y_train)

# y_pred=model.predict(x_test)
# print(y_pred)
# print(mean_squared_error(y_test,y_pred))