from sklearn.preprocessing import StandardScaler

x=[[1,2,3],[4,5,6],[7,8,9]]
scaler = StandardScaler()
scaler.fit(x)
# print()
# print(scaler.mean_)
print(scaler.transform(x))
# X_scaled = X - μ / σ

import numpy as np
class MyStandardScaler:
    def fit(self, x):
        self.mean_ = x.mean(axis=0)
        self.scale_ = x.std(axis=0)

    def transform(self, x):
        return (x - self.mean_) / self.scale_
    
    def fit_transform(self, x):
        self.fit(x)
        return self.transform(x)


my_scaler=MyStandardScaler()

x=np.array(x)

my_scaler.fit(x)
# print()
# print(scaler.mean_)
print(my_scaler.transform(x))