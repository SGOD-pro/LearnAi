import pandas as pd
import numpy as np


reg_df = pd.DataFrame({
    "Area": [800, 1000, 1200, 1500, 1800, 2000, 2200, 2500],
    "Bedrooms": [1, 2, 2, 3, 3, 4, 4, 5],
    "Age": [15, 12, 10, 8, 6, 5, 4, 2],
    "HousePrice": [20, 25, 30, 40, 48, 55, 60, 72]
})


cls_df = pd.DataFrame({
    "HoursStudied": [1, 2, 3, 4, 5, 6, 7, 8],
    "Attendance": [50, 55, 60, 65, 70, 80, 85, 95],
    "Assignments": [1, 2, 2, 3, 4, 5, 5, 6],
    "Pass": [0, 0, 0, 0, 0, 0, 1, 1]
})
# print(np.unique(cls_df["Pass"]))
# print(np.where(cls_df["Pass"]==0)[0])

def train_test(X,y,test_size=0.2,stratify=False,random_state=42):
    if random_state is not None:
        np.random.seed(random_state)
    
    n_samples=len(X) #100



    # print(indices)
    train_indices=[]
    test_indices=[]
    if stratify is True:
        print(np.unique(y))
        for cls in np.unique(y):
            cls_indices=np.where(y==cls)[0]
            print(cls_indices)
            np.random.shuffle(cls_indices)
            
            # n_count=int(len(cls_indices)*test_size) # int(3 * 0.2) = 0
            n_count=max(1, int(len(cls_indices) * test_size))
            
            test_indices.extend(cls_indices[:n_count]) # [0 - 19]
            train_indices.extend(cls_indices[n_count:]) # [20 - n]
        
        
        print(train_indices)
        print(test_indices)
        np.random.shuffle(test_indices)
        np.random.shuffle(train_indices)
        
    else:
        indices= np.arange(n_samples) #Create int array [0...n]
        np.random.shuffle(indices)
        test_count=int(test_size*n_samples) # 100 * 0.2 = 20

        test_indices=indices[:test_count] # [0 - 19]
        train_indices=indices[test_count:] # [20 - n]
        
    
    
    x_train=X.iloc[train_indices]
    x_test=X.iloc[test_indices]
    
    y_train=y.iloc[train_indices]
    y_test=y.iloc[test_indices]
    
    return x_train,x_test,y_train,y_test
    

if __name__ == "__main__":
# X=reg_df.drop(["HousePrice"],axis=1)
    X=cls_df.drop(["Pass"],axis=1)

    # print(X)
    x_train,x_test,y_train,y_test=train_test(X,cls_df["Pass"],stratify=True,test_size=.2)

    print("----------------Train---------------\n",x_train)
    print(y_train)

    print("----------------Test---------------\n",x_test)
    print(y_test) 