import pandas  as pd #Data manipulation
import numpy as np #Data manipulation
import matplotlib.pyplot as plt # Visualization
from sklearn.model_selection import train_test_split


pd.set_option('display.max_columns', None)
df = pd.read_csv('insurData.csv')
print('\nNumber of rows and columns in the data set: ',df.shape)
print('')

#Lets look into top few rows and columns in the dataset
df.head()

print ("answer 5.2")
df.insert(0, 'alpha0', 1)
df['charges'] = df['charges'] / 1000
df['smoker'] = df['smoker'].map({'yes': 1, 'no': 0})
df['sex'] = df['sex'].map({'female': 1, 'male': 0})
df = pd.get_dummies(df, columns=['region'], dtype=int)

print (df)


y = df['charges'].to_numpy()
df_drop = df.drop(columns=['charges'])
X = df_drop.to_numpy()
alpha = np.mean(y)
r_0 = alpha-y
MSE0 = 1/y.shape[0] * (r_0.T @ r_0)

print ("answer 5.3")

lambd = 0.5

for i in range (10):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
    I = np.eye(X_train.shape[1])
    XTX_train = X_train.T @ X_train + lambd * I
    XTy_train = X_train.T @ y_train

    XTX_test = X_test.T @ X_test + lambd * I
    XTy_test = X_test.T @ y_test

    train_sol = np.linalg.solve(XTX_train,XTy_train)
    r1 = X_train @ train_sol-y_train
    mse_train = (1/X_train.shape[0]) * (r1.T @ r1)

    test_sol = np.linalg.solve(XTX_test,XTy_test)
    r2 = X_test @ test_sol-y_test
    mse_test = (1/X_test.shape[0]) * (r2.T @ r2)
    
    res_train = mse_train / MSE0
    res_test = mse_test / MSE0

    print (f"res_train: {res_train}")
    print (f"res_test: {res_test}")

print("=================================================")
X_reduced = df [['alpha0' , 'age' , 'sex' ,'bmi' , 'children']].to_numpy()
for i in range (10):
    X_train, X_test, y_train, y_test = train_test_split(X_reduced, y, test_size=0.2)
    I = np.eye(X_train.shape[1])
    XTX_train = X_train.T @ X_train + lambd * I
    XTy_train = X_train.T @ y_train

    XTX_test = X_test.T @ X_test + lambd * I
    XTy_test = X_test.T @ y_test

    train_sol = np.linalg.solve(XTX_train,XTy_train)
    r1 = X_train @ train_sol-y_train
    mse_train = (1/X_train.shape[0]) * (r1.T @ r1)

    test_sol = np.linalg.solve(XTX_test,XTy_test)
    r2 = X_test @ test_sol-y_test
    mse_test = (1/X_test.shape[0]) * (r2.T @ r2)
    
    res_train = mse_train / MSE0
    res_test = mse_test / MSE0

    print (f"res_train: {res_train}")
    print (f"res_test: {res_test}")






