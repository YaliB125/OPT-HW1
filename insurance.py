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

df.insert(0, 'alpha0', 1)
df['charges'] = df['charges'] / 1000
df['smoker'] = df['smoker'].map({'yes': 1, 'no': 0})
df['sex'] = df['sex'].map({'female': 1, 'male': 0})
df = pd.get_dummies(df, columns=['region'], dtype=int)

y = df['charges'].to_numpy()
df_drop = df.drop(columns=['charges'])
X = df_drop.to_numpy()
alpha = np.mean(y)
r_0 = alpha-y
MSE0 = 1/y.shape[0] * (r_0.T @ r_0)

print ("answer 5.3")

lambd = 0.5
results_list1 = []

for i in range (10):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42+i)
    XTX_train = X_train.T @ X_train
    XTy_train = X_train.T @ y_train

    train_sol = np.array([])

    det = np.linalg.det(XTX_train)
    if np.abs(det) < 1e-12:
        I = np.eye(XTX_train.shape[0])
        train_sol = np.linalg.solve(XTX_train + lambd * I ,XTy_train)
    else:
        train_sol = np.linalg.solve(XTX_train, XTy_train)

    r1 = X_train @ train_sol - y_train
    mse_train = (1/X_train.shape[0]) * (r1.T @ r1)

    r2 = X_test @ train_sol - y_test 
    mse_test = (1/X_test.shape[0]) * (r2.T @ r2)
   
    res_train = mse_train / MSE0
    res_test = mse_test / MSE0

    results_list1.append({
        'Iteration': i + 1,
        'mse_train': mse_train,
        'mse_test' :mse_test,
        'res_train': res_train,
        'res_test': res_test
    })

results_df1 = pd.DataFrame(results_list1)
print(results_df1.to_string(index=False))

print("\n=================================================")
X_reduced = df [['alpha0' , 'age' , 'sex' ,'bmi' , 'children']].to_numpy()
results_list2 = []
for i in range (10):
    X_train, X_test, y_train, y_test = train_test_split(X_reduced, y, test_size=0.2,random_state=42+i)
    I = np.eye(X_train.shape[1])
    XTX_train = X_train.T @ X_train 
    XTy_train = X_train.T @ y_train

    train_sol = np.array([])

    det = np.linalg.det(XTX_train)
    if np.abs(det) < 1e-12:
        I = np.eye(XTX_train.shape[0])
        train_sol = np.linalg.solve(XTX_train + lambd * I ,XTy_train)
    else:
        train_sol = np.linalg.solve(XTX_train, XTy_train)

    r1 = X_train @ train_sol - y_train
    mse_train = (1/X_train.shape[0]) * (r1.T @ r1)

    r2 = X_test @ train_sol - y_test 
    mse_test = (1/X_test.shape[0]) * (r2.T @ r2)

    res_train = mse_train / MSE0
    res_test = mse_test / MSE0

    results_list2.append({
        'Iteration': i + 1,
        'mse_train': mse_train,
        'mse_test' : mse_test,
        'res_train': res_train,
        'res_test': res_test
    })

results_df2 = pd.DataFrame(results_list2)
print(results_df2.to_string(index=False))






