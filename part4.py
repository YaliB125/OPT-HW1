import numpy as np

A = np.array([[2, 1, 2], [1, -2, 1], [1, 2, 3], [1, 1, 1]])
b = np.array([6, 1, 5, 2])

print ("answer 4.1")
ATA = A.T @ A
ATb = A.T @ b

print (np.linalg.solve(ATA, ATb))


print ("answer 4.4")
weights = np.array ([1, 10000 , 1, 1])
W = np.diag(weights)
x_weights = np.linalg.solve (A.T @ W @ A, A.T@ W @ b)
print (x_weights)
r_weights = A @ x_weights - b
print (r_weights)
print (f"r2 = {abs(r_weights[1])}")

print ("answer 4.5")
lambd = 0.5
I = np.eye(3)
x_lambd= np.linalg.solve (A.T @ A + lambd * I, A.T @ b)
print (x_lambd)
