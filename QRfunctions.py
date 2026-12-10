import numpy as np
import matplotlib.pyplot as plt

tol = 1e-10

t = np.linspace(0, 1, 50)
tests = []
for k in range(2, 15):
    A = np.vander(t, k + 1, increasing=True)   # columns t^0, t^1, ..., t^k
    x_true = np.ones(k + 1)
    b = A @ x_true
    tests.append((k, A, b, x_true))


#solves A = QR for Q and R where Q is a matrix with orthonormal vectors that covers the same column space as A and R is square vector to convert it. 
def gram_schmidt(A):
    numcols = A.shape[1]
    Q = np.zeros(A.shape)
    R = np.zeros((numcols, numcols))
    for i in range(0, numcols):
        #for Q
        an = A[:, i] 
        c = np.zeros(numcols)
        for j in range(i): 
            c[j] = Q[:, j] @ an
        en = an - Q @ c
        length_en = np.linalg.norm(en)
        length_an = np.linalg.norm(an)
        if length_en <= tol * length_an:
            raise ValueError("Matrix is linearlly dependent")
        qn = en * (1 / length_en)
        Q[:, i] = qn

        #for R
        R[:, i] = c
        R[i, i] = length_en

    return Q, R


#solves Ax = y for x
def back_substitute(R, y): 
    size = R.shape[0]
    x = np.zeros(size)
    for i in range(size-1, -1, -1):
        xval = y[i]
        arr = R[i, i+1:] * x[i + 1:]
        net = np.sum(arr)
        xval -= net
        xval /= R[i, i]
        x[i] = xval
    return x

#solves least squares using Gram-Schmidt QR decomposition that I made
def lstsq_gram_schmidt(A, b):
    Q, R = gram_schmidt(A)
    v = Q.T @ b
    x = back_substitute(R, v)
    return x


#solves least squares using QR method from numpy
def lstsq_qr(A, b):
    Q, R = np.linalg.qr(A)
    v = Q.T @ b
    x = back_substitute(R, v)
    return x

#solves least squares using normal brute method
def lstsq_normal(A, b):
    M = A.T @ A
    v = A.T @ b
    return np.linalg.solve(M, v)

def lstsq_svd(A, b):
    U, s, Vt = np.linalg.svd(A, full_matrices = False)
    S = np.diag(1 / s)
    x = Vt.T @ S @ U.T @ b
    return x

'''
val1 = lstsq_gram_schmidt(A, b)
val2 = lstsq_normal(A, b)
val3 = lstsq_svd(A, b)
x = np.linspace(-3, 12, 1000)
e1 = b - A @ val1
e2 = b - A @ val2
e3 = b - A @ val3 

fig1, (ax1, ax2) = plt.subplots(2, 1)
ax1.scatter(A[:, 1], b)
ax1.plot(x, val1[0] + val1[1] * x, label = 'QR method')
ax1.set_title('QR vs SVD vs Normal method')
ax1.plot(x, val2[0] + val2[1] * x, label = 'Normal method')
ax1.plot(x, val3[0] + val3[1] * x, label = 'SVD method')


ax2.set_title('Error comparison')
ax2.set_xlabel('t')
ax1.set_ylabel('y')
ax2.set_ylabel('error')
ax2.scatter(A[:, 1], e1, label = "QR method")
ax2.scatter(A[:, 1], e2, label = 'Normal method')
ax2.scatter(A[:, 1], e3, label = 'SVD method')
ax2.plot(x, x*0)
plt.tight_layout()
ax1.legend()
ax2.legend()
plt.savefig('QR vs SVD vs Normal LstSq')
'''

def plot_lstsq_methods(tests):
    y1 = np.zeros(13)
    y2 = np.zeros(13)
    y3 = np.zeros(13)
    y4 = np.zeros(13)
    kA = np.zeros(13)

    for k, A, b, x_true in tests:
        val1 = np.linalg.norm(lstsq_normal(A, b) - x_true) / np.linalg.norm(x_true)
        val2 = np.linalg.norm(lstsq_qr(A, b) - x_true) / np.linalg.norm(x_true)
        val3 = np.linalg.norm(lstsq_svd(A, b) - x_true) / np.linalg.norm(x_true)
        val4 = np.linalg.norm(lstsq_gram_schmidt(A, b) - x_true) / np.linalg.norm(x_true)

        kA[k - 2] = np.linalg.cond(A)
        y1[k-2] = val1
        y2[k-2] = val2
        y3[k-2] = val3
        y4[k - 2] = val4

    fig1, ax1 = plt.subplots()
    ax1.set_title("Normal/QR/SVD Least Square Comparison")
    ax1.set_ylabel("Relative Error")
    ax1.set_xlabel("Condition Number")
    ax1.loglog(kA, y1, 'o', label = 'normal')
    ax1.loglog(kA, y2, 'o', label = 'qr')  
    ax1.loglog(kA, y3, 'o', label = 'svd')
    ax1.loglog(kA, y4, 'o', label = 'gram_schmidt')
    ax1.legend()
    fig1.savefig("Least Squares Comparison")

plot_lstsq_methods(tests)