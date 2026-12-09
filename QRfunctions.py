import numpy as np

tol = 0.0001
A = np.array([[1, 0], [1, 1], [1, 2]])
b = (6, 0, 0)
y = (2*np.sqrt(3), -3 * np.sqrt(2))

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

def lstsq_qr(A, b):
    Q, R = gram_schmidt(A)
    v = Q.T @ b
    x = back_substitute(R, v)
    return x

def lstsq_normal(A, b):
    M = A.T @ A
    v = A.T @ b
    return np.linalg.solve(M, v)

