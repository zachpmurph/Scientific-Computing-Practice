import numpy as np

tol = 0.0001
A = np.array([[1, 0], [1, 1], [1, 2]])
y = (2*np.sqrt(3), -3 * np.sqrt(2))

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


def back_substitute(R, y): 
    size = R.shape[0]
    x = np.zeros(size)
    for i in range(size-1, -1, -1):
        xval = y[i]
        j = size - 1
        while (i != j):
            xval -= R[i][j] * x[j]
            j -= 1
        xval /= R[i, j]
        x[i] = xval
    return x

Q, R = gram_schmidt(A)
x = back_substitute(R, y)
print(x)

