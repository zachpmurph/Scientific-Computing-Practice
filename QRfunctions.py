import numpy as np

tol = 0.0001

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

A = np.array([[1, 2], [1, 2], [1, 2]])
Q, R = gram_schmidt(A)


def check(A, R, Q):
    print("A = QR")
    print(A)
    print(Q @ R)
    print("QtQ = I")
    print(Q.T @ Q)

check(A, R, Q)
