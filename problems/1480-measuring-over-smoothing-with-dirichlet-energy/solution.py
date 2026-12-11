import numpy as np


def dirichlet_energy(A, H, normalized=False):
    # TODO: sum over undirected edges of ||h_i - h_j||^2, with rows scaled by 1/sqrt(d_i + 1) when normalized
    n=A.shape[0]
    if normalized:
        d=np.sum(A,axis=1)
        d_tilde=d+1
        H_scaled=H/np.sqrt(d_tilde)[:,None]
    else:
        H_scaled=H
    result=0.0
    for i  in range(n):
        for j in range(n):
            dist_sq=np.sum((H_scaled[i]-H_scaled[j])**2)
            result+=0.5*A[i,j]*dist_sq

    return float(result)

def gcn_propagate(A, X, k):
    # TODO: k applications of D~^-1/2 (A + I) D~^-1/2
    n=A.shape[0]
    I=np.eye(n)
    d_tilde=np.sum(A+I,axis=1)
    d_inv_sqrt=1.0/np.sqrt(d_tilde)
    D_inv_sqrt=np.diag(d_inv_sqrt)
    A_hat=D_inv_sqrt@(A+I)@D_inv_sqrt
    for _ in range(k):
        X=A_hat@X
    return X
    
def energy_curve(A, X, K):
    # TODO: normalized energies for k = 0..K
    energies=[]
    for k in range(K+1):   
        X_k=gcn_propagate(A,X,k)
        result=dirichlet_energy(A,X_k,normalized=True) 
        energies.append(float(result))
    return energies

def residual_propagate(A, X, k, alpha):
    # TODO: H <- (1 - alpha) A_hat H + alpha X, k times
    H=X.copy()
    n=A.shape[0]
    I=np.eye(n)
    d_tilde=np.sum(A+I,axis=1)
    d_inv_sqrt=1.0/np.sqrt(d_tilde)
    D_inv_sqrt=np.diag(d_inv_sqrt)
    A_hat=D_inv_sqrt@(A+I)@D_inv_sqrt
    for _ in range(k): 
       H=(1-alpha)*A_hat@H+alpha*X
    return H

def mean_pairwise_distance(H):
    n=H.shape[0]
    distance=[]
    if n<2:
        return 0.0
    for i in range(n):
        for j in range(i+1,n):
            value=np.linalg.norm(H[i]-H[j])
            distance.append(value)
    result=np.mean(distance)
    return float(result)
        
     
