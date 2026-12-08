import numpy as np
#from k_means_clus_sm import euc_dis
def euc_dis(a,b):
    return np.sum((a-b)**2) #AVOIDING SQRT AS ITS UNNECESSARY AND IT REDUCES COMPUTATIONAL COST
def calcProb(matrix,sigma):
    #STEP 2:- SIMILARITIES (UNSCALED)
        n=len(matrix)
        sim_mat_unsc=np.exp(-matrix/(2*sigma.reshape(n,1)**2))
        np.fill_diagonal(sim_mat_unsc,0)

        #STEP 3:- EXTRACT CONDITIONAL PROBABILITY
        probs=sim_mat_unsc/np.sum(sim_mat_unsc,axis=1).reshape(n,1)

        return probs
def calcQ(Y):
    n=len(Y)
    W=np.zeros((n,n))
    #CALCULATING SIMILARITY USING STUDENTS DISTRIBUTION
    for i in range(len(Y)):
        for j in range(len(Y)):
            W[i,j]=1/(1+euc_dis(Y[i],Y[j]))
    
        W[i,i]=0
        
    Q=W/np.sum(W)
    return Q,W

def SNT(X,dim=2,lr=800,train=True):
    n=len(X)
    dist_mat=np.zeros((n,n))

    #STEP 1:- DISTANCE MATRIX
    for i in range(n):
        for j in range(i+1,n):
            dist_mat[i,j]=euc_dis(X[i],X[j])
            dist_mat[j,i]=dist_mat[i,j]

    low=np.zeros((n))
    high=np.full(n,1000.0)
    target=30           #TARGET PERPLEXITY

    #STEP 4:- BINARY SEARCH FOR OPTIMAL SIGMA
    for _ in range(100):
        sigma=(low+high)/2
        probs=calcProb(dist_mat,sigma)
        entropy=-np.sum(probs*np.log2(np.maximum(probs,1e-300)),axis=1)
        perplexity=2**entropy

        low_idx=perplexity < target
        hgh_idx=perplexity > target
        low[low_idx]=sigma[low_idx]
        high[hgh_idx]=sigma[hgh_idx]
            
    #STEP 5:- SYMMETRICIZATION AND NORMALISING ALL SIMILARITIES
    probs=(probs+probs.T)/(2*n)

    #LOWER DIMENSIONAL MATRIX
    Y=np.random.randn(n,dim)*0.0001
    for _ in range(180):
        #KL DIVERGANCE
        loss=0
        Q,W=calcQ(Y)
        for i in range(n):
            for j in range(n): 
                if probs[i,j]==0: continue
                loss+=probs[i,j]*np.log(probs[i,j]/Q[i,j])

        print(loss)
        #CALCULATE GRADIENTS
        grad=[]
        for i in range(n):
            grad_i=0
            for j in range(n):
                if j==i: continue
                grad_i+=4*(probs[i,j]-Q[i,j])*W[i,j]*(Y[i]-Y[j])
            grad.append(grad_i)
        grad_np=np.array(grad)
        Y-=lr*grad_np
    return Y