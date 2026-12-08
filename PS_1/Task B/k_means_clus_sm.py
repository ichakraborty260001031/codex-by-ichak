import numpy as np
import matplotlib.pyplot as plt
import random
from snt import SNT
#THE DATA!!!
def readFile(filename):
    with open(filename,'rb') as f:
        header=np.fromfile(f,dtype='>i4',count=4)

        data=np.fromfile(f,dtype=np.uint8)
        data=data.reshape(header[1],header[2]*header[3])
        return data


#PCA !!
def pca(data,centroids):
    #MAKE COVARIENCE MATRIX
    X=data.astype(np.float32)
    mean=np.mean(X,axis=0)
    X=X-mean
    covarience=(X.T @ X)/len(X)

    #FIND ITS EIGEN VALUES!

    vals=np.linalg.eigh(covarience)
    vec1=vals.eigenvectors[:,-1]
    vec2=vals.eigenvectors[:,-2]

    #PROJECTION MATRIX

    projMat=np.array([vec1,vec2])
    print(projMat.shape)
    print(X.shape)
    result=projMat @ X.T
    result=result.T

    C_2d=(projMat @ (centroids-mean).T).T

    return result,C_2d



data=readFile("mnist/train-images.idx3-ubyte")
np.random.seed(1655)
indices = np.random.choice(len(data), 1500, replace=False)
data = data[indices]
print(data.shape)

X=data.astype(np.float32)
train=False

if train:
    Y=SNT(X)
    np.save("projection_1500.npy",Y)
else:
    Y=np.load("projection_1500.npy")
K=10
epochs=50
#CLUSTER CHART
chart={}
for i in range(len(X)):
    chart[i]=0
#CREATING THE CLUSTER LABEL ARRAY....
clus=[]
for i in range(K):
    clus.append(i+1)

clusters=np.array(clus)


#CREATING THE CENTROID MATRIX
np.random.seed(1655)
C=[]
for _ in range(K):
    index=np.random.choice(len(data))
    C.append(X[index])

C_py=np.array(C)

history={}



#EUCLIDIAN DISTANCE (MA103N VIBES!!)
def euc_dis(a,b):
    return np.sum((a-b)**2) #AVOIDING SQRT AS ITS UNNECESSARY AND IT REDUCES COMPUTATIONAL COST



#STEP 1:- ASSIGN DATA POINT TO CLUSTERS
def assignData():
    for i in range(len(X)):
        best_C=0
        best_dist=float('inf')
        for j in range(len(C_py)):
            dist=euc_dis(C_py[j],X[i])
            if(dist<best_dist):
                best_dist=dist
                best_C=j
        chart[i]=best_C+1

#STEP 2:- FOR EVERY CLUSTER RECOMPUTE THE CENTROID
def calcCentroid():
    for i in range(len(clus)):
        my_Xs=[]
        for j in range(len(X)):
            if chart[j]==clus[i]:
                my_Xs.append(X[j])

        if len(my_Xs)==0: continue
        my_Xs=np.array(my_Xs)
        proper_C=np.mean(my_Xs,axis=0)
        C_py[i]=proper_C

color_dict={
    1:'red',2:'blue',3:'green',4:'cyan',5:'maroon',6:'orange',7:'lime',8:'pink',9:'yellow',10:'gray'
}
for n in range(epochs):
    assignData()
    calcCentroid()
    history[n]=[]
    inertia=0
    for i in range(len(X)):
        inertia+=euc_dis(C_py[chart[i]-1],X[i])      #IGNORED SQRT AGAIN

    history[n].append(inertia)


#DISPLAY THE CLUSTERING 

#1.PCA
X_pca,C_pca=pca(X,C_py)

X_snt=Y

#CENTROID FINDING FOR SNT
C_snt=np.zeros((K,2))

labels=np.array([chart[i] for i in range(len(Y))])

for i in range(K):
    mask=labels==i+1
    if np.any(mask):
        C_snt[i]=np.mean(Y[mask],axis=0)
    else:
        C_snt[i]=np.nan

fig,axes=plt.subplots(1,2,figsize=(40,20))
for i in range(len(X)):
    
    axes[0].scatter(X_pca[i][0],X_pca[i][1],color=color_dict[chart[i]])
    axes[1].scatter(X_snt[i][0],X_snt[i][1],color=color_dict[chart[i]])

axes[0].scatter(C_pca[:,0],C_pca[:,1],marker='x',color='black')
axes[1].scatter(C_snt[:,0],C_snt[:,1],marker='x',color='black')
plt.show()
fig,axes=plt.subplots(2,5,figsize=(10,10))
fig.suptitle("Visualising the Cluster Centroids!!")
for i in range(2):
    for j in range(5):
        axes[i,j].imshow(C_py[5*i+j].reshape(28,28))
        axes[i,j].set_title(f"Cluster {(5*i+j)+1}")

plt.show()


#EVALUATION USING HISTORY
#1. INERTIA 
iterations=list(history.keys())
inertias=list(history[i][0] for i in iterations)
plt.plot(iterations,inertias)
plt.xlabel("Inertia")
plt.ylabel("Epoch")
plt.title("Evaluation")
plt.show()

#SILHOUTTE SCORE

#Calculate avg distance from cluster points
#find the minimum of distances from other clusters
#choose the cluster and apply silhoutte score formula
silhouttes=[]
for i in range(len(X)):
    
    count=0
    self_score=0
    for j in range(len(X)):
        if labels[i]==labels[j] and i!=j:
            self_score+=np.sqrt(euc_dis(X[i],X[j]))
            count+=1
    self_score=self_score/count
    best_other_score=np.float64("inf")
    for k in range(K):
        if k+1==labels[i]:
            continue
        other_score=0
        count2=0
        for j in range(len(X)):
            if labels[j]==k+1 and labels[j]!=labels[i]:
                other_score+=np.sqrt(euc_dis(X[i],X[j]))
                count2+=1

        other_score=other_score/count2
        best_other_score=min(best_other_score,other_score)
    silhoutte_one=(best_other_score-self_score)/max(self_score,best_other_score)
    silhouttes.append(silhoutte_one)

silhoutte_final=np.mean(silhouttes)
print(silhoutte_final)

#LABEL CHECK TIME !!
def readLabels(filename):
    with open(filename,'rb') as f:
        header=np.fromfile(f,dtype='>i4',count=2)
        data=np.fromfile(f,dtype=np.uint8)
        return data

actual_labels=readLabels("mnist/train-labels.idx1-ubyte")
actual_labels=actual_labels[indices]

#ARI(Adaptive Rand Index)

TP=0
TN=0
FP=0
FN=0

for i in range(len(X)):
    for j in range(i+1,len(X)):
        if actual_labels[i]==actual_labels[j] and labels[i]==labels[j]:
            TP+=1
        elif actual_labels[i]!=actual_labels[j] and labels[i]!=labels[j]:
            TN+=1
        elif actual_labels[i]!=actual_labels[j] and labels[i]==labels[j]:
            FP+=1
        elif actual_labels[i]==actual_labels[j] and labels[i]!=labels[j]:
            FN+=1

total_pairs=TP+TN+FP+FN

RI=(TP+TN)/total_pairs

actual_same=TP+FN
actual_diff=TN+FP

predicted_same=TP+FP
predicted_diff=TN+FN

expected_RI=(actual_same*predicted_same+actual_diff*predicted_diff)/(total_pairs**2)

if expected_RI==1:
    ARI=1
else:
    ARI=(RI-expected_RI)/(1-expected_RI)

print("Rand Index:",RI)
print("ARI:",ARI)

#NMI
#CREATING THE CONTINGENCY MATRIX
contingency=np.zeros((10,K))
for i in range(len(X)):
    contingency[actual_labels[i],labels[i]-1]+=1

actual_counts=np.sum(contingency,axis=1)
predicted_counts=np.sum(contingency,axis=0)

actual_probs=actual_counts/len(X)
predicted_probs=predicted_counts/len(X)
joint_probs=contingency/len(X)

actual_entropy=0
predicted_entropy=0

for i in range(10):
    if actual_probs[i]>0:
        actual_entropy-=actual_probs[i]*np.log2(actual_probs[i])
for i in range(K):
    if predicted_probs[i]>0:
        predicted_entropy-=predicted_probs[i]*np.log2(predicted_probs[i])
MI=0
for i in range(10):
    for j in range(K):
        if joint_probs[i,j]>0:
            MI+=joint_probs[i,j]*np.log2(joint_probs[i,j]/(actual_probs[i]*predicted_probs[j]))
if actual_entropy+predicted_entropy==0:
    NMI=1.0
else:
    NMI=2*MI/(actual_entropy+predicted_entropy)

print("NMI:",NMI)