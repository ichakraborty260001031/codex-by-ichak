import numpy as np
import csv
X=np.load("mfccs_delta_with_mean_n_std_filt_1.npy")
import random as rand

def euc_dis(a,b):
    return np.sum((a-b)**2,axis=1)


def cosineSim(a,b):
    fact=np.linalg.norm(a,axis=1,keepdims=True)
    a=a/fact
    b=b/np.linalg.norm(b)
    prod=a@b
    return prod

print(X.shape)

organised_dataset={}
fore_gs=[]
back_gs=[]
file_names=[]
with open("process_log.csv","r",newline="") as f:
    reader=csv.reader(f)
    header=next(reader,None)

    for row in reader:
        file_names.append(row[1])
        fore_gs.append(row[2])
        back_gs.append(row[3])
        organised_dataset[row[2]]={}
    
for f,b in zip(fore_gs,back_gs):
    organised_dataset[f][b]=[]
    
for idx,(f,b) in enumerate(zip(fore_gs,back_gs)):
    organised_dataset[f][b].append(idx)

fore_gs_=fore_gs.copy()
back_gs_=back_gs.copy()
n_episodes=30
fore_gs=np.unique(fore_gs).tolist()
back_gs=np.unique(back_gs).tolist()

same_acc=0
changed_acc=0
rand.seed(42)
with open("episodes.csv","w",newline="") as f:
    writer=csv.writer(f)
    writer.writerow(["episode","condition","query_file","query_bg","true_label","pred_label","correct","true_support_file","pred_support_bg"])
    for e in range(n_episodes):
        chosen_fore_gs=rand.sample(fore_gs,k=3)
        print(chosen_fore_gs)

        supports=[]
        support_idxs=[]
        matches=[]
        change_arr=[]
        for j,fg in enumerate(chosen_fore_gs):
            eligible_bgs_for_support=[bg for bg,idxs in organised_dataset[fg].items() if len(idxs)>=2]
            chosen_bg_sprt=rand.choice(eligible_bgs_for_support)
            print(chosen_bg_sprt)

            eligible_bgs_for_change=[bg for bg,idxs in organised_dataset[fg].items() if bg!=chosen_bg_sprt]
            chosen_bg_change=rand.choice(eligible_bgs_for_change)
            print(chosen_bg_change)
            print("-------------")

            support_pool=organised_dataset[fg][chosen_bg_sprt]
            change_pool=organised_dataset[fg][chosen_bg_change]

            no_name=rand.sample(support_pool,k=2)
            support=no_name[0]

            supports.append(X[support])
            support_idxs.append(support)
            match=no_name[1]
            matches.append(match)

            change=rand.choice(change_pool)
            change_arr.append(change)
            
        supports=np.array(supports)
        matches=np.array(matches,dtype=np.int16)
        change_arr=np.array(change_arr,dtype=np.int16)

        query1_same=X[matches[0]]
        query2_same=X[matches[1]]
        query3_same=X[matches[2]]

        query1_diff=X[change_arr[0]]
        query2_diff=X[change_arr[1]]
        query3_diff=X[change_arr[2]]

        seq=np.concatenate((matches,change_arr))

        for i,s in enumerate(seq):
            
            #distances=euc_dis(supports,X[s])
            distances=cosineSim(supports,X[s])
            #index=np.argmin(distances)
            index=np.argmax(distances)
            #"episode","condition","query_file","query_bg","true_label","pred_label","correct","true_support_file","pred_support_bg"
            if(i<=2):
                if (i%3)==index:
                    same_acc+=1
                writer.writerow([e+1,"Same",file_names[s],back_gs_[s],chosen_fore_gs[i%3],chosen_fore_gs[index],(i%3)==index,file_names[support_idxs[i%3]],back_gs_[support_idxs[index]]])    
            else:
                if (i%3)==index:
                    changed_acc+=1
                writer.writerow([e+1,"Changed",file_names[s],back_gs_[s],chosen_fore_gs[i%3],chosen_fore_gs[index],(i%3)==index,file_names[support_idxs[i%3]],back_gs_[support_idxs[index]]])    


    print("########")
    print(f"Same acc: {same_acc/(n_episodes*3)}")
    print(f"Change acc: {changed_acc/(n_episodes*3)}")
