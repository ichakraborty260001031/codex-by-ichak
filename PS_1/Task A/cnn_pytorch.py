import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torchvision import datasets,transforms
from torch.utils.data import DataLoader,random_split
import json
import math

device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)
def BCEWithLogitsLoss(predictions,labels):
    loss=torch.mean(torch.clamp(predictions,min=0)-labels*predictions+torch.log1p(torch.pow(torch.e,-torch.abs(predictions))))
    return loss
def BCEWithLogitsLoss_backward(predictions,labels):
    part1=torch.sigmoid(predictions)
    dZ=(part1-labels)/len(predictions)
    return dZ
class Conv2d:
    def __init__(self,ch_in,ch_ou,k_size,padding=0,stride=1):
        self.ch_in=ch_in
        self.ch_ou=ch_ou
        self.k=k_size
        self.padding=padding
        self.s=stride
        std=(2/(self.ch_in*self.k*self.k))**0.5
        self.W=torch.normal(0,std,(ch_ou,ch_in,k_size,k_size)).to(device)     
        self.b=torch.zeros((ch_ou,)).to(device)   
        self.dW=torch.zeros_like(self.W).to(device)  
        self.db=torch.zeros_like(self.b).to(device)  
        self.v_dW=torch.zeros_like(self.W).to(device)  
        self.v_db=torch.zeros_like(self.b).to(device)  
    def forward(self,X):
        self.input_shape=X.shape
        X_pad=torch.nn.functional.pad(X,(self.padding,self.padding,self.padding,self.padding))
        X_pad=X_pad.unfold(2,self.k,self.s).unfold(3,self.k,self.s)
        X_pad=X_pad.permute(0,2,3,1,4,5)
        B,Ho,Wo,Cin,Kh,Kw=X_pad.shape
        self.input_trans=X_pad
        X_pad=torch.reshape(X_pad,(B,Ho*Wo,Cin*Kh*Kw))
        W_=torch.reshape(self.W,(self.ch_ou,Cin*Kh*Kw))
        Y=X_pad @ W_.T + self.b
        Y=Y.reshape((B,Ho,Wo,self.ch_ou))
        Y=Y.permute(0,3,1,2)
        return Y
    
    def backward(self,dY):
        X_=self.input_trans
        B,Ho,Wo,Cin,Kh,Kw=X_.shape
        X_=X_.reshape((B*Ho*Wo,Cin*Kh*Kw))
        B,Cout,Ho,Wo=dY.shape
        dY=dY.permute(0,2,3,1)
        dY=dY.reshape((B*Ho*Wo,Cout))
        dW=dY.T@X_
        dB=torch.sum(dY,dim=0)
        self.dW=dW.reshape((Cout,Cin,Kh,Kw))
        self.db=dB
        W_=torch.reshape(self.W,(self.ch_ou,Cin*Kh*Kw))
        dU=dY@W_
        dU=dU.reshape((B,Ho,Wo,Cin,Kh,Kw))
        dU=dU.permute((0,3,1,2,4,5))
        B,Cin,H,W=self.input_shape
        dX=dU.new_zeros((B,Cin,H+2*self.padding,W+2*self.padding))
        for a in range(self.k):
            for b in range(self.k):
                dX[:,:,a:a+Ho*self.s:self.s,b:b+Wo*self.s:self.s]+=dU[:,:,:,:,a,b]
        p=self.padding
        dX=dX[:,:,p:p+H,p:p+W]
        return dX
class Linear:
    def __init__(self,n_in,n_out):
        self.std=(2/n_in)**0.5
        self.W=torch.normal(mean=0,std=self.std,size=(n_in,n_out)).to(device)  
        self.b=torch.zeros((1,n_out)).to(device)  
        self.dW=torch.zeros((n_in,n_out)).to(device)  
        self.db=torch.zeros((1,n_out)).to(device)  
        self.v_dW=torch.zeros((n_in,n_out)).to(device)  
        self.v_db=torch.zeros((1,n_out)).to(device)  
    def forward(self,X):
        self.X=X
        Y=X@self.W +self.b
        return Y
    def backward(self,dY):
        self.dW=self.X.T@dY
        self.db=torch.sum(dY,dim=0,keepdim=True)
        dX=dY @ self.W.T
        return dX

class ReLU:
    def forward(self,X):
        self.X=X
        zero=torch.zeros_like(X)
        Y=torch.maximum(zero,self.X)
        return Y
    def backward(self,dY):
        dReLU=self.X>0
        dX=dY*dReLU
        return dX
    
class MaxPool2d:
    def __init__(self,k_size,stride):
        self.k=k_size
        self.s=stride
    def forward(self,X):
        unfolded=X.unfold(2,self.k,self.s).unfold(3,self.k,self.s)
        self.input_shape=X.shape
        self.unfolded=unfolded
        Y=torch.amax(unfolded,dim=(4,5),keepdim=True).to(device)  
        mask=unfolded==Y
        self.mask=mask/torch.sum(mask,dim=(4,5),keepdim=True)
        return Y.squeeze(-1).squeeze(-1)
    def backward(self,dY):
            dX=dY.new_zeros(self.input_shape)
            s=self.s
            k=self.k
            Y_w=dY.shape[3]
            Y_h=dY.shape[2]
            for a in range(k):
                for b in range(k):
                    dX[:,:,a:a+Y_h*s:s,b:b+Y_w*s:s]+=self.mask[:,:,:,:,a,b]*dY
    
            return dX

class AvgPool2d:
    def __init__(self,k_size,stride):
        self.k=k_size
        self.s=stride

    def forward(self,X):
        self.input_shape=X.shape
        unfolded=X.unfold(2,self.k,self.s).unfold(3,self.k,self.s)
        Y=torch.mean(unfolded,dim=(4,5)).to(device)  
        return Y
    def backward(self,dY):
        dX=dY.new_zeros(self.input_shape)
        s=self.s
        k=self.k
        Y_w=dY.shape[3]
        Y_h=dY.shape[2]

        G=dY/(self.k**2)
        for a in range(k):
            for b in range(k):
                dX[:,:,a:a+Y_h*s:s,b:b+Y_w*s:s]+=G

        return dX

class BatchNorm2d:
    def __init__(self,channels):
        self.gammas=torch.ones((1,channels,1,1)).to(device)  
        self.betas=torch.zeros((1,channels,1,1)).to(device)  

        self.d_gammas=torch.zeros((1,channels,1,1)).to(device)  
        self.d_betas=torch.zeros((1,channels,1,1)).to(device)  

        self.v_d_gammas=torch.zeros((1,channels,1,1)).to(device)  
        self.v_d_betas=torch.zeros((1,channels,1,1)).to(device)  

        self.momentum = 0.15
        self.running_mean =torch.zeros((1,channels,1,1)).to(device)  
        self.running_var =torch.ones((1,channels,1,1)).to(device)  

    def forward(self,X,mode=0):
        eps=1e-8
        if mode==1:
            mus=self.running_mean
            sigmas=self.running_var
        else:
            mus=torch.mean(X,axis=(0,2,3),keepdims=True).to(device)  
            sigmas=torch.var(X,axis=(0,2,3),keepdims=True,correction=0).to(device)  
            
            self.running_mean=(1-self.momentum)*self.running_mean+self.momentum*mus
            self.running_var=(1-self.momentum)*self.running_var+self.momentum*sigmas

        self.s=torch.sqrt(sigmas+eps)
        self.x_bar=(X-mus)/self.s
        Y=self.gammas*(self.x_bar) + self.betas

        return Y
    def backward(self,dY):
        self.d_gammas=torch.sum(self.x_bar*dY,dim=(0,2,3),keepdim=True).to(device)   
        self.d_betas=torch.sum(dY,dim=(0,2,3),keepdim=True).to(device)  

        d_x_bar=dY*self.gammas
        snd_term=torch.mean(d_x_bar,dim=(0,2,3),keepdim=True).to(device)  
        third_term=torch.mean(d_x_bar*self.x_bar,dim=(0,2,3),keepdim=True).to(device)  
        third_term=self.x_bar*third_term
        dX=(d_x_bar-snd_term-third_term)/self.s
        return dX

class Flatten:
    def __init__(self,start_dim=0):
        self.start_dim=start_dim
    def forward(self,X):
        self.input_shape=X.shape
        X=X.reshape(*X.shape[:self.start_dim],-1)
        return X
    def backward(self,dY):
        dX=dY.reshape(self.input_shape)
        return dX


class Block:
    def __init__(self,ch_in,ch_ou,final=False):  #ch_ou is channels after max pooling 
        self.conv2=Conv2d(ch_in,ch_ou,3,padding=1)
        self.b_norm2=BatchNorm2d(ch_ou) 
        self.relu2=ReLU()
        self.conv3=Conv2d(ch_ou,ch_ou,3,padding=1)
        self.b_norm3=BatchNorm2d(ch_ou)
        self.projection1=Conv2d(ch_in,ch_ou,1)
        self.relu3=ReLU()
        self.final=final
        if final:
            self.pool2=MaxPool2d(2,2)
    def forward(self,X,mode=0):
        residue1=X
        X=self.conv2.forward(X)
        X=self.b_norm2.forward(X,mode)
        X=self.relu2.forward(X)
        X=self.conv3.forward(X)
        X=self.b_norm3.forward(X,mode)
        X=X+self.projection1.forward(residue1)
        X=self.relu3.forward(X)
        if self.final:
            X=self.pool2.forward(X)

        return X

    def backward(self,dY):
        if self.final:
            dY=self.pool2.backward(dY)
        dY=self.relu3.backward(dY)
        parent_grad=dY
        residues_part=self.projection1.backward(parent_grad)
        dY=self.b_norm3.backward(dY)
        dY=self.conv3.backward(dY)
        dY=self.relu2.backward(dY)
        dY=self.b_norm2.backward(dY)
        dY=self.conv2.backward(dY)
        dY=dY+residues_part

        return dY
    def step(self,lr,beta=0.9):
        layers=[
            self.conv2,
            self.conv3,
            self.projection1
        ]
        for layer in layers:
            layer.v_dW=beta*layer.v_dW + (1-beta)*layer.dW
            layer.v_db=beta*layer.v_db + (1-beta)*layer.db
            layer.W-=lr*layer.v_dW
            layer.b-=lr*layer.v_db
    
        norm_layers=[
            self.b_norm2,
            self.b_norm3
        ]
    
        for layer in norm_layers:
            layer.v_d_gammas=beta*layer.v_d_gammas + (1-beta)*layer.d_gammas
            layer.v_d_betas=beta*layer.v_d_betas + (1-beta)*layer.d_betas
            layer.gammas-=lr*layer.v_d_gammas
            layer.betas-=lr*layer.v_d_betas

class Dropout:
    def __init__(self,p):
        self.p=p
        self.mask=0
    def forward(self,X):
        p=(torch.ones_like(X)*self.p).to(device)  
        self.mask=torch.bernoulli(p).to(device)  
        X=(self.mask*X)/self.p
        return X
    def backward(self,dY):
        dX=(self.mask*dY)/self.p
        return dX
class ConvNeuNet:
    def __init__(self,drop,num_blocks=1,max_width=64,width_scale_down=4):
        self.mode=0   #0- Training 1-Evaluation
        ch_in=int(max_width/2)
        self.conv1=Conv2d(3,ch_in,3,padding=1)
        self.b_norm1=BatchNorm2d(ch_in)
        self.relu1=ReLU()
        self.pool1=MaxPool2d(2,2)
        
        self.blocks=[]
        for i in range(num_blocks):
            final=False
            if(i==num_blocks-1):
                ch_ou=int(max_width/width_scale_down)
                final=True
            else:
                ch_ou=max_width
            self.blocks.append(Block(ch_in,ch_ou,final=final))
            ch_in=ch_ou
        self.dropout1=Dropout(1-drop)
        self.dropout2=Dropout(1-drop)
        self.pool3=AvgPool2d(4,4)

        size_=int(128/(16))
        self.lin_layer1=Linear(ch_in*size_**2,1)
        self.flatten=Flatten(start_dim=1)
    

    def state_dict(self):
        state={}

        def save_conv(layer,name):
            state[name+".W"]=layer.W.detach().clone()
            state[name+".b"]=layer.b.detach().clone()
            state[name+".v_dW"]=layer.v_dW.detach().clone()
            state[name+".v_db"]=layer.v_db.detach().clone()

        def save_bn(layer,name):
            state[name+".gammas"]=layer.gammas.detach().clone()
            state[name+".betas"]=layer.betas.detach().clone()
            state[name+".running_mean"]=layer.running_mean.detach().clone()
            state[name+".running_var"]=layer.running_var.detach().clone()
            state[name+".v_d_gammas"]=layer.v_d_gammas.detach().clone()
            state[name+".v_d_betas"]=layer.v_d_betas.detach().clone()

        save_conv(self.conv1,"conv1")
        save_bn(self.b_norm1,"b_norm1")

        save_conv(self.lin_layer1,"lin_layer1")

        for i,b in enumerate(self.blocks):
            name="block"+str(i)

            save_conv(b.conv2,name+".conv2")
            save_bn(b.b_norm2,name+".b_norm2")

            save_conv(b.conv3,name+".conv3")
            save_bn(b.b_norm3,name+".b_norm3")

            save_conv(b.projection1,name+".projection1")

        return state

    def load_state_dict(self,state):
        def load_conv(layer,name):
            layer.W.copy_(state[name+".W"].to(device))
            layer.b.copy_(state[name+".b"].to(device))
            layer.v_dW.copy_(state[name+".v_dW"].to(device))
            layer.v_db.copy_(state[name+".v_db"].to(device))

        def load_bn(layer,name):
            layer.gammas.copy_(state[name+".gammas"].to(device))
            layer.betas.copy_(state[name+".betas"].to(device))
            layer.running_mean.copy_(state[name+".running_mean"].to(device))
            layer.running_var.copy_(state[name+".running_var"].to(device))
            layer.v_d_gammas.copy_(state[name+".v_d_gammas"].to(device))
            layer.v_d_betas.copy_(state[name+".v_d_betas"].to(device))

        with torch.no_grad():
            load_conv(self.conv1,"conv1")
            load_bn(self.b_norm1,"b_norm1")
            load_conv(self.lin_layer1,"lin_layer1")

            for i,b in enumerate(self.blocks):
                name="block"+str(i)

                load_conv(b.conv2,name+".conv2")
                load_bn(b.b_norm2,name+".b_norm2")

                load_conv(b.conv3,name+".conv3")
                load_bn(b.b_norm3,name+".b_norm3")

                load_conv(b.projection1,name+".projection1")

    def forward(self,X):
        X=self.conv1.forward(X)
        X=self.b_norm1.forward(X,self.mode)
        X=self.relu1.forward(X)
        X=self.pool1.forward(X)
        if self.mode==0:
            X=self.dropout1.forward(X)

        for b in self.blocks:
            X=b.forward(X,self.mode)
        if self.mode==0:
            X=self.dropout2.forward(X)
        X=self.pool3.forward(X)
        X=self.flatten.forward(X)
        X=self.lin_layer1.forward(X)
        return X

    def backward(self,dY):
        dY=self.lin_layer1.backward(dY)
        dY=self.flatten.backward(dY)
        dY=self.pool3.backward(dY)
        if self.mode==0:
            dY=self.dropout2.backward(dY)
        for b in reversed(self.blocks):
            dY=b.backward(dY)
        if self.mode==0:
            dY=self.dropout1.backward(dY)
        dY=self.pool1.backward(dY)
        dY=self.relu1.backward(dY)
        dY=self.b_norm1.backward(dY)
        dY=self.conv1.backward(dY)

        return dY
    def step(self,lr,beta=0.9):
        layers=[
            self.conv1,
            self.lin_layer1
        ]

        for layer in layers:
            layer.v_dW=beta*layer.v_dW+ (1-beta)*layer.dW
            layer.v_db=beta*layer.v_db+ (1-beta)*layer.db
            layer.W-=lr*layer.v_dW
            layer.b-=lr*layer.v_db

        for b in self.blocks:
            b.step(lr,beta)

        self.b_norm1.v_d_gammas=beta*self.b_norm1.v_d_gammas + (1-beta)*self.b_norm1.d_gammas
        self.b_norm1.v_d_betas=beta*self.b_norm1.v_d_betas + (1-beta)*self.b_norm1.d_betas
        self.b_norm1.gammas-=lr*self.b_norm1.v_d_gammas
        self.b_norm1.betas-=lr*self.b_norm1.v_d_betas

    def update_lr(self,lr_max,e,lr_min,epochs):
        lr=lr_min + ((lr_max-lr_min)/2)*(1+math.cos(torch.pi*e/epochs))
        return lr
    def fit(self,train_data,vald_data,beta=0.9,lr_max=0.1,epochs=10,lr_scheduling=True):
        history = {
            "training_loss": [],
            "validation_loss": [],
            "training_acc": [],
            "validation_acc": []
        }
        best_val_acc=float(0)
        for e in range(epochs):
            total_loss = 0
            vald_acc=0
            train_acc=0
            vald_loss=0
            lr=self.update_lr(lr_max,e,lr_min=0.00008,epochs=epochs) if lr_scheduling==True else lr_max
           
            for i,(images,labels) in enumerate(train_data):
                images=images.to(device)
                labels=labels.to(device)
                predictions=self.forward(images)
                labels=labels.float().unsqueeze(1)
                loss=BCEWithLogitsLoss(predictions,labels)
                gradient_last=BCEWithLogitsLoss_backward(predictions,labels)
                self.backward(gradient_last)
                self.step(lr,beta=beta)
                total_loss += loss.item()*len(labels)

                predicted_label=(predictions>=0).float()
                train_acc+=(predicted_label==labels).sum().item()
                
                #print(f"Batch {i+1}/{len(train_data)}: Loss={loss.item():.6f}")
                # Track loss
                
            #Validation
            self.mode=1

            for images,labels in vald_data:
                images=images.to(device)
                labels=labels.to(device)
                vald_pred=self.forward(images)
                labels=labels.float().unsqueeze(1)
                predicted_label=(vald_pred>=0).float()
                vald_acc+=(predicted_label==labels).sum().item()
                vald_loss+=BCEWithLogitsLoss(vald_pred,labels).item()*len(labels)

            self.mode=0 #reset
            total_loss=total_loss/len(train_data.dataset)
            vald_loss=vald_loss/len(vald_data.dataset)
            
            train_acc=100*train_acc/len(train_data.dataset)
            vald_acc=100*vald_acc/len(vald_data.dataset)
            if vald_acc>best_val_acc:
                best_val_acc=vald_acc
                torch.save(self.state_dict(),"custom-cnn-cat-dog.pth")

            history["training_loss"].append(total_loss)
            history["validation_loss"].append(vald_loss)
            history["training_acc"].append(train_acc)
            history["validation_acc"].append(vald_acc)

            print(f"After Epoch {e+1}/{epochs}")
            print(f"Training Loss:       {total_loss:.6f}")
            print(f"Validation Loss:     {vald_loss:.6f}")
            print(f"Training Accuracy:   {train_acc:.2f}%")
            print(f"Validation Accuracy: {vald_acc:.2f}%")
            print(" ")

        with open("custom-history.json","w") as file:
            json.dump(history,file,indent=4)


if __name__ == "__main__":
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor()
    ])
    dataset = datasets.ImageFolder(
        root="PetImages",
        transform=transform
    )

    model=ConvNeuNet(drop=0.2,num_blocks=2)
    print(dataset.classes)

    train_dataset,vald_dataset=random_split(dataset,[10000,2568],generator=torch.Generator().manual_seed(882))
    train_data = DataLoader(train_dataset, batch_size=32,shuffle=True)  
    vald_data = DataLoader(vald_dataset, batch_size=32,shuffle=False) 

    model.fit(train_data,vald_data,lr_max=0.1,beta=0.6,epochs=50,lr_scheduling=True)

    torch.set_printoptions(sci_mode=False)