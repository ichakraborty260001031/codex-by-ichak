import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torchvision import datasets,transforms
from torch.utils.data import DataLoader,random_split
import json

class MaxPool2d:
    def __init__(self,k_size,stride):
        self.k=k_size
        self.s=stride

    def apply(self,X):
        """h_new=(X.shape[2]-self.k)//self.s+1
        w_new=(X.shape[3]-self.k)//self.s+1     #SLOW NON VECTORISED EXPRESSION
        Y=torch.zeros((X.shape[0],X.shape[1],h_new,w_new))
        for i in range((h_new)):
            for j in range((w_new)):
                window=X[:,:,i*self.s:i*self.s+self.k,j*self.s:j*self.s+self.k]
                val=torch.amax(window,dim=(2,3))
                Y[:,:,i,j]=val"""
        unfolded=X.unfold(2,self.k,self.s).unfold(3,self.k,self.s)
        Y=torch.amax(unfolded,dim=(4,5))
        return Y

class AvgPool2d:
    def __init__(self,k_size,stride):
        self.k=k_size
        self.s=stride

    def apply(self,X):
        """h_new=(X.shape[2]-self.k)//self.s+1
        w_new=(X.shape[3]-self.k)//self.s+1             #SLOW NON VECTORISED EXPRESSION
        Y=torch.zeros((X.shape[0],X.shape[1],h_new,w_new))
        for i in range((h_new)):
            for j in range((w_new)):
                window=X[:,:,i*self.s:i*self.s+self.k,j*self.s:j*self.s+self.k]
                val=torch.mean(window,dim=(2,3))
                Y[:,:,i,j]=val"""
        unfolded=X.unfold(2,self.k,self.s).unfold(3,self.k,self.s)
        Y=torch.mean(unfolded,dim=(4,5))
        return Y


class ConvNeuNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1=nn.Conv2d(3,32,3,padding=1)
        self.relu=nn.ReLU()
        #self.pool1=nn.MaxPool2d(4,4)
        self.pool1=MaxPool2d(2,2)
        self.conv2=nn.Conv2d(32,16,3,padding=1)
        self.conv3=nn.Conv2d(16,16,3,padding=1)
        self.pool2=MaxPool2d(2,2)
        self.pool3=AvgPool2d(4,4)
        self.projection1=nn.Conv2d(32,16,1)
        self.lin_layer1=nn.Linear(1024,1)
        self.flatten=nn.Flatten(start_dim=1)
    def forward(self,X):
        X=self.conv1(X)
        X=self.relu(X)
        X=self.pool1.apply(X)
        residue1=X
        X=self.conv2(X)
        X=self.relu(X)
        X=self.conv3(X)
        X=X+self.projection1(residue1)
        X=self.relu(X)
        X=self.pool2.apply(X)
        X=self.pool3.apply(X)
        
        X=self.flatten(X)
        X=self.lin_layer1(X)
        return X

    
    def fit(self,train_data,vald_data,lr=0.1,epochs=10):
        loss_type = nn.BCEWithLogitsLoss()
        vald_loss_type=nn.BCELoss()

        history = {
            "training_loss": [],
            "validation_loss": [],
            "training_acc": [],
            "validation_acc": []
        }
        for e in range(epochs):
            total_loss = 0
            vald_acc=0
            train_acc=0
            vald_loss=0
            for images,labels in train_data:
                predictions=self.forward(images)
                labels=labels.float().unsqueeze(1)
                loss=loss_type(predictions,labels)
                loss.backward()
                total_loss += loss.item()*len(labels)

                predicted_label=(predictions>=0).float()
                train_acc+=(predicted_label==labels).sum().item()
                with torch.no_grad():
                    for param in self.parameters():
                        param -= lr * param.grad
                        param.grad.zero_()

                # Track loss
                

            for images,labels in vald_data:
                vald_pred=self.pred(images)
                labels=labels.float().unsqueeze(1)
                predicted_label=(vald_pred>=0.5).float()
                vald_acc+=(predicted_label==labels).sum().item()
                vald_loss+=vald_loss_type(vald_pred,labels).item()*len(labels)

            total_loss=total_loss/len(train_data.dataset)
            vald_loss=vald_loss/len(vald_data.dataset)
            train_acc=100*train_acc/len(train_data.dataset)
            vald_acc=100*vald_acc/len(vald_data.dataset)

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

        torch.save(self.state_dict(),"custom-cnn-cat-dog.pth")
        with open("custom-history.json","w") as file:
            json.dump(history,file,indent=4)


    def pred(self,X):
        with torch.no_grad():
            X=self.forward(X)
            X=torch.sigmoid(X).to(torch.float32)
            return X

if __name__ == "__main__":
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor()
    ])
    dataset = datasets.ImageFolder(
        root="dataset",
        transform=transform
    )

    model=ConvNeuNet()
    print(dataset.classes)

    train_dataset,vald_dataset=random_split(dataset,[4000,1000],generator=torch.Generator().manual_seed(1655))
    train_data = DataLoader(train_dataset, batch_size=32,shuffle=True)
    vald_data = DataLoader(vald_dataset, batch_size=32,shuffle=False)

    model.fit(train_data,vald_data,lr=0.1,epochs=50)

    torch.set_printoptions(sci_mode=False)
