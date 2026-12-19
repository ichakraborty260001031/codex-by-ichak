import torch
import torch.nn as nn
from torchvision import transforms,models,datasets
from torch.utils.data import DataLoader,random_split
import json
import matplotlib.pyplot as plt
import sys
from cnn_pytorch import ConvNeuNet
from PIL import Image

if len(sys.argv) != 2:
    print("Enter model type (custom/mob-net)")
    sys.exit(1)

choice=sys.argv[1]

if choice != "custom" and choice !="mob-net":
    print("Invalid choice type")
    sys.exit(1)

device=torch.device("cuda" if torch.cuda.is_available() else "cpu")

def loadModel(choice):
    if choice=="mob-net":
        transform=transforms.Compose(
            [
                transforms.Resize(232),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],std=[0.229, 0.224, 0.225]
                )
            ]
        )

        dataset=datasets.ImageFolder(root="PetImages",transform=transform)
        training_dataset,vald_dataset=random_split(dataset,[10000,2568],generator=torch.Generator().manual_seed(882))
        vald_data=DataLoader(vald_dataset,batch_size=32,shuffle=False)

        model=models.mobilenet_v2(weights=None)
        model.classifier[1]=nn.Linear(1280,2,bias=True)

        saved_weights=torch.load("cat-dog-model.pth",map_location=device,weights_only=True)
        model.load_state_dict(saved_weights)

        
        with open("history.json","r") as f:
            history=json.load(f)
    elif choice=="custom":
        #do nothing
        transform=transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor()
        ])
        dataset=datasets.ImageFolder(root="PetImages",transform=transform)
        training_dataset,vald_dataset=random_split(dataset,[10000,2568],generator=torch.Generator().manual_seed(882))
        vald_data=DataLoader(vald_dataset,batch_size=32,shuffle=False)
        model=ConvNeuNet(drop=0.2,num_blocks=2)
        saved_weights=torch.load("custom-cnn-cat-dog.pth",map_location=device,weights_only=True)
        model.load_state_dict(saved_weights)
        model.mode=1
        with open("custom-history.json","r") as f:
            history=json.load(f)

    if choice=="mob-net":
        model.eval()
        model=model.to(device)
    elif choice=="custom":
        model.mode=1
        
    return history,vald_data,model,transform

history,vald_data,model,transform=loadModel(choice)
training_loss=history["training_loss"]
validation_loss=history["validation_loss"]
training_acc=history["training_acc"]
validation_acc=history["validation_acc"]

cf_mat=torch.zeros((2,2))

with torch.no_grad():
    for images,labels in vald_data:
        images=images.to(device)
        labels=labels.to(device)

        
        if choice=="mob-net":
            predictions=model(images)
            classified_label=predictions.argmax(dim=1)
        elif choice=="custom":
            predictions=model.forward(images)
            classified_label=(predictions>=0).long().squeeze(1)
        for x,y in zip(labels,classified_label):
            cf_mat[x.item()][y.item()]+=1
        

print(cf_mat)

#METRICS (ASSUMING DOG IS POSITIVE CLASS)
def calculateMetrics(cf_mat):
    TN=cf_mat[0][0].item()
    FP=cf_mat[0][1].item()
    FN=cf_mat[1][0].item()
    TP=cf_mat[1][1].item()

    metrics={
        "accuracy":0,
        "precision":0,
        "recall":0,
        "f1_score":0
    }

    metrics["accuracy"]=(TP+TN)/(TP+TN+FP+FN) if TP+TN+FP+FN!=0 else 0
    metrics["precision"]=(TP)/(TP+FP) if TP+FP!=0 else 0
    metrics["recall"]=TP/(TP+FN) if TP+FN!=0 else 0
    metrics["f1_score"]=(2*metrics["precision"]*metrics["recall"])/(metrics["recall"]+metrics["precision"]) if metrics["recall"]+metrics["precision"]!=0 else 0

    return metrics

fig,axes=plt.subplots(2,2,figsize=(40,20))
epochs=torch.arange(1,len(training_loss)+1)
if choice=="mob-net":
    vald_epochs=torch.arange(len(validation_loss))
else:
    vald_epochs=torch.arange(1,len(validation_loss)+1)
metrics=calculateMetrics(cf_mat)

fig.suptitle("Learning graphs")
axes[0,0].plot(epochs,training_loss,label="Training loss")
axes[0,0].plot(vald_epochs,validation_loss,label="Validation loss")
axes[0,0].set_xlabel("Epochs")
axes[0,0].set_ylabel("Loss")
axes[0,0].legend()

axes[0,1].plot(epochs,training_acc,label="Training accuracy")
axes[0,1].plot(vald_epochs,validation_acc,label="Validation accuracy")
axes[0,1].set_xlabel("Epochs")
axes[0,1].set_ylabel("Accuracy")
axes[0,1].legend()

names=list(metrics.keys())
values=[v*100 for v in metrics.values()]

bars=axes[1,1].bar(names,values,color="red")
axes[1,1].set_ylabel("Percentage (%)")
axes[1,1].bar_label(bars,fmt="%.2f%%",padding=3)
axes[1,1].set_ylim(0,110)

im=axes[1,0].imshow(cf_mat.numpy(),cmap="Greens")
fig.colorbar(im,ax=axes[1][0])

axes[1,0].set_xticks([0,1],["Cat","Dog"])
axes[1,0].set_yticks([0,1],["Cat","Dog"])
axes[1,0].set_xlabel("Predicted Class")
axes[1,0].set_ylabel("Actual Class")


plt.show()

#Prediction time!!
no=2009
img=Image.open(f"testing_samples/{no}.jpg").convert("RGB")
img=transform(img)
img=img.unsqueeze(0)
img=img.to(device)

with torch.no_grad():
    

    if choice=="mob-net":
        predictions=model(img)
        probabilities=torch.softmax(predictions,dim=1)
        cat_prob=probabilities[0,0].item()
        dog_prob=probabilities[0,1].item()

    elif choice=="custom":
        predictions=model.forward(img)
        dog_prob=torch.sigmoid(predictions).item()
        cat_prob=1-dog_prob

print(f"Cat Probability: {cat_prob*100:.2f}%")
print(f"Dog Probability: {dog_prob*100:.2f}%")

print("Predicted Class:", "Dog" if dog_prob>=0.5 else "Cat")