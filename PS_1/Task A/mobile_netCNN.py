import torch
import torch.nn as nn
from torchvision import transforms,models,datasets
from torch.utils.data import DataLoader,random_split
import json

transform=transforms.Compose([
        transforms.Resize(232),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],std=[0.229, 0.224, 0.225]
        )
    ]
    )

dataset=datasets.ImageFolder(root="dataset",transform=transform)
train_dataset,vald_dataset=random_split(dataset,[4000,1000],generator=torch.Generator().manual_seed(1655))

train_data=DataLoader(train_dataset,batch_size=32,shuffle=True)
vald_data=DataLoader(vald_dataset,batch_size=32,shuffle=False)

device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
weights=models.MobileNet_V2_Weights.DEFAULT
model=models.mobilenet_v2(weights=weights)

history={
    "training_loss":[],
    "validation_loss":[],
    "training_acc":[],
    "validation_acc":[]
}

for param in model.parameters():
    param.requires_grad=False

model.classifier[1]=nn.Linear(1280,2,bias=True)

model=model.to(device)
model.eval()



criterion=nn.CrossEntropyLoss()
optimiser=torch.optim.Adam(
        model.classifier.parameters(),
        lr=0.001
    )

epochs=6
for e in range(epochs):
    total_loss=0
    vald_loss=0
    train_acc=0
    vald_acc=0

    model.eval()
    with torch.no_grad():
        for images,labels in vald_data:
            correct_preds=0
            images=images.to(device)
            labels=labels.to(device)
            predictions=model(images)
            predicted_labels=predictions.argmax(dim=1)
            correct_preds=(predicted_labels==labels).sum().item()
            vald_acc+=(correct_preds)*100
            loss=criterion(predictions,labels)
            vald_loss+=loss.item()*len(labels)

    history["validation_loss"].append(vald_loss/len(vald_dataset))
    
    vald_acc=vald_acc/len(vald_dataset)
    history["validation_acc"].append(vald_acc)

    model.classifier.train()
    for images,labels in train_data:
        correct_preds=0
        images=images.to(device)
        labels=labels.to(device)
        predictions=model(images)
        predicted_labels=predictions.argmax(dim=1)
        correct_preds=(predicted_labels==labels).sum().item()
        train_acc+=(correct_preds)*100
        optimiser.zero_grad()
        loss=criterion(predictions,labels)
        total_loss+=loss.item()*len(labels)
        loss.backward()
        optimiser.step()
    history["training_loss"].append(total_loss/len(train_dataset))
    print(total_loss/len(train_dataset),"After epoch",e)
    train_acc=train_acc/len(train_dataset)
    history["training_acc"].append(train_acc)
    print("Accuracy:",train_acc,"After epoch",e)

    torch.save(model.state_dict(),"cat-dog-model.pth")
    with open("history.json","w") as file:
        json.dump(history,file,indent=4)