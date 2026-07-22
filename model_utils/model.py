import torchvision
import torch.nn as nn
from torchvision.models import vgg19


class style_transfer(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = vgg19(weights=torchvision.models.VGG19_Weights).features[:30]
        for param in self.model.parameters():
           param.requires_grad = False
        # define the required layer to get feature from 
        self.required_layer=[1, 6, 11, 20, 29]
        self.contnet_layer =21
        
        self.model.fc = nn.Identity()

    
    def forward(self,image):
        output_feature_map=[]
        x=image
        content_feature=None

        for i,layer in enumerate(self.model):
            x=layer(x)
    
            if i in self.required_layer:
             output_feature_map.append(x)

            if i == self.contnet_layer:
               content_feature = x
               
               
    
        return output_feature_map , content_feature

        