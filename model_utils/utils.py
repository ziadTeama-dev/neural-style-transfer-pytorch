import torchvision.transforms as transforms
import torchvision.utils as vutils
import torch 
import torch.nn as nn 
import streamlit as st


from model_utils.model import *
from PIL import Image

# transform and normalize the image
def transform_style_content(content_image : str , style_image:str):

   max_size = 1080
   
   
   transform = transforms.Compose([
   
       transforms.Resize(max_size), 
       
       transforms.ToTensor(),
       
   
       transforms.Normalize(
           mean=[0.485, 0.456, 0.406], 
           std=[0.229, 0.224, 0.225]
       )
   ])
   
   
   content_image = Image.open(content_image).convert("RGB")
   style_image = Image.open(style_image).convert("RGB")
   
#    adding batch to the image using unsqueeze
   content_tensor = transform(content_image).unsqueeze(0)
   style_tensor = transform(style_image).unsqueeze(0)

   return content_tensor ,style_tensor


# this function will generate each epoch an stylized image

def style_image(
    content_image,
    style_image,
    image_placeholder,
    progress_bar,
    loss_text
):
    print(torch.cuda.is_available())
    content_tensor, style_tensor = transform_style_content(
        content_image,
        style_image
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = style_transfer().to(device)
    model.eval()

    content_tensor = content_tensor.to(device)
    style_tensor = style_tensor.to(device)

    generated_image = content_tensor.clone().to(device)
    generated_image.requires_grad_(True)

    lr = 0.005
    epochs = 2000

    optimizer = torch.optim.Adam([generated_image], lr=lr)

    content_loss = nn.MSELoss()
    style_loss = nn.MSELoss()

    for e in range(epochs):

        if st.session_state.stop:
          st.warning(f"Stopped at epoch {e}")
          break

        optimizer.zero_grad()

        _, out_content_tensor = model(content_tensor)
        out_generated, out_generated_content = model(generated_image)
        out_style, _ = model(style_tensor)

        c_loss = content_loss(
            out_generated_content,
            out_content_tensor
        )

        st_loss = 0

        for genfeature, style_feature in zip(out_generated, out_style):

            B, C, H, W = genfeature.shape
            _, _, Hs, Ws = style_feature.shape

            genfeature = genfeature.view(B, C, H * W)
            style_feature = style_feature.view(B, C, Hs * Ws)

            gen_gram = torch.bmm(
                genfeature,
                genfeature.transpose(1, 2)
            )

            style_gram = torch.bmm(
                style_feature,
                style_feature.transpose(1, 2)
            )

            st_loss += style_loss(gen_gram, style_gram)

        total_loss = c_loss + 1e4 * st_loss

        total_loss.backward()
        optimizer.step()

      
        progress_bar.progress((e + 1) / epochs)


        if e % 100 == 0 or e == epochs - 1:

            img = generated_image.detach().cpu().squeeze(0)

            # HWC
            img = img.permute(1, 2, 0)

          
            mean = torch.tensor([0.485, 0.456, 0.406])
            std = torch.tensor([0.229, 0.224, 0.225])

            img = img * std + mean
            img = img.clamp(0, 1).numpy()

            image_placeholder.image(
                img,
                caption=f"Epoch {e}",
                
            )

            loss_text.metric(
                "Total Loss",
                f"{total_loss.item():.4f}"
            )

    return generated_image
    





    





    
    