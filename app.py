import streamlit as st
from PIL import Image
from model_utils.utils import *
from model_utils.model import *

st.set_page_config(
    page_title="Neural Style Transfer",
    page_icon="🎨",
    layout="wide"
)

# Stop flag
if "stop" not in st.session_state:
    st.session_state.stop = False


st.title("🎨 Neural Style Transfer")

st.write(
    "Upload a **content image** and a **style image**, then click "
    "**Generate** to create your stylized artwork."
)


uploaded_content_image = st.file_uploader(
    "🖼️ Upload Content Image",
    type=["jpg", "jpeg", "png"]
)

uploaded_style_image = st.file_uploader(
    "🎭 Upload Style Image",
    type=["jpg", "jpeg", "png"]
)


# check if the content image is uploaded and style image
if uploaded_content_image and uploaded_style_image:

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Content Image")
        st.image(Image.open(uploaded_content_image))

    with col2:
        st.subheader("Style Image")
        st.image(Image.open(uploaded_style_image))


    st.divider()


    col1, col2 = st.columns(2)


    with col1:
        generate = st.button(
            "✨ Generate Stylized Image"
        )


    with col2:
        stop = st.button(
            "🛑 Stop"
        )


    if stop:
        st.session_state.stop = True


    if generate:

        st.session_state.stop = False

        loss_text = st.empty()

        progress_bar = st.progress(0)

        image_placeholder = st.empty()


        with st.spinner("Generating... This may take a minute ⏳"):
            # passing image placeholder to style image function which wiil generate image each epoch

            style_image(
                uploaded_content_image,
                uploaded_style_image,
                image_placeholder,
                progress_bar,
                loss_text
            )


        st.success("Done! 🎉")