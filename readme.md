# 🎨 Neural Style Transfer with PyTorch & Streamlit

Transform any image into a work of art by combining the **content** of one image with the **style** of another using **Neural Style Transfer (NST)**.

This project implements Neural Style Transfer from scratch using a pretrained **VGG19** network in PyTorch and provides an interactive **Streamlit** web application.

---

## 📸 Demo

- With training on 512 of **max size** image  
![result](results/stylized_output.png)

--

- With training on 1080 of **max size** image  
![result](results/highres_image.png)



---

## ✨ Features

- 🖼️ Upload any content image
- 🎨 Upload any style image
- ⚡ Interactive Streamlit interface
- 🔥 Uses pretrained VGG19 feature extractor
- 📊 Live loss updates
- 📈 Progress bar during optimization
- 💾 Automatically saves generated image
- 🛑 Stop button to interrupt optimization

---

## 🧠 How It Works

Neural Style Transfer optimizes a generated image to simultaneously minimize:

### Content Loss

Preserves the structure and objects of the content image.

Uses feature maps extracted from VGG19.

---

### Style Loss

Captures textures, colors, and artistic patterns using **Gram Matrices**.

For each selected VGG layer:

- Extract feature maps
- Compute Gram Matrix
- Compare with style image Gram Matrix using MSE loss

---

### Total Loss

```
Total Loss = Content Loss + 10000 × Style Loss
```

The generated image is optimized directly using gradient descent.

---

## 🏗️ Model Architecture

Pretrained:

- VGG19

Feature Layers Used for Style:

```
1
6
11
20
29
```

Content Layer:

```
21
```

Optimizer:

```
Adam
```

Loss:

- Mean Squared Error (MSE)

---

## 📂 Project Structure

```
Neural-Style-Transfer/
│
├── app.py
├── requirements.txt
│
├── model_utils/
│   ├── model.py
│   └── utils.py
│
├── Images/
│   ├── content_images/
│   └── style_images/
│
├── assets/
│   └── demo.gif
│
├── stylized_output.png
│
└── README.md
```

---

## 🚀 Installation

Clone the repository

```bash
git clone https://github.com/ziadTeama-dev/neural-style-transfer-pytorch.git

cd neural-style-transfer
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Run the App

```bash
streamlit run app.py
```

---

## 🖥️ Usage

1. Upload a **Content Image**
2. Upload a **Style Image**
3. Click **Generate Stylized Image**
4. Watch the optimization process
5. Download the generated image

---

## ⚙️ Hyperparameters

| Parameter | Value |
|------------|-------|
| Image Size | 512 |
| Optimizer | Adam |
| Learning Rate | 0.005 |
| Epochs | 2000 |
| Content Weight | 1 |
| Style Weight | 10000 |

---

## 📦 Dependencies

- Python
- PyTorch
- TorchVision
- Streamlit
- Pillow
- Matplotlib

Install everything with:

```bash
pip install -r requirements.txt
```

---

## 🔬 Future Improvements

- Multiple style blending
- Adjustable style/content weights
- Different optimization algorithms
- Mixed precision inference
- Video style transfer
- Faster feed-forward style transfer
- Download generated image directly from the app

---

## 📚 References

- Gatys, Leon A., Alexander S. Ecker, and Matthias Bethge. *A Neural Algorithm of Artistic Style* (2015)
- PyTorch Documentation
- VGG19 Architecture

---

## 👨‍💻 Author

**Ziad Abdelhaliem Teama**

GitHub:
https://github.com/ziadTeama-dev

---
**Note : if didn't find the Images folder it's too big to upload so consider do your own if you want to run the notebook**
---

## ⭐ If you found this project useful, consider giving it a star!


