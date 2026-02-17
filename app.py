import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import re
import pickle
import os
import __main__

# --- CONFIGURATION (Matches your Pro Model) ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EMBED_SIZE = 768
HIDDEN_SIZE = 768
NUM_LAYERS = 2


# --- VOCAB CLASS (needed for unpickling) ---
class Vocabulary:
    # Minimal scaffold so pickle can restore stored attributes (stoi/itos, etc.).
    def __init__(self):
        self.itos = []
        self.stoi = {}

    def __len__(self):
        return len(self.itos)


# Make Vocabulary discoverable at the module name used during pickling ("main").
__main__.Vocabulary = Vocabulary


# --- MODEL ARCHITECTURE ---
class EncoderCNN(nn.Module):
    def __init__(self, embed_size):
        super(EncoderCNN, self).__init__()
        self.linear = nn.Linear(2048, embed_size)
        self.relu = nn.ReLU()

    def forward(self, images):
        return self.relu(self.linear(images))


class DecoderRNN(nn.Module):
    def __init__(self, embed_size, hidden_size, vocab_size, num_layers):
        super(DecoderRNN, self).__init__()
        self.embed = nn.Embedding(vocab_size, embed_size)
        self.lstm = nn.LSTM(embed_size, hidden_size, num_layers, dropout=0.5)
        self.linear = nn.Linear(hidden_size, vocab_size)

    def forward(self, features, captions):
        embeddings = self.embed(captions)
        inputs = torch.cat((features.unsqueeze(0), embeddings), dim=0)
        hiddens, _ = self.lstm(inputs)
        return self.linear(hiddens)


class CNNtoRNN(nn.Module):
    def __init__(self, embed_size, hidden_size, vocab_size, num_layers):
        super(CNNtoRNN, self).__init__()
        self.encoder = EncoderCNN(embed_size)
        self.decoder = DecoderRNN(embed_size, hidden_size, vocab_size, num_layers)


# --- LOADING UTILITIES ---
@st.cache_resource
def load_all():
    # Small helper to tolerate file names like "file (1).pth" by trying a few options.
    def _first_existing(paths):
        for p in paths:
            if os.path.exists(p):
                return p
        raise FileNotFoundError(f"None of the candidate files exist: {paths}")

    # 1. Load Vocab
    vocab_path = _first_existing(["vocab.pkl", "vocab (1).pkl"])
    with open(vocab_path, "rb") as f:
        vocab = pickle.load(f)

    # 2. Load Model
    model_path = _first_existing(
        ["my_caption_model_pro.pth", "my_caption_model_pro (1).pth"]
    )
    model = CNNtoRNN(EMBED_SIZE, HIDDEN_SIZE, len(vocab), NUM_LAYERS).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # 3. Load ResNet50 for Features
    resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    resnet = nn.Sequential(*list(resnet.children())[:-1]).to(device)
    resnet.eval()

    return vocab, model, resnet


# --- APP UI ---
st.set_page_config(page_title="AI Image Captioner", page_icon="📷")
st.title("📷 AI Image Captioning")
st.write("Upload an image and let the Pro Model describe it.")

try:
    vocab, model, resnet = load_all()

    uploaded_file = st.file_uploader("Upload Image...", type=["jpg", "jpeg", "png"])

    if uploaded_file:
        img = Image.open(uploaded_file).convert("RGB")
        st.image(img, caption="Target Image", use_container_width=True)

        if st.button("Generate Caption"):
            with st.spinner("Analyzing image..."):
                # Preprocess
                transform = transforms.Compose(
                    [
                        transforms.Resize((224, 224)),
                        transforms.ToTensor(),
                        transforms.Normalize(
                            (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
                        ),
                    ]
                )
                img_t = transform(img).unsqueeze(0).to(device)

                with torch.no_grad():
                    # Extract Features
                    feat = resnet(img_t).reshape(1, 2048)
                    encoded = model.encoder(feat).unsqueeze(0)

                    # Generate Caption (Greedy)
                    states = None
                    caption = []
                    current_input = encoded

                    for _ in range(20):
                        hiddens, states = model.decoder.lstm(current_input, states)
                        output = model.decoder.linear(hiddens.squeeze(0))
                        predicted = output.argmax(1)

                        word = vocab.itos[predicted.item()]
                        if word == "<EOS>":
                            break
                        caption.append(word)
                        current_input = model.decoder.embed(predicted).unsqueeze(0)

                st.success(f"**AI Says:** {' '.join(caption)}")

except Exception as e:
    st.error(f"Error loading model or vocab: {e}")
    st.info(
        "Make sure 'my_caption_model_pro.pth' and 'vocab.pkl' are in the working directory."
    )
