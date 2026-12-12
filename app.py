import io
import os
import subprocess
import sys
import zipfile
import cv2
from huggingface_hub import hf_hub_download, list_repo_files
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import streamlit as st
import torch

st.set_page_config(page_title="Sparsh Tactile Force Field", layout="wide")
st.title("Sparsh: Self-Supervised Tactile Force-Field Visualization")

# Clone Sparsh repo on first boot so we can import its models & configs
if not os.path.exists("sparsh"):
    subprocess.run(
        [
            "git",
            "clone",
            "--depth",
            "1",
            "https://github.com/facebookresearch/sparsh.git",
            "sparsh",
        ],
        check=True,
    )

if "sparsh" not in sys.path:
    sys.path.insert(0, os.path.abspath("sparsh"))


def find_weight_file(repo_id: str) -> str:
    """Automatically find the checkpoint/safetensors file in a Hugging Face repo."""
    files = list_repo_files(repo_id)
    for ext in (".ckpt", ".pth", ".pt", ".safetensors"):
        matches = [f for f in files if f.endswith(ext)]
        if matches:
            # Prefer dino-specific checkpoint if multiple exist
            dino_matches = [m for m in matches if "dino" in m.lower()]
            return dino_matches[0] if dino_matches else matches[0]
    raise FileNotFoundError(f"No model weight files found in {repo_id}. Files: {files}")


@st.cache_resource
def load_sparsh_forcefield_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Download pretrained DINO encoder from facebook/sparsh-dino-base
    encoder_ckpt = hf_hub_download(
        repo_id="facebook/sparsh-dino-base",
        filename="dino_vitbase.ckpt",
    )

    # 2. Download DIGIT force-field decoder from facebook/sparsh-digit-forcefield-decoder
    decoder_repo = "facebook/sparsh-digit-forcefield-decoder"
    decoder_filename = find_weight_file(decoder_repo)
    decoder_ckpt = hf_hub_download(
        repo_id=decoder_repo,
        filename=decoder_filename,
    )

    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate

    with initialize_config_dir(
        config_dir=os.path.abspath("sparsh/config"), version_base=None
    ):
        cfg = compose(
            config_name="default",
            overrides=[
                "+experiment=downstream_task/forcefield/digit_dino",
                "override data: digit",
            ],
        )

    model = instantiate(cfg.task.model)

    # Load encoder weights
    enc_state = torch.load(encoder_ckpt, map_location=device)
    enc_dict = enc_state.get("state_dict", enc_state.get("model", enc_state))
    model.load_state_dict(enc_dict, strict=False)

    # Load decoder weights (supports both .ckpt/.pth and .safetensors)
    if decoder_ckpt.endswith(".safetensors"):
        from safetensors.torch import load_file
        dec_dict = load_file(decoder_ckpt, device=device)
    else:
        dec_state = torch.load(decoder_ckpt, map_location=device)
        dec_dict = dec_state.get("state_dict", dec_state.get("model", dec_state))

    model.load_state_dict(dec_dict, strict=False)
    model.to(device).eval()
    return device, model


def preprocess_pair(pressed_arr, blank_arr, size=(224, 224)):
    p = cv2.resize(pressed_arr, size).astype(np.float32) / 255.0
    b = cv2.resize(blank_arr, size).astype(np.float32) / 255.0
    stacked = np.concatenate([p, b], axis=-1)  # (H, W, 6)
    return torch.from_numpy(stacked).permute(2, 0, 1).unsqueeze(0)  # (1, 6, H, W)


with st.spinner("Loading Sparsh DINO encoder & force-field decoder..."):
    try:
        device, model = load_sparsh_forcefield_model()
        model_ready = True
    except Exception as e:
        st.error(f"Model loading error: {e}")
        model_ready = False

col1, col2 = st.columns(2)
with col1:
    pressed_files = st.file_uploader(
        "Upload Pressed DIGIT Photos",
        type=["png", "jpg", "jpeg"],
        accept_multiple_files=True,
    )
with col2:
    blank_file = st.file_uploader(
        "Upload Blank (No-Contact) Photo",
        type=["png", "jpg", "jpeg"],
    )

arrow_scale = st.slider("Shear Arrow Scale", 0.5, 5.0, 1.5, 0.1)

if pressed_files and blank_file and model_ready:
    blank_arr = np.array(Image.open(blank_file).convert("RGB"))
    zip_buffer = io.BytesIO()

    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for idx, p_file in enumerate(pressed_files):
            st.divider()
            pressed_arr = np.array(Image.open(p_file).convert("RGB"))
            inp = preprocess_pair(pressed_arr, blank_arr).to(device)

            with torch.no_grad():
                pred = model(inp)

            field = pred.squeeze(0).cpu().numpy()
            fx, fy, fz = field[0], field[1], field[2]
            gh, gw = fz.shape
            yy, xx = np.mgrid[0:gh, 0:gw]

            fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
            ax[0].imshow(pressed_arr)
            ax[0].set_title(f"Pressed Photo ({p_file.name})")
            ax[0].axis("off")

            im = ax[1].imshow(fz, cmap="inferno")
            ax[1].set_title("Predicted Normal Force (Fz)")
            ax[1].axis("off")
            fig.colorbar(im, ax=ax[1], shrink=0.7)

            ax[2].imshow(fz, cmap="gray", alpha=0.4)
            ax[2].quiver(
                xx, yy, fx, -fy, color="cyan", scale=10.0 / arrow_scale, width=0.006
            )
            ax[2].set_title("Shear Force Vector Field (Fx, Fy)")
            ax[2].axis("off")

            plt.tight_layout()
            st.pyplot(fig)

            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
            zf.writestr(f"{idx+1:02d}_sparsh_forcefield.png", buf.getvalue())
            plt.close(fig)

    st.sidebar.download_button(
        "Download Force Field Outputs (ZIP)",
        data=zip_buffer.getvalue(),
        file_name="sparsh_forcefields.zip",
        mime="application/zip",
    )
