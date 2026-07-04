"""
AI Image Caption Generator
---------------------------
A Streamlit web app that generates descriptive captions for uploaded images
using a vision-language model (Qwen2.5-VL) via the HuggingFace Inference
Providers chat-completions API.

Features:
- Drag & drop image upload (single or batch)
- Auto-generated captions
- Multiple caption style options (Detailed, Short, Alt-text, Social Media)
- Copy-to-clipboard for each caption
- Batch image processing
- Bonus: multilingual captions (generated natively by the model) + CSV export

Note on model choice: classic image-captioning pipelines (e.g. BLIP) are no
longer served by HuggingFace's free "hf-inference" provider as of 2026 - that
provider now focuses on embeddings/classification/small text models. Image
captioning is done instead by prompting a vision-language chat model, which
is the currently supported approach for this task on the Inference API.
"""

import io
import time
import base64
import requests
import pandas as pd
import streamlit as st
from PIL import Image

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Image Caption Generator",
    page_icon="🖼️",
    layout="wide",
)

VISION_MODEL = "google/gemma-4-31B-it"  # simple instruct model, answers directly (no hidden reasoning)

# Confirmed via https://huggingface.co/api/models?inference_provider=...&pipeline_tag=image-text-to-text
# that these model/provider combos are currently live. gemma-4-31B-it is tried
# first since it's a plain instruct model that answers directly; GLM-4.6V-Flash
# is a reasoning-style model that can spend its token budget "thinking" before
# writing the visible answer, so it's kept as a fallback with a larger budget.
CAPTION_ENDPOINTS = [
    ("https://router.huggingface.co/v1/chat/completions", "google/gemma-4-31B-it:novita"),
    ("https://router.huggingface.co/v1/chat/completions", "google/gemma-4-31B-it:nscale"),
    ("https://router.huggingface.co/v1/chat/completions", "zai-org/GLM-4.6V-Flash:novita"),
    ("https://router.huggingface.co/v1/chat/completions", "zai-org/GLM-4.6V-Flash:nscale"),
]

CAPTION_STYLES = ["Detailed", "Short", "Alt-text", "Social Media"]

LANGUAGES = [
    "English",
    "Hindi",
    "Spanish",
    "French",
    "German",
    "Japanese",
    "Arabic",
]

STYLE_INSTRUCTIONS = {
    "Detailed": "Write a detailed, descriptive caption for this image in 2-3 sentences.",
    "Short": "Write a very short caption for this image, 5-10 words maximum. No period at the end.",
    "Alt-text": (
        "Write concise, accessibility-friendly alt text for this image, under 125 "
        "characters, describing only what is visibly present in neutral language."
    ),
    "Social Media": (
        "Write a fun, engaging social-media-style caption for this image, "
        "including 1-2 relevant emojis."
    ),
}

# ----------------------------------------------------------------------------
# Session state init
# ----------------------------------------------------------------------------
if "results" not in st.session_state:
    st.session_state.results = []  # list of dicts: filename, style, language, caption, image

# ----------------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------------


def build_prompt(style: str, language: str) -> str:
    instruction = STYLE_INSTRUCTIONS.get(style, STYLE_INSTRUCTIONS["Detailed"])
    if language != "English":
        instruction += f" Respond only in {language}, using {language} script."
    return instruction


def image_to_data_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


def _try_endpoint(url: str, model_id: str, token: str, prompt: str, image_data_uri: str, retries: int = 2):
    """Attempt a single provider endpoint. Returns caption text, or raises."""
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model_id,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": image_data_uri}},
                ],
            }
        ],
        "max_tokens": 800,  # generous headroom in case the model does internal reasoning first
    }

    last_error = None
    for _ in range(retries):
        response = requests.post(url, headers=headers, json=payload, timeout=90)

        if response.status_code == 200:
            data = response.json()
            try:
                content = data["choices"][0]["message"]["content"]
            except (KeyError, IndexError, TypeError):
                raise RuntimeError(f"Unexpected response format: {str(data)[:300]}")

            content = (content or "").strip()
            if not content:
                # Some models (reasoning-style) can return an empty visible
                # answer if they spend the whole budget "thinking". Don't
                # silently show a blank caption - treat this as a failure so
                # the caller can fall back to the next model/provider.
                raise RuntimeError(
                    f"Model returned an empty caption (finish_reason="
                    f"{data['choices'][0].get('finish_reason', '?')}) - "
                    f"likely spent its token budget on internal reasoning."
                )
            return content

        elif response.status_code in (503, 429):
            # Model loading or rate-limited - wait and retry the SAME endpoint
            last_error = f"{response.status_code}: {response.text[:200]}"
            time.sleep(5)
            continue
        else:
            # 400/404/model_not_supported etc - not worth retrying this endpoint
            raise RuntimeError(f"{response.status_code}: {response.text[:300]}")

    raise RuntimeError(f"No response after {retries} retries. Last error: {last_error}")


def query_caption(img: Image.Image, token: str, style: str, language: str) -> str:
    """Ask a vision-language model to caption the image, trying several providers."""
    if not token:
        raise RuntimeError(
            "No HuggingFace API token provided. Add a free token in the sidebar - "
            "the chat-completions endpoint requires authentication even for free-tier use."
        )

    prompt = build_prompt(style, language)
    data_uri = image_to_data_uri(img)

    errors = []
    for url, model_id in CAPTION_ENDPOINTS:
        try:
            return _try_endpoint(url, model_id, token, prompt, data_uri)
        except Exception as e:
            errors.append(f"[{model_id}] {e}")
            continue

    raise RuntimeError(
        "All providers failed. Details: " + " | ".join(errors)
    )


def copy_button(text: str, key: str):
    """A small HTML/JS copy-to-clipboard button (Streamlit has no native one)."""
    safe_text = text.replace("`", "'").replace("\\", "\\\\").replace("\n", " ")
    st.components.v1.html(
        f"""
        <button onclick="navigator.clipboard.writeText(`{safe_text}`)"
            style="
                background-color:#6c5ce7;
                color:white;
                border:none;
                padding:6px 14px;
                border-radius:6px;
                cursor:pointer;
                font-size:13px;
            ">
            📋 Copy Caption
        </button>
        """,
        height=40,
    )


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
st.sidebar.title("⚙️ Settings")

hf_token = st.sidebar.text_input(
    "HuggingFace API Token",
    type="password",
    help=(
        "Get a free token at huggingface.co/settings/tokens (Read access is enough). "
        "Required - the chat-completions API needs authentication."
    ),
)

selected_styles = st.sidebar.multiselect(
    "Caption style(s)", CAPTION_STYLES, default=["Detailed"]
)

selected_languages = st.sidebar.multiselect(
    "Language(s)", LANGUAGES, default=["English"]
)

st.sidebar.markdown("---")
st.sidebar.caption(
    f"Tech stack: Python, Streamlit, HuggingFace Inference Providers ({VISION_MODEL})"
)

# ----------------------------------------------------------------------------
# Main UI
# ----------------------------------------------------------------------------
st.title("🖼️ AI Image Caption Generator")
st.write(
    "Upload one or more images and generate descriptive captions using a "
    "vision-language model. Choose caption styles and languages in the sidebar."
)

uploaded_files = st.file_uploader(
    "Drag & drop image(s) here, or click to browse",
    type=["png", "jpg", "jpeg", "webp"],
    accept_multiple_files=True,
)

generate = st.button("✨ Generate Captions", type="primary", disabled=not uploaded_files)

if generate:
    if not hf_token:
        st.error(
            "Please add a free HuggingFace API token in the sidebar - it's required "
            "for this API. Get one at huggingface.co/settings/tokens."
        )
    elif not selected_styles:
        st.error("Please select at least one caption style in the sidebar.")
    elif not selected_languages:
        st.error("Please select at least one language in the sidebar.")
    else:
        st.session_state.results = []
        progress = st.progress(0, text="Starting...")
        total_calls = len(uploaded_files) * len(selected_styles) * len(selected_languages)
        done = 0

        for file in uploaded_files:
            try:
                img = Image.open(file).convert("RGB")
            except Exception as e:
                st.error(f"Could not open {file.name}: {e}")
                continue

            for style in selected_styles:
                for lang_name in selected_languages:
                    progress.progress(
                        done / total_calls,
                        text=f"Captioning {file.name} ({style} / {lang_name})...",
                    )
                    try:
                        caption = query_caption(img, hf_token, style, lang_name)
                        st.session_state.results.append(
                            {
                                "filename": file.name,
                                "style": style,
                                "language": lang_name,
                                "caption": caption,
                                "image": img,
                            }
                        )
                    except Exception as e:
                        st.error(f"Failed on {file.name} ({style}/{lang_name}): {e}")
                    done += 1

        progress.progress(1.0, text="Done!")
        time.sleep(0.3)
        progress.empty()

# ----------------------------------------------------------------------------
# Results display
# ----------------------------------------------------------------------------
if st.session_state.results:
    st.markdown("## Results")

    # Group by filename for a clean layout
    seen_files = []
    for r in st.session_state.results:
        if r["filename"] not in seen_files:
            seen_files.append(r["filename"])

    for fname in seen_files:
        file_results = [r for r in st.session_state.results if r["filename"] == fname]
        st.markdown(f"### 📁 {fname}")
        col_img, col_caps = st.columns([1, 2])

        with col_img:
            st.image(file_results[0]["image"], use_container_width=True)

        with col_caps:
            for idx, r in enumerate(file_results):
                st.markdown(f"**{r['style']} · {r['language']}**")
                st.code(r["caption"], language=None)
                copy_button(r["caption"], key=f"{fname}_{idx}")
                st.markdown("")

        st.divider()

    # CSV export (bonus feature)
    export_df = pd.DataFrame(
        [
            {
                "filename": r["filename"],
                "style": r["style"],
                "language": r["language"],
                "caption": r["caption"],
            }
            for r in st.session_state.results
        ]
    )
    csv_bytes = export_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "⬇️ Export all captions to CSV",
        data=csv_bytes,
        file_name="image_captions.csv",
        mime="text/csv",
    )
