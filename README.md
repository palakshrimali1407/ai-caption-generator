# 🖼️ AI Image Caption Generator

A Streamlit web app that generates descriptive captions for uploaded images
using a **vision-language model** (Qwen2.5-VL) via the HuggingFace Inference
Providers chat-completions API.

## Features

- ✅ Drag & drop image upload (single or batch)
- ✅ Auto-generated captions
- ✅ Multiple caption styles: **Detailed**, **Short**, **Alt-text**, **Social Media**
- ✅ Copy-to-clipboard button per caption
- ✅ Batch image processing
- ✅ Bonus: alt-text for accessibility, multilingual captions (generated
  natively by the model, in 7 languages), CSV export

## Tech Stack

Python · Streamlit · HuggingFace Inference Providers (google/gemma-4-31B-it, with zai-org/GLM-4.6V-Flash as fallback)

### Why this specific model?

The HuggingFace Inference Providers marketplace changes which models each
provider hosts fairly often, and the "auto" routing endpoint depends on
provider settings tied to your specific account, which isn't predictable in
advance. The models used here were verified live (not guessed) by querying
HuggingFace's own model-listing API right before building this:

```
https://huggingface.co/api/models?inference_provider=novita,nscale&pipeline_tag=image-text-to-text
```

`google/gemma-4-31B-it` is tried first because it's a plain instruct model
that writes its answer directly. `zai-org/GLM-4.6V-Flash` is kept as a
fallback, but it's a **reasoning-style** model - it can spend its entire
token budget on internal "thinking" before writing the visible caption,
which produces an empty-looking result if the budget runs out too soon. The
app gives it a generous 800-token budget and treats an empty response as a
failure so it automatically falls through to the next model/provider rather
than silently showing a blank caption.

If image captioning ever stops working again (HuggingFace's provider catalog
keeps shifting), re-run that same API query (swap in whichever providers you
have enabled at https://huggingface.co/settings/inference-providers) to see
what's currently live, then update `VISION_MODEL` / `CAPTION_ENDPOINTS` in
`app.py` accordingly. The app already tries 4 model/provider combinations in
sequence before giving up, and reports exactly which ones failed and why.

---

## 1. Get a free HuggingFace API token

1. Create a free account at https://huggingface.co/join
2. Go to https://huggingface.co/settings/tokens
3. Click **New token** → give it "Read" access → copy it

You'll paste this into the app's sidebar (or set it as a secret when deploying).
This is required — the chat-completions endpoint needs authentication even
for casual/free-tier use.

## 2. Run locally

```bash
git clone <this-repo-or-copy-these-files>
cd image-caption-generator
pip install -r requirements.txt
streamlit run app.py
```

Open the URL Streamlit prints (usually `http://localhost:8501`), paste your
HF token into the sidebar, upload an image, and click **Generate Captions**.

## 3. Deploy for your demo (free options)

### Option A — Streamlit Community Cloud (easiest)

1. Push this folder to a GitHub repo.
2. Go to https://share.streamlit.io → **New app** → select your repo/branch → set main file to `app.py`.
3. In **Advanced settings → Secrets**, add:
   ```toml
   HF_TOKEN = "hf_xxxxxxxxxxxxxxxxxxxx"
   ```
   (Then update `app.py` to read `st.secrets.get("HF_TOKEN", "")` as the default
   value for the token field, so judges don't need to type it in.)
4. Click **Deploy**. You'll get a public `*.streamlit.app` URL to share.

### Option B — HuggingFace Spaces

1. Create a new Space at https://huggingface.co/new-space → pick **Streamlit** as the SDK.
2. Upload `app.py`, `requirements.txt`, and the `.streamlit/` folder.
3. Add your HF token as a Space secret named `HF_TOKEN`.
4. The Space builds automatically and gives you a public URL.

---

## Troubleshooting

- **`NameResolutionError` / `getaddrinfo failed` for `api-inference.huggingface.co`**:
  That old endpoint was deprecated in favor of `router.huggingface.co`. This
  app already uses the current URL - if you forked an older version of this
  code, update `HF_CHAT_URL` in `app.py`.
- **`400: Model not supported by provider hf-inference`**: this happens if you
  try to point the app back at a classic captioning model like
  `Salesforce/blip-image-captioning-large` - that pipeline type isn't served
  by `hf-inference` anymore. This app uses `Qwen/Qwen2.5-VL-7B-Instruct`
  through the chat-completions endpoint instead, which is supported.
- **`400: model_not_supported` / "not supported by any provider you have
  enabled"**: HuggingFace's auto-router only considers providers enabled on
  your account's Inference Providers settings page, which varies per account.
  The app already handles this by trying HF's own `hf-inference` provider
  first, then falling back through a few named providers
  (`fireworks-ai`, `novita`, `hyperbolic`) that are known to host this model.
  If all of them fail for your account, check
  https://huggingface.co/settings/inference-providers and enable a couple of
  providers there, or swap in a different vision model from
  https://huggingface.co/models?pipeline_tag=image-text-to-text
- **401 Unauthorized**: your HF token is missing, expired, or lacks "Read"
  permission — generate a new one at huggingface.co/settings/tokens.
- **Empty caption box, no error shown**: this happened with
  `zai-org/GLM-4.6V-Flash`, a reasoning-style model that can spend its whole
  token budget "thinking" before writing a visible answer. Fixed by trying a
  plain instruct model (`google/gemma-4-31B-it`) first and by having the app
  treat an empty response as a failure (triggering fallback) rather than
  displaying it as a blank caption.
- **429 / 503 errors**: free-tier rate limiting or a cold-starting model —
  the app automatically retries a few times with a short delay.
- **Other connection errors**: check that your network/firewall allows
  outbound HTTPS to `router.huggingface.co` (some corporate/campus Wi-Fi
  blocks unfamiliar domains — try a phone hotspot if the bootcamp Wi-Fi is
  restrictive).

## Notes for the bootcamp demo

- Since HuggingFace's model landscape changes fairly often, if captioning
  ever breaks again during your demo, the fastest fix is usually swapping the
  `VISION_MODEL` constant in `app.py` for another vision-capable chat model
  from https://huggingface.co/models?pipeline_tag=image-text-to-text&inference_provider=hf-inference
- Without an API token the app won't work at all now (the chat-completions
  endpoint always requires auth) — always demo with a token loaded.
- Multilingual captions are generated directly by the model via the prompt
  (no separate translation library needed), which tends to read more
  naturally than machine-translating an English caption afterward.
