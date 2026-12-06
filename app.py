import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import streamlit as st
from huggingface_hub import snapshot_download
from huggingface_hub.errors import HfHubHTTPError
from streamlit.errors import StreamlitSecretNotFoundError

from routing import (
    download_model_archive,
    load_baseline,
    load_distilbert,
    missing_model_files,
    predict_baseline,
    predict_distilbert,
)


EXAMPLES = {
    "Duplicate card charge": "I was charged twice for one purchase on my credit card.",
    "Collection calls": (
        "A debt collector keeps calling about a credit card balance I already paid."
    ),
    "Incorrect credit report": (
        "My credit report still shows a loan that is not mine after I filed a dispute."
    ),
}


def setting(name):
    value = os.getenv(name)
    if value:
        return value
    try:
        return st.secrets.get(name)
    except StreamlitSecretNotFoundError:
        return None


@st.cache_resource(show_spinner=False)
def load_bundle(model_dir, repo_id, revision, token, archive_url, archive_checksum):
    folder = Path(model_dir)
    temporary = None
    if archive_url:
        temporary = TemporaryDirectory(prefix="cfpb-model-")
        folder = Path(temporary.name)
        download_model_archive(archive_url, archive_checksum, folder)
    elif repo_id:
        folder = Path(
            snapshot_download(
                repo_id,
                revision=revision,
                token=token or False,
                allow_patterns=[
                    "model.safetensors",
                    "config.json",
                    "routing.json",
                    "tokenizer*.json",
                    "special_tokens_map.json",
                    "vocab.txt",
                    "baseline.json",
                ],
            )
        )
    return folder, load_distilbert(folder), temporary


@st.cache_resource(show_spinner=False)
def load_comparison(folder):
    return load_baseline(folder)


def compare_complaint(complaint, folder):
    if not (folder / "baseline.json").is_file():
        return "This model export does not include the TF-IDF baseline."
    try:
        return predict_baseline(complaint, *load_comparison(folder))
    except (KeyError, OSError, TypeError, ValueError):
        return "Could not read the exported TF-IDF baseline."


def use_example():
    example = st.session_state["example"]
    if example is not None:
        st.session_state["complaint"] = EXAMPLES[example]
        st.session_state.pop("routing_result", None)
        st.session_state.pop("routing_error", None)


def show_prediction(prediction):
    if prediction.needs_review:
        st.warning("Send to manual review")
        st.write(f"Suggested category: **{prediction.category}**")
    else:
        st.success(f"Route to **{prediction.category}**")

    if prediction.threshold is None:
        st.caption(f"Model score: {prediction.score:.3%} · Policy: manual review")
    else:
        st.caption(
            f"Model score: {prediction.score:.3%} · "
            f"Routing threshold: {prediction.threshold:.3%}"
        )


st.set_page_config(page_title="Complaint Router")
st.title("Complaint Router")
st.write("Classify an English-language financial complaint or send it to manual review.")

default_dir = Path(__file__).resolve().with_name("distilbert")
model_dir = Path(os.getenv("CFPB_MODEL_DIR", str(default_dir))).expanduser()
missing = missing_model_files(model_dir)
archive_url = setting("CFPB_MODEL_ARCHIVE_URL") if missing else None
repo_id = setting("CFPB_MODEL_REPO") if missing and not archive_url else None
remote_model = bool(repo_id or archive_url)
source_available = not missing or remote_model
comparison_available = remote_model or (model_dir / "baseline.json").is_file()

if not source_available:
    st.info(f"Add the exported model to enable routing. Missing files: {', '.join(missing)}.")

st.selectbox(
    "Try a fictional example",
    list(EXAMPLES),
    index=None,
    placeholder="Choose an example",
    key="example",
    on_change=use_example,
)
with st.form("routing_form", border=False):
    complaint = st.text_area(
        "Complaint text",
        height=180,
        placeholder="Describe what happened…",
        key="complaint",
    )
    compare = (
        st.checkbox("Compare with TF-IDF + logistic regression") if comparison_available else False
    )
    submitted = st.form_submit_button(
        "Route complaint", type="primary", disabled=not source_available
    )

if submitted:
    st.session_state.pop("routing_result", None)
    st.session_state.pop("routing_error", None)
    if not complaint.strip():
        st.session_state["routing_error"] = "Enter a complaint to continue."
    elif source_available:
        with st.spinner("Routing complaint…"):
            try:
                folder, distilbert, _ = load_bundle(
                    str(model_dir),
                    repo_id,
                    setting("CFPB_MODEL_REVISION") if repo_id else None,
                    setting("HF_TOKEN") if repo_id else None,
                    archive_url,
                    setting("CFPB_MODEL_ARCHIVE_SHA256") if archive_url else None,
                )
                primary = predict_distilbert(complaint, *distilbert)
            except FileNotFoundError as error:
                st.session_state["routing_error"] = str(error)
            except (BadZipFile, HfHubHTTPError, KeyError, OSError, RuntimeError, ValueError):
                st.session_state["routing_error"] = (
                    "Could not load the exported model or score the complaint. "
                    "Check the model files and download settings."
                )
            else:
                comparison = compare_complaint(complaint, folder) if compare else None
                st.session_state["routing_result"] = (primary, comparison)

error = st.session_state.get("routing_error")
predictions = st.session_state.get("routing_result")
if error:
    st.warning(error)
elif predictions:
    primary, comparison = predictions
    st.subheader("DistilBERT decision")
    show_prediction(primary)
    if comparison is not None:
        st.subheader("TF-IDF + logistic regression")
        if isinstance(comparison, str):
            st.info(comparison)
        else:
            show_prediction(comparison)
