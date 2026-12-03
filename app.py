# -*- coding: utf-8 -*-
import json
import time
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

# ==========================================
# 1. NOME E CONFIGURAÇÃO DA APLICAÇÃO
# ==========================================
APP_NAME = "FinScan" 
APP_SUBTITLE = "Identificação Inteligente de Espécies Nativas e Invasoras na Costa Portuguesa"

st.set_page_config(
    page_title=f"{APP_NAME} — {APP_SUBTITLE}",
    page_icon="🐟",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "modelo_efficientnetv2b0_meta3.keras"
CLASSES_PATH = BASE_DIR / "classes_meta3.json"
IMG_SIZE = (224, 224)

SPECIES_INFO = {
    "peixe_agulha": ("Peixe-agulha", "Corpo alongado e prateado, comum em águas costeiras superficiais."),
    "peixe_balao_comum": ("Peixe-balão-comum", "Atenção: família Tetraodontidae, potencialmente tóxico (tetrodotoxina)."),
    "peixe_balao_lebre": ("Peixe-balão-lebre", "Atenção: espécie invasora e altamente tóxica (Lagocephalus sceleratus)."),
    "peixe_balao_pintas": ("Peixe-balão-de-pintas", "Atenção: peixe-balão com padrão de pintas, potencialmente tóxico."),
    "peixe_coelho": ("Peixe-coelho", "Espécie herbívora costeira com espinhos dorsais ligeiramente venenosos."),
    "peixe_corneta": ("Peixe-corneta", "Corpo extremamente estreito e focinho tubular característico."),
    "peixe_escorpiao_vermelho": ("Peixe-escorpião-vermelho", "Atenção: possui espinhos dorsais venenosos e elevada camuflagem."),
    "peixe_leao": ("Peixe-leão", "Atenção: espécie com longas barbatanas raiadas e espinhos venenosos."),
    "robalo": ("Robalo", "Espécie costeira prateada muito comum e apreciada na pesca."),
}


# ==========================================
# 2. CARREGAMENTO EM CACHE DO MODELO E CLASSES
# ==========================================
@st.cache_resource(show_spinner="A carregar modelo EfficientNetV2B0...")
def load_artifacts():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Modelo não encontrado: {MODEL_PATH}")
    if not CLASSES_PATH.exists():
        raise FileNotFoundError(f"Ficheiro de classes não encontrado: {CLASSES_PATH}")

    model = tf.keras.models.load_model(MODEL_PATH, compile=False)

    with open(CLASSES_PATH, "r", encoding="utf-8") as f:
        raw_classes = json.load(f)

    if isinstance(raw_classes, dict):
        class_names = [raw_classes[str(i)] for i in range(len(raw_classes))]
    else:
        class_names = list(raw_classes)

    return model, class_names


def format_species_name(raw_name: str) -> str:
    if raw_name in SPECIES_INFO:
        return SPECIES_INFO[raw_name][0]
    return raw_name.replace("_", " ").capitalize()


# ==========================================
# 3. PRÉ-PROCESSAMENTO E INFERÊNCIA
# ==========================================
def preprocess_image(image: Image.Image) -> np.ndarray:
    img = ImageOps.exif_transpose(image).convert("RGB")
    img_array = np.asarray(img, dtype=np.float32)
    img_resized = tf.image.resize(img_array, IMG_SIZE, method="bilinear").numpy()
    return np.expand_dims(img_resized, axis=0)


def predict_species(model: tf.keras.Model, class_names: list[str], image: Image.Image):
    batch = preprocess_image(image)
    t0 = time.perf_counter()
    probs = model(batch, training=False).numpy()[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    results = (
        pd.DataFrame({
            "Classe_Raw": class_names,
            "Espécie": [format_species_name(c) for c in class_names],
            "Probabilidade (%)": np.round(probs * 100.0, 2),
        })
        .sort_values(by="Probabilidade (%)", ascending=False)
        .reset_index(drop=True)
    )

    return results, elapsed_ms


# ==========================================
# 4. INTERFACE WEB (STREAMLIT)
# ==========================================
st.title(f"🐟 {APP_NAME} — {APP_SUBTITLE}")
st.markdown(
    "Aplicação desenvolvida no âmbito da **Fase III de Inteligência Computacional (ISEC)**. "
    "Carregue uma fotografia ou utilize a câmara para identificar automaticamente **9 espécies marinhas** "
    "através de *Transfer Learning* (`EfficientNetV2B0` otimizada com *Grey Wolf Optimizer*)."
)

with st.sidebar:
    st.header(f"🐟 {APP_NAME}")
    st.caption(APP_SUBTITLE)
    st.divider()
    st.subheader("Informação do Modelo")
    st.markdown(
        """
        - **Arquitetura:** `EfficientNetV2B0` (224×224)
        - **Otimização:** Grey Wolf Optimizer (GWO)
        - **Fine-Tuning:** Últimas 60 camadas (BN congeladas)
        - **Test Accuracy:** **82,52%** (1 499 imagens)
        - **F1-Score Macro:** **81,62%**
        """
    )
    st.divider()
    st.subheader("Espécies Reconhecidas (9)")
    for raw_k, (pretty_name, _) in SPECIES_INFO.items():
        st.markdown(f"- {pretty_name}")

    st.divider()
    if st.button("Limpar histórico da sessão", use_container_width=True):
        st.session_state["history"] = []
        st.rerun()

if "history" not in st.session_state:
    st.session_state["history"] = []
if "last_image_sig" not in st.session_state:
    st.session_state["last_image_sig"] = None

try:
    model, class_names = load_artifacts()
except Exception as e:
    st.error(f"Erro ao carregar o modelo ou o ficheiro de classes: {e}")
    st.stop()

input_mode = st.radio(
    "Escolha a origem da imagem:",
    options=["📁 Carregar ficheiro de imagem", "📷 Capturar via câmara / webcam"],
    horizontal=True,
)

uploaded_file = None
source_label = ""

if input_mode == "📁 Carregar ficheiro de imagem":
    uploaded_file = st.file_uploader(
        "Selecione uma imagem (JPG, JPEG, PNG ou WEBP) — pode carregar novas imagens sucessivamente:",
        type=["jpg", "jpeg", "png", "webp"],
    )
    source_label = "Upload"
else:
    uploaded_file = st.camera_input("Aponte a câmara para a fotografia ou exemplar e tire a foto:")
    source_label = "Câmara"

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    results_df, infer_ms = predict_species(model, class_names, image)

    top1 = results_df.iloc[0]
    top2 = results_df.iloc[1]
    raw_pred = top1["Classe_Raw"]
    pretty_pred = top1["Espécie"]
    conf_pct = float(top1["Probabilidade (%)"])

    file_sig = f"{source_label}:{getattr(uploaded_file, 'name', 'cam')}:{uploaded_file.size}"
    if st.session_state["last_image_sig"] != file_sig:
        st.session_state["last_image_sig"] = file_sig
        st.session_state["history"].insert(0, {
            "Origem": source_label,
            "Ficheiro": getattr(uploaded_file, "name", "Captura câmara"),
            "Espécie Prevista": pretty_pred,
            "Confiança (%)": conf_pct,
            "2.ª Opção": f"{top2['Espécie']} ({top2['Probabilidade (%)']:.1f}%)",
            "Tempo (ms)": round(infer_ms, 1),
        })

    col_img, col_res = st.columns([1, 1.3], gap="large")

    with col_img:
        st.subheader("Imagem Submetida")
        display_img = ImageOps.exif_transpose(image)
        st.image(display_img, width=min(display_img.size[0], 500))
        st.caption(f"Dimensão original: {display_img.size[0]}×{display_img.size[1]} px | Redimensionada para 224×224 px")

    with col_res:
        st.subheader("Resultado da Classificação")

        # Cartão completo para o nome da espécie nunca ser cortado
        st.markdown(
            f"""
            <div style="padding: 0.9rem 1.2rem; border-radius: 0.6rem;
                        border: 1px solid rgba(128, 128, 128, 0.35); margin-bottom: 0.8rem;">
                <div style="font-size: 0.88rem; opacity: 0.75; margin-bottom: 0.2rem;">Espécie Prevista</div>
                <div style="font-size: 1.8rem; font-weight: 700; line-height: 1.25; word-wrap: break-word;">
                    {pretty_pred}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        m1, m2 = st.columns(2)
        m1.metric("Nível de Confiança", f"{conf_pct:.2f}%")
        m2.metric("Tempo de Inferência", f"{infer_ms:.0f} ms")

        if conf_pct < 50.0:
            st.warning(
                "Confiança moderada/baixa (< 50%). A imagem pode apresentar pouca iluminação, "
                "estar desfocada ou corresponder a uma espécie fora das 9 classes treinadas."
            )
        elif raw_pred in SPECIES_INFO:
            st.info(f"**Nota:** {SPECIES_INFO[raw_pred][1]}")

        st.markdown("#### Distribuição de Probabilidades por Espécie")
        chart = (
            alt.Chart(results_df)
            .mark_bar(cornerRadiusEnd=4, color="#38bdf8")
            .encode(
                x=alt.X(
                    "Probabilidade (%):Q",
                    scale=alt.Scale(domain=[0, 100]),
                    title="Probabilidade (%)",
                ),
                y=alt.Y(
                    "Espécie:N",
                    sort="-x",
                    title=None,
                    axis=alt.Axis(labelLimit=260, labelFontSize=13),
                ),
                tooltip=[
                    alt.Tooltip("Espécie:N", title="Espécie"),
                    alt.Tooltip("Probabilidade (%):Q", title="Probabilidade (%)", format=".2f"),
                ],
            )
            .properties(height=310)
        )
        st.altair_chart(chart, use_container_width=True)

        with st.expander("Ver tabela detalhada de probabilidades (9 classes)", expanded=False):
            st.dataframe(
                results_df[["Espécie", "Probabilidade (%)"]],
                use_container_width=True,
                hide_index=True,
            )

if st.session_state["history"]:
    st.divider()
    st.subheader(f"Histórico de Testes desta Sessão ({len(st.session_state['history'])} imagens)")
    st.dataframe(
        pd.DataFrame(st.session_state["history"]),
        use_container_width=True,
        hide_index=True,
    )