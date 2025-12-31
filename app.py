import streamlit as st
import cv2
import numpy as np
from PIL import Image

st.title("🧑‍🦱 Détection de visages avec Viola-Jones")

st.markdown("""
### 📌 Mode d'emploi
- Téléversez une image contenant un ou plusieurs visages
- Ajustez les paramètres de détection
- Les visages détectés seront entourés de rectangles
- Vous pourrez enregistrer l'image finale
""")

uploaded_file = st.file_uploader(
    "📤 Téléverser une image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    # ===== Charger l'image =====
    image = Image.open(uploaded_file).convert("RGB")
    image_np = np.array(image)
    image_cv = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)

    st.subheader("📷 Image originale")
    st.image(image, width="stretch")

    # ===== Sidebar paramètres =====
    st.sidebar.header("⚙️ Paramètres de détection")

    rect_color = st.sidebar.color_picker(
        "🎨 Couleur des rectangles",
        "#00FF00"
    )

    min_neighbors = st.sidebar.slider(
        "minNeighbors", 1, 10, 5
    )

    scale_factor = st.sidebar.slider(
        "scaleFactor", 1.05, 1.5, 1.1, step=0.05
    )

    # ===== Détection Viola-Jones =====
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    gray = cv2.cvtColor(image_cv, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=scale_factor,
        minNeighbors=min_neighbors
    )

    # ===== Dessin des rectangles =====
    rect_color = rect_color.lstrip("#")
    bgr_color = tuple(int(rect_color[i:i+2], 16) for i in (4, 2, 0))

    for (x, y, w, h) in faces:
        cv2.rectangle(
            image_cv,
            (x, y),
            (x + w, y + h),
            bgr_color,
            2
        )

    st.subheader(f"🧑‍🦱 Visages détectés : {len(faces)}")

    image_result = cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB)
    st.image(image_result, width="stretch")

    # ======================
    # Enregistrement / Téléchargement de l'image
    # ======================
    _, buffer = cv2.imencode(".jpg", image_cv)

    st.download_button(
        label="💾 Télécharger l'image avec détection",
        data=buffer.tobytes(),
        file_name="image_detection_visages.jpg",
        mime="image/jpeg"
    )
