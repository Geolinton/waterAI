from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

CSV_PATH = Path(
    Path(
        r"D:/waterAI/dataset/open-set_DS/flowcam_L1-S-R1-10x_9_12_2024/annotations/open_set_dev_predictions.csv"
    )
)

IMAGES_DIR = Path(
    r"D:/waterAI/dataset/open-set_DS/flowcam_L1-S-R1-10x_9_12_2024/images"
)


def load_annotations(
    csv_path,
    annotation_order="Highest Confidence",
):

    df = pd.read_csv(csv_path)

    df["human_label"] = df["human_label"].fillna("").astype(str)

    df["notes"] = df["notes"].fillna("").astype(str)

    if annotation_order == "Highest Confidence":
        df = df.sort_values("confidence", ascending=False)

    elif annotation_order == "Lowest Confidence":
        df = df.sort_values("confidence", ascending=True)

    elif annotation_order == "Original Order":
        df = df.sort_values("id")

    return df


def save_annotations(df, csv_path):

    df.to_csv(csv_path, index=False)


def main():
    st.title("Open Set Annotation Tool")

    annotation_order = st.sidebar.radio(
        "Annotation Order",
        [
            "Highest Confidence",
            "Lowest Confidence",
            "Original Order",
        ],
    )

    df = load_annotations(CSV_PATH, annotation_order)

    # get first un-reviewed record
    unlabeled = df[df["human_label"].isna() | (df["human_label"] == "")]

    if len(unlabeled) == 0:
        st.success("All images labeled.")
        st.stop()

    current_idx = unlabeled.index[0]

    row = df.loc[current_idx]

    num_done = len(df) - len(unlabeled)

    # Sidebar
    st.sidebar.header("Progress")

    st.sidebar.write(f"Completed: {num_done}")

    st.sidebar.write(f"Remaining: {len(unlabeled)}")

    # st.progress(num_done / len(df))

    # st.write(f"{num_done}/{len(df)} completed")

    left, right = st.columns(2)

    with left:
        st.markdown("### Image Preview", unsafe_allow_html=True)
        with st.container(border=True, height=700):
            # Display image and prediction
            image_path = IMAGES_DIR / row["image_path"]

            image = Image.open(image_path)

            st.image(image, caption=Path(row["image_path"]).name)

    with right:
        st.markdown("### Make Annotations", unsafe_allow_html=True)
        with st.container(border=True, height=700):
            st.container(height=30, border=False)  # some spacing
            # get prediction and confidence
            prediction = row["predicted_class"]
            confidence = row["confidence"]

            if confidence < 0.5:
                st.error(f"""
                    Prediction: {prediction} ----- 
                    Confidence: {confidence:.3f}
                """)

            elif confidence < 0.8:
                st.warning(f"""
                    Prediction: {prediction} ----- 
                    Confidence: {confidence:.3f}
                """)

            else:
                st.success(f"""
                    Prediction: {prediction} ----- 
                    Confidence: {confidence:.3f}
                """)

            # Annotate with human label and notes
            label = st.radio(
                "Human Label",
                [
                    "Anabaena",
                    "Cylindrospermopsis",
                    "Microcystis",
                    "Planktothrix",
                    "unknown",
                ],
            )

            notes = st.text_area("Notes", value="")

            st.container(height=30, border=False)  # some spacing

            # Save
            if st.button("Save & Next"):
                df.loc[current_idx, "human_label"] = label

                df.loc[current_idx, "notes"] = notes

                save_annotations(df, CSV_PATH)

                st.rerun()


main()
