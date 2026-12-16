from pathlib import Path
import sys

import pandas as pd
import streamlit as st
from PIL import Image


import os
import argparse
import pandas as pd


def load_annotations(
    annotate_to_path,
    manifest_path,
    annotation_order="Highest Confidence",
):
    """
    Load an annotation file if it exists. Otherwise, create a new one from the manifest.

    Returns a dataframe with columns id, image_path, predicted_class, confidence, human_label, notes
    """

    if not os.path.exists(annotate_to_path):
        manifest_df = pd.read_csv(manifest_path)

        df = pd.DataFrame(
            {
                "id": range(1, len(manifest_df) + 1),
                "image_path": manifest_df["image_path"],
                "predicted_class": pd.NA,
                "confidence": pd.NA,
                "human_label": pd.NA,
                "notes": pd.NA,
            }
        )

        df.to_csv(annotate_to_path, index=False)

    else:
        df = pd.read_csv(annotate_to_path)

    # Prepare columns for annotation UI
    df["human_label"] = df["human_label"].fillna("").astype(str)
    df["notes"] = df["notes"].fillna("").astype(str)

    # ensure confidence sorts numerically
    df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce")

    if annotation_order == "Highest Confidence":
        df = df.sort_values("confidence", ascending=False, na_position="last")

    elif annotation_order == "Lowest Confidence":
        df = df.sort_values("confidence", ascending=True, na_position="last")

    elif annotation_order == "Original Order":
        df = df.sort_values("id")

    return df


def save_annotations(df, save_to_path):
    annotations_save_file = Path(save_to_path)

    df.to_csv(annotations_save_file, index=False)


def main(annotate_to_path, manifest_path, dataset_dir):
    st.title("Open Set Annotation Tool")

    annotation_order = st.sidebar.radio(
        "Annotation Order",
        [
            "Highest Confidence",
            "Lowest Confidence",
            "Original Order",
        ],
    )

    df = load_annotations(annotate_to_path, manifest_path, annotation_order)

    # get first un-reviewed record
    unlabeled = df[df["human_label"] == ""]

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
            image_path = Path(dataset_dir) / row["image_path"]

            image = Image.open(image_path)

            st.image(image, caption=Path(row["image_path"]).name)

    with right:
        st.markdown("### Make Annotations", unsafe_allow_html=True)
        with st.container(border=True, height=700):
            st.container(height=30, border=False)  # some spacing
            # get prediction and confidence
            prediction = row["predicted_class"]
            confidence = row["confidence"]

            if pd.isna(confidence):
                st.info("No predictions available yet.")

            elif confidence < 0.5:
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
                    "Plantothrix",
                    "unknown",
                ],
            )

            notes = st.text_area("Notes", value="")

            st.container(height=30, border=False)  # some spacing

            # Save
            if st.button("Save & Next"):
                df.loc[current_idx, "human_label"] = label
                df.loc[current_idx, "notes"] = notes

                save_annotations(
                    df,
                    save_to_path=annotate_to_path,
                )

                st.rerun()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--annotate_to_path", required=True)
    parser.add_argument("--manifest_path", required=True)
    parser.add_argument("--dataset_path", required=True)

    args = parser.parse_args()

    main(
        annotate_to_path=args.annotate_to_path,
        manifest_path=args.manifest_path,
        dataset_dir=args.dataset_path,
    )
