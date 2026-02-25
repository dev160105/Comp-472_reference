import os
import pandas as pd
from PIL import Image

# Get the absolute path to the directory where this script is located
# This should resolve to C:\Users\dalsa\COMP-472-Project-Group-R\preprocessing\ham10000
BASE_PATH = os.path.dirname(os.path.abspath(__file__))

# Build absolute paths to the datasets
# This goes up two levels to C:\Users\dalsa\COMP-472-Project-Group-R
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_PATH, "../../"))
RAW_BASE_DIR = os.path.join(PROJECT_ROOT, "datasets", "HAM10000", "raw")
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "datasets", "HAM10000", "processed")

TARGET_SIZE = (224, 224)

DX_TO_LABEL = {
    "akiec": "Actinic keratoses",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis-like lesions",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic nevi",
    "vasc": "Vascular lesions",
}


def _save_labels_csv(records):
    # Keep the CSV shape stable even when no data is found.
    if records:
        df = pd.DataFrame(records)
    else:
        df = pd.DataFrame(columns=["filepath", "label"])

    output_csv = os.path.join(PROCESSED_DIR, "labels_clean.csv")
    df.to_csv(output_csv, index=False)

    class_count = len(df["label"].unique()) if ("label" in df.columns and not df.empty) else 0
    print(f"Finished! Processed {len(df)} images across {class_count} classes.")


def _process_from_metadata():
    metadata_path = os.path.join(RAW_BASE_DIR, "HAM10000_metadata.csv")
    if not os.path.exists(metadata_path):
        return False

    print("Detected HAM10000 metadata format. Processing from metadata CSV...")
    metadata_df = pd.read_csv(metadata_path)
    required_cols = {"image_id", "dx"}
    if not required_cols.issubset(metadata_df.columns):
        print(f"Error: {metadata_path} is missing required columns: {required_cols}")
        return True

    image_lookup = {}
    for root, _, files in os.walk(RAW_BASE_DIR):
        for filename in files:
            if filename.lower().endswith((".jpg", ".jpeg", ".png")):
                image_lookup[os.path.splitext(filename)[0]] = os.path.join(root, filename)

    processed_data = []
    missing_count = 0

    for row in metadata_df.itertuples(index=False):
        image_id = row.image_id
        dx_code = row.dx
        label = DX_TO_LABEL.get(dx_code, dx_code)

        src_path = image_lookup.get(image_id)
        if src_path is None:
            missing_count += 1
            continue

        class_output_dir = os.path.join(PROCESSED_DIR, label)
        os.makedirs(class_output_dir, exist_ok=True)

        ext = os.path.splitext(src_path)[1].lower() or ".jpg"
        dest_filename = f"{image_id}{ext}"
        dest_path = os.path.join(class_output_dir, dest_filename)

        try:
            with Image.open(src_path) as img:
                img_resized = img.convert("RGB").resize(TARGET_SIZE, Image.Resampling.BILINEAR)
                img_resized.save(dest_path)

            processed_data.append(
                {
                    "filepath": f"{label}/{dest_filename}",
                    "label": label,
                    "image_id": image_id,
                    "dx": dx_code,
                }
            )
        except Exception as e:
            print(f"Error processing {image_id}: {e}")

    if missing_count:
        print(f"Warning: {missing_count} images from metadata were not found on disk.")

    _save_labels_csv(processed_data)
    return True


def _process_from_split_dirs():
    processed_data = []

    if not os.path.exists(PROCESSED_DIR):
        os.makedirs(PROCESSED_DIR)
    
    # We loop through the existing subfolders (train, test, val)
    subsets = ['train', 'test', 'val']
    
    for subset in subsets:
        subset_path = os.path.join(RAW_BASE_DIR, subset)
        if not os.path.exists(subset_path):
            continue
            
        print(f"Processing subset: {subset}")
        
        # Each folder inside 'test' (like Chickenpox) is a class
        classes = [d for d in os.listdir(subset_path) if os.path.isdir(os.path.join(subset_path, d))]
        
        for dx_class in classes:
            class_input_dir = os.path.join(subset_path, dx_class)
            class_output_dir = os.path.join(PROCESSED_DIR, dx_class)
            
            # Create output folder for the class if it doesn't exist
            os.makedirs(class_output_dir, exist_ok=True)
            
            for img_name in os.listdir(class_input_dir):
                if not img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                    continue
                    
                img_path = os.path.join(class_input_dir, img_name)
                # Avoid filename collisions when different subsets contain same image name.
                dest_filename = f"{subset}_{img_name}"
                dest_path = os.path.join(class_output_dir, dest_filename)
                
                try:
                    with Image.open(img_path) as img:
                        img_resized = img.convert('RGB').resize(TARGET_SIZE, Image.Resampling.BILINEAR)
                        img_resized.save(dest_path)
                    
                    processed_data.append({
                        'filepath': f"{dx_class}/{dest_filename}",
                        'label': dx_class
                    })
                except Exception as e:
                    print(f"Error processing {img_name}: {e}")

    _save_labels_csv(processed_data)


def process_without_csv():
    if _process_from_metadata():
        return
    _process_from_split_dirs()

if __name__ == "__main__":
    process_without_csv()
