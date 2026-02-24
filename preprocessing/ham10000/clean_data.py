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

def process_without_csv():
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
                dest_path = os.path.join(class_output_dir, img_name)
                
                try:
                    with Image.open(img_path) as img:
                        img_resized = img.convert('RGB').resize(TARGET_SIZE, Image.Resampling.BILINEAR)
                        img_resized.save(dest_path)
                    
                    processed_data.append({
                        'filepath': f"{dx_class}/{img_name}",
                        'label': dx_class
                    })
                except Exception as e:
                    print(f"Error processing {img_name}: {e}")

    # Generate the clean labels CSV for your training script
    df = pd.DataFrame(processed_data)
    df.to_csv(os.path.join(PROCESSED_DIR, "labels_clean.csv"), index=False)
    print(f"Finished! Processed {len(df)} images across {len(df['label'].unique())} classes.")

if __name__ == "__main__":
    process_without_csv()