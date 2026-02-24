import os
import shutil
from sklearn.model_selection import train_test_split

# Absolute path setup
BASE_PATH = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_PATH, "../../"))
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "datasets", "HAM10000", "processed")
FINAL_SPLIT_DIR = os.path.join(PROJECT_ROOT, "datasets", "HAM10000", "final_split")

# The 4 most common classes required by our Final Proposal
DESIRED_CLASSES = [
    'Melanoma', 
    'Basal cell carcinoma', 
    'Melanocytic nevi', 
    'Actinic keratoses'
]

def create_stratified_split():
    for split in ['train', 'val', 'test']:
        for dx_class in DESIRED_CLASSES:
            os.makedirs(os.path.join(FINAL_SPLIT_DIR, split, dx_class), exist_ok=True)

    print("Starting stratified split for the 4 proposal classes...")

    for dx_class in DESIRED_CLASSES:
        class_path = os.path.join(PROCESSED_DIR, dx_class)
        if not os.path.exists(class_path):
            print(f"Warning: Folder for {dx_class} not found in processed directory.")
            continue

        images = [f for f in os.listdir(class_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        # Split: 80% Train, 20% Temp (which becomes 10% Val, 10% Test)
        train_imgs, temp_imgs = train_test_split(images, test_size=0.20, random_state=42)
        val_imgs, test_imgs = train_test_split(temp_imgs, test_size=0.50, random_state=42)

        # Move files to respective folders
        split_map = {'train': train_imgs, 'val': val_imgs, 'test': test_imgs}
        
        for split_name, img_list in split_map.items():
            for img in img_list:
                src = os.path.join(class_path, img)
                dst = os.path.join(FINAL_SPLIT_DIR, split_name, dx_class, img)
                shutil.copy(src, dst)
        
        print(f"  - {dx_class}: {len(train_imgs)} Train, {len(val_imgs)} Val, {len(test_imgs)} Test")

    print(f"\nStratified splitting complete! Data is ready in: {FINAL_SPLIT_DIR}")

if __name__ == "__main__":
    create_stratified_split()