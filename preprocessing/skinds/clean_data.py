import pandas as pd
from PIL import Image
from pathlib import Path
import uuid


RAW_DIR = Path("datasets/SkinDs/raw") 
PROCESSED_DIR = Path("datasets/SkinDs/processed")
IMG_SIZE = 224 

def main():
    records = []
    
    
    for img_path in RAW_DIR.rglob("*.jpg"):
        
        class_name = img_path.parent.name
        
        # Skip the generic Kaggle folder names so they don't become labels
        if class_name.lower() in ['train', 'test', 'val', 'raw']:
            continue
            
        output_class_dir = PROCESSED_DIR / class_name
        output_class_dir.mkdir(parents=True, exist_ok=True)
        
        # Create a unique ID 
        image_id = f"{uuid.uuid4().hex[:8]}_{img_path.name}"
        dst_path = output_class_dir / image_id
        
        try:
            with Image.open(img_path) as img:
                img = img.convert("RGB")
                img = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
                img.save(dst_path, quality=95)
            
            records.append({
                "image_id": image_id,
                "label": class_name,
                "image_path": dst_path.as_posix()
            })
        except Exception as e:
            print(f"Skipping {img_path.name}: {e}")

    df = pd.DataFrame(records)
    df.to_csv(PROCESSED_DIR / "labels_clean.csv", index=False)
    print(f"Done! Found classes: {df['label'].unique()}")
    print(f"Cleaned {len(df)} images total.")

if __name__ == "__main__":
    main()