import os
import json
from pathlib import Path

out_dir = Path('scratch/test_seg_out')
out_dir.mkdir(parents=True, exist_ok=True)

images = ['Tr-glTr_0000.jpg', 'Tr-glTr_0001.jpg', 'Tr-glTr_0002.jpg', 'Tr-gl_0023.jpg', 'Tr-gl_0033.jpg', 'Tr-me_0010.jpg', 'Tr-pi_0010.jpg']
for img in images:
    img_path = f'Training_BM/malignant/{img}'
    if not os.path.exists(img_path):
        img_path = f'Training/{img.split("_")[1].split("Tr-")[0]}/{img}' # try to guess path if it's not malignant
        if not os.path.exists(img_path):
             continue
             
    os.system(f'.\.venv\Scripts\python.exe tumor_analysis_system.py --image \"{img_path}\" --model \"best_model.keras\" --output-dir \"{out_dir}\" > nul 2>&1')
    
    json_path = out_dir / f'{Path(img).stem}_report.json'
    if json_path.exists():
        with open(json_path) as f:
            data = json.load(f)
            metrics = data['Imaging_Analysis']['Metrics']
            print(f'{img}: Size={metrics["Size"]}, Edema={metrics["Edema_Area"]}, Shape={metrics["Shape"]}')
