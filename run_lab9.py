import os
import sys
import time
import base64
import nbformat
from nbclient import NotebookClient

notebook_path = os.path.abspath('LAB9/ViT_vs_CNN.ipynb')
lab_dir = os.path.abspath('LAB9')
plots_dir = os.path.join(lab_dir, 'plots')
os.makedirs(plots_dir, exist_ok=True)

print(f"📖 Loading {notebook_path}...")
with open(notebook_path, encoding='utf-8') as f:
    nb = nbformat.read(f, as_version=4)

client = NotebookClient(
    nb,
    timeout=1800,  # 30 minutes timeout
    kernel_name='dll',
    resources={'metadata': {'path': lab_dir}}
)

print(f"🚀 Starting execution of Lab 9 with GPU acceleration...")
start_time = time.time()

with client.setup_kernel():
    for idx, cell in enumerate(nb.cells):
        if cell.cell_type == 'code':
            cell_start = time.time()
            first_line = cell.source.strip().split('\n')[0] if cell.source.strip() else '<empty>'
            print(f"\n--- [Cell {idx}] {first_line[:70]} ---")
            client.execute_cell(cell, idx)
            elapsed = time.time() - cell_start
            print(f"    Done in {elapsed:.1f}s")
            
            # Print text outputs
            for out in cell.get('outputs', []):
                if out.get('output_type') == 'stream':
                    lines = out.get('text', '').strip().split('\n')
                    for l in lines[-5:]:
                        print(f"    [out] {l}")
                elif out.get('output_type') == 'error':
                    print(f"    [ERR] {out.get('ename')}: {out.get('evalue')}")

total_elapsed = time.time() - start_time
print(f"\n🎉 Lab 9 finished execution in {total_elapsed:.1f}s ({total_elapsed/60:.1f} min)")

# Save executed notebook
with open(notebook_path, 'w', encoding='utf-8') as f:
    nbformat.write(nb, f)
print(f"💾 Saved executed notebook to {notebook_path}")

# Extract and save images
img_count = 0
for idx, cell in enumerate(nb.cells):
    if cell.cell_type == 'code':
        for out in cell.get('outputs', []):
            if 'data' in out and 'image/png' in out['data']:
                img_data = base64.b64decode(out['data']['image/png'])
                img_path = os.path.join(plots_dir, f'lab9_cell_{idx}_plot_{img_count+1}.png')
                with open(img_path, 'wb') as img_f:
                    img_f.write(img_data)
                print(f"🖼️ Saved plot: {img_path}")
                img_count += 1

print(f"✅ Extracted {img_count} plots from Lab 9.")
