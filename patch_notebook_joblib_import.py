import json
path = 'KMeans_ArsiitekKopi.ipynb'
with open(path, encoding='utf-8') as f:
    nb = json.load(f)
changed = False
for cell in nb['cells']:
    if cell['cell_type'] == 'code' and cell['source']:
        if isinstance(cell['source'], list) and cell['source'][0].strip().startswith('# Simpan model K-Means'):
            if not any('import joblib' in line for line in cell['source']):
                cell['source'] = ['import joblib\n'] + cell['source']
                changed = True
                print('Patched cell with import joblib')
            else:
                print('Cell already contains import joblib')
if changed:
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
else:
    print('No changes needed')
