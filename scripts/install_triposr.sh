#!/usr/bin/env bash
# Installe TripoSR sur ce PC (CPU) et télécharge les modèles UNE FOIS,
# pour pouvoir ensuite travailler sans Internet (le jour de la soutenance).
set -e
cd "$(dirname "$0")/.."
[ -f .venv/bin/activate ] && source .venv/bin/activate

echo "== 1/4 PyTorch (version CPU)"
python -c "import torch" 2>/dev/null || \
  pip install torch --index-url https://download.pytorch.org/whl/cpu

echo "== 2/4 Bibliothèques de TripoSR"
pip install -r requirements-triposr.txt

echo "== 3/4 Code TripoSR"
if [ ! -f third_party/TripoSR/tsr/system.py ]; then
  git clone --depth 1 https://github.com/VAST-AI-Research/TripoSR third_party/TripoSR
fi

echo "== 4/4 Téléchargement des modèles (~1,9 Go, une seule fois)"
python - <<'PY'
from huggingface_hub import hf_hub_download as get
for f in ("config.yaml", "model.ckpt"):
    print(" ", get("stabilityai/TripoSR", f))
print(" ", get("facebook/dino-vitb16", "config.json"))
import rembg
rembg.new_session("u2net")   # modèle de suppression du fond (~170 Mo)
print("  rembg OK")
PY
echo "Terminé. Lancez ./demo.sh puis la page « Une image → 3D »."
