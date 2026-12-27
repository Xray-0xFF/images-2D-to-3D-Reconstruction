#!/usr/bin/env bash
# Démarre l'application pour la démonstration en direct.
#   ./demo.sh            -> http://localhost:8501 sur l'ordinateur
#                           + adresse à ouvrir depuis le téléphone (même Wi-Fi)
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -f .venv/bin/activate ]; then
  echo "ERREUR : environnement .venv absent. Lancez d'abord :"
  echo "  python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt"
  exit 1
fi
# shellcheck disable=SC1091
source .venv/bin/activate

python - <<'EOF'
import importlib.util, sys
missing = [m for m in ("cv2", "pycolmap", "open3d", "streamlit", "plotly") if importlib.util.find_spec(m) is None]
if missing:
    sys.exit(f"ERREUR : modules manquants {missing}. Lancez : pip install -r requirements.txt")
print("Dépendances OK")
EOF

PORT="${PORT:-8501}"
echo
echo "Ordinateur : http://localhost:${PORT}"
for ip in $(hostname -I 2>/dev/null); do
  case "$ip" in 127.*|172.17.*|*:*) ;; *) echo "Téléphone (même Wi-Fi) : http://${ip}:${PORT}" ;; esac
done
echo "Arrêt : Ctrl+C"
echo
exec streamlit run app.py --server.address 0.0.0.0 --server.port "${PORT}" --server.headless true
