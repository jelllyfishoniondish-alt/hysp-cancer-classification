#!/usr/bin/env bash
# Reproduction HYSP, NTU-60 xview, flux joint, protocole linéaire (article : 82.6).
# Pré-entraînement raccourci : 100 epochs, float16 mixte, 1 GPU V100 (article : 600 epochs, 8 GPU).
#
# Usage (depuis la racine du dépôt, sur la machine GPU) :
#   bash scripts/repro_ntu.sh setup      # dépendances + données NTU-60 xview
#   bash scripts/repro_ntu.sh smoke      # 1 epoch pour mesurer le temps
#   bash scripts/repro_ntu.sh pretrain   # lance le pré-entraînement en arrière-plan (nohup)
#   bash scripts/repro_ntu.sh resume     # reprend depuis le dernier checkpoint
#   bash scripts/repro_ntu.sh eval       # évaluation linéaire sur epoch-100.ckpt
#   bash scripts/repro_ntu.sh status     # GPU, dernières lignes du journal, checkpoints
set -euo pipefail

PRE_CFG=config/ntu60/pretext/pretext_xview_100ep.yaml
EVAL_CFG=config/ntu60/eval/eval_xview_100ep.yaml
CKPT_DIR=checkpoints/hysp/ntu60/xview_joint_100ep
DATA_DIR=data/action_dataset/ntu60_frame50/xview
LOG_DIR=logs
DRIVE_FOLDER=1VnD3CLcD7bT5fMGI3tDGPlcWZmBbXS0m   # dossier action_dataset des auteurs (README d'origine)
mkdir -p "$LOG_DIR"
VENV=${VENV:-$HOME/venv-v100}
[ -f "$VENV/bin/activate" ] && source "$VENV/bin/activate"

case "${1:-}" in
setup)
  nvidia-smi || { echo "Pas de GPU visible"; exit 1; }
  python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
  # Le torch de l image MyDocker (NVIDIA 26.08) n a pas de noyaux sm_70 : la V100 n est pas prise en charge.
  # On installe donc le torch officiel cu126 (sm_50 a sm_90) dans un venv dedie.
  [ -d "$VENV" ] || python -m venv "$VENV"
  source "$VENV/bin/activate"
  pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cu126
  pip install -q pytorch-lightning geoopt scikit-learn pyyaml gdown pandas pyarrow imageio
  mkdir -p "$DATA_DIR"
  # Ne télécharge que ntu60_frame50/xview (le dossier complet contient aussi NTU-120 et PKU-MMD)
  python - "$DRIVE_FOLDER" "$DATA_DIR" <<'PY'
import sys, os, gdown
folder, out = sys.argv[1], sys.argv[2]
files = gdown.download_folder(id=folder, skip_download=True, quiet=True)
want = [f for f in files if 'ntu60_frame50' in f.path and '/xview/' in f.path.replace('\\', '/')]
print('fichiers trouvés :', [f.path for f in want])
if not want:
    sys.exit("Rien trouvé : télécharger à la main ntu60_frame50/xview depuis le Drive (README d'origine)")
for f in want:
    dst = os.path.join(out, os.path.basename(f.path))
    if not os.path.exists(dst):
        gdown.download(id=f.id, output=dst, quiet=False)
PY
  ls -lh "$DATA_DIR"
  ;;
smoke)
  # 1 epoch, sans validation, pour estimer la durée totale
  sed -e 's/^num_epoch: .*/num_epoch: 1/' -e "s#^work_dir: .*#work_dir: $CKPT_DIR/smoke#" \
      -e 's/^save_interval: .*/save_interval: 1000/' -e 's/^eval_interval: .*/eval_interval: 1000/' \
      "$PRE_CFG" > /tmp/pretext_smoke.yaml
  start=$(date +%s)
  python main_pretrain.py --config /tmp/pretext_smoke.yaml 2>&1 | tee "$LOG_DIR/smoke.log"
  t=$(( $(date +%s) - start ))
  echo "1 epoch : ${t}s -> 100 epochs ≈ $(( t * 100 / 3600 )) h (hors validation)"
  ;;
pretrain)
  nohup python main_pretrain.py --config "$PRE_CFG" > "$LOG_DIR/pretrain.log" 2>&1 &
  echo "PID $! ; suivre avec : tail -f $LOG_DIR/pretrain.log"
  ;;
resume)
  last=$(ls -1 "$CKPT_DIR"/epoch-*.ckpt 2>/dev/null | sort -t- -k2 -n | tail -1)
  [ -n "$last" ] || { echo "Aucun checkpoint dans $CKPT_DIR"; exit 1; }
  echo "Reprise depuis $last"
  sed "s#^resume_from: .*#resume_from: $last#" "$PRE_CFG" > /tmp/pretext_resume.yaml
  nohup python main_pretrain.py --config /tmp/pretext_resume.yaml >> "$LOG_DIR/pretrain.log" 2>&1 &
  echo "PID $!"
  ;;
eval)
  python main_eval.py --config "$EVAL_CFG" 2>&1 | tee "$LOG_DIR/eval_linear.log"
  echo "Meilleur checkpoint (top1_acc dans le nom) :"; ls "$CKPT_DIR"/eval/linear/ 2>/dev/null
  ;;
status)
  nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv || true
  ls -1 "$CKPT_DIR" 2>/dev/null || true
  tail -n 5 "$LOG_DIR/pretrain.log" 2>/dev/null || true
  ;;
*)
  sed -n '2,12p' "$0"; exit 1 ;;
esac
