# MSGNIA

## Environment

Run the following commands from the repository directory. Use Python 3.10.

```bash
conda create -n msgnia python=3.10 -y
conda activate msgnia
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install torch_scatter torch_sparse torch_cluster pyg_lib \
  -f https://data.pyg.org/whl/torch-2.5.1+cu121.html
pip install -r requirements.txt
```

## Data download

The training command downloads the selected dataset automatically. To download it in advance, run

```bash
python - <<'PY'
from torch_geometric.datasets import Planetoid, Flickr

for name in ('Cora', 'Citeseer', 'Pubmed'):
    Planetoid(root='./data', name=name)
Flickr(root='./data/Flickr')
PY
```

## Training

Train on Cora with seed 0 and GPU 0.

```bash
python main.py --mode train --dataset Cora --seed 0 \
  --architecture gcn --device-id 0
```

Set `--dataset` to `Cora`, `Citeseer`, `Pubmed`, or `Flickr`. Set `--architecture` to `gcn`, `gat`, or `graphsage`. Training files are written to `checkpoints/<dataset>/seed_<seed>/`.

Use `--vgae-epochs` and `--victim-epochs` to set the training duration. Additional MSGNIA parameters can be supplied in a JSON file.

```json
{
  "alpha": 1.0,
  "beta": 1.0,
  "temperature": 1.0,
  "attention_temperature": 0.5,
  "geometry_neighbors": 20,
  "center_anchors": 100,
  "boundary_anchors": 100,
  "preimage_contrast_weight": 0.3,
  "preimage_objective_weight": 0.5
}
```

Save the file as `config.json` and run

```bash
python main.py --mode train --dataset Cora --seed 0 \
  --architecture gcn --device-id 0 --config config.json
```

## Testing

Evaluate the saved records before OD and after MLPAE filtering. MLPAE is fitted on the reference features containing historical generated nodes. `--contamination` sets both the historical-node ratio and removal fraction.

```bash
python main.py --mode test --dataset Cora --seed 0 \
  --architecture gcn --device-id 0 \
  --detector-epochs 100 --contamination 0.01
```

The command prints MCR and ASR before OD, and MCR, ASR, and CSR after OD. Results are saved as `checkpoints/Cora/seed_0/metrics_gcn.json`. MCR is the fraction of targets classified incorrectly. ASR is the fraction of initially correct targets that become incorrect, using the original graph before OD and the filtered graph after OD as the respective reference. CSR is the fraction of generated nodes retained after filtering. Metrics are stored as fractions in `[0, 1]`.

Use `--without-od` to run the prediction evaluation alone.

```bash
python main.py --mode test --dataset Cora --seed 0 \
  --architecture gcn --device-id 0 --without-od
```

Train and test seeds 0–9 with each architecture.

```bash
for seed in $(seq 0 9); do
  for architecture in gcn gat graphsage; do
    bash run.sh --dataset Cora --seed "$seed" \
      --architecture "$architecture" --device-id 0
  done
done
```

For a short CPU run, evaluate 20 targets.

```bash
bash run.sh --dataset Cora --seed 0 --no-cuda \
  --vgae-epochs 2 --victim-epochs 5 --detector-epochs 2 \
  --eval-max-targets 20 --checkpoint-dir ./checkpoints/quickstart
```

Use `--root` to choose the download directory and `--checkpoint-dir` to choose the training output directory.
