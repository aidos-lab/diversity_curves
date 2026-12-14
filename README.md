# Diversity Curves for Graph Representation Learning

[![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-4b44ce.svg)](https://arxiv.org/abs/2605.06466)
[![arXiv](https://img.shields.io/badge/arXiv-2605.06466-b31b1b.svg)](https://arxiv.org/abs/2605.06466)
[![Blog](https://img.shields.io/badge/Blog-aidos.group-orange.svg)](https://aidos.group/blog/divcurves/)
[![Video](https://img.shields.io/badge/YouTube-Video-red?logo=youtube)](https://www.youtube.com/watch?v=RVBCrWuP0a4)

This repository provides some code examples for the computation of Diversity
Curves. In particular, we provide the code to reproduce the experiments on
distinguishing and clustering graphs from different distributions. 

```bibtex
@inproceedings{Limbeck26c,
  title         = {Diversity Curves for Graph Representation Learning},
  author        = {Katharina Limbeck and Nadja Häusermann and Martin Carrasco and Guy Wolf and Bastian Rieck},
  year          = 2026,
  booktitle     = {Advances in Neural Information Processing Systems},
  volume        = {39},
  publisher     = {Curran Associates, Inc.},
  pubstate      = {inpress},
  eprint        = {2605.06466},
  archiveprefix = {arXiv},
  primaryclass  = {cs.LG},
}
```

## Dependencies

Our dependencies are managed with `uv`. To get started, we recommend you to
install `uv` and then execute the following steps:
1. Clone this repository locally.
2. Specify which Python version to use via `uv venv --python 3.10`.
3. Run the command `uv sync` to install all neccessary dependencies.
4. Install this repository locally using for example `uv pip install -e .`.

## Experiments

### Diversity curves distinguish graph distributions

The experiment to distinguish graph distributions is in the script 
`sim_distributions.py`, and the experiment for distinguishing parameter
choices is in the scripts `sim_params.py`.

To reproduce the first experiment, run the script with the command 
`uv run -m simulations.sim_distributions`.
This will use the configurations as described in the paper and create a 
.csv file with all results and the PCA visualisations in `./simulations/results/sim_distributions`.
After running the script, you can run the notebook `sim_distributions.ipynb`
to reproduce the table with the full results.

For comparing diversity curves in this setting against simple structural baselines, run `./simulations/struct_baselines/dist.py`, the notebook `./simulations/struct_baselines/dist.ipynb` reproduces the table.

To reproduce the experiment distinguishing parameter choices, run the command
`uv run -m simulations.sim_params`.
Again, all the configurations will be used as described in the paper. 
A .csv file will be created with all results. For each random graph model a PCA plot of the
diversity curves will also be created. After running the script, you can run the notebook
`sim_params.ipynb` to reproduce the full tables and the plot of the silhouette 
scores. 

### Diversity curves distinguish trajectory or cluster structures in single-cell graphs

To run the single-cell experiment, the processed single-cell datasets and geometry scores by Lim and Qui should be downloaded as described in 
[https://github.com/pqiu/Quantifying_clusterness_trajectoriness/tree/main/data](https://github.com/pqiu/Quantifying_clusterness_trajectoriness/tree/main/data) and saved in `./data/sc/`. Specifically, you need the files `data/data_type.csv` and `data/real_data_dict.pkl` as well as `Supplementary Table 2` from the paper [A comparison of single-cell trajectory inference methods](https://www.nature.com/articles/s41587-019-0071-9#Sec34).

Then, the notebook in `./single_cell/single_cell.ipynb` can be used to reproduce the main results used in the paper from the precomputed graph embeddings saved in `./single_cell/results`. To recompute the graph embeddings, one can run `single_cell/run_baselines.sh`, which will store the results in `./single_cell/results/recomputed`.

### Diversity curves characterise molecular graph datasets

The notebook in `./enzymes/two_sample_test_enzymes.ipynb` can be used to reproduce the main results used in the paper from the precomputed graph embeddings saved in `./enzymes/results`. To recompute the graph embeddings, one can run `./enzymes/embeddings.sh`, the new embeddings will be stored in `.enzymes/results/{DATASET}/recomputed/"`.

### Diversity curves are expressive graph representations

To reproduce the results on expressivity on the BREC dataset reported in Table S.9, run  `./expressivity/brec_emb_test.py` to test the expressivity of graph embedding methods, and `./expressivity/brec_diversity_curves.ipynb` to evaluate the expressivity of diversity curves.

### Extended results and ablation studies

To run the empirical complexity, run `.complexity/complexity.py`, you have to specify the method using the `--method` argument. With `./complexity/time_complexity.ipynb` you can create the plot from Figure S.9, which uses the stored values in `complexity/results/full_df.csv`. 

The results from Table S.11 can be reproduced by running  `sim_scalecomplexity.py`.

For the ablation study on the choice of distance and edge scores, run first `ablations/metric_and_score/metric_score_params.py`, the tables and figure are generated in the notebook `ablations/metric_and_score/metric_score_params.ipynb`.

To reproduce our results on stability with respect to the edge contraction sequence, first running `ablations/seed/seed_stability_dist.py` generates in the notebook `ablations/seed/seed_stability_dist.ipynb` the results when computing diversity curves over 10 different seeds and studying the difference distributions. The code for the ablation study on the number of repetitions we average the diversity curve over is in `ablations/nreps/nreps_stability_dist.py` with the notebook `ablations/nreps/nreps_stability_dist.ipynb` creating Figure S.12.

The ablation regarding the trade-off between the choice of evaluation scales, the computational efficiency, and expressivity resulting in Table 6 can be reproduced by first running `ablations/eval_scales/sim_distributions.py` and then generating the table in the notebook `ablations/eval_scales/sim_distributions.ipynb`.

To recreate Table S.16 with the performance when only using up- or downsampling, run `ablations/updown/sim_params.py` and generate the table in `ablations/updown/sim_params.ipynb`