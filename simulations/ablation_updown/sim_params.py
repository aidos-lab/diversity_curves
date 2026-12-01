import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib
import matplotlib.pyplot as plt
import argparse
import os
import random

from sklearn.decomposition import PCA

from magnipy.magnitude.distances import get_dist

from diversity_curves.process import get_mag_graphs, get_funs_df
from diversity_curves.simulate import simulate_graphs_kwargs
from diversity_curves.classifiers import knn_classifier
from diversity_curves.clustering_performance import (
    compute_clustering_scores_resample,
    compute_rand_agglo,
    compute_rand_kmeans,
    all_clustering_results_euclidean,
)

if __name__ == "__main__":
    np.random.seed(43)
    random.seed(314)

    argparser = argparse.ArgumentParser()
    argparser.add_argument(
        "--output_dir",
        type=str,
        default="./simulations/results/sim_params/",
        help="Output directory for results",
    )
    argparser.add_argument(
        "--models",
        type=str,
        nargs="*",
        default=None,
        help="select the models to be computed, has to be a subset of the models specifies in models_configs",
    )
    argparser.add_argument(
        "--ngraphs",
        type=int,
        default=3,
        help="Number of graphs that are generated per cardinality",
    )
    argparser.add_argument(
        "--nrange",
        type=int,
        nargs=2,
        default=[10, 30],
        help="specify the range of cardinalities of the generated graphs",
    )
    argparser.add_argument(
        "--nsteps",
        type=int,
        default=1,
        help="Specify the stepsize for the cardinalities of the generated graphs",
    )
    argparser.add_argument(
        "--downsample_below",
        type=int,
        default=10,
        help="the downsample-only diversity curve is evaluated at cardinalities below this value",
    )
    argparser.add_argument(
        "--upsample_range",
        type=int,
        nargs=2,
        default=[40, 50], #31
        help="the upsample-only diversity curve is evaluated at cardinalities within this range",
    )

    args = argparser.parse_args()
    results_dir = args.output_dir
    n_low = args.nrange[0]
    n_high = args.nrange[1]
    n_steps = args.nsteps
    n_graphs = args.ngraphs
    downsample_below = args.downsample_below
    upsample_low, upsample_high = args.upsample_range
    native_max = max(range(n_low, n_high, n_steps))

    # setting the parameters as reported in the paper
    models_configs = {
        "ER": {"ER_probs": [0.1, 0.5, 0.9], "ER_nps": None},
        "SBM": {
            "SBM_probs": [0.6, 0.01],
            "SBM_blocks": [[1 / 2], [1 / 3, 1 / 3], [1 / 4, 1 / 4, 1 / 4]],
        },
        "RG": {"RG_probs": [0.25, 0.5, 0.75]},
        "RPG": {
            "RPG_probs": [[0.9, 0.01], [0.9, 0.1], [0.9, 0.5]],
            "RPG_props": [1 / 3, 1 / 3],
        },
    }

    if args.models is None:
        models = models = list(models_configs.keys())
    else:
        models = args.models

    # choice of graph metric we use for the spread computation
    graph_metrics = ["shortest_path_distance"]

    # three versions of the diversity curve: one that only downsamples graphs
    # to cardinalities below `downsample_below`, one that only upsamples
    # graphs to cardinalities within `upsample_range`, and one evaluated over
    # the graphs' native generation range (--nrange). The upsample-only
    # version needs a single low-cardinality anchor point (the smallest
    # native graph size) alongside the target range so that the coarsening
    # loop is entered at all; only that one extra point is not purely upsampled.
    version_configs = {
        "downsample": {
            "compute_at_cardinality": list(range(2, downsample_below)),
            "downsample_to": None,
            "upsample_to": None,
        },
        "upsample": {
            "compute_at_cardinality": [1] +list(range(upsample_low, upsample_high + 1)), #[n_low] +
            "downsample_to": None,
            "upsample_to": upsample_high,
        },
        "midrange": {
            "compute_at_cardinality": list(range(n_low, native_max + 1)),
            "downsample_to": None,
            "upsample_to": native_max,
        },
    }

    if not os.path.exists(results_dir):
        os.makedirs(results_dir)

    all_configs = {}
    all_results = {}

    for model in models:
        model_results = {}
        model_params = models_configs[model].keys()
        config = [models_configs[model][para] for para in model_params]
        model_kwargs = models_configs[model]

        # setting parameters and folder for plots
        sns.set_style("white")
        matplotlib.rcParams.update({"font.size": 18})
        if not os.path.exists(results_dir + f"{model}/"):
            os.makedirs(results_dir + f"{model}/")

        # generate graphs
        G_nx, Gs, y, y_probs, n_nodes = simulate_graphs_kwargs(
            model=model,
            n_graphs=n_graphs,
            nodes_range=range(n_low, n_high, n_steps),
            **model_kwargs,
        )

        # labels for PCA plots
        match model:
            case "ER":
                hue_names = {
                    str(i): f"$p={p}$" for i, p in enumerate(model_kwargs["ER_probs"])
                }
            case "RG":
                hue_names = {
                    str(i): f"$r={r}$" for i, r in enumerate(model_kwargs["RG_probs"])
                }
            case "SBM":
                hue_names = {
                    str(0): "$2$ communities",
                    str(1): "$3$ communities",
                    str(2): "$4$ communities",
                }
            case "RPG":
                hue_names = {
                    str(i): f"$p_{{in}}={p[0]}, p_{{out}}={p[1]}$"
                    for i, p in enumerate(model_kwargs["RPG_probs"])
                }

        ##################################
        ### computing diversity curves ###
        ##################################

        for metric in graph_metrics:
            def dist_fn(G):
                return get_dist(G=G, X=None, X2=None, metric=metric, mode="structure")

            for version, version_kwargs in version_configs.items():
                key = f"divcurves_{metric}_{version}"
                pca_key = f"divcurves_pca_{metric}_{version}"
                model_results[key] = {}
                model_results[pca_key] = {}

                print(f"Computing MAG with metric: {metric}, version: {version}")

                all_spreads, weights_lists = get_mag_graphs(
                    [g.copy() for g in G_nx],
                    dist_fn,
                    ts=[1],
                    n_repeats=3,
                    scores_method="random",
                    mode="structure",
                    **version_kwargs,
                )
                
                mag_funs = get_funs_df(all_spreads)
                if "up" in version:
                    mag_funs.drop(columns=[1])
                mag_funs_interpolated = mag_funs.interpolate(
                    method="linear", axis="columns"
                )

                # graphs that never reach a cardinality within this version's
                # compute_at_cardinality window (e.g. sparse/disconnected graphs
                # that run out of edges before coarsening below downsample_below)
                # contribute no row at all; align labels/groups to the graphs
                # that actually produced a curve
                present = mag_funs_interpolated.index
                if len(present) < len(G_nx):
                    print(
                        f"Dropped {len(G_nx) - len(present)} of {len(G_nx)} graphs "
                        f"for {model}/{version}/{metric}: no cardinality within the "
                        "target window was reached (likely too sparse/disconnected)."
                    )
                y_version = np.array(y)[present]
                n_nodes_version = np.array(n_nodes)[present]

                # compute clustering metrics based on euclidean distance of diversity curve vectors
                ari_kmeans_mean, ari_kmeans_std = compute_rand_kmeans(
                    np.array(mag_funs_interpolated), y_version
                )
                ari_agglo_mean, ari_agglo_std = compute_rand_agglo(
                    np.array(mag_funs_interpolated), y_version, metric="euclidean"
                )

                means, stds = compute_clustering_scores_resample(
                    np.array(mag_funs_interpolated), y_version
                )

                (
                    model_results[key]["silh_mean"],
                    model_results[key]["db_mean"],
                    model_results[key]["ch_mean"],
                ) = means
                (
                    model_results[key]["silh_std"],
                    model_results[key]["db_std"],
                    model_results[key]["ch_std"],
                ) = stds
                model_results[key]["ari_agglo_mean"] = ari_agglo_mean
                model_results[key]["ari_agglo_std"] = ari_agglo_std
                model_results[key]["ari_kmeans_mean"] = ari_kmeans_mean
                model_results[key]["ari_kmeans_std"] = ari_kmeans_std

                # computing accuracies
                if n_graphs > 1:
                    test_accs = knn_classifier(
                        np.array(mag_funs_interpolated),
                        y_version,
                        precomputed=False,
                        groups=n_nodes_version,
                    )
                else:
                    test_accs = knn_classifier(
                        np.array(mag_funs_interpolated), y_version, precomputed=False
                    )

                model_results[key]["acc_mean"] = np.mean(test_accs)
                model_results[key]["acc_std"] = np.std(test_accs)

                # doing PCA with Euclidean distance between the diversity curves
                pca_embedding = PCA(n_components=2)
                X_pca = pca_embedding.fit_transform(np.array(mag_funs_interpolated))

                # computing clustering scores and accuracies on transformed data from PCA
                all_clustering_results_euclidean(pca_key, model_results, X_pca, y_version)
                if n_graphs > 1:
                    test_accs = knn_classifier(
                        X_pca, y_version, precomputed=False, groups=n_nodes_version
                    )
                else:
                    test_accs = knn_classifier(X_pca, y_version, precomputed=False)

                model_results[pca_key]["acc_mean"] = np.mean(test_accs)
                model_results[pca_key]["acc_std"] = np.std(test_accs)

                # creating PCA plots
                fig = sns.scatterplot(
                    x=X_pca[:, 0], y=X_pca[:, 1], hue=y_version, palette="tab10"
                )
                handles, labels = fig.get_legend_handles_labels()
                fig.legend(
                    handles=handles,
                    labels=[hue_names[old_label] for old_label in labels],
                    frameon=False,
                    loc=(1.04, 0),
                    bbox_to_anchor=(1, 0.5),
                )
                sns.despine()
                plt.savefig(
                    results_dir + f"{model}/{pca_key}.pdf",
                    dpi=300,
                    format="pdf",
                    bbox_inches="tight",
                )
                plt.savefig(
                    results_dir + f"{model}/{pca_key}.png",
                    dpi=300,
                    format="png",
                    bbox_inches="tight",
                )
                plt.close()

        # storing results of model
        res_df = pd.DataFrame.from_dict(model_results, orient="index")
        all_results[model] = res_df
        all_configs[model] = str(config)

    # combine results of all models
    res_combined = pd.concat(
        [all_results[key] for key in all_results.keys()],
        axis=1,
        keys=all_results.keys(),
    )

    # save results
    df_n_nodes = pd.DataFrame({"n_nodes": n_nodes})
    df_n_nodes.to_csv(f"{results_dir}/n_nodes.csv")

    res_combined.to_csv(f"{results_dir}/results_combined.csv")

    df_best_configs = pd.DataFrame.from_dict(
        all_configs, orient="index", columns=["configurations"]
    )
    df_best_configs.to_csv(f"{results_dir}/configs.csv")
