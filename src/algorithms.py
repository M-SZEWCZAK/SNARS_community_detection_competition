import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import sklearn.metrics as skm
import genieclust as gcl
import pandas as pd
from envs.workspace.Lib.turtledemo.sorting_animate import partition
from scipy.io import mmread
def KroneckerDelta(a,b):
    if a==b:
        return 1
    return 0
#%%
def modularity(A,k,m,communities):
    if m==0:
        return 0
    n=len(A)
    total=0.0
    for i in range(n):
        for j in range(n):
            total+=(A[i][j]-k[i]*k[j]/(2*m))*KroneckerDelta(communities[i],communities[j])
    return total/(2*m)

#%%
# zwraca słownik z sumą wag krawędzi do communities sąsiadujących z wierzchołkiem i
def neighbor_community_weights(A, communities, i):
    weights_by_comm = {}
    row = A[i]
    for j in range(len(row)):
        w = row[j]
        if w != 0:
            c = communities[j]
            weights_by_comm[c] = weights_by_comm.get(c, 0.0) + w
    return weights_by_comm
#%%
def DeltaQ(ki, m, k_i_to_cv, k_i_to_cu_excl_i, tot_cv, tot_cu, cu, cv, gamma=1.0):
    if m == 0 or cu == cv:
        return 0.0

    edge_gain = (k_i_to_cv - k_i_to_cu_excl_i) / m
    null_change = -gamma * (ki / (2.0 * m * m)) * (tot_cv - tot_cu + ki)
    # null_change = -gamma * (ki / (2.0 * m * m)) * (tot_cv - tot_cu + 2.0 * ki)
    return edge_gain + null_change
#%%
def aggregate_graph(A,communities_assigned):
    n=len(A)
    unique_communities = sorted(set(communities_assigned))
    remap = {old_c: new_idx for new_idx, old_c in enumerate(unique_communities)} #aby labele miec ciagle
    dense_comm = [remap[c] for c in communities_assigned]
    k_super = len(unique_communities)
    A_next = np.zeros((k_super, k_super), dtype=float)
    for u in range(n):
        cu_new = dense_comm[u]
        row = A[u]
        for v in range(n):
            w = row[v]
            if w != 0:
                cv_new = dense_comm[v]
                A_next[cu_new][cv_new] += w
    return A_next,dense_comm
#%%
def moving_at_level(A,k,m,communities_assigned,tot,gamma=1.0,tolerance=1e-12):
    n=len(A)
    if m==0:
        return False
    moved_at_level=False
    while True:
        moved_in_sweep = False
        for i in range(n):
            cu = communities_assigned[i]
            ki = k[i]
            if ki == 0:
                continue
            comm_weights = neighbor_community_weights(A, communities_assigned, i)
            k_i_to_cu_excl_i = comm_weights.get(cu, 0.0) - A[i][i]
            tot_cu = tot[cu]
            best_cv = cu
            best_delta = tolerance

            for cv, k_i_to_cv in comm_weights.items():
                if cv == cu:
                    continue
                delta = DeltaQ(
                    ki=ki,
                    m=m,
                    k_i_to_cv=k_i_to_cv,
                    k_i_to_cu_excl_i=k_i_to_cu_excl_i,
                    tot_cv=tot[cv],
                    tot_cu=tot_cu,
                    cu=cu,
                    cv=cv,
                    gamma=gamma
                )
                if delta > best_delta:
                    best_delta = delta
                    best_cv = cv

            if best_cv != cu:
                communities_assigned[i] = best_cv
                tot[cu] -= ki
                tot[best_cv] += ki
                moved_in_sweep = True
                moved_at_level = True

        if not moved_in_sweep:
            break
    return moved_at_level
import random


def refine_partition(A, k, m, P,gamma=1.0,seed=2137):
    n = len(A)
    R = list(range(n))
    totR = k.copy()
    size = [1] * n
    order = list(range(n))
    rng=random.Random(seed)
    rng.shuffle(order)
    for i in order:
        if size[R[i]] > 1 or k[i] == 0:
            continue
        w = neighbor_community_weights(A, R, i)
        best_c, best_d = R[i], 1e-12
        for c, k_i_to_c in w.items():
            if c == R[i] or P[c] != P[i]:
                continue
            d = DeltaQ(k[i], m, k_i_to_c, 0.0, totR[c], totR[i], R[i], c,gamma)
            if d > best_d:
                best_c, best_d = c, d
        if best_c != R[i]:
            old = R[i]
            R[i] = best_c
            totR[old] -= k[i]; totR[best_c] += k[i]
            size[old] -= 1;    size[best_c] += 1
    return R
#%%
def louvain_method(G,gamma=1.0,seed=2137):
    nodes=list(G.nodes())
    A= nx.to_numpy_array(G, nodelist=nodes)
    k = A.sum(axis=1) #sum wag
    m=k.sum()/2.0
    n=len(nodes)
    communities_assigned = list(range(n))
    tot=k.copy()
    level_assignments = []
    while True:
        moved=moving_at_level(A,k,m,communities_assigned,tot,gamma)
        A_next, dense_comm = aggregate_graph(A, communities_assigned)
        level_assignments.append(dense_comm)
        if not moved:
            break
        A = A_next
        k = A.sum(axis=1)
        m = k.sum() / 2.0
        n = len(A)
        communities_assigned = list(range(n))
        tot = k.copy()
    final_labels = []
    for idx in range(len(nodes)):
        cid = idx
        for mapping in level_assignments:
            cid = mapping[cid]
        final_labels.append(cid)

    return {node: cid for node, cid in zip(nodes, final_labels)}


#%%
def leiden_method(G,gamma=1.0,seed=2137):
    nodes = list(G.nodes())
    A = nx.to_numpy_array(G, nodelist=nodes)
    k = A.sum(axis=1)
    m = k.sum() / 2.0
    n = len(nodes)
    communities_assigned = list(range(n))
    tot = k.copy()
    level_assignments = []
    while True:
        moving_at_level(A, k, m, communities_assigned, tot,gamma)
        if len(set(communities_assigned)) == len(A):
            break
        level_seed = seed * 100_003 + np.random.randint(0,100)
        refined = refine_partition(A, k, m, communities_assigned,gamma,seed=level_seed)
        A_next, dense_comm = aggregate_graph(A, refined)
        if len(A_next) == len(A):
            break
        level_assignments.append(dense_comm)

        comm_next = [0] * len(A_next)
        for old, c in enumerate(dense_comm):
            comm_next[c] = communities_assigned[old]
        remap = {c: i for i, c in enumerate(sorted(set(comm_next)))}
        communities_assigned = [remap[c] for c in comm_next]

        A = A_next
        k = A.sum(axis=1)
        m = k.sum() / 2.0
        tot = np.zeros(len(A))
        for c in range(len(A)):
            tot[communities_assigned[c]] += k[c]

    final_labels = []
    for idx in range(n):
        cid = idx
        for mapping in level_assignments:
            cid = mapping[cid]
        final_labels.append(communities_assigned[cid])

    return {node: cid for node, cid in zip(nodes, final_labels)}
#written by llm (all below this point)
import matplotlib.pyplot as plt

def find_gamma_for_k(G, target_k, low=0.05, high=5.0, steps=12, method="leiden"):
    solver = leiden_method if method == "leiden" else louvain_method
    best_gamma = 1.0
    best_diff = float("inf")

    for _ in range(steps):
        mid = 0.5 * (low + high)
        part = solver(G, gamma=mid)
        k_found = len(set(part.values()))
        diff = abs(k_found - target_k)
        if diff < best_diff:
            best_diff = diff
            best_gamma = mid
        if k_found > target_k:
            high = mid
        else:
            low = mid

    return best_gamma
def plot_communities(G, partition, title="Louvain Communities", pos=None):
    if pos is None:
        pos = nx.spring_layout(G, seed=42)

    unique_comms = sorted(set(partition.values()))
    color_map = {cid: idx for idx, cid in enumerate(unique_comms)}
    node_colors = [color_map[partition[node]] for node in G.nodes()]

    plt.figure(figsize=(8, 6))
    nx.draw_networkx_edges(G, pos, alpha=0.35, width=1.0)
    nx.draw_networkx_nodes(
        G,
        pos,
        node_color=node_colors,
        cmap=plt.cm.tab20,
        node_size=300,
        edgecolors="black",
        linewidths=0.8,
    )
    nx.draw_networkx_labels(G, pos, font_size=9)

    plt.title(f"{title} ({len(unique_comms)} communities)")
    plt.axis("off")
    plt.tight_layout()
    plt.show()
#also written by llm, helper tools used only in eda to validate the sensibility of methods,
# but not in final clustering
def evaluate_seed_consensus(G, gamma=1.0, n_runs=30, base_seed=0, method="leiden"):
    solver = leiden_method if method == "leiden" else louvain_method
    nodes = list(G.nodes())
    seeds = [base_seed + i for i in range(n_runs)]

    labels_list = []
    n_comms = []
    for s in seeds:
        part = solver(G, gamma=gamma, seed=s) if method == "leiden" else solver(G, gamma=gamma)
        vec = [part[node] for node in nodes]
        labels_list.append(vec)
        n_comms.append(len(set(vec)))

    ari_mat = np.ones((n_runs, n_runs), dtype=float)
    nmi_mat = np.ones((n_runs, n_runs), dtype=float)
    ari_vals = []
    nmi_vals = []

    for i in range(n_runs):
        for j in range(i + 1, n_runs):
            ari = skm.adjusted_rand_score(labels_list[i], labels_list[j])
            nmi = skm.normalized_mutual_info_score(labels_list[i], labels_list[j])
            ari_mat[i, j] = ari_mat[j, i] = ari
            nmi_mat[i, j] = nmi_mat[j, i] = nmi
            ari_vals.append(ari)
            nmi_vals.append(nmi)

    summary = {
        "gamma": gamma,
        "n_runs": n_runs,
        "k_mean": float(np.mean(n_comms)),
        "k_std": float(np.std(n_comms)),
        "ari_mean": float(np.mean(ari_vals)) if ari_vals else 1.0,
        "ari_std": float(np.std(ari_vals)) if ari_vals else 0.0,
        "nmi_mean": float(np.mean(nmi_vals)) if nmi_vals else 1.0,
        "nmi_std": float(np.std(nmi_vals)) if nmi_vals else 0.0,
    }
    return summary, ari_mat, nmi_mat, labels_list


def plot_consensus_matrices(ari_mat, nmi_mat, gamma):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, mat, title in zip(
        axes,
        [ari_mat, nmi_mat],
        [f"Pairwise ARI (γ={gamma})", f"Pairwise NMI (γ={gamma})"],
    ):
        im = ax.imshow(mat, vmin=0.0, vmax=1.0, cmap="viridis")
        ax.set_title(title)
        ax.set_xlabel("Run index")
        ax.set_ylabel("Run index")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.show()