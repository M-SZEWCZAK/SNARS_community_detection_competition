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
def moving_at_level(A,k,m,communities_assigned,tot,tolerance=1e-12):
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


def refine_partition(A, k, m, P):
    n = len(A)
    R = list(range(n))
    totR = k.copy()
    size = [1] * n
    order = list(range(n))
    random.shuffle(order)
    for i in order:
        if size[R[i]] > 1 or k[i] == 0:
            continue
        w = neighbor_community_weights(A, R, i)
        best_c, best_d = R[i], 1e-12
        for c, k_i_to_c in w.items():
            if c == R[i] or P[c] != P[i]:
                continue
            d = DeltaQ(k[i], m, k_i_to_c, 0.0, totR[c], totR[i], R[i], c)
            if d > best_d:
                best_c, best_d = c, d
        if best_c != R[i]:
            old = R[i]
            R[i] = best_c
            totR[old] -= k[i]; totR[best_c] += k[i]
            size[old] -= 1;    size[best_c] += 1
    return R
#%%
def louvain_method(G):
    nodes=list(G.nodes())
    A= nx.to_numpy_array(G, nodelist=nodes)
    k = A.sum(axis=1) #sum wag
    m=k.sum()/2.0
    n=len(nodes)
    communities_assigned = list(range(n))
    tot=k.copy()
    level_assignments = []
    while True:
        moved=moving_at_level(A,k,m,communities_assigned,tot)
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
def leiden_method(G):
    nodes = list(G.nodes())
    A = nx.to_numpy_array(G, nodelist=nodes)
    k = A.sum(axis=1)
    m = k.sum() / 2.0
    n = len(nodes)
    communities_assigned = list(range(n))
    tot = k.copy()
    level_assignments = []
    while True:
        moving_at_level(A, k, m, communities_assigned, tot)
        if len(set(communities_assigned)) == len(A):
            break
        refined = refine_partition(A, k, m, communities_assigned)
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