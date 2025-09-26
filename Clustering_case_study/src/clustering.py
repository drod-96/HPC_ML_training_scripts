from src.dhnv2 import DistrictHeatingNetworkFromExcel
from src.constants import CP, RHO
from src.helpers import *

import networkx as nx
import traceback
import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score

import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import LearningRateScheduler, EarlyStopping
from tensorflow.keras.models import save_model, Sequential, load_model
from tensorflow.keras.layers import GRU, Dense, BatchNormalization
from keras.regularizers import L1

import ast
import csv
import os
import json
import joblib as jbl

import traceback

import copy

from sklearn.cluster import AgglomerativeClustering as HAgglo

class ClusteringDHN(object):
    """Object used to perform the clustering of a DHN
    """
    
    def __init__(self, 
                 dhn_indicator: int,
                 dhn: DistrictHeatingNetworkFromExcel,
                 producers: list[int],
                 ) -> None:
        """Initializer

        Args:
            dhn_indicator (int): The ID of the DHN
            dhn (DistrictHeatingNetworkFromExcel): The DHN object
            producers (list[int]): List of the producers nodes using python index (0-base)
        """
        
        self.dhn_indicator = dhn_indicator
        self.dhn = dhn
        self.graph = nx.from_edgelist(list(dhn.edges_nodes.values()), create_using=nx.DiGraph)
        self.producers = producers
        self.task_driven_distance_matrix = {}
        self._temperature_distances_matrix = {}
        self._topology_distances_matrix = {}
        self.all_clusters = []                          # Clusters are indexed in 1-base (julia index)
        self.all_clusters_keys = []                     # Keys for clusters indexedin 1-base
        self.all_clustering_results_metrics = []
        
        self._saved_cluster_losses = {} # loss of clusters already computed, clusters are in julia index
        self._saved_cluster_cut_ratios = {}
    
    def set_distance_matrix(self):
        """Creates the distance matrix based on task driven distance matrices D = D^{(topology)} + D^{(temperature)}, 
            We generate for different value of gamma and alphas
        """
        
        #  distance_topology_matrix, distance_temperatures_matrix = compute_distance_matrices(sources=sources, clusters=clusters, dhn=dhn, gamma=gamma, normalization_norm=normalization_norm)
        # distance_matrix = alpha*distance_topology_matrix + (1-alpha)*distance_temperatures_matrix
        # return distance_matrix
        # We create the distance matrix for different alpha and gamma values
        gammas = np.arange(0.0, 1.1, 0.1)
        alphas = np.arange(0.0, 1.1, 0.1) 
        
        for alpha in alphas:
            self.task_driven_distance_matrix[alpha] = {}
            for gamma in gammas:
                print(f'Computing distance matrix for alpha = {alpha} and gamma = {gamma}')
                self.task_driven_distance_matrix[alpha][gamma] = self._compute_distance_matrix(alpha=alpha, gamma=gamma)

    def set_topology_and_temperatures_distance_matrix(self):
        """Creates the topology and temperatures distance matrix
            We generate for different value of gamma and alphas
        """
        
        #  distance_topology_matrix, distance_temperatures_matrix = compute_distance_matrices(sources=sources, clusters=clusters, dhn=dhn, gamma=gamma, normalization_norm=normalization_norm)
        # distance_matrix = alpha*distance_topology_matrix + (1-alpha)*distance_temperatures_matrix
        # return distance_matrix
        # We create the distance matrix for different alpha and gamma values
        gammas = np.arange(0.0, 1.1, 0.1)

        for gamma in gammas:
            topology_distance, temperature_distance = self._compute_distance_matrices(gamma=gamma)
            self._topology_distances_matrix[gamma] = topology_distance
        self._temperature_distances_matrix = temperature_distance # normally it is the same whatever is the gamma
    
    #region Computing the distances
    def _are_nodes_connected(self, node_a: list[int], node_b: list[int]):
        """Tests if two nodes are connected

        Args:
            node_a (int): left node (list of one node)
            node_b (int): right node

        Returns:
            bool: True if connected, False otherwise
        """
        if (node_a[0], node_b[0]) in self.dhn.edge_labels or (node_b[0], node_a[0]) in self.dhn.edge_labels:
            return True
        return False
    
    def _merge_clusters(self, node_a: list[int], node_b: list[int]):
        """Merges two clusters of nodes

        Args:
            node_a (list[int]): the left node (list of one node)
            node_b (list[int]): the right node

        Returns:
            list: the lis of nodes in merged cluster
        """
        merged_cluster = node_a.copy()
        merged_cluster.extend(node_b)
        return merged_cluster
    
    def _has_source(self,  node_a: list[int], node_b: list[int]):
        """Tests if any of the two clusters have sources

        Args:
            node_a (list[int]): the left node (list of one node)
            node_b (list[int]): the right node

        Returns:
            bool: True if it has a source, False otherwise
        """
        for el in self.producers: # starts with sources as they have fewer elements
            if el in node_a or el in node_b:
                return True
        return False
    
    def _get_in_out_degree_cluster(self, cluster: list[int]):
        """Computes the number of external degree

        Args:
            cluster (list[int]): the cluster in python index (0-base)

        Returns:
            tuple: [number of incoming edges, number of outgoing edges, total of external edges]
        """
        cluster_ = [i+1 for i in cluster]
        ins, in_, out_, _ = self.dhn.get_cluster_qualities_and_identify_connecting_pipes(cluster_)
        return len(in_), len(out_), len(ins)+len(in_)+len(out_) 
    
    def _compute_distance_topology_between_(self, cluster_a: list[int], cluster_b: list[int], gamma: float):
        """Computes the distance topology between two clusters

        Args:
            cluster_a (list[int]): the left node (list in clusters)
            cluster_b (list[int]): the right node
            gamma (float): the gamma hyperparameters

        Returns:
            array: the distance matrix
        """
        merged = self._merge_clusters(cluster_a, cluster_b)
        inc_degree, out_degree, _ = self._get_in_out_degree_cluster(cluster=merged)
        distance = gamma*(inc_degree) + (1-gamma)*(out_degree)
        return distance
    
    def _compute_total_ts_tr_signals_distances(self, node_a: int, node_b: int):
        
        dhn = self.dhn
        indexes = set(dhn.edge_features_v2[(dhn.edge_features_v2['start node'] == node_a) & (dhn.edge_features_v2['end node'] == node_b)].index)
        if len(indexes) != 1:
            indexes = set(dhn.edge_features_v2[(dhn.edge_features_v2['end node'] == node_a) & (dhn.edge_features_v2['start node'] == node_b)].index)
            if len(indexes) != 1:
                raise Exception(f"Index of edge between nodes {node_a} and {node_b} not found") # note here that nodes are already connected verified
            
        for e_index in indexes:
            ts1 = dhn.dict_physical_values['Tsin'][e_index,:]
            tr1 = dhn.dict_physical_values['Trout'][e_index,:]
            ts2 = dhn.dict_physical_values['Tsout'][e_index,:]
            tr2 = dhn.dict_physical_values['Trin'][e_index,:]
            mw = np.abs(dhn.dict_physical_values['mw'][e_index,:])
            distance = np.mean(mw * (np.abs(ts1 - ts2) + np.abs(tr1 - tr2)))
            return distance
            
    def _compute_distance_temperatures_between_(self, cluster_a: list[int], cluster_b: list[int]):
        
        dhn = self.dhn
        if len(cluster_a) != 1 or len(cluster_b) != 1:
            raise Exception("Only distance between pair of nodes are considered! Review this !")
        
        left_node = cluster_a[0]
        right_node = cluster_b[0]
        return self._compute_total_ts_tr_signals_distances(left_node, right_node)
    
    def _compute_distance_matrices(self, gamma: float, normalization_norm= 'inf'):
        
        nNodes = self.graph.number_of_nodes()
        nodes_in_clusters = [[i] for i in range(nNodes)]
        
        topology_distance_matrix = np.zeros(shape=(len(nodes_in_clusters), len(nodes_in_clusters))) # 1 value to not merge the clusters
        temperatures_distance_matrix = np.zeros(shape=(len(nodes_in_clusters), len(nodes_in_clusters))) # 1 value to not merge the clusters
        
        np.fill_diagonal(topology_distance_matrix, 0) # self distance = 0
        np.fill_diagonal(temperatures_distance_matrix, 0)
        
        for i in range(len(nodes_in_clusters)):
            for j in range(len(nodes_in_clusters)):
                if i == j:
                    continue
                node_i = nodes_in_clusters[i]
                node_j = nodes_in_clusters[j]
                if self._are_nodes_connected(node_i, node_j):
                    merged = self._merge_clusters(node_i, node_j)
                    if self._has_source(node_i, node_j) or assess_inversion_flux([i+1 for i in merged], self.dhn):
                        dist_topology = 0.0
                        dist_temperatures = 0.0
                    else:
                        dist_topology = self._compute_distance_topology_between_(node_i, node_j, gamma=gamma)
                        dist_temperatures = self._compute_distance_temperatures_between_(node_i, node_j)
                    
                    topology_distance_matrix[i, j] = dist_topology
                    temperatures_distance_matrix[i, j] = dist_temperatures
                else:
                    topology_distance_matrix[i, j] = 0.0
                    temperatures_distance_matrix[i, j] = 0.0
        
        # Normalization
        if normalization_norm == 'inf':
            topology_distance_matrix /= np.max(topology_distance_matrix)
            temperatures_distance_matrix /= np.max(temperatures_distance_matrix)
        else:
            topology_distance_matrix /= np.linalg.norm(topology_distance_matrix)
            temperatures_distance_matrix /= np.linalg.norm(temperatures_distance_matrix)
            
        topology_distance_matrix[topology_distance_matrix == 0.0] = 1.0
        temperatures_distance_matrix[temperatures_distance_matrix == 0.0] = 1.0 
        
        np.fill_diagonal(topology_distance_matrix, 0)
        np.fill_diagonal(temperatures_distance_matrix, 0)
            
        # Check symmetry
        if (topology_distance_matrix != topology_distance_matrix.T).all():
            raise Exception('Stopping error: distance topology matrix is not symmetric')
        
        if (temperatures_distance_matrix != temperatures_distance_matrix.T).all():
            raise Exception('Stopping error: distance topology matrix is not symmetric')
        
        return topology_distance_matrix, temperatures_distance_matrix
    
    def _compute_distance_matrix(self, alpha: float, gamma: float):
        topology_distance, temperature_distance = self._compute_distance_matrices(gamma=gamma)
        return alpha * topology_distance + (1.0 - alpha) * temperature_distance
    #endregion
    
    #region Clusters metrics
    def _create_list_clusters_from_labels_clustering(self, clustering_labels) -> list:
        clusters = {}
        for i, cl in enumerate(clustering_labels):
            if cl not in clusters:
                clusters[cl] = []
            clusters[cl].append(i)
        return list(clusters.values())

    def _create_list_clusters_from_labels_in_string(self, clusters_labels) -> dict:
        clusters = {}
        try:
            labels = clusters_labels
            cleaned_label_str = labels.replace("[", "").replace("]", "").replace("\n", "")
            label_list_str = cleaned_label_str.split()
            label_list = [int(num) for num in label_list_str]
        except Exception:
            label_list = clusters_labels

        for node, cl_label in enumerate(label_list):
            if cl_label not in clusters:
                clusters[cl_label] = []
            clusters[cl_label].append(node)
            
        return list(clusters.values())
    
    def _compute_e_loss_through_edge(self, edge_idx):
        """Computes the thermal energy loss through an edge

        Args:
            edge_idx (int): the index of the edge
            
        Return:
            tuple: (thermal energy loss (W), thermal incoming energy, thermal outgoing energy)
        """
        dhn = self.dhn
        p_in = np.abs(dhn.dict_physical_values['mw'][edge_idx,:]) * CP * (dhn.dict_physical_values['Tsin'][edge_idx,:] - dhn.dict_physical_values['Trout'][edge_idx,:])
        p_out = np.abs(dhn.dict_physical_values['mw'][edge_idx,:]) * CP * (dhn.dict_physical_values['Tsout'][edge_idx,:] - dhn.dict_physical_values['Trin'][edge_idx,:])
        e_in = np.sum(p_in)
        e_out = np.sum(p_out)
        e_loss = e_in - e_out
        return e_loss, e_in, e_out
    
    def _compute_e_loss_through_cluster(self, cluster: list) -> tuple:
        """Computes thermal losses of cluster

        Args:
            cluster (list): list of nodes in the cluster [python indexx]

        Returns:
            tuple: (real power losses, power losses / incoming power, power losses / total consumption, power losses / (incoming - outgoing))
        """
        
        dhn = self.dhn
        cluster_to_use = [i+1 for i in cluster]
        _, incoming_pipes, outgoing_pipes, _ = dhn.get_cluster_qualities_and_identify_connecting_pipes(cluster_to_use)
        
        total_e_consumptions = np.abs(dhn.dict_physical_values['Real_Pc'][[i-1 for i in cluster_to_use],:]).sum() # Total energy consumed
        total_e_incomings = 0
        total_e_outgoings = 0
        
        for pipe_index in incoming_pipes:
            # p_in = np.abs(dhn.dict_physical_values['mw'][pipe_index,:]) * CP * (dhn.dict_physical_values['Tsin'][pipe_index,:] - dhn.dict_physical_values['Trout'][pipe_index,:]) # modified
            p_in = np.abs(dhn.dict_physical_values['mw'][pipe_index,:]) * CP * (dhn.dict_physical_values['Tsout'][pipe_index,:] - dhn.dict_physical_values['Trin'][pipe_index,:])
            total_e_incomings += p_in.sum()
        
        for pipe_index in outgoing_pipes:
            p_out = np.abs(dhn.dict_physical_values['mw'][pipe_index,:]) * CP * (dhn.dict_physical_values['Tsin'][pipe_index,:] - dhn.dict_physical_values['Trout'][pipe_index,:])
            # p_out = np.abs(dhn.dict_physical_values['mw'][pipe_index,:]) * CP * (dhn.dict_physical_values['Tsout'][pipe_index,:] - dhn.dict_physical_values['Trin'][pipe_index,:])
            total_e_outgoings += p_out.sum()

        total_e_losses = total_e_incomings - total_e_consumptions - total_e_outgoings
        cluster_thermal_losses_percentage = 100*total_e_losses / total_e_incomings
        cluster_thermal_losses_percentage_v2 = 100*total_e_losses / total_e_consumptions
        cluster_thermal_losses_percentage_v3 = 100*total_e_losses / (total_e_incomings - total_e_outgoings)

        return total_e_losses, cluster_thermal_losses_percentage, cluster_thermal_losses_percentage_v2, cluster_thermal_losses_percentage_v3
        
    def compute_losses(self, list_clusters: list[list[int]]): # clusters are in python index
        dhn = self.dhn
        # Compute total losses of the network
        total_e_loss = 0
        for e, _ in dhn.edge_features.iterrows(): # type: ignore
            e_loss, _, _ = self._compute_e_loss_through_edge(e)
            total_e_loss += e_loss
        
        total_e_demands = dhn.dict_physical_values['Demands'].sum()
        pw_losses = []
        pw_losses_perc_2 = []
        pw_losses_perc_3 = []
        for cluster in list_clusters:
            if len(cluster) > 1:
                cluster_julia_index = [i+1 for i in cluster]
                cluster_julia_index.sort()
                key_cluster = create_cluster_unique_key(cluster_julia_index, self.dhn_indicator)
                
                if key_cluster not in self._saved_cluster_losses:
                    pw_loss, _, r_2, r_3 = self._compute_e_loss_through_cluster(cluster)
                    self._saved_cluster_losses[key_cluster] = [pw_loss, r_2, r_3]
                
                pw_losses_values = self._saved_cluster_losses[key_cluster]
                pw_losses.append(pw_losses_values[0])   
                pw_losses_perc_2.append(pw_losses_values[1])   
                pw_losses_perc_3.append(pw_losses_values[2])
                    
        mean_losses = np.mean(pw_losses) # W
        mean_losses_per_demanded_e = np.mean(pw_losses_perc_2) # %
        mean_losses_per_transit_e = np.mean(pw_losses_perc_3)
        mean_losses_per_total_demanded_dhn = 100* mean_losses / total_e_demands
        mean_losses_per_total_loss_dhn = 100 *mean_losses / total_e_loss
        return np.array([mean_losses, mean_losses_per_demanded_e, mean_losses_per_transit_e, mean_losses_per_total_demanded_dhn, mean_losses_per_total_loss_dhn])
    
    def compute_cut_ratio(self, list_clusters: list[list[int]]):
        dhn = self.dhn
        n_nodes = dhn.dict_physical_values['Demands'].shape[0]
        cut_ratios = []
        for cluster in list_clusters:
            if len(cluster) > 1:
                cluster_julia_index = [i+1 for i in cluster]
                cluster_julia_index.sort()
                key_cluster = create_cluster_unique_key(cluster_julia_index, self.dhn_indicator)
                
                if key_cluster not in self._saved_cluster_cut_ratios:
                    in_d, out_d, cut = self._get_in_out_degree_cluster(cluster) # cut = in_d + out_d
                    ns = len(cluster)
                    cut_ratio = cut / (ns*(n_nodes-ns))
                    self._saved_cluster_cut_ratios[key_cluster] = cut_ratio
                
                cut_ratios.append(self._saved_cluster_cut_ratios[key_cluster])
        return np.mean(cut_ratios)
    
    def compute_clustering_metrics(self, distance_matrix, clustering_labels):
        
        clusters_lists = self._create_list_clusters_from_labels_clustering(clustering_labels)
        metrics = {}
        clusters_julia_index_for_visualization = {}
        try:
            # Clustering labels are python indexed (0-base index)
            slh_score = silhouette_score(distance_matrix, clustering_labels, metric="precomputed", random_state=2)
            metrics['silhouette_score'] = slh_score
            
            mean_array_losses = self.compute_losses(clusters_lists)
            mean_cut_ratio = self.compute_cut_ratio(clusters_lists)
            
            cl_i = 1
            clusters_types = []
            clusters_sizes = []
            clusters_cut_sizes = []
            for cluster in clusters_lists: # clusters are in python indices
                if len(cluster) > 1:
                    clusters_julia_index_for_visualization[f'cluster_{cl_i}'] = [i+1 for i in cluster]
                    in_, out_, _ = self._get_in_out_degree_cluster(cluster)
                    clusters_types.append(f'{in_}-{out_}')
                    clusters_sizes.append(len(cluster))
                    clusters_cut_sizes.append(in_ + out_)
                    cl_i += 1
                    
            metrics["mean_power_losses_clusters"] = mean_array_losses[0]
            metrics['mean_losses_per_conso_clusters'] = mean_array_losses[1]
            metrics['mean_losses_per_power_transit_clusters'] = mean_array_losses[2]
            metrics['mean_losses_per_total_demands'] = mean_array_losses[3]
            metrics['mean_losses_per_total_losses_dhn'] = mean_array_losses[4]
            metrics['corrected_cut_ratio'] = mean_cut_ratio
                    
            metrics['clusters_mean_size'] = np.mean(clusters_sizes)
            metrics['clusters_std_size'] = np.std(clusters_sizes)
            
            metrics['clusters_mean_cut_size'] = np.mean(clusters_cut_sizes)
            metrics['clusters_total_cut_size'] = np.sum(np.array(clusters_cut_sizes))
            
            metrics['Types 1-0'] = len([typ for typ in clusters_types if typ == '1-0'])
            metrics['Types 1-1'] = len([typ for typ in clusters_types if typ == '1-1'])
            metrics['Higher cuts'] = len([typ for typ in clusters_types if (typ != '1-1' and typ != '1-0')])
            metrics['Count_clusters'] = len(clusters_types)
            
        except ValueError as valerror:
            print(f'Value error exception clustering -- {valerror}')
            print(traceback.format_exc())
        
        except KeyError as keyerror:
            print(f'Key error exception clustering -- {keyerror}')
            print(traceback.format_exc())
            
        except Warning as warning:
            print(f'Warning clustering -- {warning}')
                        
        return metrics, clusters_julia_index_for_visualization
    #endregion
    
    #region Performing the clustering
    def update_clustering_labels(self, new_clusters):
        """
        Rewrites the clustering labels of nodes based on new merged clusters.

        Parameters:
            new_clusters (list of lists): The updated list of clusters after merging.

        Returns:
            clustering_labels (dict): Dictionary mapping each node to its new cluster label.
        """
        clustering_labels = {}  # Dictionary to store new labels

        for cluster_index, cluster in enumerate(new_clusters):
            for node in cluster:
                clustering_labels[node] = cluster_index  # Assign new label

        sorted_clustering_labels_dict = dict(sorted(clustering_labels.items()))
        return list(sorted_clustering_labels_dict.values())
    
    def merge_clusters(self, clusters):
        """
        Merges clusters that are connected in the original graph.
        
        Parameters:
            clusters: List of clusters where each cluster is a list of node indices.
            
        Returns:
            new_clusters: Merged list of clusters.
        """
        
        dhn = self.dhn
        # Step 1: Identify connected clusters
        list_edges = list(dhn.edges_nodes.values())  # Get the list of edges
        connected_clusters = []  # Stores pairs of clusters that should be merged
        new_clusters = copy.deepcopy(clusters)  # Copy original clusters to modify
        
        for i in range(len(clusters)):
            cluster_i = clusters[i]
            if len(cluster_i) == 1:  # Ignore single-node clusters
                continue
                
            for j in range(i + 1, len(clusters)):
                cluster_j = clusters[j]
                if len(cluster_j) == 1:  # Ignore single-node clusters
                    continue
                    
                is_connected = False
                for el_i in cluster_i:
                    for el_j in cluster_j:
                        if (el_i, el_j) in list_edges or (el_j, el_i) in list_edges:
                            connected_clusters.append([i, j])  # Store connection
                            print(f'Connected clusters at indices {i} and {j}')
                            is_connected = True
                            break
                            
                if is_connected:
                    break  # Move to next cluster after finding a connection
                    
        # Step 2: Merge all connected clusters recursively
        merged_indices = {}  # Mapping from old cluster indices to new merged ones
        
        # Create a Union-Find structure for merging
        def find(x):
            """Find the root of cluster x."""
            while merged_indices[x] != x:
                merged_indices[x] = merged_indices[merged_indices[x]]  # Path compression
                x = merged_indices[x]
            return x

        def union(x, y):
            """Merge clusters x and y."""
            root_x = find(x)
            root_y = find(y)
            if root_x != root_y:
                merged_indices[root_y] = root_x  # Merge y into x

        # Initialize each cluster as its own set
        for i in range(len(clusters)):
            merged_indices[i] = i

        # Merge connected clusters
        for i, j in connected_clusters:
            union(i, j)

        # Step 3: Create new clusters based on merged indices
        merged_groups = {}  # Maps new cluster indices to their nodes
        for i in range(len(clusters)):
            root = find(i)  # Find the root representative of each cluster
            if root not in merged_groups:
                merged_groups[root] = []
            merged_groups[root].extend(clusters[i])

        # Convert merged_groups dictionary into final list of clusters
        new_clusters = list(merged_groups.values())

        return new_clusters
    
    def post_process_obtained_clusters(self, clustering_labels):
        """
            Post process the clustering labels by connecting adjacent clusters for the task behind
        Parameters:
            clustering_labels (list): results of Hierarchical agglomerative
            
        Returns:
            new_clustering_labels: list
        """
        list_clusters = self._create_list_clusters_from_labels_clustering(clustering_labels)
        new_clusters_merged_adjacent = self.merge_clusters(list_clusters)
        new_clustering_labels = self.update_clustering_labels(new_clusters_merged_adjacent)
        return new_clustering_labels
        
        
    def perform_clustering(self, alpha: float, gamma: float, with_post_processing: bool):
    
        print(f'Performing the clustering for DHN {self.dhn_indicator}  with gamma={gamma} and alpha={alpha} - - - ->')
        
        distance_matrix_to_use = None
        
        if alpha not in self.task_driven_distance_matrix:
            self.task_driven_distance_matrix[alpha] = {}
            self.task_driven_distance_matrix[alpha][gamma] = self._compute_distance_matrix(alpha=alpha, gamma=gamma)
            
        elif gamma not in self.task_driven_distance_matrix[alpha]:
            self.task_driven_distance_matrix[alpha][gamma] = self._compute_distance_matrix(alpha=alpha, gamma=gamma)
        
        distance_matrix_to_use = self.task_driven_distance_matrix[alpha][gamma]
        
        for h_cut in np.linspace(0.1,1.0,90, endpoint=False):
            
            print(f'H cut = {h_cut}')
            distance_matrix = distance_matrix_to_use.copy()
            
            model_agglo = HAgglo(n_clusters=None, metric='precomputed', linkage='single', distance_threshold=h_cut)
            model_agglo.fit(distance_matrix)
            clustering_labels = model_agglo.labels_
            
            if with_post_processing:
                new_clustering_labels = self.post_process_obtained_clusters(clustering_labels)
                clustering_labels = new_clustering_labels
            
            metrics, nodes_clusters_visualisation = self.compute_clustering_metrics(distance_matrix, clustering_labels)
            
            metrics['height_cut'] = h_cut
            metrics['alpha'] = alpha
            metrics['gamma'] = gamma
            
            metrics['dhn_id'] = self.dhn_indicator
            metrics['clusters_labels'] = clustering_labels
        
            self.all_clustering_results_metrics.append(metrics)
            
            for key in nodes_clusters_visualisation:
                cluster = nodes_clusters_visualisation[key] # julia index
                cluster.sort()
                key_cluster = create_cluster_unique_key(cluster, self.dhn_indicator)
                if key_cluster not in self.all_clusters_keys:
                    self.all_clusters.append(cluster)
                    self.all_clusters_keys.append(key_cluster)
    #endregion
    
    #region Saving/loading/training
    def save_distance_matrix(self):
        folder = os.path.join('clustering_saved', f'dhn_{self.dhn_indicator}')
        if not os.path.isdir(folder):
            os.makedirs(folder)
            
        for alpha in self.task_driven_distance_matrix:
            for gamma in self.task_driven_distance_matrix[alpha]:
                file_path = os.path.join(folder, f'distance_alpha_{alpha}_gamma_{gamma}.npz')
                np.savez(file_path, self.task_driven_distance_matrix[alpha][gamma])

        self.save_two_distances_matrix()

    def save_two_distances_matrix(self):
        folder = os.path.join('clustering_saved', f'dhn_{self.dhn_indicator}')
        if not os.path.isdir(folder):
            os.makedirs(folder)

        for gamma in self._topology_distances_matrix:
            file_path = os.path.join(folder, f'topology_distance_gamma_{gamma}.npz')
            np.savez(file_path, self._topology_distances_matrix[gamma])

        file_path = os.path.join(folder, f'temperature_distance.npz')
        np.savez(file_path, self._temperature_distances_matrix)

    def load_distance_matrix(self):
        folder = os.path.join('clustering_saved', f'dhn_{self.dhn_indicator}')
        gammas = np.arange(0.0, 1.1, 0.1)
        alphas = np.arange(0.0, 1.1, 0.1)
        for alpha in alphas:
            if alpha not in self.task_driven_distance_matrix:
                self.task_driven_distance_matrix[alpha] = {}
            for gamma in gammas:
                file_path = os.path.join(folder, f'distance_alpha_{alpha}_gamma_{gamma}.npz')
                if os.path.isfile(file_path):
                    ds = np.load(file_path, allow_pickle=True)
                    self.task_driven_distance_matrix[alpha][gamma] = ds['arr_0']

        self.load_two_distances_matrix()

    def load_two_distances_matrix(self):
        folder = os.path.join('clustering_saved', f'dhn_{self.dhn_indicator}')
        if not os.path.isdir(folder):
            os.makedirs(folder)

        gammas = np.arange(0.0, 1.1, 0.1)
        for gamma in gammas:
            file_path = os.path.join(folder, f'topology_distance_gamma_{gamma}.npz')
            if os.path.isfile(file_path):
                ds = np.load(file_path, allow_pickle=True)
                self._topology_distances_matrix[gamma] = ds['arr_0']
            
        file_path = os.path.join(folder, f'temperature_distance.npz')
        if os.path.isfile(file_path):
            ds = np.load(file_path, allow_pickle=True)
            self._temperature_distances_matrix = ds['arr_0']
            
    def save_clustering_results_with_post_processing(self):
        df = pd.DataFrame.from_records(self.all_clustering_results_metrics)
        folder = os.path.join('clustering_saved', f'dhn_{self.dhn_indicator}')
        if not os.path.isdir(folder):
            os.makedirs(folder)
            
        df.to_csv(os.path.join(folder, 'clustering_results_with_post_processing.csv'))
                    
    def save_clustering_results(self):
        df = pd.DataFrame.from_records(self.all_clustering_results_metrics)
        folder = os.path.join('clustering_saved', f'dhn_{self.dhn_indicator}')
        if not os.path.isdir(folder):
            os.makedirs(folder)
            
        df.to_csv(os.path.join(folder, 'clustering_results.csv'))
        
    def load_clustering_results(self, with_post_processing=False):
        folder = os.path.join('clustering_saved', f'dhn_{self.dhn_indicator}')
        if not with_post_processing:
            file_path = os.path.join(folder, 'clustering_results.csv')
        else:
            file_path = os.path.join(folder, 'clustering_results_with_post_processing.csv') #!!!!!!!!!!!!

        if os.path.isfile(file_path):
            df = pd.read_csv(file_path, index_col=0)
            self.all_clustering_results_metrics = df.to_dict(orient='records')
            for dict_metrics in self.all_clustering_results_metrics:
                labels = dict_metrics['clusters_labels']
                clusters_from_labels = self._create_list_clusters_from_labels_in_string(labels)
                for cluster in clusters_from_labels:
                    if len(cluster) > 1:
                        cluster_copy = [int(i)+1 for i in cluster]
                        cluster_copy.sort()
                        key_cluster = create_cluster_unique_key(cluster_copy, self.dhn_indicator)
                        if key_cluster not in self.all_clusters_keys:
                            self.all_clusters.append(cluster_copy)
                            self.all_clusters_keys.append(key_cluster)

    def train_all_clusters(self):
        # We start by loading all pre-trained clusters
        df_ = pd.read_csv('Condensated_learning_performances.csv', index_col=0)
        already_trained_clusters = df_[df_['dhn_id'] == self.dhn_indicator]['unique_key'].values.tolist()
        
        # folder to save the RNN model
        folder = os.path.join('clustering_saved', f'dhn_{self.dhn_indicator}', 'trained_models')
        if not os.path.isdir(folder):
            os.makedirs(folder)
            
        long_clusters_trained_keys = []
        long_clusters_trained_new_keys = []
        long_clusters_dicts = []

        file_long_clusters = os.path.join(folder, 'long_clusters_trained_keys.csv')
        if os.path.isfile(file_long_clusters):
            # Get long clusters keys 
            long_clusters_trained = pd.read_csv(file_long_clusters, index_col=0) # table of unique key and long cluster key
            long_clusters_trained_keys = long_clusters_trained['unique_key'].values.tolist()
            long_clusters_trained_new_keys = long_clusters_trained['associated_key'].values.tolist()
            long_clusters_dicts = long_clusters_trained.to_dict(orient='records')
            

        for (key, cluster) in zip(self.all_clusters_keys, self.all_clusters):
            if key in already_trained_clusters:
                print(f'Cluster {key} has previously been trained!')
                continue

            file_path = os.path.join(folder, f'model_grunn1_{key}.h5')
            if os.path.isfile(file_path):
                print(f'Model for cluster {key} is already present!')
                continue
            
            is_long_cluster = False
            if len(cluster) > 50:
            
                if key in long_clusters_trained_keys:
                    continue
                
                new_key_name = create_unique_key_for_long_cluster(cluster, self.dhn_indicator, 1)
                if new_key_name in long_clusters_trained_new_keys:
                    new_key_name = create_unique_key_for_long_cluster(cluster, self.dhn_indicator, 2)
                    
                file_path = os.path.join(folder, f'model_grunn1_{new_key_name}.h5') # we have error of file name too long
                is_long_cluster = True

            try:
                
                # print(cluster)
                train_x, train_y, test_x, test_y, scaller_y, scaller_x = get_data_cluster_dhn(self.dhn, cluster, shuffle_data=True)

                result = 100
                best_result = 100
                best_model = None
                best_model_history = None
                n_h = 20
                b_size = 100
                n_dense = 60
                n_epochs = 100
                regulazer_rate = 0.0001

                # Training cluster key_cluster
                for _ in range(3):

                    model = Sequential([
                        
                        GRU(units=n_h, unroll=False, return_sequences=True, input_shape=(train_x.shape[1], train_x.shape[2]), kernel_initializer='he_normal', reset_after=True, name='gru1'),    
                        GRU(units=n_h, unroll=False, return_sequences=False, kernel_initializer='he_normal', reset_after=True, name='gru2'),
                        Dense(n_dense, activation='relu', name='dense_h'),
                        Dense(train_y.shape[1], activation='relu', name='output_dense')
                        
                    ])
                    
                    model.compile(optimizer=Adam(learning_rate=0.001), loss='mae')
                    early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
                    scheduler_cl = LearningRateScheduler(schedule=step_scheduler)
                    history = model.fit(train_x, train_y, epochs=n_epochs, batch_size=b_size, validation_split=0.2, verbose=2, callbacks=[early_stopping, scheduler_cl])
                    result = model.evaluate(test_x, test_y)

                    if result < best_result:
                        print('Best result:',result)
                        best_result = result
                        best_model = model
                        best_model_history = history
                        
                    if result <= 0.01:
                        break
                    
                save_model(filepath=file_path, model=best_model, save_traces=False)
                
                if is_long_cluster:
                    long_clusters_dicts.append({
                    'unique_key': key,
                    'associated_key': new_key_name,
                    })
                    pd.DataFrame.from_records(long_clusters_dicts).to_csv(file_long_clusters)
                    
            
            except Exception as ex:
                print(f'Exception during training cluster {key} - {ex}')
                
        print("All clusters have been trained or considered for DHN {self.dhn_indicator}")

    def train_all_modified_clusters(self):
        # We start by loading all pre-trained clusters
        already_trained_clusters = []
        if os.path.isfile('Condensated_learning_performances_modified.csv'):
            df_ = pd.read_csv('Condensated_learning_performances_modified.csv', index_col=0)
            already_trained_clusters = df_[df_['dhn_id'] == self.dhn_indicator]['key'].values.tolist()
        
        # folder to save the RNN model
        folder = os.path.join('clustering_saved', f'dhn_{self.dhn_indicator}', 'trained_models_modified')
        if not os.path.isdir(folder):
            os.makedirs(folder)

        # unique name of the clusters models
        associated_clusters_identifiers_file = os.path.join('clustering_saved', f'dhn_{self.dhn_indicator}', 'clusters_identifiers.json')
        if os.path.isfile(associated_clusters_identifiers_file):
            with open(associated_clusters_identifiers_file, 'r') as file:
                associated_clusters_identifiers = json.load(file)
        else:
            i = 0
            associated_clusters_identifiers = {}
            for (key, cluster) in zip(self.all_clusters_keys, self.all_clusters):
                associated_clusters_identifiers[f'K{i}'] = {
                    'cluster': cluster,
                    'unique_key': key
                }
                i += 1

            with open(associated_clusters_identifiers_file, 'w') as file:
                json.dump(associated_clusters_identifiers, file)


        # for (key, cluster) in zip(self.all_clusters_keys, self.all_clusters):
        for key in associated_clusters_identifiers:
            cluster = associated_clusters_identifiers[key]['cluster']

            if key in already_trained_clusters:
                print(f'Cluster {key} has previously been trained!')
                continue

            file_path = os.path.join(folder, f'model_grunn1_{key}.h5')
            if os.path.isfile(file_path):
                print(f'Model for cluster {key} is already present!')
                continue

            try:
                
                # print(cluster)
                train_x, train_y, test_x, test_y, scaller_y, scaller_x = get_data_cluster_modified_dhn(self.dhn, cluster, shuffle_data=True)

                result = 100
                best_result = 100
                best_model = None
                best_model_history = None
                n_h = 20
                b_size = 100
                n_dense = 60
                n_epochs = 100
                regulazer_rate = 0.0001

                # Training cluster key_cluster
                for _ in range(3):

                    model = Sequential([
                        
                        GRU(units=n_h, unroll=False, return_sequences=True, input_shape=(train_x.shape[1], train_x.shape[2]), kernel_initializer='he_normal', reset_after=True, name='gru1'),    
                        GRU(units=n_h, unroll=False, return_sequences=False, kernel_initializer='he_normal', reset_after=True, name='gru2'),
                        Dense(n_dense, activation='relu', name='dense_h'),
                        Dense(train_y.shape[1], activation='relu', name='output_dense')
                        
                    ])
                    
                    model.compile(optimizer=Adam(learning_rate=0.001), loss=tf.keras.losses.MeanAbsoluteError())
                    early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
                    scheduler_cl = LearningRateScheduler(schedule=step_scheduler)
                    history = model.fit(train_x, train_y, epochs=n_epochs, batch_size=b_size, validation_split=0.2, verbose=2, callbacks=[early_stopping, scheduler_cl])
                    result = model.evaluate(test_x, test_y)

                    if result < best_result:
                        print('Best result:',result)
                        best_result = result
                        best_model = model
                        best_model_history = history
                        
                    if result <= 0.01:
                        break
                    
                save_model(filepath=file_path, model=best_model, save_traces=False)

                scaller_x_name = os.path.join(folder, f'scaller_x_{key}.joblib')
                scaller_y_name = os.path.join(folder, f'scaller_y_{key}.joblib')

                jbl.dump(scaller_x, scaller_x_name)
                jbl.dump(scaller_y, scaller_y_name)
            
            except Exception as ex:
                print(f'Exception during training cluster {key} - {ex}')
                traceback.print_exc()
                
        print(f"All clusters have been trained or considered for DHN {self.dhn_indicator}")
                          
                
    def generate_scallers_clusters(self):
        import joblib as jbl

        # folder to save the RNN model
        folder = os.path.join('scallers', f'dhn_{self.dhn_indicator}')
        if not os.path.isdir(folder):
            os.makedirs(folder)

        for (key, cluster) in zip(self.all_clusters_keys, self.all_clusters):

            scaller_x_name = os.path.join(folder, f'scaller_x_{key}.joblib')
            scaller_y_name = os.path.join(folder, f'scaller_y_{key}.joblib')

            if len(cluster) > 40:
                new_key_name = f'long_cluster_{cluster[0]}-{cluster[-1]}'
                scaller_x_name = os.path.join(folder, f'scaller_x_{new_key_name}.joblib')
                scaller_y_name = os.path.join(folder, f'scaller_y_{new_key_name}.joblib')

            try:

                _, _, _, _, scaller_y, scaller_x = get_data_cluster_dhn(self.dhn, cluster, shuffle_data=True)
                jbl.dump(scaller_x, scaller_x_name)
                jbl.dump(scaller_y, scaller_y_name)
            
            except Exception as ex:
                print(f'Exception during training cluster {key} - {ex}')
    
    #endregion
    
    #region Post-treatment including performances
    def read_trained_surrogate_models_performances(self):
        # We start by loading all pre-trained clusters
        df_ = pd.read_csv('Condensated_learning_performances.csv', index_col=0)
        already_trained_clusters = df_[df_['dhn_id'] == self.dhn_indicator]
        already_trained_clusters_keys = df_[df_['dhn_id'] == self.dhn_indicator]['unique_key'].values.tolist()

        # folder with the saved RNN models
        folder = os.path.join('clustering_saved', f'dhn_{self.dhn_indicator}', 'trained_models')
        if not os.path.isdir(folder):
            raise Exception(f"No models have been generated for the DHN {self.dhn_indicator}")
            
        # Long clusters folder
        file_long_clusters = os.path.join(folder, 'long_clusters_trained_keys.csv')
        long_clusters_trained_keys = []
        if os.path.isfile(file_long_clusters):
            # Get long clusters keys 
            long_clusters_trained = pd.read_csv(file_long_clusters, index_col=0) # table of unique key and long cluster key
            long_clusters_trained_keys = long_clusters_trained['unique_key'].values.tolist()
            long_clusters_trained_new_keys = long_clusters_trained['associated_key'].values.tolist()
        
        metrics_clusters_trained = []
        
        for (key, cluster) in zip(self.all_clusters_keys, self.all_clusters):
            file_path = os.path.join(folder, f'model_grunn1_{key}.h5')
            if key in long_clusters_trained_keys:
                df_row = long_clusters_trained[long_clusters_trained['unique_key'] == key]
                if len(df_row) == 1:
                    new_key = df_row.iloc[0]['associated_key']
                    file_path = os.path.join(folder, f'model_grunn1_{new_key}.h5')
        
            dict_metrics = {}
            if key in already_trained_clusters_keys:
                mae = already_trained_clusters[already_trained_clusters['unique_key'] == key].iloc[0]['mae']
                # energy_error, energy_error_per_loss = self.compute_errors_in_energy(cluster, mae) # cluster is already in julia index
                energy_error, energy_error_per_loss = self.compute_errors_in_energy_test_set(cluster, mae) # cluster is already in julia index
                dict_metrics = {
                    'unique_key': key,
                    'dhn_id': self.dhn_indicator,
                    'mae': mae,
                    'energy_mae':  energy_error,
                    'energy_mare_per_loss': energy_error_per_loss,
                    'cluster': cluster
                }

            elif os.path.isfile(file_path):
                _, _, test_x, test_y, scaller_y, _ = get_data_cluster_dhn(self.dhn, cluster, shuffle_data=True)
                model = load_model(file_path)
                model.compile(optimizer=Adam(learning_rate=0.001), loss='mae')
                predicted_test_y = scaller_y.inverse_transform(model.predict(test_x, verbose=0))
                real_test_y = scaller_y.inverse_transform(test_y)
                mae = np.mean(np.abs(predicted_test_y - real_test_y))
                # energy_error, energy_error_per_loss = self.compute_errors_in_energy(cluster, mae) # cluster is already in julia index
                energy_error, energy_error_per_loss = self.compute_errors_in_energy_test_set(cluster, mae) # cluster is already in julia index
                dict_metrics = {
                    'unique_key': key,
                    'dhn_id': self.dhn_indicator,
                    'mae': mae,
                    'energy_mae':  energy_error,
                    'energy_mare_per_loss': energy_error_per_loss,
                    'cluster': cluster
                }
            else:
                print(f'Cluster {key} passed during the read of performances!')
                continue

            metrics_clusters_trained.append(dict_metrics)

        df_perfs = pd.DataFrame.from_records(metrics_clusters_trained)
        df_perfs.to_csv(f'Condensated_learning_performances_with_energy_dhn_{self.dhn_indicator}.csv')

    def read_trained_surrogate_models_performances_modified(self):
        # We start by loading all pre-trained clusters
        metrics_clusters_trained = []

        # folder to save the RNN model
        folder = os.path.join('clustering_saved', f'dhn_{self.dhn_indicator}', 'trained_models_modified')
        if not os.path.isdir(folder):
            os.makedirs(folder)

        # unique name of the clusters models
        associated_clusters_identifiers_file = os.path.join('clustering_saved', f'dhn_{self.dhn_indicator}', 'clusters_identifiers.json')

        with open(associated_clusters_identifiers_file, 'r') as file:
            associated_clusters_identifiers = json.load(file)

        for key in associated_clusters_identifiers:
            cluster = associated_clusters_identifiers[key]['cluster']

            file_path = os.path.join(folder, f'model_grunn1_{key}.h5')
            if not os.path.isfile(file_path):
                print(f'Model for cluster {key} is not present!')
                continue
 
            dict_metrics = {}
            _, _, test_x, test_y, scaller_y, _ = get_data_cluster_modified_dhn(self.dhn, cluster, shuffle_data=True)
            model = load_model(file_path)
            model.compile(optimizer=Adam(learning_rate=0.001), loss='mae')
            predicted_test_y = scaller_y.inverse_transform(model.predict(test_x, verbose=0))
            real_test_y = scaller_y.inverse_transform(test_y)
            mae = np.mean(np.abs(predicted_test_y - real_test_y))
            # energy_error, energy_error_per_loss = self.compute_errors_in_energy(cluster, mae) # cluster is already in julia index
            energy_error, energy_error_per_loss, energy_loss = self.compute_errors_in_energy_test_set_modified(cluster, mae) # cluster is already in julia index

            dict_metrics = {
                'unique_key': key,
                'dhn_id': self.dhn_indicator,
                'mae': mae,
                'energy_mae':  energy_error,
                'energy_mare_per_loss': energy_error_per_loss,
                'energy_loss_wh': energy_loss * 60 / 3600,
                'cluster': cluster
            }

            metrics_clusters_trained.append(dict_metrics)

        df_perfs = pd.DataFrame.from_records(metrics_clusters_trained)
        df_perfs.to_csv(f'Condensated_learning_performances_with_energy_dhn_{self.dhn_indicator}_modified.csv')

    def compute_errors_in_energy_test_set(self, cluster, mae):
        """Computes the errors in energy using only the test set physical values

        Args:
            cluster (list[int]): the cluster with julia index (1-base)
            mae (float): the MAE performances

        Returns:
            tuple: eerror in energy, etc
        """
        dhn = self.dhn
        cluster_to_use = cluster # clustering in julia index
        
        # Let's identify the indexes of the test set
        _, incoming_pipes, outgoing_pipes, _ = dhn.get_cluster_qualities_and_identify_connecting_pipes(cluster_to_use)
        real_pcs = dhn.dict_physical_values['Real_Pc'].copy()
        real_pcs[real_pcs < 0.0] = 0.0
        
        indexes_test = get_test_set_dynamic_indexes(real_pcs[0,:], is_shuffle=True, time_step=60)
        if self.dhn_indicator not in [1,2,3,4]:
            real_pcs *= 1000.0
          
        real_pcs_test = real_pcs[:,indexes_test]
        tsin_test = dhn.dict_physical_values['Tsin'][:,indexes_test]
        trin_test = dhn.dict_physical_values['Trin'][:,indexes_test]
        tsout_test = dhn.dict_physical_values['Tsout'][:,indexes_test]
        trout_test = dhn.dict_physical_values['Trout'][:,indexes_test]
        mw_test = dhn.dict_physical_values['mw'][:,indexes_test]

        total_e_consumptions = np.abs(real_pcs_test[[i-1 for i in cluster_to_use],:]).sum() # Total energy consumed
        total_e_incomings = 0
        total_e_outgoings = 0
        total_e_error = 0
        
        for pipe_index in incoming_pipes:
            p_in = np.abs(mw_test[pipe_index,:]) * CP * (tsin_test[pipe_index,:] - trout_test[pipe_index,:])
            total_e_incomings += p_in.sum()
            total_e_error += np.sum(np.abs(mw_test[pipe_index,:]) * CP * mae)
        
        for pipe_index in outgoing_pipes:
            p_out = np.abs(mw_test[pipe_index,:]) * CP * (tsout_test[pipe_index,:] - trin_test[pipe_index,:])
            total_e_outgoings += p_out.sum()
            total_e_error += np.sum(np.abs(mw_test[pipe_index,:]) * CP * mae)

        total_e_loss = total_e_incomings - total_e_consumptions - total_e_outgoings
        print(f'Loss e = {total_e_loss} with incoming {total_e_incomings}, outgoing {total_e_outgoings} and consumed {total_e_consumptions}')
        return total_e_error, 100* total_e_error / total_e_loss
    
    def compute_errors_in_energy_test_set_modified(self, cluster, mae):
        """Computes the errors in energy using only the test set physical values

        Args:
            cluster (list[int]): the cluster with julia index (1-base)
            mae (float): the MAE performances

        Returns:
            tuple: eerror in energy, etc
        """
        dhn = self.dhn
        cluster_to_use = cluster # clustering in julia index
        
        # Let's identify the indexes of the test set
        _, upstream_nodes, incoming_pipes, downstream_nodes, outgoing_pipes = dhn.get_cluster_boundary_nodes(cluster) # notes that nodes are in julia indexes
        real_pcs = dhn.dict_physical_values['Real_Pc'].copy()
        real_pcs[real_pcs < 0.0] = 0.0
        # indexes_test = get_test_set_dynamic_indexes(real_pcs[0,:], is_shuffle=True, time_step=60)
        if self.dhn_indicator not in [1,2,3,4]:
            real_pcs *= 1000.0
          
        real_pcs_test = real_pcs[:,:]
        tsin_test = dhn.dict_physical_values['Tsin'][:,:]
        trin_test = dhn.dict_physical_values['Trin'][:,:]
        tsout_test = dhn.dict_physical_values['Tsout'][:,:]
        trout_test = dhn.dict_physical_values['Trout'][:,:]
        mw_test = dhn.dict_physical_values['mw'][:,:]

        total_e_consumptions = np.abs(real_pcs_test[[i-1 for i in cluster_to_use],:]).sum() # Total energy consumed
        total_e_incomings = 0
        total_e_outgoings = 0
        total_e_error = 0
        
        # We may have bigger error / loss as the losses are lower
        for pipe_index in incoming_pipes:
            p_in = np.abs(mw_test[pipe_index,:]) * CP * (tsout_test[pipe_index,:] - trin_test[pipe_index,:])
            total_e_incomings += p_in.sum()
            total_e_error += np.sum(np.abs(mw_test[pipe_index,:]) * CP * mae)
        
        for pipe_index in outgoing_pipes:
            p_out = np.abs(mw_test[pipe_index,:]) * CP * (tsin_test[pipe_index,:] - trout_test[pipe_index,:])
            total_e_outgoings += p_out.sum()
            total_e_error += np.sum(np.abs(mw_test[pipe_index,:]) * CP * mae)

        total_e_loss = total_e_incomings - total_e_consumptions - total_e_outgoings
        # print(f'Loss e = {total_e_loss} with incoming {total_e_incomings}, outgoing {total_e_outgoings} and consumed {total_e_consumptions}')
        return total_e_error, 100* total_e_error / total_e_loss, total_e_loss
    

    def compute_errors_in_energy(self, cluster, mae):
        """Computes the errors in energy

        Args:
            cluster (list[int]): the cluster with julia index (1-base)
            mae (float): the MAE performances

        Returns:
            tuple: eerror in energy, etc
        """
        dhn = self.dhn
        cluster_to_use = cluster # clustering in julia index
        
        _, incoming_pipes, outgoing_pipes, _ = dhn.get_cluster_qualities_and_identify_connecting_pipes(cluster_to_use)
        real_pcs = dhn.dict_physical_values['Real_Pc']
        real_pcs[real_pcs < 0.0] = 0.0
        if self.dhn_indicator not in [1,2,3,4]:
            real_pcs *= 1000.0
        total_e_consumptions = np.abs(real_pcs[[i-1 for i in cluster_to_use],:]).sum() # Total energy consumed
        total_e_incomings = 0
        total_e_outgoings = 0
        total_e_error = 0
        
        for pipe_index in incoming_pipes:
            p_in = np.abs(dhn.dict_physical_values['mw'][pipe_index,:]) * CP * (dhn.dict_physical_values['Tsin'][pipe_index,:] - dhn.dict_physical_values['Trout'][pipe_index,:])
            total_e_incomings += p_in.sum()
            total_e_error += np.sum(np.abs(dhn.dict_physical_values['mw'][pipe_index,:]) * CP * mae)
        
        for pipe_index in outgoing_pipes:
            p_out = np.abs(dhn.dict_physical_values['mw'][pipe_index,:]) * CP * (dhn.dict_physical_values['Tsout'][pipe_index,:] - dhn.dict_physical_values['Trin'][pipe_index,:])
            total_e_outgoings += p_out.sum()
            total_e_error += np.sum(np.abs(dhn.dict_physical_values['mw'][pipe_index,:]) * CP * mae)

        total_e_loss = total_e_incomings - total_e_consumptions - total_e_outgoings
        return total_e_error, 100* total_e_error / total_e_loss
    
    #endregion
