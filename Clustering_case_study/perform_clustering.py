# Import packages

from src.dhnv2 import *
from src.helpers import *

from src.clusteringNew import ClusteringNew

import pickle as pkl 

import numpy as np

import argparse
import os
import pandas as pd

import numpy as np
import os
from multiprocessing import Pool
import sys


# def perform_clustering(dhn_id):

#     # we start by reading the DHN from pickles
#     file_pkl = os.path.join('pickled_dhns', f'dhn{dhn_id}.pkl')
#     dhn = None
#     if os.path.exists(file_pkl):
#         with open(file_pkl, 'rb') as file:
#             dhn = pkl.load(file)
            
#     if dhn == None:
#         raise Exception(f"DHN {dhn_id} couldn't be pickled! ")

#     # Get the producers indices
#     producers = get_producers_indices(dhn, dhn_id)

#     # Creates the clustering object
#     clusteringDHN = ClusteringDHN(dhn_indicator=dhn_id, dhn=dhn, producers=producers)

#     # Performs the clustering
#     try:
#         clusteringDHN.load_distance_matrix()
#         if len(clusteringDHN.task_driven_distance_matrix) == 0 or len(clusteringDHN.task_driven_distance_matrix[0.0]) == 0:
#             clusteringDHN.set_distance_matrix()
#             clusteringDHN.set_topology_and_temperatures_distance_matrix()
#             clusteringDHN.save_distance_matrix()

#         for alpha in np.arange(0.0, 1.1, 0.1):
#             for gamma in np.arange(0.0, 1.1, 0.1):
#                 clusteringDHN.perform_clustering(alpha, gamma, True) # with post processing
#                 # clusteringDHN.save_clustering_results()
#                 clusteringDHN.save_clustering_results_with_post_processing()
#     except Exception as ex:
#         print(f'Exception: {ex}')
        
def perform_clustering_new(dhn_id):

    # we start by reading the DHN from pickles
    file_pkl = os.path.join('pickled_dhns', f'dhn{dhn_id}.pkl')
    dhn = None
    if os.path.exists(file_pkl):
        with open(file_pkl, 'rb') as file:
            dhn = pkl.load(file)
            
    if dhn == None:
        raise Exception(f"DHN {dhn_id} couldn't be pickled! ")

    # Get the producers indices
    producers = get_producers_indices(dhn, dhn_id)

    # Creates the clustering object
    clusteringDHN = ClusteringNew(dhn_indicator=dhn_id, dhn=dhn, producers=producers, folder=os.path.join('clustering_saved', f'dhn_{dhn_id}'))

    # Performs the clustering
    try:
        for alpha in np.arange(0.0, 1.1, 0.1):
            print(f'Doing for alpha {alpha}\n')
            for beta in np.arange(0.0, 1.1, 0.1):
                clusteringDHN.perform_clustering_with_different_delta(alpha=alpha, beta=beta, 
                                csv_file_path=os.path.join(f'clustering_results_new_dhn_{dhn_id}_2hypr.csv'))
            
    except Exception as ex:
        print(f'Exception: {ex}')

        
def resave_distance_matrices(dhn_id):

    # we start by reading the DHN from pickles
    file_pkl = os.path.join('pickled_dhns', f'dhn{dhn_id}.pkl')
    dhn = None
    if os.path.exists(file_pkl):
        with open(file_pkl, 'rb') as file:
            dhn = pkl.load(file)
            
    if dhn == None:
        raise Exception(f"DHN {dhn_id} couldn't be pickled! ")

    # Get the producers indices
    producers = get_producers_indices(dhn, dhn_id)

    # Creates the clustering object
    clusteringDHN = ClusteringDHN(dhn_indicator=dhn_id, dhn=dhn, producers=producers)

    # Performs the clustering
    try:
        clusteringDHN.load_distance_matrix()
        clusteringDHN.set_topology_and_temperatures_distance_matrix()
        clusteringDHN.save_two_distances_matrix()
    except Exception as ex:
        print(f'Exception: {ex}')

def process_alpha(alpha, dhn_id):
    """Function to process each alpha value for a given dhn_id"""
    # we start by reading the DHN from pickles
    file_pkl = os.path.join('pickled_dhns', f'dhn{dhn_id}.pkl')
    dhn = None
    if os.path.exists(file_pkl):
        with open(file_pkl, 'rb') as file:
            dhn = pkl.load(file)
            
    if dhn == None:
        raise Exception(f"DHN {dhn_id} couldn't be pickled! ")

    # Get the producers indices
    producers = get_producers_indices(dhn, dhn_id)

    # Creates the clustering object
    clusteringDHN = ClusteringNew(dhn_indicator=dhn_id, dhn=dhn, producers=producers)

    print(f'Doing for alpha {alpha} with dhn_id {dhn_id}\n')
    result = clusteringDHN.perform_clustering_with_different_delta(
        alpha=alpha,
        csv_file_path=os.path.join(f'clustering_saved', f'dhn_{dhn_id}', f'clustering_results_new_dhn_{dhn_id}_alpha_{alpha}.csv')
    )
    return result

def parallel_clustering(dhn_id):
    alpha_values = np.arange(0.0, 1.1, 0.1)
    # cpus_number = os.cpu_count()
    cpus_number = 10
    print(f'{cpus_number} cpus found!')
    with Pool(processes=cpus_number) as pool:  # Use 10 CPUs for alpha parallelization
        results = pool.starmap(
            process_alpha, 
            [(alpha, dhn_id) for alpha in alpha_values]
        )
    return list(results)

# if __name__ == '__main__':
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--dhn_id", required=True, type=int)

#     args = parser.parse_args()
#     dhn_id = args.dhn_id
#     list_results = parallel_clustering(dhn_id)
#     df_ = pd.DataFrame.from_records(list_results)
#     df_.to_csv(f'clustering_results_new_dhn_{dhn_id}_all.csv')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dhn_id", required=True, type=int)

    args = parser.parse_args()
    dhn_id = args.dhn_id
    perform_clustering_new(dhn_id)
    # resave_distance_matrices(dhn_id)


