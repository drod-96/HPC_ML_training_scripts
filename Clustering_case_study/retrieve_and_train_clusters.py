# Import packages

from src.dhnv2 import *
from src.helpers import *

from src.clustering import ClusteringDHN

import pickle as pkl 

import numpy as np

import argparse

def retrieve_clusters(dhn_id):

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
    
    # Verify clustering results file
    clusteringDHN.load_clustering_results(with_post_processing=False)

    return clusteringDHN


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dhn_id", required=True, type=int)

    args = parser.parse_args()
    dhn_id = args.dhn_id

    clusteringDHN = retrieve_clusters(dhn_id)
    # clusteringDHN.train_all_clusters()
    clusteringDHN.train_all_modified_clusters()


