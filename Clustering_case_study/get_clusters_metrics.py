# Import packages

from src.dhnv2 import *

import pickle as pkl 
import json 
import pandas as pd

import os

if __name__ == "__main__":
    # parser = argparse.ArgumentParser()
    # parser.add_argument("--dhn_id", required=True, type=int)

    # args = parser.parse_args()
    # dhn_id = args.dhn_id
    for dhn_id in [1, 2, 3, 4, 100, 101, 102, 103, 104, 105, 106, 108, 109, 110, 111, 112, 122, 133, 137]:

        csv_filename = os.path.join(f'clusters_metrics_dhn_{dhn_id}_new_energy_error.csv')
        # if os.path.isfile(csv_filename):
        #     print(f"DHN {dhn_id} already done!")
        #     continue
        
        # dhn_id = 1
        print(f'DHN id {dhn_id}')

        # we start by reading the DHN from pickles
        file_pkl = os.path.join('pickled_dhns', f'dhn{dhn_id}.pkl')
        dhn = None
        if os.path.exists(file_pkl):
            with open(file_pkl, 'rb') as file:
                dhn = pkl.load(file)
                
        if dhn == None:
            raise Exception(f"DHN {dhn_id} couldn't be pickled! ")
        
        associated_clusters_identifiers_file = os.path.join('clustering_saved', f'dhn_{dhn_id}', 'clusters_identifiers.json')
        with open(associated_clusters_identifiers_file, 'r') as file:
                associated_clusters_identifiers = json.load(file)
        
        all_clusters_metrics = []
        for key in associated_clusters_identifiers:
            cluster = associated_clusters_identifiers[key]['cluster']
            print(f'Cluster: {cluster}')
            cluster_metrics = dhn.compute_cluster_all_metrics(cluster, key)
            cluster_metrics['dhn_id'] = dhn_id
            all_clusters_metrics.append(cluster_metrics)

        # Define the CSV file name
        df = pd.DataFrame(all_clusters_metrics)

        df.to_csv(csv_filename, index=False)