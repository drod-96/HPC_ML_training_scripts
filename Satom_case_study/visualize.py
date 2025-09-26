
import os
import pandas as pd 
import numpy as np

import joblib as jlb

import mat73 as mat

import matplotlib.pyplot as plt

import tensorflow as tf 
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import GRU, Dense, Input, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, LearningRateScheduler, ModelCheckpoint
from tensorflow.keras.initializers import HeNormal
from tensorflow.keras.regularizers import L2

import json

import sys
# sys.path.insert(1, '\src\')

from src.dhnv3 import DistrictHeatingNetworkIDIAP
from src.helpers import create_time_sequential_dataset, _get_data_from_dataframe, create_time_sequential_dataset

import copy

SEASON = "winter" # CHANGE THIS

DATAFILE = f"thermal_data_training_{SEASON}.mat"
TOPOLOGYFILE = "topology_satom_loop.xlsx"

CLUSTERJSON = "selected_clusters.json"

def step_scheduler(epoch, lr):
    if epoch != 0 and epoch%1000==0 and lr >= 1e-8:
        lr = lr*0.1
    return lr
    
    
def visualize_data(cluster_key, parameters):

    dhn_satom_traininig = DistrictHeatingNetworkIDIAP(TOPOLOGYFILE, DATAFILE, last_limit_simulation=60, transient_delay_in_time_step=6*24)
    
    with open(os.path.join('selected_clusters.json'), 'r') as file:
        selected_clusters = json.load(file)
        
    cluster = selected_clusters[cluster_key]['nodes_labels']
    df_inputs, df_outputs = dhn_satom_traininig.generate_sequential_input_data_idiap_v2(cluster, use_sum_demands=False)
    
    n_split = 40000
    df_inputs_training, df_outputs_training = df_inputs.iloc[0:n_split], df_outputs.iloc[0:n_split] # should include all extreme values
    df_inputs_test, df_outputs_test = df_inputs.iloc[n_split:], df_outputs.iloc[n_split:]
    
    train_x, train_y, val_x, val_y, scaller_y, scaller_x = _get_data_from_dataframe(df_inputs_training, df_outputs_training, shuffle_data=True, time_step=60, split_ratio=0.2) # type: ignore

    x, y = scaller_x.transform(np.asarray(df_inputs_test)), scaller_y.transform(np.asarray(df_outputs_test))
    test_x, test_y = create_time_sequential_dataset(x, y, 60)
    
    parameters_model = copy.deepcopy(parameters)
    
    parameters_model['input_shape'] = (train_x.shape[1], train_x.shape[2])
    parameters_model['output_features'] = train_y.shape[1]
    
    fig, ax = plt.subplots(figsize=(8,6))
    ax.plot(df_outputs_training.index, df_outputs_training, label='train_val')
    ax.plot(df_inputs_test.index, df_outputs_test, label='test')
    fig.savefig(f"data_visual_{cluster_key}.pdf", format="pdf")
    
        

if __name__ == '__main__':
    # cluster_key = 'K3'
    # parameters_optimal_found = {
    #     'gru_units': 60,
    #     'dense_units': 100,
    #     'dense_layers': 3,
    #     'l2_reg': 1e-8,
    #     'batch_size': 32
    # }
    
    # train_cluster_satom(cluster_key, parameters_optimal_found)
    
    cluster_key = 'K1'
    parameters_optimal_found = {
        'gru_units': 30,
        'dense_units': 60,
        'dense_layers': 3,
        'l2_reg': 1e-5,
        'batch_size': 32
    }
    
    visualize_data(cluster_key, parameters_optimal_found)
    
    # cluster_key = 'K2'
    # parameters_optimal_found = {
    #     'gru_units': 50,
    #     'dense_units': 60,
    #     'dense_layers': 3,
    #     'l2_reg': 1e-10,
    #     'batch_size': 128
    # }
    
    # train_cluster_satom(cluster_key, parameters_optimal_found)
