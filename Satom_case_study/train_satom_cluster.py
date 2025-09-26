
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
from tensorflow.keras.initializers import HeNormal, GlorotUniform
from tensorflow.keras.regularizers import L2

import json

import sys
# sys.path.insert(1, '\src\')

from src.dhnv3 import DistrictHeatingNetworkIDIAP
from src.helpers import create_time_sequential_dataset, _get_data_from_dataframe, create_time_sequential_dataset

import copy

SEASON = "winter" # CHANGE THIS

DATAFILE = f"thermal_data_training_{SEASON}_heatinglaw.mat"
TOPOLOGYFILE = "topology_satom_loop.xlsx"

CLUSTERJSON = "selected_clusters.json"

def step_scheduler(epoch, lr):
    if epoch != 0 and epoch%100==0 and lr >= 1e-8:
        lr = lr*0.1
    return lr

def decay_scheduler(epoch, lr):
    if epoch <= 10:
        return lr 
    else:
        return 0.001 * 0.01 ** (epoch / 10000)
    
    
def build_model(parameters):
    gru_units = parameters['gru_units']
    dense_units = parameters['dense_units']
    nb_dense = parameters['dense_layers']
    # initializer = HeNormal()
    initializer = GlorotUniform()
    regularizer_factor = parameters['l2_reg']
    input_shape = parameters['input_shape']
    output_features = parameters['output_features']

    if nb_dense == 3:
        model = Sequential([
            Input(input_shape),
            GRU(units=gru_units, unroll=False, return_sequences=True, reset_after=True, kernel_initializer=initializer, kernel_regularizer=L2(regularizer_factor)),
            Dropout(rate=0.2),
            GRU(units=gru_units, unroll=False, return_sequences=False, reset_after=True, kernel_initializer=initializer, kernel_regularizer=L2(regularizer_factor)),
            Dropout(rate=0.2),
            Dense(dense_units, activation='relu', kernel_initializer=initializer, kernel_regularizer=L2(regularizer_factor)),
            Dropout(rate=0.2),
            Dense(dense_units, activation='relu', kernel_initializer=initializer, kernel_regularizer=L2(regularizer_factor)),
            Dropout(rate=0.2),
            Dense(output_features, name='output_dense', kernel_initializer=initializer, kernel_regularizer=L2(regularizer_factor))
        ])
        
    else:
        model = Sequential([
            Input(input_shape),
            GRU(units=gru_units, unroll=False, return_sequences=True, reset_after=True, kernel_initializer=initializer, kernel_regularizer=L2(regularizer_factor)),
            Dropout(rate=0.2),
            GRU(units=gru_units, unroll=False, return_sequences=False, reset_after=True, kernel_initializer=initializer, kernel_regularizer=L2(regularizer_factor)),
            Dropout(rate=0.2),
            Dense(dense_units, activation='relu', kernel_initializer=initializer, kernel_regularizer=L2(regularizer_factor)),
            Dropout(rate=0.2),
            Dense(output_features, name='output_dense', kernel_initializer=initializer, kernel_regularizer=L2(regularizer_factor))
        ])
    
    # model.compile(optimizer=Adam(learning_rate = 0.001), loss='mse', metrics=['mae'])
    
    return model
    
def train_cluster_satom(cluster_key, parameters):

    dhn_satom_traininig = DistrictHeatingNetworkIDIAP(TOPOLOGYFILE, DATAFILE, last_limit_simulation=60, transient_delay_in_time_step=6*60)
    
    with open(os.path.join('selected_clusters.json'), 'r') as file:
        selected_clusters = json.load(file)
        
    cluster = selected_clusters[cluster_key]['nodes_labels']
    df_inputs, df_outputs = dhn_satom_traininig.generate_sequential_input_data_idiap_v1(cluster, use_sum_demands=False)
    
    n_split = 40000
    df_inputs_training, df_outputs_training = df_inputs.iloc[0:n_split], df_outputs.iloc[0:n_split] # should include all extreme values
    df_inputs_test, df_outputs_test = df_inputs.iloc[n_split:], df_outputs.iloc[n_split:]
    
    train_x, train_y, val_x, val_y, scaller_y, scaller_x = _get_data_from_dataframe(df_inputs_training, df_outputs_training, shuffle_data=True, time_step=60, split_ratio=0.2) # type: ignore

    x, y = scaller_x.transform(np.asarray(df_inputs_test)), scaller_y.transform(np.asarray(df_outputs_test))
    test_x, test_y = create_time_sequential_dataset(x, y, 60)
    
    fig, ax = plt.subplots(figsize=(8,6))
    ax.plot(df_outputs_training.index, np.asarray(df_outputs_training), label='training')
    ax.plot(df_outputs_test.index, np.asarray(df_outputs_test), label='test')
    fig.savefig(f'data_{cluster_key}.pdf')
    
    parameters_model = copy.deepcopy(parameters)
    
    parameters_model['input_shape'] = (train_x.shape[1], train_x.shape[2])
    parameters_model['output_features'] = train_y.shape[1]
    
    batch_size = parameters_model['batch_size']
    
    model = build_model(parameters_model)
    
    model.compile(optimizer=Adam(learning_rate = 0.001), loss='mae', metrics=['mse'])
    
    n_epochs = 1000
    early_stopping = EarlyStopping(monitor='val_loss', patience=1000, restore_best_weights=True)
    scheduler_cl = LearningRateScheduler(schedule=step_scheduler)
    model_path = f'model_{cluster_key}_{SEASON}_v2_heatinglaw.h5'
    threshold_initial = 1
    if os.path.isfile(model_path):
        model = load_model(model_path)
        model.compile(optimizer=Adam(learning_rate = 0.0001), loss='mse', metrics=['mae']) 
        threshold_initial = model.evaluate(train_x, train_y) # verify it returns a float
        
    model_checkpoint = ModelCheckpoint(model_path, monitor='val_loss', verbose=0, save_best_only=True, save_weights_only=False, initial_value_threshold=threshold_initial)
    history = model.fit(train_x, train_y, epochs=n_epochs, batch_size=batch_size, validation_data=(val_x, val_y), verbose=2, callbacks=[early_stopping, scheduler_cl, model_checkpoint])

    # convert the history.history dict to a pandas DataFrame:     
    hist_df = pd.DataFrame(history.history) 

    # or save to csv: 
    hist_csv_file = f'history_{cluster_key}_{SEASON}_v2_heatinglaw.csv'
    with open(hist_csv_file, mode='w') as f:
        hist_df.to_csv(f)
    
    predictions = scaller_y.inverse_transform(model.predict(test_x))
    reals = scaller_y.inverse_transform(test_y)
    print(f'MAE on test set = {np.mean(np.abs(predictions - reals)):.4f} °C')

    fig, ax = plt.subplots(figsize=(8,6))
    ax.plot(predictions)
    ax.plot(reals)
    ax.legend(['predictions', 'reals'])
    fig.savefig(f'results_cluster_{cluster_key}.pdf', format='pdf')
    # plt.show()
        

if __name__ == '__main__':
    # cluster_key = 'K3'
    # parameters_optimal_found = {
    #     'gru_units': 60,
    #     'dense_units': 60,
    #     'dense_layers': 3,
    #     'l2_reg': 1e-8,
    #     'batch_size': 128
    # }
    
    # train_cluster_satom(cluster_key, parameters_optimal_found)
    
    cluster_key = 'K1'
    parameters_optimal_found = {
        'gru_units': 30,
        'dense_units': 60,
        'dense_layers': 2,
        'l2_reg': 1e-6,
        'batch_size': 128
    }
    
    train_cluster_satom(cluster_key, parameters_optimal_found)
    
    # cluster_key = 'K2'
    # parameters_optimal_found = {
    #     'gru_units': 30,
    #     'dense_units': 80,
    #     'dense_layers': 3,
    #     'l2_reg': 1e-12,
    #     'batch_size': 64
    # }
    
    # train_cluster_satom(cluster_key, parameters_optimal_found)
