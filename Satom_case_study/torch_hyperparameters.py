
import os
import pandas as pd 
import numpy as np
import sys

import matplotlib.pyplot as plt
import joblib

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import optuna

import matplotlib.pyplot as plt

import copy

import traceback

from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

torch.manual_seed(0)
np.random.seed(112)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device found = {device}')

# torch.backends.cudnn.enabled = False
torch.backends.cudnn.benchmark = True

from src.dhnv3 import DistrictHeatingNetworkIDIAP
from src.helpers import create_time_sequential_dataset

import simplejson as json

with open(os.path.join('selected_clusters.json'), 'r') as file:
    selected_clusters = json.load(file)
    
# mat_file_path = 'data_optim/thermal_data_gen_var_ts.mat'
winter_folder = 'data_winter_measurements'
mat_file_path_train = os.path.join(winter_folder, 'thermal_data_training_winter_measurements.mat')
topology_file_path = 'topology_satom_loop.xlsx'

results_tuning = []

import torch
import torch.nn as nn

from clusterGRUNN import ClusterGRUNN

def _get_data_normalized(df_inputs:pd.DataFrame, df_outputs:pd.DataFrame):
    inputs = df_inputs.copy()
    outputs = df_outputs.copy()

    X = np.asarray(inputs)
    Y = np.asarray(outputs)
    
    scaller_x = MinMaxScaler().fit(X)
    scaller_y = MinMaxScaler().fit(Y)
    
    X = scaller_x.transform(X)
    Y = scaller_y.transform(Y)
    
    return X, Y, scaller_y, scaller_x

def initialize_linear_weigths_using_he(model):
    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            torch.nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
            if module.bias is not None:
                torch.nn.init.constant_(module.bias, 0)
                
def create_torch_tensor(array):
    return torch.Tensor(array).to(device)

def generate_torch_dataset(batch_size, cluster_key, seq_length):
    
    inputs = df_inputs.iloc[60*2:].copy()
    outputs = df_outputs.iloc[60*2:].copy()

    X_normalized, Y_normalized, scaller_y, scaller_x = _get_data_normalized(inputs, outputs)

    X_train, Y_train = X_normalized[0:670*60, :], Y_normalized[0:670*60, :]
    X_test, Y_test = X_normalized[670*60:, :], Y_normalized[670*60:, :]

    x_train, y_train = create_time_sequential_dataset(X_train, Y_train, seq_length) 
    x_test, y_test = create_time_sequential_dataset(X_test, Y_test, seq_length) 

    input_size = X_normalized.shape[1]
    output_size = Y_normalized.shape[1]
    
    # filename = os.path.join(winter_folder, f'scaller_x_{cluster_key}_winter.gz')
    # joblib.dump(scaller_x, filename)

    # filename = os.path.join(winter_folder, f'scaller_y_{cluster_key}_winter.gz')
    # joblib.dump(scaller_y, filename)

    x_train_sampled, x_val, y_train_sampled, y_val = train_test_split(x_train, y_train, test_size=0.2, random_state=111)

    x_train_tensor, y_train_tensor = create_torch_tensor(x_train_sampled), create_torch_tensor(y_train_sampled)
    train_set = TensorDataset(x_train_tensor, y_train_tensor)

    x_val_tensor, y_val_tensor = create_torch_tensor(x_val), create_torch_tensor(y_val)
    val_set = TensorDataset(x_val_tensor, y_val_tensor)

    x_test_tensor, y_test_tensor = create_torch_tensor(x_test), create_torch_tensor(y_test)
    test_set = TensorDataset(x_test_tensor, y_test_tensor)

    train_dataloader = DataLoader(dataset=train_set, batch_size=batch_size, shuffle=True)
    val_dataloader = DataLoader(dataset=val_set, shuffle=True)
    test_dataloader = DataLoader(dataset=test_set, shuffle=False)

    return train_dataloader, val_dataloader, test_dataloader, input_size, output_size, scaller_y, scaller_x

def create_model(params, input_features, output_features):

    gru_hidden_size = params['gru_units']
    dense_size = params['dense_units']
    # batch_size = params['batch_size']
    dropout = params['dropout']
    gru_nb_layers = params['gru_layers']
    dense_nb_layers = params['dense_layers']
    act_function = params['act_funct']
    cliped_output = params['cliped_output']
    
    model = ClusterGRUNN(input_features=input_features, 
                  hidden_size=gru_hidden_size, 
                  output_features=output_features,
                  dense_size=dense_size, 
                  nb_layers_gru=gru_nb_layers, 
                  nb_layers_dense=dense_nb_layers,
                  dropout=dropout,
                  activation_function=act_function,
                  cliped_output=cliped_output).to(device)

    return model

def train_one_epoch(model, optimizer, criterion, train_loader):
    total_loss = 0.0
    model.train(True)
    for (i, data) in enumerate(train_loader):
        x, y = data
        x = x.to(device) # not necessary
        y = y.to(device)

        optimizer.zero_grad() # zero gradients for every batch

        pred = model(x)
        loss = criterion(pred, y)
        loss.backward() # compute the loss gradients using backprop

        optimizer.step() # Update weights

        total_loss += loss.item()

    return total_loss / len(train_loader.dataset)
    
def _eval(model, test_dataloader, scaller_y, unnormalized=True):
    total_loss = 0.0
    model.eval() # Disable dropouts
    with torch.no_grad():
        for i, data in enumerate(test_dataloader):
            x, y = data
            x = x.to(device)
            y = y.to(device)
            pred = model(x)
            # assert x.dim() == 3, f"Expected input shape (batch, seq_len, input_features), got {x.shape}"
            y_cpu = y.cpu().detach().numpy()
            pred_cpu = pred.cpu().detach().numpy()
            
            if unnormalized:
                y_real = scaller_y.inverse_transform(y_cpu)
                y_pred = scaller_y.inverse_transform(pred_cpu)
                score = np.mean(np.abs(y_real - y_pred))
            else:
                score = np.mean(np.abs(y_cpu - pred_cpu))
    
            total_loss += score
          
    total_loss /= len(test_dataloader.dataset)
    return total_loss
    
def test_model(model, test_dataloader, scaller_y, key):
    true_values = []
    predictions = []
    
    total_loss = 0.0
    model.eval() # Disable dropouts
    
    with torch.no_grad():
        for i, data in enumerate(test_dataloader):
            x, y = data
            x = x.to(device)
            y = y.to(device)
            # assert x.dim() == 3, f"Expected input shape (batch, seq_len, input_features), got {x.shape}"
            pred = model(x)
            
            y_cpu = y.cpu().detach().numpy()
            pred_cpu = pred.cpu().detach().numpy()
            
            y_real = scaller_y.inverse_transform(y_cpu)
            y_pred = scaller_y.inverse_transform(pred_cpu)
            
            predictions.append(y_pred)
            true_values.append(y_real)
    
    
    true_values = np.concatenate(true_values, axis=0)
    predictions = np.concatenate(predictions, axis=0)
          
    mae = np.mean(np.abs(true_values - predictions))
    
    # fig, ax = plt.subplots(figsize=(8,6))
    # ax.plot(true_values, label='True Values', color='blue')
    # ax.plot(predictions, label='Predictions', color='red', linestyle='dashed')
    # ax.legend()
    # ax.set_xlabel('Time Step')
    # ax.set_ylabel('Value')
    # fig.savefig(os.path.join(winter_folder, f'cluster_{key}_predictions.pdf'), format='pdf')
    # plt.show()
    
    return mae

def train_tune(parameters, cluster_to_do):

    optim_batch_size = parameters['batch_size']
    seq_length = parameters['seq_length']
    
    nb_epochs = 150
    train_loader, val_loader, test_loader, input_size, output_size, scaller_y, scaller_x = generate_torch_dataset(optim_batch_size, cluster_to_do, seq_length)

    best_train_loss = 10000
    best_val_loss = 10000
        
    iterations_per_epoch = len(train_loader) // optim_batch_size  # 625 iterations per epoch for bs of 125
    step_size_up = 10 * iterations_per_epoch  # Increase over 10 epochs
    
    patience = 100
        
    model = create_model(parameters, input_size, output_size)
    initialize_linear_weigths_using_he(model)
        
    best_model_wts = copy.deepcopy(model.state_dict())
    best_val_loss = _eval(model, val_loader, scaller_y)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, betas=(0.9, 0.999), weight_decay=parameters['weight_decay'])
    # optimizer = torch.optim.SGD(model.parameters(),  lr=0.001, weight_decay=1e-8, momentum=0.9) # CHANGER CA EN 0.01 AU DEBUT
    criterion = nn.MSELoss(reduction='sum') if parameters['loss'] == 'mse' else nn.L1Loss(reduction='sum') # maybe use MAE in fine-tuning
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.1)
    
    epochs_without_improvement = 0
    
    for ne in range(nb_epochs):
        avg_train_loss = train_one_epoch(model, optimizer, criterion, train_loader)
        learning_rate = optimizer.param_groups[0]["lr"]

        # for name, param in model.named_parameters():
        #     if param.grad is not None:
        #         print(f"{name}: {param.grad.norm().item()}") # Also to know if we need to clip gradient
        
        if ne % 10 == 0.0:
            avg_val_loss = _eval(model, val_loader, scaller_y, unnormalized=False)
            print(f'Epoch {ne}, lr {learning_rate}, train loss {avg_train_loss:.6f}, val loss {avg_val_loss}')
            
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_train_loss = avg_train_loss
                best_model_wts = copy.deepcopy(model.state_dict())
                epochs_without_improvement = 0
                
            else:
                epochs_without_improvement += 1
                
            if epochs_without_improvement >= patience:
                break

        scheduler.step() # udpate lr
        
    model.load_state_dict(best_model_wts)

    # Evaluate on test loader
    performance_general = test_model(model, test_loader, scaller_y, cluster_to_do)
    return performance_general
           
def objetive(trial):

    batch_size = trial.suggest_categorical('batch_size', [32, 64, 128])
    gru_hidden_units = trial.suggest_categorical('gru_hidden_units', [20, 40, 60])
    gru_nb_layers = trial.suggest_categorical('nb_gru_layer', [1, 2])
    dense_hidden_units = trial.suggest_categorical('dense_hidden_units', [60, 80, 100])
    dropout_values = trial.suggest_categorical('dropout', [0.0, 0.1, 0.2])
    nb_dense_layers = trial.suggest_categorical('nb_dense_layer', [1, 2, 3, 4])
    weight_decay = trial.suggest_categorical('weight_decay', [1e-6, 1e-8, 1e-10])
    sequence_lengths = trial.suggest_categorical('seq_length', [60, 120, 180])

    params = {
            'dropout': dropout_values,
            'gru_units': gru_hidden_units,
            'dense_units': dense_hidden_units,
            'batch_size': batch_size, # if it is too low it does not converge fast
            'gru_layers': gru_nb_layers,
            'dense_layers': nb_dense_layers,
            'act_funct': 'relu',
            'loss': 'mse',
            'cliped_output': cliped_output,
            'weight_decay': weight_decay,
            'seq_length': sequence_lengths
        }
        
    print(f'Training with: ', params)
    
    perf = train_tune(params, key_cluster)

    params['perf'] = perf

    with open(os.path.join(winter_folder, f'tune_cluster_{key_cluster}_results.txt'), 'a') as file:
        file.write(f'{params}\n')
    file.close()

    return perf

if __name__ == '__main__':

    dhn_satom_loop_version = DistrictHeatingNetworkIDIAP(topology_file_path, mat_file_path_train, last_limit_simulation=60)

    key_cluster = str(sys.argv[1])
    cliped_output = False

    try:
        
        # tuned_file = os.path.join(winter_folder, f'tune_cluster_{key_cluster}_treated_hyperparamters.json')
        # tuned_hyperparameters = []
        # if os.path.isfile(tuned_file):
        #     with open(tuned_file, 'r') as file:
        #         tuned_hyperparameters = json.load(file)


        print(f'Training cluster {key_cluster}')
        cluster = selected_clusters[key_cluster]['nodes_labels']

        df_inputs, df_outputs = dhn_satom_loop_version.generate_sequential_input_data_idiap_v3(cluster)

        study = optuna.create_study(direction='minimize')
        study.optimize(objetive, n_trials=2000)

        with open(f'tune_cluster_{key_cluster}.txt', 'w') as file:
            file.write(f'Best hypermeters: ', study.best_params)
        file.close()

    except Exception as ex:
        print(f'Training model winter for cluster {key_cluster} resulted in error: {ex}')
        print(traceback.format_exc())