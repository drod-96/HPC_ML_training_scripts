
import os
import pandas as pd 
import numpy as np
import sys

import matplotlib.pyplot as plt
import joblib

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# from torchsummary import summary

import matplotlib.pyplot as plt

import copy

import traceback

from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

torch.manual_seed(112)
np.random.seed(112)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device found = {device}')

# torch.backends.cudnn.enabled = False
torch.backends.cudnn.benchmark = True

from src.dhnv3 import DistrictHeatingNetworkIDIAP
from src.helpers import create_time_sequential_dataset

# import torch 
# import torch.nn as nn 
import json

with open(os.path.join('selected_clusters.json'), 'r') as file:
    selected_clusters = json.load(file)

winter_folder = 'data_winter_measurements_different_tss_profiles'
mat_file_path_train = os.path.join(winter_folder, 'training_thermal_data.mat')
# mat_file_path_testing = os.path.join(winter_folder, 'thermal_data_testing.mat')
mat_file_path_testing_1 = os.path.join('data_winter_measurements', 'evaluation_thermal_original.mat')
mat_file_path_testing_2 = os.path.join('data_winter_measurements_tss_heating_law', 'thermal_data_testing.mat')

topology_file_path = 'topology_satom_loop.xlsx'

# save_file_path = os.path.join(winter_folder, 'GRU_Models_LN')
# from clusterGRUNNv2 import ClusterGRUNNv2 # CHANGE THIS IF NO LN

save_file_path = os.path.join(winter_folder, 'GRU_Models')
from clusterGRUNN import ClusterGRUNN # LO LN

def initialize_linear_weigths_using_he(model):
    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            torch.nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
            if module.bias is not None:
                torch.nn.init.constant_(module.bias, 0)
                
def create_torch_tensor(array):
    return torch.tensor(array, device=device, dtype=torch.float32)

def _get_data_normalized(df_inputs:pd.DataFrame, df_outputs:pd.DataFrame, normalizer_name: str):

    inputs = df_inputs.copy()
    outputs = df_outputs.copy()

    X = np.asarray(inputs)
    Y = np.asarray(outputs)

    if normalizer_name == "min_max":
        scaller_x = MinMaxScaler().fit(X)
        scaller_y = MinMaxScaler().fit(Y)
    elif normalizer_name == "z_score":
        scaller_x = StandardScaler().fit(X)
        scaller_y = StandardScaler().fit(Y)
    else:
        scaller_x = RobustScaler().fit(X)
        scaller_y = RobustScaler().fit(Y)
    
    return scaller_y, scaller_x


def generate_torch_dataset_long_sequence(cluster, batch_size, seq_length, version_model, scaller_to_use, cluster_key):
    dhn_satom_loop_version = DistrictHeatingNetworkIDIAP(topology_file_path, mat_file_path_train, last_limit_simulation=60)
    dhn_satom_loop_version_testing_1 = DistrictHeatingNetworkIDIAP(topology_file_path, mat_file_path_testing_1, last_limit_simulation=60)
    dhn_satom_loop_version_testing_2 = DistrictHeatingNetworkIDIAP(topology_file_path, mat_file_path_testing_2, last_limit_simulation=60)

    if version_model == "v1":
        df_inputs, df_outputs = dhn_satom_loop_version.generate_sequential_input_data_idiap_v3(cluster, use_sum_demands=False)
        df_inputs_test_1, df_outputs_test_1 = dhn_satom_loop_version_testing_1.generate_sequential_input_data_idiap_v3(cluster, use_sum_demands=False)
        df_inputs_test_2, df_outputs_test_2 = dhn_satom_loop_version_testing_2.generate_sequential_input_data_idiap_v3(cluster, use_sum_demands=False)
    elif version_model == "v2":
        df_inputs, df_outputs = dhn_satom_loop_version.generate_sequential_input_data_idiap_v3(cluster, use_sum_demands=True)
        df_inputs_test_1, df_outputs_test_1 = dhn_satom_loop_version_testing_1.generate_sequential_input_data_idiap_v3(cluster, use_sum_demands=True)
        df_inputs_test_2, df_outputs_test_2 = dhn_satom_loop_version_testing_2.generate_sequential_input_data_idiap_v3(cluster, use_sum_demands=True)
    elif version_model == "v3":
        df_inputs, df_outputs = dhn_satom_loop_version.generate_sequential_input_data_idiap_v4(cluster, use_sum_demands=False)
        df_inputs_test_1, df_outputs_test_1 = dhn_satom_loop_version_testing_1.generate_sequential_input_data_idiap_v4(cluster, use_sum_demands=False)
        df_inputs_test_2, df_outputs_test_2 = dhn_satom_loop_version_testing_2.generate_sequential_input_data_idiap_v4(cluster, use_sum_demands=False)
    elif version_model == "v4":
        df_inputs, df_outputs = dhn_satom_loop_version.generate_sequential_input_data_idiap_v4(cluster, use_sum_demands=True)
        df_inputs_test_1, df_outputs_test_1 = dhn_satom_loop_version_testing_1.generate_sequential_input_data_idiap_v4(cluster, use_sum_demands=True)
        df_inputs_test_2, df_outputs_test_2 = dhn_satom_loop_version_testing_2.generate_sequential_input_data_idiap_v4(cluster, use_sum_demands=True)
    elif version_model == "v5":
        df_inputs, df_outputs = dhn_satom_loop_version.generate_sequential_input_data_idiap_v5(cluster, use_sum_demands=False)
        df_inputs_test_1, df_outputs_test_1 = dhn_satom_loop_version_testing_1.generate_sequential_input_data_idiap_v5(cluster, use_sum_demands=False)
        df_inputs_test_2, df_outputs_test_2 = dhn_satom_loop_version_testing_2.generate_sequential_input_data_idiap_v5(cluster, use_sum_demands=False)
    elif version_model == "v6":
        df_inputs, df_outputs = dhn_satom_loop_version.generate_sequential_input_data_idiap_v5(cluster, use_sum_demands=True)
        df_inputs_test_1, df_outputs_test_1 = dhn_satom_loop_version_testing_1.generate_sequential_input_data_idiap_v5(cluster, use_sum_demands=True)
        df_inputs_test_2, df_outputs_test_2 = dhn_satom_loop_version_testing_2.generate_sequential_input_data_idiap_v5(cluster, use_sum_demands=True)
    else:
        raise Exception(f"version {version_model} is not known. I do not know which data I should use for this version!")

    print(f'Inputs columns are ({version_model}): {df_inputs.columns}')
    print(f'Outputs columns are ({version_model}): {df_outputs.columns}')

    df_inputs_concat = pd.concat([df_inputs])
    df_outputs_concat = pd.concat([df_outputs])
    df_inputs_test_concat = pd.concat([df_inputs_test_1, df_inputs_test_2])
    df_outputs_test_concat = pd.concat([df_outputs_test_1, df_outputs_test_2])

    scaller_y, scaller_x = _get_data_normalized(df_inputs_concat, df_outputs_concat, scaller_to_use)

    # X_train_normalized, Y_train_normalized = scaller_x.transform(np.asarray(df_inputs_concat)), scaller_y.transform(np.asarray(df_outputs_concat))
    X_train_normalized, Y_train_normalized = scaller_x.transform(np.asarray(df_inputs)), scaller_y.transform(np.asarray(df_outputs))
    X_test_normalized, Y_test_normalized = scaller_x.transform(np.asarray(df_inputs_test_concat)), scaller_y.transform(np.asarray(df_outputs_test_concat))
    
    x_train, y_train = create_time_sequential_dataset(X_train_normalized, Y_train_normalized, seq_length) 
    x_test, y_test = create_time_sequential_dataset(X_test_normalized, Y_test_normalized, seq_length) 

    generator = torch.Generator().manual_seed(112)
    train_dataset = TensorDataset(create_torch_tensor(x_train), create_torch_tensor(y_train))
    train_set, val_set = torch.utils.data.random_split(train_dataset, [0.8, 0.2], generator)
    test_set = TensorDataset(create_torch_tensor(x_test), create_torch_tensor(y_test))

    scallers_folders = os.path.join(save_file_path, "scallers")
    if not os.path.isdir(scallers_folders):
        os.makedirs(scallers_folders)
    filename = os.path.join(scallers_folders, f'scaller_x_{cluster_key}_winter_{version_model}_{scaller_name}.gz') # redo this
    if not os.path.isfile(filename):
        joblib.dump(scaller_x, filename)

    filename = os.path.join(scallers_folders, f'scaller_y_{cluster_key}_winter_{version_model}_{scaller_name}.gz')
    if not os.path.isfile(filename):
        joblib.dump(scaller_y, filename)

    input_size = X_train_normalized.shape[1]
    output_size = Y_train_normalized.shape[1]

    train_dataloader = DataLoader(dataset=train_set, batch_size=batch_size, shuffle=True)
    val_dataloader = DataLoader(dataset=val_set, shuffle=True)
    test_dataloader = DataLoader(dataset=test_set, shuffle=False)

    return train_dataloader, val_dataloader, test_dataloader, input_size, output_size, scaller_y, scaller_x

def create_model(params, input_features, output_features):

    gru_hidden_size = params['gru_units']
    dense_size = params['dense_units']
    dropout = params['dropout']
    gru_nb_layers = params['gru_layers']
    dense_nb_layers = params['dense_layers']
    act_function = params['act_funct']
    
    model = ClusterGRUNN(input_features=input_features, 
                  hidden_size=gru_hidden_size, 
                  output_features=output_features,
                  dense_size=dense_size, 
                  nb_layers_gru=gru_nb_layers, 
                  nb_layers_dense=dense_nb_layers,
                  dropout=dropout,
                  activation_function=act_function).to(device)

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
    
def _eval(model, test_dataloader):

    total_loss = 0.0
    model.eval() # Disable dropouts

    with torch.no_grad():
        for i, data in enumerate(test_dataloader):
            x, y = data
            x = x.to(device)
            y = y.to(device)
            pred = model(x)
            y_cpu = y.cpu().detach().numpy()
            pred_cpu = pred.cpu().detach().numpy()

            score = np.mean(np.abs(y_cpu - pred_cpu))
    
            total_loss += score
          
    total_loss /= len(test_dataloader.dataset)
    return total_loss
    
def test_model(model, test_dataloader, scaller_y):
    true_values = []
    predictions = []

    model.eval() # Disable dropouts
    with torch.no_grad():
        for i, data in enumerate(test_dataloader):
            x, y = data
            x = x.to(device)
            y = y.to(device)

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
    return mae, true_values, predictions

def train_cluster_long_sequence(cluster, parameters, cluster_to_do):

    optim_batch_size = parameters['batch_size']
    weight_decay = parameters['weight_decay']
    seq_length = parameters['seq_length']
    scaller_to_use = parameters['scaller']
    model_version = parameters['version']

    # train_loader, val_loader, test_loader, input_size, output_size, scaller_y, scaller_x = generate_torch_dataset_sum_long_sequence(cluster, optim_batch_size, cluster_to_do, seq_length)
    train_loader, val_loader, test_loader, input_size, output_size, scaller_y, scaller_x = generate_torch_dataset_long_sequence(cluster, optim_batch_size, seq_length, model_version, scaller_to_use, cluster_to_do)
    nb_epochs = 500 # change in fine tuning

    best_train_loss = 10000
    best_val_loss = 10000

    history_path = os.path.join(save_file_path, 'History')
    models_path = os.path.join(save_file_path, 'Models')
    figures_path = os.path.join(save_file_path, 'Figures')
    tests_path = os.path.join(save_file_path, 'Test_perf')

    perf_file = os.path.join(history_path, f'history_{cluster_to_do}_seq_{seq_length}_{model_version}_{scaller_to_use}_gru_nodrop_corrected.txt') # _gru_nodrop.txt
    model_path = os.path.join(models_path, f'model_cluster_{cluster_to_do}_seq_{seq_length}_{model_version}_{scaller_to_use}_gru_nodrop_corrected.pt')
    fig_name = os.path.join(figures_path, f'figure_{cluster_to_do}_seq_{seq_length}_{model_version}_{scaller_to_use}_gru_nodrop_corrected.pdf')
    # test_results_path = os.path.join(tests_path, f'test_perf_{cluster_to_do}_{seq_length}_{model_version}_{scaller_to_use}_gru_nodrop.txt')
    test_results_path = os.path.join(tests_path, f'test_perf_{cluster_to_do}_{seq_length}_{model_version}_{scaller_to_use}_gru_nodrop_correctd.txt')
    concat_results_path = os.path.join(save_file_path, f'cluster_{cluster_to_do}_concat_results_gru.txt')

    if not os.path.isdir(history_path):
        os.makedirs(history_path)
    if not os.path.isdir(models_path):
        os.makedirs(models_path)
    if not os.path.isdir(figures_path):
        os.makedirs(figures_path)
    if not os.path.isdir(tests_path):
        os.makedirs(tests_path)

    is_fine_tuning = False # deactivate that if necessary

    if not os.path.isfile(test_results_path) or is_fine_tuning:

        if scaller_to_use == "min_max":
            # criterion = nn.SmoothL1Loss(reduction='sum', beta=0.2)
            criterion = nn.SmoothL1Loss(reduction='sum', beta=0.6)
        elif scaller_to_use == "z_score":
            # criterion = nn.SmoothL1Loss(reduction='sum', beta=0.8)
            criterion = nn.SmoothL1Loss(reduction='sum', beta=1.0)
        elif scaller_to_use == "robust":
            # criterion = nn.SmoothL1Loss(reduction='sum', beta=0.5)
            criterion = nn.SmoothL1Loss(reduction='sum', beta=0.8)
        else:
            criterion = nn.L1Loss(reduction='sum')

        if is_fine_tuning:
            criterion = nn.MSELoss(reduction='sum')

            
        for id_train in range(1): # Here performing well, increase this
            print(f"Training {id_train}-th")
            if os.path.isfile(model_path):
                print(f'Model {model_path} reloaded!')
                model = torch.load(model_path, weights_only=False, map_location=device)
                model = model.to(device) # safe
                is_loaded = True
            else:
                print(f'Model {model_path} created!')
                model = create_model(parameters, input_size, output_size)
                initialize_linear_weigths_using_he(model)
                is_loaded = False
            
            print(f'Model = ', model)
            if is_loaded:
                optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, betas=(0.9, 0.999), weight_decay=weight_decay)
                scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=200, gamma=0.1)
            else:
                optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, betas=(0.9, 0.999), weight_decay=weight_decay)
                scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=200, gamma=0.1) # before 400

            best_model_wts = copy.deepcopy(model.state_dict())
            
            for ne in range(nb_epochs):
                avg_train_loss = train_one_epoch(model, optimizer, criterion, train_loader)
                learning_rate = optimizer.param_groups[0]["lr"]
               
                if ne % 20 == 0.0:
                    for name, param in model.named_parameters():
                        if param.grad is not None:
                            grad_norm = param.grad.data.norm(2).item()
                            print(f"{name}: grad norm = {grad_norm:.6f}")

                if ne % 40 == 0.0:
                    avg_val_loss = _eval(model, val_loader)
                    print(f'Epoch {ne}, lr {learning_rate}, train loss {avg_train_loss:.6f}, val loss {avg_val_loss}')
                    
                    if avg_val_loss < best_val_loss:
                        best_val_loss = avg_val_loss
                        best_train_loss = avg_train_loss
                        best_model_wts = copy.deepcopy(model.state_dict())

                        torch.save(model, model_path)
                        with open(perf_file, 'a') as f:
                            f.write(f'\nEpoch {ne}, lr {learning_rate}, train loss {best_train_loss:.6f}, val loss {best_val_loss}')
                        f.close()
                        
                scheduler.step() # udpate lr

            # Testing
            model.load_state_dict(best_model_wts)
            mae_test, true_values, predictions = test_model(model, test_loader, scaller_y)

            fig, ax = plt.subplots(figsize=(8,6))
            ax.plot(true_values, label='True Values', color='blue')
            ax.plot(predictions, label='Predictions', color='red', linestyle='dashed')
            ax.legend()
            ax.set_xlabel('Time Step')
            ax.set_ylabel('Value')
            fig.savefig(fig_name, format='pdf')

            with open(test_results_path, 'a') as f:
                f.write(f'Scaller={scaller_to_use}, {mae_test}°C\n')
            f.close()

            with open(concat_results_path, 'a') as f:
                f.write(f'{scaller_name}, {seq_length}, {model_version}, {mae_test}\n')
            f.close()

if __name__ == '__main__':

    key_cluster = str(sys.argv[1])
    version_model = str(sys.argv[2])
    scaller_name = str(sys.argv[3])
    seq_length = int(sys.argv[4])

    try:
        print(f'Training cluster {key_cluster}')
        # cluster = selected_clusters[key_cluster]['nodes_labels']

        for seq in [seq_length]: # CHANGE HERE TO 120 AND 180 

            if key_cluster == 'K1':
                params = {
                    'dropout': 0.0,
                    'gru_units': 40,
                    'dense_units': 80,
                    'batch_size': 64, # if it is too low it does not converge fast
                    'gru_layers': 2,
                    'dense_layers': 3,
                    'act_funct': 'relu',
                    'loss': 'mse',
                    'cliped_output': False,
                    'weight_decay': 1e-6,
                    'seq_length': seq,
                }
                cluster = selected_cluster[key_cluster]['nodes_labels']

            elif key_cluster == 'K2':
                params = {
                    'dropout': 0.0,
                    'gru_units': 40,
                    'dense_units': 100,
                    'batch_size': 128, # if it is too low it does not converge fast (128 before)
                    'gru_layers': 2,
                    'dense_layers': 3, # si ca marche pas, pendre plus ici
                    'act_funct': 'relu',
                    'loss': 'mse',
                    'cliped_output': False,
                    'weight_decay': 1e-6,
                    'seq_length': seq,

                }
                cluster = selected_cluster[key_cluster]['nodes_labels']

            elif key_cluster == 'K3':
                params = {
                    'dropout': 0.0,
                    'gru_units': 40,
                    'dense_units': 100,
                    'batch_size': 64, 
                    'gru_layers': 1,
                    'dense_layers': 2,
                    'act_funct': 'relu',
                    'loss': 'mse',
                    'cliped_output': False,
                    'weight_decay': 1e-6,
                    'seq_length': seq,
                }
                cluster = selected_cluster[key_cluster]['nodes_labels']
            else:
                params = {
                    'dropout': 0.0,
                    'gru_units': 40,
                    'dense_units': 100,
                    'batch_size': 64,
                    'gru_layers': 2,
                    'dense_layers': 3,
                    'act_funct': 'relu',
                    'loss': 'mse',
                    'cliped_output': False,
                    'weight_decay': 1e-6,
                    'seq_length': seq
                }

                cluster = list(range(1, 1111))
                cluster.remove(727)
                cluster.remove(323)
                cluster.remove(400)
        
            
            params["scaller"] = scaller_name
            params["version"] = version_model

            train_cluster_long_sequence(cluster, params, key_cluster)
    
    except Exception as ex:
        print(f'Training model winter for cluster {key_cluster} resulted in error: {ex}')
        print(traceback.format_exc())
