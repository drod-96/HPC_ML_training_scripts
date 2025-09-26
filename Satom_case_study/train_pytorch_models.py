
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

from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler
from sklearn.model_selection import train_test_split

torch.manual_seed(0)
np.random.seed(112)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device found = {device}')

# torch.backends.cudnn.enabled = False
torch.backends.cudnn.benchmark = True

from src.dhnv3 import DistrictHeatingNetworkIDIAP
from src.helpers import create_time_sequential_dataset

# import torch 
# import torch.nn as nn 
import simplejson as json

with open(os.path.join('selected_clusters.json'), 'r') as file:
    selected_clusters = json.load(file)
    
# mat_file_path = 'data_optim/thermal_data_gen_var_ts.mat'
# mat_file_path_train = os.path.join('data_winter', 'thermal_data_training_winter.mat')
winter_folder = 'data_winter_measurements'
mat_file_path_train = os.path.join(winter_folder, 'thermal_data_training_winter_measurements.mat')
mat_file_path_test = os.path.join(winter_folder, 'evaluation_thermal_original.mat')
topology_file_path = 'topology_satom_loop.xlsx'

# import torch

from clusterGRUNN import ClusterGRUNN


VERSION_MODEL = "v1" # v6 similar to v5 but different arch for K2, v5 Ts mw separated, V4 Hin opt new, v2 opt new, v1 (sans v) opt before 

def _get_data_normalized(df_inputs:pd.DataFrame, df_outputs:pd.DataFrame, scaller):
    inputs = df_inputs.copy()
    outputs = df_outputs.copy()
    X = np.asarray(inputs)
    Y = np.asarray(outputs)
    
    if scaller == "robust":
        scaller_x = RobustScaler().fit(X)
        scaller_y = RobustScaler().fit(Y)
    elif scaller == "z_score":
        scaller_x = StandardScaler().fit(X)
        scaller_y = StandardScaler().fit(Y)
    else:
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

def generate_torch_dataset_long_sequence(cluster, batch_size, cluster_key, seq_length):
    dhn_satom_loop_version = DistrictHeatingNetworkIDIAP(topology_file_path, mat_file_path_train, last_limit_simulation=60)
    dhn_satom_loop_version_test = DistrictHeatingNetworkIDIAP(topology_file_path, mat_file_path_test, last_limit_simulation=60)

    if VERSION_MODEL in ["v1", "v2"]:
        df_inputs, df_outputs = dhn_satom_loop_version.generate_sequential_input_data_idiap_v3(cluster)
        df_inputs_test, df_outputs_test = dhn_satom_loop_version_test.generate_sequential_input_data_idiap_v3(cluster)
    elif VERSION_MODEL == "v4":
        df_inputs, df_outputs = dhn_satom_loop_version.generate_sequential_input_data_idiap_v4(cluster)
        df_inputs_test, df_outputs_test = dhn_satom_loop_version_test.generate_sequential_input_data_idiap_v4(cluster)
    elif VERSION_MODEL in ["v5", "v6"]:
        df_inputs, df_outputs = dhn_satom_loop_version.generate_sequential_input_data_idiap_v5(cluster)
        df_inputs_test, df_outputs_test = dhn_satom_loop_version_test.generate_sequential_input_data_idiap_v4(cluster)
    else:
        raise Exception(f"version {VERSION_MODEL} is not known. I do not know which data I should use for this version!")

    inputs = df_inputs.iloc[:].copy()
    outputs = df_outputs.iloc[:].copy()
    
    show_columns = True
    if show_columns:
        print(inputs.columns)
        print(outputs.columns)

    X_normalized, Y_normalized, scaller_y, scaller_x = _get_data_normalized(inputs, outputs, scaller="z_score")

    X_train, Y_train = X_normalized, Y_normalized
    X_test, Y_test = scaller_x.transform(np.asarray(df_inputs_test)), scaller_y.transform(np.asarray(df_outputs_test))

    x_train, y_train = create_time_sequential_dataset(X_train, Y_train, seq_length) 
    x_test, y_test = create_time_sequential_dataset(X_test, Y_test, seq_length) 

    input_size = X_normalized.shape[1]
    output_size = Y_normalized.shape[1]
    
    save_scallers = True
    if save_scallers:
        scallers_folders = os.path.join(winter_folder, "scallers")
        if not os.path.isdir(scallers_folders):
            os.makedirs(scallers_folders)
        filename = os.path.join(scallers_folders, f'scaller_x_{cluster_key}_winter_{VERSION_MODEL}.gz')
        joblib.dump(scaller_x, filename)

        filename = os.path.join(scallers_folders, f'scaller_y_{cluster_key}_winter_{VERSION_MODEL}.gz')
        joblib.dump(scaller_y, filename)

    x_train_sampled, x_val, y_train_sampled, y_val = train_test_split(x_train, y_train, test_size=0.2, random_state=111, shuffle=True)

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
    

def test_model(model, test_dataloader, scaller_y, key, lagged):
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
    
    fig, ax = plt.subplots(figsize=(8,6))
    ax.plot(true_values, label='True Values', color='blue')
    ax.plot(predictions, label='Predictions', color='red', linestyle='dashed')
    ax.legend()
    ax.set_xlabel('Time Step')
    ax.set_ylabel('Value')
    if lagged:
        fig.savefig(os.path.join(winter_folder, f'cluster_{key}_predictions_lagged_opt_{VERSION_MODEL}.pdf'), format='pdf')
    else:
        fig.savefig(os.path.join(winter_folder, f'cluster_{key}_predictions_opt_{VERSION_MODEL}.pdf'), format='pdf')
    # plt.show()
    
    return mae

def test_model_long_seq(model, test_dataloader, scaller_y, fig_name):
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
    
    fig, ax = plt.subplots(figsize=(8,6))
    ax.plot(true_values, label='True Values', color='blue')
    ax.plot(predictions, label='Predictions', color='red', linestyle='dashed')
    ax.legend()
    ax.set_xlabel('Time Step')
    ax.set_ylabel('Value')
    # fig.savefig(os.path.join('data_winter', f'cluster_{key}_predictions_long_seq_sum_demands.pdf'), format='pdf')
    # fig.savefig(os.path.join(winter_folder, f'cluster_{key}_predictions_long_seq.pdf'), format='pdf')
    fig.savefig(fig_name, format='pdf')
    
    return mae

def train_cluster(cluster, save_model_name, parameters, cluster_to_do, lagged):

    optim_batch_size = parameters['batch_size']
    weight_decay = parameters['weight_decay']
    
    nb_epochs = 2000
    if lagged:
        train_loader, val_loader, test_loader, input_size, output_size, scaller_y, scaller_x = generate_torch_dataset_lagged(cluster, optim_batch_size, cluster_to_do)
    else:
        train_loader, val_loader, test_loader, input_size, output_size, scaller_y, scaller_x = generate_torch_dataset(cluster, optim_batch_size, cluster_to_do)

    best_train_loss = 10000
    best_val_loss = 10000

    if lagged:
        perf_file = os.path.join(winter_folder, f'model_cluster_{cluster_to_do}_history_lagged_opt_{VERSION_MODEL}.txt')
    else:
        perf_file = os.path.join(winter_folder, f'model_cluster_{cluster_to_do}_history_opt_{VERSION_MODEL}.txt')
        
    iterations_per_epoch = len(train_loader) // optim_batch_size  # 625 iterations per epoch for bs of 125
    step_size_up = 10 * iterations_per_epoch  # Increase over 10 epochs
    
    patience = 400
        
    for id_train in range(3):
        print(f"Training {id_train}-th")
        if os.path.isfile(save_model_name):
            print(f'Model {save_model_name} reloaded!')
            model = torch.load(save_model_name, weights_only=False, map_location=device)
            model = model.to(device) # safe
        else:
            print(f'Model {save_model_name} created!')
            model = create_model(parameters, input_size, output_size)
            initialize_linear_weigths_using_he(model)
            
        best_model_wts = copy.deepcopy(model.state_dict())
        best_val_loss = _eval(model, val_loader, scaller_y, unnormalized=False)

        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, betas=(0.9, 0.999), weight_decay=weight_decay)
        # optimizer = torch.optim.SGD(model.parameters(),  lr=0.001, weight_decay=1e-8, momentum=0.9) # CHANGER CA EN 0.01 AU DEBUT
        criterion = nn.MSELoss(reduction='sum') if params['loss'] == 'mse' else nn.L1Loss(reduction='sum') # maybe use MAE in fine-tuning
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=400, gamma=0.1)
        
        epochs_without_improvement = 0
        
        for ne in range(nb_epochs):
            avg_train_loss = train_one_epoch(model, optimizer, criterion, train_loader)
            learning_rate = optimizer.param_groups[0]["lr"]

            # for name, param in model.named_parameters():
            #     if param.grad is not None:
            #         print(f"{name}: {param.grad.norm().item()}") # Also to know if we need to clip gradient

            if ne % 10 == 0.0:
                print(f'Epoch {ne}, lr {learning_rate}, train loss {avg_train_loss:.6f}')
                for name, param in model.named_parameters():
                    if param.grad is not None:
                        print(f"{name}: {param.grad.norm().item()}") # Also to know if we need to clip gradient
            
            if ne % 50 == 0.0:
                avg_val_loss = _eval(model, val_loader, scaller_y, unnormalized=False)
                print(f'Epoch {ne}, lr {learning_rate}, train loss {avg_train_loss:.6f}, val loss {avg_val_loss}')
                
                if avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss
                    best_train_loss = avg_train_loss
                    best_model_wts = copy.deepcopy(model.state_dict())
                    epochs_without_improvement = 0

                    torch.save(model, save_model_name)
                    with open(perf_file, 'a') as f:
                        f.write(f'\nEpoch {ne}, lr {learning_rate}, train loss {best_train_loss:.6f}, val loss {best_val_loss}')
                    f.close()
                    
                else:
                    epochs_without_improvement += 1
                    
                if epochs_without_improvement >= patience:
                    break

            scheduler.step() # udpate lr
            
        model.load_state_dict(best_model_wts)

        # Evaluate on test loader
        performance_general = test_model(model, test_loader, scaller_y, cluster_to_do, lagged)
        if lagged:
            print(f'Performance on test set (lagged): {performance_general:.4f} °C')
            with open(os.path.join(winter_folder, f'perf_test_set_{cluster_to_do}_lagged_opt_{VERSION_MODEL}.txt'), 'a') as f:
                f.write(f'Performance on test set: {performance_general:.4f} °C')
            f.close()
        else:
            print(f'Performance on test set : {performance_general:.4f} °C')
            with open(os.path.join(winter_folder, f'perf_test_set_{cluster_to_do}_opt_{VERSION_MODEL}.txt'), 'a') as f:
                f.write(f'Performance on test set: {performance_general:.4f} °C')
            f.close()

def train_cluster_long_sequence(cluster, save_model_name, parameters, cluster_to_do):

    optim_batch_size = parameters['batch_size']
    weight_decay = parameters['weight_decay']
    seq_length = parameters['seq_length']

    # train_loader, val_loader, test_loader, input_size, output_size, scaller_y, scaller_x = generate_torch_dataset_sum_long_sequence(cluster, optim_batch_size, cluster_to_do, seq_length)
    train_loader, val_loader, test_loader, input_size, output_size, scaller_y, scaller_x = generate_torch_dataset_long_sequence(cluster, optim_batch_size, cluster_to_do, seq_length)
    nb_epochs = 2000

    best_train_loss = 10000
    best_val_loss = 10000

    # perf_file = os.path.join('data_winter', f'model_cluster_{cluster_to_do}_history_long_seq_sum_demands.txt')
    # perf_file = os.path.join(winter_folder, f'model_cluster_{cluster_to_do}_history_seq_{seq_length}.txt')
    perf_file = os.path.join(winter_folder, f'model_cluster_{cluster_to_do}_history_seq_{seq_length}_{VERSION_MODEL}.txt')
        
    iterations_per_epoch = len(train_loader) // optim_batch_size  # 625 iterations per epoch for bs of 125
    step_size_up = 10 * iterations_per_epoch  # Increase over 10 epochs
    
    patience = 200
        
    for id_train in range(2): # Here performing well, increase this
        print(f"Training {id_train}-th")
        if os.path.isfile(save_model_name):
            print(f'Model {save_model_name} reloaded!')
            model = torch.load(save_model_name, weights_only=False, map_location=device)
            model = model.to(device) # safe
            is_loaded = True
        else:
            print(f'Model {save_model_name} created!')
            model = create_model(parameters, input_size, output_size)
            initialize_linear_weigths_using_he(model)
            is_loaded = False
        
        print(f'Model = ', model)
        best_model_wts = copy.deepcopy(model.state_dict())
        best_val_loss = _eval(model, val_loader, scaller_y, unnormalized=False)

        if is_loaded:
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, betas=(0.9, 0.999), weight_decay=weight_decay)
            # optimizer = torch.optim.SGD(model.parameters(),  lr=0.001, weight_decay=1e-8, momentum=0.9) # CHANGER CA EN 0.01 AU DEBUT
            # criterion = nn.MSELoss(reduction='sum') if params['loss'] == 'mse' else nn.L1Loss(reduction='sum') # maybe use MAE in fine-tuning
            criterion = nn.SmoothL1Loss(reduction='sum', beta=0.8)
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1000, gamma=0.1)
        else:
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, betas=(0.9, 0.999), weight_decay=weight_decay)
            # optimizer = torch.optim.SGD(model.parameters(),  lr=0.001, weight_decay=1e-8, momentum=0.9) # CHANGER CA EN 0.01 AU DEBUT
            # criterion = nn.MSELoss(reduction='sum') if params['loss'] == 'mse' else nn.L1Loss(reduction='sum') # maybe use MAE in fine-tuning
            criterion = nn.SmoothL1Loss(reduction='sum', beta=0.8)
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=500, gamma=0.1) # before 400
        
        epochs_without_improvement = 0
        
        for ne in range(nb_epochs):
            avg_train_loss = train_one_epoch(model, optimizer, criterion, train_loader)
            learning_rate = optimizer.param_groups[0]["lr"]

            # for name, param in model.named_parameters():
            #     if param.grad is not None:
            #         print(f"{name}: {param.grad.norm().item()}") # Also to know if we need to clip gradient

            # if ne % 10 == 0.0:
            #     print(f'Epoch {ne}, lr {learning_rate}, train loss {avg_train_loss:.6f}')
            #     for name, param in model.named_parameters():
            #         if param.grad is not None:
            #             print(f"{name}: {param.grad.norm().item()}") # Also to know if we need to clip gradient
            
            if ne % 10 == 0.0:
                avg_val_loss = _eval(model, val_loader, scaller_y, unnormalized=False) # change this to test set if still not performing
                print(f'Epoch {ne}, lr {learning_rate}, train loss {avg_train_loss:.6f}, val loss {avg_val_loss}')
                
                if avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss
                    best_train_loss = avg_train_loss

                    best_model_wts = copy.deepcopy(model.state_dict())
                    epochs_without_improvement = 0

                    torch.save(model, save_model_name)
                    with open(perf_file, 'a') as f:
                        f.write(f'\nEpoch {ne}, lr {learning_rate}, train loss {best_train_loss:.6f}, val loss {best_val_loss}')
                    f.close()
                    
                else:
                    epochs_without_improvement += 1
                    
                if epochs_without_improvement >= patience:
                    break

            scheduler.step() # udpate lr
            
        model.load_state_dict(best_model_wts)

        # Evaluate on test loader
        # fig_name = os.path.join(winter_folder, f'cluster_{cluster_to_do}_seq_{seq_length}.pdf')
        fig_name = os.path.join(winter_folder, f'cluster_{cluster_to_do}_seq_{seq_length}_{VERSION_MODEL}.pdf')
        performance_general = test_model_long_seq(model, test_loader, scaller_y, fig_name)
        print(f'Performance on test set (long sequence): {performance_general:.4f} °C')
        # with open(os.path.join('data_winter', f'perf_test_set_{cluster_to_do}_long_seq_sum_demands.txt'), 'a') as f:
        with open(os.path.join(winter_folder, f'new_perf_test_set_{cluster_to_do}_{VERSION_MODEL}.txt'), 'a') as f:
            f.write(f'Performance on test set (seq {seq_length}): {performance_general:.4f} °C\n')
        f.close()

if __name__ == '__main__':

    key_cluster = str(sys.argv[1])
    cliped_output = False

    lagged_arg = int(sys.argv[2])
    # lagged_arg = int(sys.argv[2])
    
    try:
        print(f'Training cluster {key_cluster}')
        cluster = selected_clusters[key_cluster]

        only_scallers = False
        if only_scallers:
            for version_model in ["v1", "v2", "v3", "v4", "v5"]:
                print(f"Version {version_model}") 
                VERSION_MODEL = version_model
                for key in ["K1", "K2", "K3"]:
                    _,_,_,_,_,_,_ = generate_torch_dataset_long_sequence(selected_clusters[key]['nodes_labels'], 64, key, 60)

        else:
            for seq in [60, 120, 180]: # CHANGE HERE TO 120 AND 180 

                if key_cluster == 'K1':
                    # best K1
                    # {'dropout': 0.2, 'gru_units': 40, 'dense_units': 80, 'batch_size': 64, 'gru_layers': 1, 'dense_layers': 1, 'act_funct': 'relu', 'loss': 'mse', 'cliped_output': False, 'weight_decay': 1e-10}
                    params = {
                        'dropout': 0.2,
                        'gru_units': 40,
                        'dense_units': 80,
                        'batch_size': 32, # if it is too low it does not converge fast
                        'gru_layers': 2,
                        'dense_layers': 3,
                        'act_funct': 'relu',
                        'loss': 'mse',
                        'cliped_output': False,
                        'weight_decay': 1e-6,
                        'seq_length': seq,
                    }

                elif key_cluster == 'K2':
                    # best K2
                    # params = {
                    #     'dropout': 0.0,
                    #     'gru_units': 40,
                    #     'dense_units': 100,
                    #     'batch_size': 128, # if it is too low it does not converge fast (128 before)
                    #     'gru_layers': 2,
                    #     'dense_layers': 1, # si ca marche pas, pendre plus ici
                    #     'act_funct': 'relu',
                    #     'loss': 'mse',
                    #     'cliped_output': False,
                    #     'weight_decay': 1e-8,
                    #     'seq_length': seq,

                    # }

                    # v2 and v4 1
                    # params = {
                    #     'dropout': 0.0,
                    #     'gru_units': 20,
                    #     'dense_units': 100,
                    #     'batch_size': 32, # if it is too low it does not converge fast (128 before)
                    #     'gru_layers': 2,
                    #     'dense_layers': 3, # si ca marche pas, pendre plus ici
                    #     'act_funct': 'relu',
                    #     'loss': 'mse',
                    #     'cliped_output': False,
                    #     'weight_decay': 1e-6,
                    #     'seq_length': seq,

                    # }

                    # v6
                    params = {
                        'dropout': 0.2,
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

                elif key_cluster == 'K3':
                    # best K3
                    # Previous leads to better values
                    # {'dropout': 0.0, 'gru_units': 20, 'dense_units': 80, 'batch_size': 64, 'gru_layers': 2, 'dense_layers': 3, 'act_funct': 'relu', 'loss': 'mse', 'cliped_output': False, 'weight_decay': 1e-08}
                    # params = {
                    #     'dropout': 0.0,
                    #     'gru_units': 40,
                    #     'dense_units': 60,
                    #     'batch_size': 64, # if it is too low it does not converge fast
                    #     'gru_layers': 1,
                    #     'dense_layers': 3,
                    #     'act_funct': 'relu',
                    #     'loss': 'mse',
                    #     'cliped_output': False,
                    #     'weight_decay': 1e-8,
                    #     'seq_length': seq,
                    # }

                    # New opt found
                    # v2 and v4 1
                    params = {
                        'dropout': 0.2,
                        'gru_units': 40,
                        'dense_units': 100,
                        'batch_size': 64, # v4_1 has 64 here
                        'gru_layers': 1,
                        'dense_layers': 2, # v4_1 has 4 here here
                        'act_funct': 'relu',
                        'loss': 'mse',
                        'cliped_output': False,
                        'weight_decay': 1e-6,
                        'seq_length': seq,
                    }

                seq = params['seq_length']
                gru_h = params['gru_units']

                # train_cluster_long_sequence(cluster['nodes_labels'], os.path.join('data_winter', f"cluster_{key_cluster}_long_seq_sum_demands_{seq}.pt"), params, key_cluster)
                # train_cluster_long_sequence(cluster['nodes_labels'], os.path.join(winter_folder, f"cluster_{key_cluster}_seq_{seq}_opt.pt"), params, key_cluster)
                train_cluster_long_sequence(cluster['nodes_labels'], os.path.join(winter_folder, f"cluster_{key_cluster}_seq_{seq}_opt_{VERSION_MODEL}.pt"), params, key_cluster)

            # if lagged_arg == 1:
            #     train_cluster(cluster['nodes_labels'], os.path.join('data_winter', f"cluster_{key_cluster}_long_seq_sum_demands_{seq}.pt"), params, key_cluster, True)
            # else:
            #     train_cluster(cluster['nodes_labels'], os.path.join('data_winter', f"cluster_{key_cluster}_winter_rnn_opt.pt"), params, key_cluster, False)

    
    except Exception as ex:
        print(f'Training model winter for cluster {key_cluster} resulted in error: {ex}')
        print(traceback.format_exc())
            
    
    
    
    
    
    
    
    
    
