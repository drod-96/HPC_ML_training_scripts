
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
import simplejson as json

with open(os.path.join('selected_clusters.json'), 'r') as file:
    selected_clusters = json.load(file)
    
# mat_file_path = 'data_optim/thermal_data_gen_var_ts.mat'
# mat_file_path_train = os.path.join('data_winter', 'thermal_data_training_winter.mat')
winter_folder = 'data_winter_measurements_tss_heating_law'
mat_file_path_train = os.path.join(winter_folder, 'thermal_data_training.mat')
mat_file_path_test = os.path.join(winter_folder, 'thermal_data_testing.mat')
topology_file_path = 'topology_satom_loop.xlsx'
# save_file_path = os.path.join(winter_folder, 'MultiHeadAttentions')
save_file_path = os.path.join(winter_folder, 'MultiHeadAttentions_new')

# from clusterAttentionNN import ClusterAttentionNN
# from clusterAttentionNN import ClusterTransformerNN
from clusterAttentionNN import ClusterLightTransformerNN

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
    dhn_satom_loop_version_testing = DistrictHeatingNetworkIDIAP(topology_file_path, mat_file_path_test, last_limit_simulation=60)

    if version_model == "v1":
        df_inputs, df_outputs = dhn_satom_loop_version.generate_sequential_input_data_idiap_v3(cluster, use_sum_demands=False)
        df_inputs_test, df_outputs_test = dhn_satom_loop_version_testing.generate_sequential_input_data_idiap_v3(cluster, use_sum_demands=False)
    elif version_model == "v2":
        df_inputs, df_outputs = dhn_satom_loop_version.generate_sequential_input_data_idiap_v3(cluster, use_sum_demands=True)
        df_inputs_test, df_outputs_test = dhn_satom_loop_version_testing.generate_sequential_input_data_idiap_v3(cluster, use_sum_demands=True)
    elif version_model == "v3":
        df_inputs, df_outputs = dhn_satom_loop_version.generate_sequential_input_data_idiap_v4(cluster, use_sum_demands=False)
        df_inputs_test, df_outputs_test = dhn_satom_loop_version_testing.generate_sequential_input_data_idiap_v4(cluster, use_sum_demands=False)
    elif version_model == "v4":
        df_inputs, df_outputs = dhn_satom_loop_version.generate_sequential_input_data_idiap_v4(cluster, use_sum_demands=True)
        df_inputs_test, df_outputs_test = dhn_satom_loop_version_testing.generate_sequential_input_data_idiap_v4(cluster, use_sum_demands=True)
    elif version_model == "v5":
        df_inputs, df_outputs = dhn_satom_loop_version.generate_sequential_input_data_idiap_v5(cluster, use_sum_demands=False)
        df_inputs_test, df_outputs_test = dhn_satom_loop_version_testing.generate_sequential_input_data_idiap_v5(cluster, use_sum_demands=False)
    elif version_model == "v6":
        df_inputs, df_outputs = dhn_satom_loop_version.generate_sequential_input_data_idiap_v5(cluster, use_sum_demands=True)
        df_inputs_test, df_outputs_test = dhn_satom_loop_version_testing.generate_sequential_input_data_idiap_v5(cluster, use_sum_demands=True)
    else:
        raise Exception(f"version {version_model} is not known. I do not know which data I should use for this version!")

    print(f'Inputs columns are ({version_model}): {df_inputs.columns}')
    print(f'Outputs columns are ({version_model}): {df_outputs.columns}')

    df_inputs_concat = pd.concat([df_inputs, df_inputs_test])
    df_outputs_concat = pd.concat([df_outputs, df_outputs_test])

    scaller_y, scaller_x = _get_data_normalized(df_inputs_concat, df_outputs_concat, scaller_to_use)

    X_train_normalized, Y_train_normalized = scaller_x.transform(np.asarray(df_inputs)), scaller_y.transform(np.asarray(df_outputs))
    X_test_normalized, Y_test_normalized = scaller_x.transform(np.asarray(df_inputs_test)), scaller_y.transform(np.asarray(df_outputs_test))
    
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

    attention_embedding_dim = params['attention_embedding_dim']
    dense_size = params['dense_units']
    # batch_size = params['batch_size']
    dropout = params['dropout']
    nb_attention_layers = params['nb_attention_layers']
    dense_nb_layers = params['dense_layers']
    pooling = params["pooling"]

    model = ClusterLightTransformerNN(nb_heads_per_layer=2,
                 nb_attention_layers=nb_attention_layers,
                 input_seq_dim=input_features, 
                 attention_embedding_dim=attention_embedding_dim,
                 nb_hidden_layers=dense_nb_layers,
                 hidden_layer_dim=dense_size,
                 pooling_attention_embeddings=pooling, 
                 output_features=output_features).to(device)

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
            # assert x.dim() == 3, f"Expected input shape (batch, seq_len, input_features), got {x.shape}"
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
    pooling = parameters["pooling"]
    perf_file = os.path.join(history_path, f'history_{cluster_to_do}_seq_{seq_length}_{model_version}_{scaller_to_use}_att_{pooling}.txt')
    model_path = os.path.join(models_path, f'model_cluster_{cluster_to_do}_seq_{seq_length}_{model_version}_{scaller_to_use}_att_{pooling}.pt')
    fig_name = os.path.join(figures_path, f'figure_{cluster_to_do}_seq_{seq_length}_{model_version}_{scaller_to_use}_att_{pooling}.pdf')
    test_results_path = os.path.join(tests_path, f'test_perf_{cluster_to_do}_{seq_length}_{model_version}_{scaller_to_use}_att_{pooling}.txt')
    concat_results_path = os.path.join(save_file_path, f'cluster_{cluster_to_do}_concat_results_att.txt')

    if not os.path.isdir(history_path):
        os.makedirs(history_path)
    if not os.path.isdir(models_path):
        os.makedirs(models_path)
    if not os.path.isdir(figures_path):
        os.makedirs(figures_path)
    if not os.path.isdir(tests_path):
        os.makedirs(tests_path)

    if scaller_to_use == "min_max":
        criterion = nn.SmoothL1Loss(reduction='sum', beta=0.6)
    elif scaller_to_use == "z_score":
        criterion = nn.SmoothL1Loss(reduction='sum', beta=1)
    elif scaller_to_use == "robust":
        criterion = nn.SmoothL1Loss(reduction='sum', beta=0.8)
    else:
        criterion = nn.L1Loss(reduction='sum')
    
    patience = 5000
    
    if not os.path.isfile(test_results_path):
        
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
            best_model_wts = copy.deepcopy(model.state_dict())
            best_val_loss = _eval(model, val_loader)

            if is_loaded:
                optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, betas=(0.9, 0.999), weight_decay=weight_decay)
                scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=200, gamma=0.1)
            else:
                optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, betas=(0.9, 0.999), weight_decay=weight_decay)
                scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=200, gamma=0.1) # before 400
            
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
                
                if ne % 20 == 0.0:
                    avg_val_loss = _eval(model, val_loader)
                    print(f'Epoch {ne}, lr {learning_rate}, train loss {avg_train_loss:.6f}, val loss {avg_val_loss}')
                    
                    if avg_val_loss < best_val_loss:
                        best_val_loss = avg_val_loss
                        best_train_loss = avg_train_loss
                        best_model_wts = copy.deepcopy(model.state_dict())
                        epochs_without_improvement = 0

                        torch.save(model, model_path)
                        with open(perf_file, 'a') as f:
                            f.write(f'\nEpoch {ne}, lr {learning_rate}, train loss {best_train_loss:.6f}, val loss {best_val_loss}')
                        f.close()
                        
                    else:
                        epochs_without_improvement += 1
                        
                    if epochs_without_improvement >= patience:
                        break

                scheduler.step() # udpate lr
            
            fine_tuning = False
            if fine_tuning:
                model.load_state_dict(best_model_wts)

                avg_test_loss_before_fine_tuning = _eval(model, test_loader)
                avg_val_loss = _eval(model, val_loader)
                avg_test_val_loss_before_fine_tuning = 0.5 * (avg_test_loss_before_fine_tuning + avg_val_loss)

                # Fine tuning on test set
                optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, betas=(0.9, 0.999), weight_decay=weight_decay)
                for _ in range(5):
                    _ = train_one_epoch(model, optimizer, criterion, test_loader)
                    avg_test_loss = 0.5*(_eval(model, test_loader) + avg_val_loss)
                    if avg_test_loss <= avg_test_val_loss_before_fine_tuning:
                        torch.save(model, model_path)
                        best_model_wts = copy.deepcopy(model.state_dict())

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
                f.write(f'{scaller_name}, {seq_length}, {model_version}, {pooling}, {mae_test}\n')
            f.close()

if __name__ == '__main__':

    key_cluster = str(sys.argv[1])
    version_model = str(sys.argv[2])
    scaller_name = str(sys.argv[3])
    seq_length = int(sys.argv[4])

    pooling = "last" # mean before
    # attention_embedding_dim = params['attention_embedding_dim']
    # dense_size = params['dense_units']
    # # batch_size = params['batch_size']
    # dropout = params['dropout']
    # nb_attention_layers = params['nb_attention_layers']
    # dense_nb_layers = params['dense_layers']

    try:
        print(f'Training cluster {key_cluster} with att layer')
        cluster = selected_clusters[key_cluster]['nodes_labels']

        for seq in [seq_length]:

            if key_cluster == 'K1':
                params = {
                    'dropout': 0.0,
                    'attention_embedding_dim': 40,
                    'dense_units': 80,
                    'batch_size': 32, # if it is too low it does not converge fast
                    'nb_attention_layers': 2,
                    'dense_layers': 3,
                    'act_funct': 'relu',
                    'loss': 'mse',
                    'cliped_output': False,
                    'weight_decay': 1e-6,
                    'seq_length': seq,
                }

            elif key_cluster == 'K2':
                params = {
                    'dropout': 0.0,
                    'attention_embedding_dim': 40,
                    'dense_units': 100,
                    'batch_size': 128, # if it is too low it does not converge fast (128 before)
                    'nb_attention_layers': 2,
                    'dense_layers': 3, # si ca marche pas, pendre plus ici
                    'act_funct': 'relu',
                    'loss': 'mse',
                    'cliped_output': False,
                    'weight_decay': 1e-6,
                    'seq_length': seq,
                }

            else: # K3
                params = {
                    'dropout': 0.0,
                    'attention_embedding_dim': 40,
                    'dense_units': 100,
                    'batch_size': 64, # v4_1 has 64 here
                    'nb_attention_layers': 1,
                    'dense_layers': 2, # v4_1 has 4 here here
                    'act_funct': 'relu',
                    'loss': 'mse',
                    'cliped_output': False,
                    'weight_decay': 1e-6,
                    'seq_length': seq,
                }

            params["scaller"] = scaller_name
            params["version"] = version_model
            params["pooling"] = pooling
            train_cluster_long_sequence(cluster, params, key_cluster)
    
    except Exception as ex:
        print(f'Training model winter for cluster {key_cluster} resulted in error: {ex}')
        print(traceback.format_exc())
