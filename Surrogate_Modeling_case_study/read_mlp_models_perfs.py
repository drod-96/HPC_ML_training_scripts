from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import LearningRateScheduler, EarlyStopping
from tensorflow.keras.models import save_model, Sequential
from tensorflow.keras.layers import GRU, Dense, BatchNormalization
from keras.regularizers import L1
from keras.models import load_model

import numpy as np
import pandas as pd
import os
import csv

import joblib

def take_one_time_data(train_x, train_y):
    train_x_ = []
    train_y_ = []
    for i_data in range(train_x.shape[0]):
        train_x_.append(train_x[i_data,-1,:])
        train_y_.append(train_y[i_data,:])
    return np.array(train_x_), np.array(train_y_)

def flatten_input_data(train_x):
    flat_x_train = train_x.reshape(-1, train_x.shape[1]*train_x.shape[2])
    return flat_x_train

def read_assess_models_performances(cluster_folder_path: str, cluster_key: str, scallery_path_name: str, set_id: int) -> None:
    try:

        data_file_path_name = os.path.join(cluster_folder_path, f'cluster_{cluster_key}_data.npz')
        

        if os.path.exists(data_file_path_name) and os.path.exists(scallery_path_name):  
            input_data_file = np.load(data_file_path_name)

            train_x = input_data_file['x_train']
            test_x = input_data_file['x_test']
            train_y = input_data_file['y_train']
            test_y = input_data_file['y_test']
            print('Data read !')

            scaller_y = joblib.load(scallery_path_name)
            print('Scaller loaded !')
            
            reals_values_test = scaller_y.inverse_transform(test_y)

            flat_x_train = flatten_input_data(train_x)
            flat_x_test = flatten_input_data(test_x)
            train_x_nostep, train_y_nostep = take_one_time_data(train_x, train_y)
            test_x_nostep, test_y_nostep = take_one_time_data(test_x, reals_values_test)

            cluster_perfs_dict_different_archis = {
                'cluster_key': cluster_key,
                'cluster_set': set_id,
                'network': 1, # CHANGE THIS TWO VALUES
            }
            
            if cluster_key in ['a_prime', 'a_prime_2']:
                cluster_key = 'a'

            # reals_values_test = scaller_y.inverse_transform(test_y)
            # reals_values_test_nostep, reals_values_test_
            for version_mlp in [1, 2]:
                if version_mlp == 1:
                    train_x_to_use = train_x_nostep
                    train_y_to_use = train_y_nostep
                    test_x_to_use = test_x_nostep
                    test_y_to_use = test_y_nostep # test here is real values as already scalled back
                else:
                    train_x_to_use = flat_x_train
                    train_y_to_use = train_y
                    test_x_to_use = flat_x_test
                    test_y_to_use = reals_values_test

                
                model_mlp_path = os.path.join(cluster_folder_path, f'model_mlp_v{version_mlp}_{cluster_key}_vector_demands.h5')
                    
                if not os.path.exists(model_mlp_path):
                    print(f'Path for model {model_mlp_path} not found! Model Passed!')
                    continue
                
                model_mlp = load_model(model_mlp_path)
                model_mlp.compile(optimizer=Adam(learning_rate=0.001), loss='mae')
                loss_value = model_mlp.evaluate(train_x_to_use, train_y_to_use, verbose=0)
                predicted_values_test = scaller_y.inverse_transform(model_mlp.predict(test_x_to_use, verbose=0))
                mae_test = np.mean(np.abs(predicted_values_test - test_y_to_use))
                
                cluster_perfs_dict_different_archis[f'mlp_v{version_mlp}_mae'] = mae_test
                cluster_perfs_dict_different_archis[f'mlp_v{version_mlp}_loss'] = loss_value


                model_mlp_path = os.path.join(cluster_folder_path, f'model_mlp_v{version_mlp}_reg_{cluster_key}_vector_demands.h5')
                    
                if not os.path.exists(model_mlp_path):
                    print(f'Path for model {model_mlp_path} not found! Model Passed!')
                    continue
                
                model_mlp = load_model(model_mlp_path)
                model_mlp.compile(optimizer=Adam(learning_rate=0.001), loss='mae')
                loss_value = model_mlp.evaluate(train_x_to_use, train_y_nostep, verbose=0)
                predicted_values_test = scaller_y.inverse_transform(model_mlp.predict(test_x_to_use, verbose=0))
                mae_test = np.mean(np.abs(predicted_values_test - test_y_to_use))
                
                cluster_perfs_dict_different_archis[f'mlp_v{version_mlp}_reg_mae'] = mae_test
                cluster_perfs_dict_different_archis[f'mlp_v{version_mlp}_reg_loss'] = loss_value

            print(f'Saving cluster {cluster_key} in cluster folder')
            np.save(os.path.join(cluster_folder_path, 'performances_results_mlp.npy'), cluster_perfs_dict_different_archis)

            # Save model best MAE on test sets for later use
            with open(f'performances_set_{set_id}_mlp.csv', 'a+', newline='') as file_csv:
                writer = csv.writer(file_csv)
                writer.writerow([cluster_key, cluster_perfs_dict_different_archis])
                
        else:
            print(f'File {data_file_path_name} or {scallery_path_name} not found')
    
    except Exception as ex:
        print(f'Cluster {cluster_folder_path} posed problem during loading! Exception {ex}')

def treat_clusters_of_set(set_id: int):
    for folders in os.walk(f'cluster_set_{set_id}_files'):
        folder_path = folders[0]
        if folder_path != f'cluster_set_{set_id}_files':
            splits = folder_path.split('/')[-1].split('_')
            if len(splits) == 3:
                key = splits[1]
            else:
                key = '_'.join(splits[1:-1])

            scallery_path = os.path.join(f'scaller_y_clusters_set_{set_id}', f'cluster_{key}_scaller_y.joblib')

            read_assess_models_performances(folder_path, key, scallery_path, set_id)


if __name__ == '__main__':
    treat_clusters_of_set(1)
    treat_clusters_of_set(2)
