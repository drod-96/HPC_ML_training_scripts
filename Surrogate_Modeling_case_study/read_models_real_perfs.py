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

            cluster_perfs_dict_different_archis = {
                'cluster_key': cluster_key,
                'cluster_set': set_id,
                'network': 1, # CHANGE THIS TWO VALUES
            }
            
            if cluster_key in ['a_prime', 'a_prime_2']:
                cluster_key = 'a'

            # model_rnn_v1_path = os.path.join(cluster_folder_path, f'new_model_{cluster_key}_vector_demands.h5')
            # model_rnn_v2_path = os.path.join(cluster_folder_path, f'new_model_2layer_dense_{cluster_key}_vector_demands.h5')
            # model_rnn_v3_path = os.path.join(cluster_folder_path, f'model_v3_{cluster_key}_vector_demands.h5')
            # model_rnn_v4_path = os.path.join(cluster_folder_path, f'model_v4_{cluster_key}_vector_demands.h5')
            # model_rnn_v5_path = os.path.join(cluster_folder_path, f'model_v5_{cluster_key}_vector_demands.h5')

            reals_values_test = scaller_y.inverse_transform(test_y)
            version = 0
            for version in [1,5,6, # v1 (base, l1, BN) 2xGRU(20)+Dense(60)
                            8,10,9, # v2 (base, l1, BN) 2xGRU(20)+2xDense(40)
                            7,12,13]: # v3 (base, l1, BN) 3xGRU(30)+Dense(40)
                
                if version == 1:
                    model_rnn_path = os.path.join(cluster_folder_path, f'new_model_{cluster_key}_vector_demands.h5')
                else:
                    model_rnn_path = os.path.join(cluster_folder_path, f'model_v{version}_{cluster_key}_vector_demands.h5')
                    
                if not os.path.exists(model_rnn_path):
                    print(f'Path for model {model_rnn_path} not found! Model Passed!')
                    continue
                
                model_rnn = load_model(model_rnn_path)
                model_rnn.compile(optimizer=Adam(learning_rate=0.001), loss='mae')
                loss_value_rnn = model_rnn.evaluate(train_x, train_y, verbose=0)
                predicted_values_test = scaller_y.inverse_transform(model_rnn.predict(test_x, verbose=0))
                mae_test = np.mean(np.abs(predicted_values_test - reals_values_test))
                
                cluster_perfs_dict_different_archis[f'rnn_v{version}_mae'] = mae_test
                cluster_perfs_dict_different_archis[f'rnn_v{version}_loss'] = loss_value_rnn

            # version = 0 # Pas grave faudra juste s'en souvenir post traitement
            for version in [7,8,9, # v1 (base, l1, BN) Conv1D(10x4)+Conv1D(20x3)+Conv1D(30x2)+Dense(40)
                            10,11,12]: # v2 (base, l1, BN) Conv1D(10x3)+Conv1D(20x2)+Dense(40)
                
                model_cnn_path = os.path.join(cluster_folder_path, f'new_cnn_model_v{version}_{cluster_key}_vector_demands.h5')
                if not os.path.exists(model_cnn_path):
                    print(f'Path for model {model_cnn_path} not found! Model Passed!')
                    continue
                
                model_cnn = load_model(model_cnn_path)
                model_cnn.compile(optimizer=Adam(learning_rate=0.001), loss='mae')
                loss_value_cnn = model_cnn.evaluate(train_x, train_y, verbose=0)
                predicted_values_test = scaller_y.inverse_transform(model_cnn.predict(test_x, verbose=0))
                mae_test = np.mean(np.abs(predicted_values_test - reals_values_test))
                         
                cluster_perfs_dict_different_archis[f'cnn_v{version}_mae'] = mae_test
                cluster_perfs_dict_different_archis[f'cnn_v{version}_loss'] = loss_value_cnn
            

            print(f'Saving cluster {cluster_key} in cluster folder')
            np.save(os.path.join(cluster_folder_path, 'performances_results_complete.npy'), cluster_perfs_dict_different_archis)

            # Save model best MAE on test sets for later use
            with open(f'performances_set_{set_id}_new_suite_cnn.csv', 'a+', newline='') as file_csv:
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
