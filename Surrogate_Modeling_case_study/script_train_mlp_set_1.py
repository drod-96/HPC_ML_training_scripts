from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import LearningRateScheduler, EarlyStopping
from tensorflow.keras.models import save_model, Sequential
from tensorflow.keras.layers import GRU, Dense, BatchNormalization, Conv1D, AvgPool1D, Flatten
from keras.regularizers import L1

import numpy as np
import pandas as pd
import os
import csv

def step_scheduler(epoch, lr):
    if epoch != 0 and epoch%20==0 and epoch<=60:
        lr = lr*0.1
    return lr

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

def train_cluster(cluster_dir, data_file_name):
    try:
        splited_paths = os.path.split(cluster_dir)
        splited_dir = splited_paths[-1].split('_')
        cluster_key = splited_dir[1]
        data_file_path = os.path.join(cluster_dir, data_file_name)
        if os.path.exists(data_file_path):  
            input_data_file = np.load(data_file_path)
            train_x = input_data_file['x_train']
            test_x = input_data_file['x_test']
            train_y = input_data_file['y_train']
            test_y = input_data_file['y_test']
            print('Data read !')

            flat_x_train = flatten_input_data(train_x)
            flat_x_test = flatten_input_data(test_x)
            train_x_nostep, train_y_nostep = take_one_time_data(train_x, train_y)
            test_x_nostep, test_y_nostep = take_one_time_data(test_x, test_y)

            for version_mlp in [1, 2]:
                if version_mlp == 1:
                    train_x_to_use = train_x_nostep
                    train_y_to_use = train_y_nostep
                    test_x_to_use = test_x_nostep
                    test_y_to_use = test_y_nostep
                else:
                    train_x_to_use = flat_x_train
                    train_y_to_use = train_y
                    test_x_to_use = flat_x_test
                    test_y_to_use = test_y

                result = 100
                best_result = 100
                best_model = None
                b_size = 100
                n_epochs = 100
                regulazer_rate = 0.0001

                # Training [one time (v1) or flatened (v2) MLP] (no reg)
                model = Sequential([
                            Dense(units=60, input_shape=(train_x_to_use.shape[1],), activation='relu'),
                            Dense(units=60, activation='relu'),
                            Dense(units=40, activation='relu'),
                            Dense(units=train_y_to_use.shape[1], activation='relu', name='output_dense')
                        ]) # 6,xxx

                model.compile(optimizer=Adam(learning_rate=0.001), loss='mae', metrics=['mae'])
                early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
                scheduler_cl = LearningRateScheduler(schedule=step_scheduler)
                history = model.fit(train_x_to_use, train_y_to_use, epochs=n_epochs, batch_size=b_size, validation_split=0.2, verbose=2, callbacks=[early_stopping, scheduler_cl])
                result = model.evaluate(test_x_to_use, test_y_to_use)
                
                print('Best result:',result)
                best_result = result
                best_model = model
                
                name = os.path.join(cluster_dir, f'model_mlp_v{version_mlp}_{cluster_key}_vector_demands.h5')
                save_model(filepath=name, model=best_model, save_traces=False)

                # Save model best MAE on test sets for later use
                with open(f'model_mlp_v{version_mlp}.csv', 'a+', newline='') as file_csv:
                    writer = csv.writer(file_csv)
                    writer.writerow([cluster_key, best_result])


                result = 100
                best_result = 100
                best_model = None
                # Trainin [one time (v1) or flatened (v2) MLP] (with reg)
                model = Sequential([
                            Dense(units=60, input_shape=(train_x_to_use.shape[1],), activation='relu', kernel_regularizer=L1(regulazer_rate), bias_regularizer=L1(regulazer_rate)),
                            Dense(units=60, activation='relu', kernel_regularizer=L1(regulazer_rate), bias_regularizer=L1(regulazer_rate)),
                            Dense(units=40, activation='relu', kernel_regularizer=L1(regulazer_rate), bias_regularizer=L1(regulazer_rate)),
                            Dense(units=train_y_to_use.shape[1], activation='relu', name='output_dense')
                        ]) # 6,xxx

                model.compile(optimizer=Adam(learning_rate=0.001), loss='mae', metrics=['mae'])
                early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
                scheduler_cl = LearningRateScheduler(schedule=step_scheduler)
                history = model.fit(train_x_to_use, train_y_to_use, epochs=n_epochs, batch_size=b_size, validation_split=0.2, verbose=2, callbacks=[early_stopping, scheduler_cl])
                result = model.evaluate(test_x_to_use, test_y_to_use)

                best_result = result
                best_model = model
                
                name = os.path.join(cluster_dir, f'model_mlp_v{version_mlp}_reg_{cluster_key}_vector_demands.h5')
                save_model(filepath=name, model=best_model, save_traces=False)

                # Save model best MAE on test sets for later use
                with open(f'model_mlp_v{version_mlp}_reg.csv', 'a+', newline='') as file_csv:
                    writer = csv.writer(file_csv)
                    writer.writerow([cluster_key, best_result])
                
        else:
            print(f'File {data_file_path} not found')
    
    except Exception as ex:
        print(f'Cluster {cluster_dir} not trained! With exception {ex}')


if __name__ == '__main__':
    for subdir, dirs, files in os.walk('cluster_set_1_files'):
        if subdir != 'cluster_set_1_files': 
            # let's not train already trained
            # -------------------------------------
            # CHANGE HERE AT NEEDS
            # if len(files) != 4:
            data_file = ''
            already_trained = False
            for file_i in files:
                if file_i.split('.')[-1] == 'npz':
                    data_file = file_i
                if file_i.startswith(f'model_mlp_v'):
                    already_trained = True
            
            if not already_trained:
                train_cluster(subdir, data_file)
