from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import LearningRateScheduler, EarlyStopping
from tensorflow.keras.models import save_model, Sequential
from tensorflow.keras.layers import GRU, Dense, BatchNormalization
from keras.regularizers import L1

import numpy as np
import pandas as pd
import os
import csv

def step_scheduler(epoch, lr):
    if epoch != 0 and epoch%20==0 and epoch<=60:
        lr = lr*0.1
    return lr

def train_cluster(cluster_dir, data_file_name, version_rnn):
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
            
            result = 100
            best_result = 100
            best_model = None
            best_model_history = None
            n_h = 20
            b_size = 100
            n_dense = 60
            n_epochs = 100
            regulazer_rate = 0.0001

            # Training cluster key_cluster
            for i in range(2):
                # v1 normal (h=20, nbl = 2, dense=60, no regul, no batch norm)
                # v2 (v1 normal but nbl = 3)
                # v3 from hyp tuning (h=30, nbl=3, dense=40, regul(0.0001) and with batch norm)
                # v4 from hyp tuning (v2 but no batch norm)
                # v5 similar of v1 with l1 regulariers
                # v6 similar of v1 with BN
                # v7 (= similar to v3) but no regul no batch norm
                
                # Version 6
                if version_rnn == 6:
                    model = Sequential([
                        
                        # Archiecture version 2 and 1 (only 2 GRU)
                        # GRU(units=n_h, unroll=False, return_sequences=True, input_shape=(train_x.shape[1], train_x.shape[2]), kernel_initializer='he_normal', reset_after=True, name='gru1'),    
                        # GRU(units=n_h, unroll=False, return_sequences=True, kernel_initializer='he_normal', reset_after=True, name='gru2'),
                        # GRU(units=n_h, unroll=False, return_sequences=False, kernel_initializer='he_normal', reset_after=True, name='gru3'),
                        # Dense(n_dense, activation='relu', name='dense_h'),
                        
                        # GRU(units=n_h, unroll=False, return_sequences=True, input_shape=(train_x.shape[1], train_x.shape[2]), reset_after=True,
                        #    kernel_regularizer=L1(regulazer_rate), recurrent_regularizer=L1(regulazer_rate), bias_regularizer=L1(regulazer_rate), name='gru_1'), # New architecture
                        # BatchNormalization(),
                        # GRU(units=n_h, unroll=False, return_sequences=True, reset_after=True,
                        #    kernel_regularizer=L1(regulazer_rate), recurrent_regularizer=L1(regulazer_rate), bias_regularizer=L1(regulazer_rate), name='gru_2'), # v4 sans BatchNormalisation vs v3 avec
                        # BatchNormalization(),
                        # GRU(units=n_h, unroll=False, return_sequences=False, reset_after=True,
                        #    kernel_regularizer=L1(regulazer_rate), recurrent_regularizer=L1(regulazer_rate), bias_regularizer=L1(regulazer_rate), name='gru_3'),
                        # BatchNormalization(),
                        # Dense(n_dense, activation='relu', kernel_regularizer=L1(regulazer_rate), bias_regularizer=L1(regulazer_rate), name='dense_h'),
                        # BatchNormalization(),
                        
                        
                        # Version 6
                        GRU(units=n_h, unroll=False, return_sequences=True, input_shape=(train_x.shape[1], train_x.shape[2]), kernel_initializer='he_normal', reset_after=True, name='gru1'),
                        BatchNormalization(),
                        GRU(units=n_h, unroll=False, return_sequences=False, kernel_initializer='he_normal', reset_after=True, name='gru2'),
                        BatchNormalization(),
                        Dense(n_dense, activation='relu', name='dense_h'),
                        BatchNormalization(),
                        Dense(train_y.shape[1], activation='relu', name='output_dense')
                      
                    ])
                
                # Version 7
                elif version_rnn == 7:
                    n_h = 30
                    n_dense = 40
                    model = Sequential([
                        
                        GRU(units=n_h, unroll=False, return_sequences=True, input_shape=(train_x.shape[1], train_x.shape[2]), reset_after=True, name='gru1'),
                        GRU(units=n_h, unroll=False, return_sequences=True, reset_after=True, name='gru2'),
                        GRU(units=n_h, unroll=False, return_sequences=False, reset_after=True, name='gru3'),
                        Dense(n_dense, activation='relu', name='dense_h'),
                        Dense(train_y.shape[1], activation='relu', name='output_dense')
                        
                    ])
                    
                
                # Version 8    
                elif version_rnn == 8:
                    n_h = 20
                    n_dense = 40
                    model = Sequential([
                        
                        GRU(units=n_h, unroll=False, return_sequences=True, input_shape=(train_x.shape[1], train_x.shape[2]), reset_after=True, name='gru1'),
                        GRU(units=n_h, unroll=False, return_sequences=False, reset_after=True, name='gru2'),
                        Dense(n_dense, activation='relu', name='dense_h_1'),
                        Dense(n_dense, activation='relu', name='dense_h_2'),
                        Dense(train_y.shape[1], activation='relu', name='output_dense')
                        
                    ])
                    
                # Version 9  
                elif version_rnn == 9:
                    n_h = 20
                    n_dense = 40
                    model = Sequential([
                        
                        GRU(units=n_h, unroll=False, return_sequences=True, input_shape=(train_x.shape[1], train_x.shape[2]), reset_after=True, name='gru1'),
                        BatchNormalization(),
                        GRU(units=n_h, unroll=False, return_sequences=False, reset_after=True, name='gru2'),
                        BatchNormalization(),
                        Dense(n_dense, activation='relu', name='dense_h_1'),
                        BatchNormalization(),
                        Dense(n_dense, activation='relu', name='dense_h_2'),
                        BatchNormalization(),
                        Dense(train_y.shape[1], activation='relu', name='output_dense')
                        
                    ])
                    
                # Version 10    
                elif version_rnn == 10:
                    n_h = 20
                    n_dense = 40
                    model = Sequential([
                        
                        GRU(units=n_h, unroll=False, return_sequences=True, input_shape=(train_x.shape[1], train_x.shape[2]), kernel_regularizer=L1(regulazer_rate), 
                              recurrent_regularizer=L1(regulazer_rate), bias_regularizer=L1(regulazer_rate), reset_after=True, name='gru1'),
                        GRU(units=n_h, unroll=False, return_sequences=False, kernel_regularizer=L1(regulazer_rate), recurrent_regularizer=L1(regulazer_rate), bias_regularizer=L1(regulazer_rate),
                              reset_after=True, name='gru2'),
                        Dense(n_dense, activation='relu', kernel_regularizer=L1(regulazer_rate), bias_regularizer=L1(regulazer_rate), name='dense_h_1'),
                        Dense(n_dense, activation='relu', kernel_regularizer=L1(regulazer_rate), bias_regularizer=L1(regulazer_rate), name='dense_h_2'),
                        Dense(train_y.shape[1], activation='relu', name='output_dense')
                        
                    ])
                    
                
                # Version 11  (peut etre egal version 4)
                elif version_rnn == 11:
                    n_h = 30
                    n_dense = 40
                    model = Sequential([
                        
                        GRU(units=n_h, unroll=False, return_sequences=True, input_shape=(train_x.shape[1], train_x.shape[2]), reset_after=True, name='gru1'),
                        GRU(units=n_h, unroll=False, return_sequences=True, reset_after=True, name='gru2'),
                        GRU(units=n_h, unroll=False, return_sequences=False, reset_after=True, name='gru3'),
                        Dense(n_dense, activation='relu', name='dense_h_1'),
                        Dense(train_y.shape[1], activation='relu', name='output_dense')
                        
                    ])
                    
                
                # Version 12  
                elif version_rnn == 12:
                    n_h = 30
                    n_dense = 40
                    model = Sequential([
                        
                        GRU(units=n_h, unroll=False, return_sequences=True, input_shape=(train_x.shape[1], train_x.shape[2]), kernel_regularizer=L1(regulazer_rate), 
                              recurrent_regularizer=L1(regulazer_rate), bias_regularizer=L1(regulazer_rate), reset_after=True, name='gru1'),
                        GRU(units=n_h, unroll=False, return_sequences=True, kernel_regularizer=L1(regulazer_rate), recurrent_regularizer=L1(regulazer_rate), bias_regularizer=L1(regulazer_rate),
                              reset_after=True, name='gru2'),
                        GRU(units=n_h, unroll=False, return_sequences=False, kernel_regularizer=L1(regulazer_rate), recurrent_regularizer=L1(regulazer_rate), bias_regularizer=L1(regulazer_rate),
                              reset_after=True, name='gru2'),
                        Dense(n_dense, activation='relu', kernel_regularizer=L1(regulazer_rate), bias_regularizer=L1(regulazer_rate), name='dense_h_1'),
                        Dense(train_y.shape[1], activation='relu', name='output_dense')
                        
                    ])
                    
                
                # Version 13  
                elif version_rnn == 13:
                    n_h = 30
                    n_dense = 40
                    model = Sequential([
                        
                        GRU(units=n_h, unroll=False, return_sequences=True, input_shape=(train_x.shape[1], train_x.shape[2]), reset_after=True, name='gru1'),
                        BatchNormalization(),
                        GRU(units=n_h, unroll=False, return_sequences=True, reset_after=True, name='gru2'),
                        BatchNormalization(),
                        GRU(units=n_h, unroll=False, return_sequences=False, reset_after=True, name='gru3'),
                        BatchNormalization(),
                        Dense(n_dense, activation='relu', name='dense_h_1'),
                        BatchNormalization(),
                        Dense(train_y.shape[1], activation='relu', name='output_dense')
                        
                    ])
                    
                # Version 14  
                elif version_rnn == 14:
                    n_h = 20
                    n_dense = 60
                    model = Sequential([
                        
                        GRU(units=n_h, unroll=False, return_sequences=True, input_shape=(train_x.shape[1], train_x.shape[2]), reset_after=True, name='gru1'),
                        BatchNormalization(),
                        GRU(units=n_h, unroll=False, return_sequences=False, reset_after=True, name='gru2'),
                        BatchNormalization(),
                        Dense(n_dense, activation='relu', name='dense_h_1'),
                        BatchNormalization(),
                        Dense(train_y.shape[1], activation='relu', name='output_dense')
                        
                    ])


                model.compile(optimizer=Adam(learning_rate=0.001), loss='mae')
                early_stopping = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)
                scheduler_cl = LearningRateScheduler(schedule=step_scheduler)
                history = model.fit(train_x, train_y, epochs=n_epochs, batch_size=b_size, validation_split=0.2, verbose=0, callbacks=[early_stopping, scheduler_cl])
                result = model.evaluate(test_x, test_y)
                
                if result < best_result:
                    print('Best result:',result)
                    best_result = result
                    best_model = model
                    best_model_history = history
            
            # name = os.path.join(cluster_dir, f'new_model_2layer_dense_{cluster_key}_vector_demands.h5')
            name = os.path.join(cluster_dir, f'model_v{version_rnn}_{cluster_key}_vector_demands.h5')
            # name = os.path.join(cluster_dir, f'model_v5_{cluster_key}_vector_demands.h5')
            save_model(filepath=name, model=best_model, save_traces=False)

            # Save to csv history of best model
            hist_df = pd.DataFrame(best_model_history.history) 
            # hist_csv_file = os.path.join(cluster_dir, 'history_model_v3.csv')
            # hist_csv_file = os.path.join(cluster_dir, 'history_model_v5.csv')
            hist_csv_file = os.path.join(cluster_dir, f'history_model_v{version_rnn}.csv')
            with open(hist_csv_file, mode='w') as f:
                hist_df.to_csv(f)

            # Save model best MAE on test sets for later use
            with open(f'clusters_set_1_v{version_rnn}.csv', 'a+', newline='') as file_csv:
                writer = csv.writer(file_csv)
                writer.writerow([cluster_key, best_result])
                
        else:
            print(f'File {data_file_path} not found')
    
    except Exception:
        print(f'Cluster {cluster_dir} not trained!')


if __name__ == '__main__':
    for version_rnn in [6,8,9,12]:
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
                    if file_i.startswith(f'model_v{version_rnn}'):
                        already_trained = True
                
                if not already_trained:
                    train_cluster(subdir, data_file, version_rnn)
