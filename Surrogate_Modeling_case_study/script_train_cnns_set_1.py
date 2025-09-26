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

def train_cluster(cluster_dir, data_file_name, version_cnn):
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
            n_h = 30
            b_size = 100
            n_dense = 40
            n_epochs = 100
            regulazer_rate = 0.0001
            optimal_filter = 10
            optimal_act = 'selu'

            # Training cluster key_cluster
            for i in range(2):

                # version 1 (new) (Conv+Avg + Flatten + Regualizer)
                # version 2 (new) (= version + No Regularizer)
                # version 3 (new) = version 3 (old) (= version 2 (new) + 1Conv+Avg + No Regularizer)
                # version 6 (new) (= version 3(old) + BNs)

                if version_cnn== 6:
                    model = Sequential([
                        Conv1D(filters=optimal_filter,
                                kernel_size=2,
                                activation=optimal_act,  
                                input_shape=(train_x.shape[1], train_x.shape[2]),
                                # kernel_regularizer=L1(regulazer_rate), bias_regularizer=L1(regulazer_rate),
                                name='cnn_1',
                        ),
                        AvgPool1D(pool_size=3, name='pooling_1'),
                        BatchNormalization(),
                        
                        Conv1D(filters=optimal_filter, 
                                kernel_size=2,
                                activation=optimal_act,
                                # kernel_regularizer=L1(regulazer_rate), bias_regularizer=L1(regulazer_rate),
                                name='cnn_2',
                        ),
                        AvgPool1D(pool_size=3, name='pooling_2'),
                        BatchNormalization(),
                        
                        Conv1D(filters=optimal_filter, 
                                kernel_size=2,
                                activation=optimal_act,
                                # kernel_regularizer=L1(regulazer_rate), bias_regularizer=L1(regulazer_rate),
                                name='cnn_3',
                        ),
                        AvgPool1D(pool_size=3, name='pooling_3'),
                        BatchNormalization(),
                        
                        # Old versions
                        # version 2 (Conv+Avg+Conv+Avg+Conv+Avg +Flatten)
                        # version 3 similar to version 2 (old) without Batch norm
                        # version 4 Conv+Avg+Conv+Avg+Flatten (with regularizer)
                        # version 5 Conv+Avg+Conv+Avg+Conv+Avg+Flatten (with regularizer)
                        
                        Flatten(),
                        Dense(units=n_dense, activation='relu', 
                            # kernel_regularizer=L1(regulazer_rate), bias_regularizer=L1(regulazer_rate), 
                            name='dense_pre_output'),
                        BatchNormalization(),
                        Dense(units=train_y.shape[1], activation='relu', name='output_dense')
                    ])


                # Version 7
                elif version_cnn == 7:
                     model = Sequential([
                        Conv1D(filters=10,
                                kernel_size=4,
                                activation=optimal_act,  
                                input_shape=(train_x.shape[1], train_x.shape[2]),
                                # kernel_regularizer=L1(regulazer_rate), bias_regularizer=L1(regulazer_rate),
                                name='cnn_1',
                        ),
                        AvgPool1D(pool_size=4, name='pooling_1'),
                        
                        Conv1D(filters=20, 
                                kernel_size=3,
                                activation=optimal_act,
                                # kernel_regularizer=L1(regulazer_rate), bias_regularizer=L1(regulazer_rate),
                                name='cnn_2',
                        ),
                        AvgPool1D(pool_size=3, name='pooling_2'),
                        
                        Conv1D(filters=30, 
                                kernel_size=2,
                                activation=optimal_act,
                                # kernel_regularizer=L1(regulazer_rate), bias_regularizer=L1(regulazer_rate),
                                name='cnn_3',
                        ),
                        AvgPool1D(pool_size=2, name='pooling_3'),
                   
                        Flatten(),
                        Dense(units=n_dense, activation='relu', 
                            # kernel_regularizer=L1(regulazer_rate), bias_regularizer=L1(regulazer_rate), 
                            name='dense_pre_output'),
                        Dense(units=train_y.shape[1], activation='relu', name='output_dense')
                    ])
                     
                # Version 8
                elif version_cnn == 8:
                     model = Sequential([
                        Conv1D(filters=10,
                                kernel_size=4,
                                activation=optimal_act,  
                                input_shape=(train_x.shape[1], train_x.shape[2]),
                                kernel_regularizer=L1(regulazer_rate), bias_regularizer=L1(regulazer_rate),
                                name='cnn_1',
                        ),
                        AvgPool1D(pool_size=4, name='pooling_1'),
                        
                        Conv1D(filters=20, 
                                kernel_size=3,
                                activation=optimal_act,
                                kernel_regularizer=L1(regulazer_rate), bias_regularizer=L1(regulazer_rate),
                                name='cnn_2',
                        ),
                        AvgPool1D(pool_size=3, name='pooling_2'),
                        
                        Conv1D(filters=30, 
                                kernel_size=2,
                                activation=optimal_act,
                                kernel_regularizer=L1(regulazer_rate), bias_regularizer=L1(regulazer_rate),
                                name='cnn_3',
                        ),
                        AvgPool1D(pool_size=2, name='pooling_3'),
                   
                        Flatten(),
                        Dense(units=n_dense, activation='relu', 
                            kernel_regularizer=L1(regulazer_rate), bias_regularizer=L1(regulazer_rate), 
                            name='dense_pre_output'),
                        Dense(units=train_y.shape[1], activation='relu', name='output_dense')
                    ])
                     
                # Version 9
                elif version_cnn == 9:
                     model = Sequential([
                        Conv1D(filters=10,
                                kernel_size=4,
                                activation=optimal_act,  
                                input_shape=(train_x.shape[1], train_x.shape[2]),
                                # kernel_regularizer=L1(regulazer_rate), bias_regularizer=L1(regulazer_rate),
                                name='cnn_1',
                        ),
                        AvgPool1D(pool_size=4, name='pooling_1'),
                        BatchNormalization(),
                        
                        Conv1D(filters=20, 
                                kernel_size=3,
                                activation=optimal_act,
                                # kernel_regularizer=L1(regulazer_rate), bias_regularizer=L1(regulazer_rate),
                                name='cnn_2',
                        ),
                        AvgPool1D(pool_size=3, name='pooling_2'),
                        BatchNormalization(),
                        
                        Conv1D(filters=30, 
                                kernel_size=2,
                                activation=optimal_act,
                                # kernel_regularizer=L1(regulazer_rate), bias_regularizer=L1(regulazer_rate),
                                name='cnn_3',
                        ),
                        AvgPool1D(pool_size=2, name='pooling_3'),
                        BatchNormalization(),
                   
                        Flatten(),
                        Dense(units=n_dense, activation='relu', 
                            # kernel_regularizer=L1(regulazer_rate), bias_regularizer=L1(regulazer_rate), 
                            name='dense_pre_output'),
                        Dense(units=train_y.shape[1], activation='relu', name='output_dense')
                    ])
                     
                
                # Version 10
                elif version_cnn == 10:
                     model = Sequential([
                        Conv1D(filters=10,
                                kernel_size=3,
                                activation=optimal_act,  
                                input_shape=(train_x.shape[1], train_x.shape[2]),
                                # kernel_regularizer=L1(regulazer_rate), bias_regularizer=L1(regulazer_rate),
                                name='cnn_1',
                        ),
                        AvgPool1D(pool_size=3, name='pooling_1'),
                        
                        Conv1D(filters=20, 
                                kernel_size=2,
                                activation=optimal_act,
                                # kernel_regularizer=L1(regulazer_rate), bias_regularizer=L1(regulazer_rate),
                                name='cnn_2',
                        ),
                        AvgPool1D(pool_size=2, name='pooling_2'),
                   
                        Flatten(),
                        Dense(units=n_dense, activation='relu', 
                            # kernel_regularizer=L1(regulazer_rate), bias_regularizer=L1(regulazer_rate), 
                            name='dense_pre_output'),
                        Dense(units=train_y.shape[1], activation='relu', name='output_dense')
                    ])
                     
                # Version 11
                elif version_cnn == 11:
                     model = Sequential([
                        Conv1D(filters=10,
                                kernel_size=3,
                                activation=optimal_act,  
                                input_shape=(train_x.shape[1], train_x.shape[2]),
                                kernel_regularizer=L1(regulazer_rate), bias_regularizer=L1(regulazer_rate),
                                name='cnn_1',
                        ),
                        AvgPool1D(pool_size=3, name='pooling_1'),
                        
                        Conv1D(filters=20, 
                                kernel_size=2,
                                activation=optimal_act,
                                kernel_regularizer=L1(regulazer_rate), bias_regularizer=L1(regulazer_rate),
                                name='cnn_2',
                        ),
                        AvgPool1D(pool_size=2, name='pooling_2'),
                   
                        Flatten(),
                        Dense(units=n_dense, activation='relu', 
                            kernel_regularizer=L1(regulazer_rate), bias_regularizer=L1(regulazer_rate), 
                            name='dense_pre_output'),
                        Dense(units=train_y.shape[1], activation='relu', name='output_dense')
                    ])
                     
                # Version 12
                elif version_cnn == 12:
                     model = Sequential([
                        Conv1D(filters=10,
                                kernel_size=3,
                                activation=optimal_act,  
                                input_shape=(train_x.shape[1], train_x.shape[2]),
                                # kernel_regularizer=L1(regulazer_rate), bias_regularizer=L1(regulazer_rate),
                                name='cnn_1',
                        ),
                        AvgPool1D(pool_size=3, name='pooling_1'),
                        BatchNormalization(),
                        
                        Conv1D(filters=20, 
                                kernel_size=2,
                                activation=optimal_act,
                                # kernel_regularizer=L1(regulazer_rate), bias_regularizer=L1(regulazer_rate),
                                name='cnn_2',
                        ),
                        AvgPool1D(pool_size=2, name='pooling_2'),
                        BatchNormalization(),
                   
                        Flatten(),
                        Dense(units=n_dense, activation='relu', 
                            # kernel_regularizer=L1(regulazer_rate), bias_regularizer=L1(regulazer_rate), 
                            name='dense_pre_output'),
                        Dense(units=train_y.shape[1], activation='relu', name='output_dense')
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
            
            name = os.path.join(cluster_dir, f'new_cnn_model_v{version_cnn}_{cluster_key}_vector_demands.h5')
            save_model(filepath=name, model=best_model, save_traces=False)

            # Save to csv history of best model
            hist_df = pd.DataFrame(best_model_history.history) 
            hist_csv_file = os.path.join(cluster_dir, f'new_cnn_model_v{version_cnn}_history.csv')
            with open(hist_csv_file, mode='w') as f:
                hist_df.to_csv(f)

            # Save model best MAE on test sets for later use
            with open(f'new_cnn_clusters_set_1_v{version_cnn}.csv', 'a+', newline='') as file_csv:
                writer = csv.writer(file_csv)
                writer.writerow([cluster_key, best_result])
                
        else:
            print(f'File {data_file_path} not found')
    
    except Exception:
        print(f'Cluster {cluster_dir} not trained!')

### RETRAIN CNN V1 V2 V3

if __name__ == '__main__':
    for version_cnn in [8,9,10,11,12]:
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
                    if file_i.startswith(f'new_cnn_model_v{version_cnn}'):
                        already_trained = True
                
                if not already_trained:
                    train_cluster(subdir, data_file, version_cnn)
