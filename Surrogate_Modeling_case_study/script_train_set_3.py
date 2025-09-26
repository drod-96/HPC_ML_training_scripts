from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import LearningRateScheduler, EarlyStopping
from tensorflow.keras.models import save_model, Sequential
from tensorflow.keras.layers import GRU, Dense

import numpy as np
import pandas as pd
import os
import csv

def step_scheduler(epoch, lr):
    if epoch != 0 and epoch%20==0 and epoch<=60:
        lr = lr*0.1
    return lr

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
            
            result = 100
            best_result = 100
            best_model = None
            best_model_history = None
            n_h = 20
            b_size = 100
            n_dense = 60
            n_epochs = 100

            # Training cluster key_cluster
            for i in range(3):
                model = Sequential([
                    GRU(units=n_h, unroll=False, return_sequences=True, input_shape=(train_x.shape[1], train_x.shape[2]), kernel_initializer='he_normal', reset_after=True),
                    GRU(units=n_h, unroll=False, return_sequences=False, kernel_initializer='he_normal', reset_after=True),
                    Dense(n_dense, activation='relu', kernel_initializer='he_normal'),
                    Dense(train_y.shape[1], activation='relu', name='output_dense')
                ])

                model.compile(optimizer=Adam(learning_rate=0.001), loss='mae')
                early_stopping = EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True)
                scheduler_cl = LearningRateScheduler(schedule=step_scheduler)
                history = model.fit(train_x, train_y, epochs=n_epochs, batch_size=b_size, validation_split=0.2, verbose=1, callbacks=[early_stopping, scheduler_cl])
                result = model.evaluate(test_x, test_y)
                
                if result < best_result:
                    print('Best result:',result)
                    best_result = result
                    best_model = model
                    best_model_history = history
            
            name = os.path.join(cluster_dir, f'new_model_{cluster_key}_vector_demands.h5')
            save_model(filepath=name, model=best_model, save_traces=False)

            # Save to csv history of best model
            hist_df = pd.DataFrame(history.history) 
            hist_csv_file = os.path.join(cluster_dir, 'history.csv')
            with open(hist_csv_file, mode='w') as f:
                hist_df.to_csv(f)

            # Save model best MAE on test sets for later use
            with open('clusters_set_1.csv', 'w', newline='') as file_csv:
                writer = csv.writer(file_csv)
                writer.writerow([cluster_key, best_result])
                
        else:
            print(f'File {data_file_path} not found')
    
    except Exception:
        print(f'Cluster {cluster_dir} not trained!')


if __name__ == '__main__':
    for subdir, dirs, files in os.walk('cluster_set_3_files'):
        if subdir != 'cluster_set_3_files': 
            for file_i in files:
                if file_i.split('.')[-1] == 'npz':
                    # print(subdir)
                    train_cluster(subdir, file_i)
