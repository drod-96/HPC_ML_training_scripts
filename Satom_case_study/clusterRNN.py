import torch
import torch.nn as nn


class ClusterRNN(nn.Module):
    
    def __init__(self, 
                 input_features, 
                 hidden_size, 
                 output_features, 
                 dense_size, 
                 nb_layers_gru, 
                 nb_layers_dense, 
                 dropout, 
                 activation_function,
                 cliped_output):
        
        super(ClusterRNN, self).__init__()
        
        self.lstms = nn.LSTM(input_size=input_features,
                                 hidden_size=hidden_size,
                                 num_layers=nb_layers_gru,
                                 bias=True,
                                 batch_first=True, # change ca if necessary
                                 dropout=dropout if nb_layers_gru > 1 else 0.0,
                                 bidirectional=False)
                                 
        
        self.dense_1 = nn.Linear(hidden_size, 2, bias=True)
        
    def forward(self, x):
        output, _ = self.lstms(x)
        y = self.dense_1(output[:,-1,:])
        return y
