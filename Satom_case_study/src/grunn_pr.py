import torch
import torch.nn as nn

class GRUNN(nn.Module):
    
    def __init__(self, 
                 input_features, 
                 hidden_size, 
                 output_features, 
                 dense_size, 
                 nb_layers_gru, 
                 nb_layers_dense, 
                 dropout, 
                 activation_function):
        
        super(GRUNN, self).__init__()
        
        self.gru_layers = nn.GRU(input_size=input_features,
                                 hidden_size=hidden_size,
                                 num_layers=nb_layers_gru,
                                 dropout=dropout,
                                 bias=True,
                                 batch_first=True, # change ca if necessary
                                 bidirectional=False)
        
        self.dense_1 = nn.Linear(hidden_size, dense_size, bias=True)
        self.act = nn.ReLU() if activation_function == 'relu' else nn.SELU()
        self.hidden_denses = nn.ModuleList()
        if nb_layers_dense > 1:
            for i in range(1, nb_layers_dense):
                self.hidden_denses.append(nn.Linear(dense_size, dense_size, bias=True))

        self.output = nn.Linear(dense_size, output_features, bias=True)
        
    def forward(self, x):
        # x must have shape (Sequence length, batch size, input_size)
        # x must have shape (batch size, Sequence length, hidden size) if batch first is true
        output, h = self.gru_layers(x)
        dense_o = self.act(self.dense_1(output[:,-1,:])) # output has shape (batch size, Sequence length, hidden size) if batch first is true
        for dense_layer in self.hidden_denses:
            dense_o = self.act(dense_layer(dense_o))
        y = self.output(dense_o)
        return y
