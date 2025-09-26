import torch
import torch.nn as nn

def create_hidden_layers(input_dim, nb_hiddens, intermediate_size, act, dropout):
    
    layers = []
    prev_dim = input_dim

    for _ in range(nb_hiddens):
        layers.append(nn.Linear(prev_dim, intermediate_size))  # Linear layer
        layers.append(nn.ReLU() if act == 'relu' else nn.SELU())  # ReLU activation
        layers.append(nn.Dropout(p=dropout))
        prev_dim = intermediate_size  # Update previous dimension for next layer

    return nn.Sequential(*layers)

class ClusterGRUNNv2(nn.Module):
    
    def __init__(self, 
                 input_features, 
                 hidden_size, 
                 output_features, 
                 dense_size, 
                 nb_layers_gru, 
                 nb_layers_dense, 
                 dropout, 
                 activation_function):
        
        super(ClusterGRUNNv2, self).__init__()

        self.ln_input = nn.LayerNorm(input_features) # WITH LAYER NORMALIZATION (VERIFY PERFORMANCES)
        
        self.gru_layers = nn.GRU(input_size=input_features,
                                 hidden_size=hidden_size,
                                 num_layers=nb_layers_gru,
                                 bias=True,
                                 batch_first=True,
                                 bidirectional=False)
        
        self.dropout_gru = nn.Dropout(p=dropout)

        self.hidden_layers = create_hidden_layers(hidden_size, nb_layers_dense, dense_size, activation_function, dropout)
        
        self.output = nn.Linear(dense_size, output_features, bias=True)
        
    def forward(self, x):
        # x must have shape (Sequence length, batch size, input_size)
        # x must have shape (batch size, Sequence length, hidden size) if batch first is true
        x = self.ln_input(x)
        h, _ = self.gru_layers(x)
        h = self.dropout_gru(h)
        y = self.hidden_layers(h[:, -1, :])  # Pass through hidden layers
        y = self.output(y)

        return y
