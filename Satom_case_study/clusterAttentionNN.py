import torch
import torch.nn as nn
import torch.nn.functional as F

# Function for creating hidden layers
def create_hidden_layers(input_dim, nb_hiddens, intermediate_size, act, dropout):
    layers = []
    prev_dim = input_dim
    for _ in range(nb_hiddens):
        layers.append(nn.Linear(prev_dim, intermediate_size))  # Linear layer
        layers.append(nn.ReLU() if act == 'relu' else nn.SELU())  # Activation function
        layers.append(nn.Dropout(p=dropout))  # Dropout for regularization
        prev_dim = intermediate_size  # Update previous dimension for next layer
    return nn.Sequential(*layers)

def pooling_func(attention_layer_output, pooling):
    """Pooling function from attention layer (dimension: L-seq x E-embeddings) # E-features

    """

    if pooling == "mean":
        return torch.mean(attention_layer_output, dim=1) # the dim to reduce to 0
    elif pooling == "max":
        return torch.max(attention_layer_output, dim=1) # the dim to reduce to 0
    else:
        return attention_layer_output[:, -1, :] # only the last value 
    
# Multi-Head Self-Attention Layer
class MyTransformer(nn.Module):

    def __init__(self, input_dim, num_heads):

        super(MyTransformer, self).__init__()
        self.attention = nn.MultiheadAttention(embed_dim=input_dim, num_heads=num_heads, batch_first=True)
    
    def forward(self, x):
        attn_output, _ = self.attention(x, x, x)  # Self-attention (query, key, value)
        return attn_output
    
class ClusterLightTransformerNN(nn.Module):
    """Surrogate models for clustering using Attention layers

    """
    def __init__(self, 
                 nb_heads_per_layer,
                 nb_attention_layers, 
                 input_seq_dim, 
                 attention_embedding_dim,
                 nb_hidden_layers,
                 hidden_layer_dim,
                 pooling_attention_embeddings,
                 output_features
                 ):

        super(ClusterLightTransformerNN, self).__init__()

        # prev = input_seq_dim
        attention_stacked_layers = []
        for _ in range(nb_attention_layers):
            attention_stacked_layers.append(MyTransformer(input_seq_dim, nb_heads_per_layer))
        
        self.attention_layers = nn.Sequential(*attention_stacked_layers)
        self.hidden_layers = create_hidden_layers(input_seq_dim, nb_hidden_layers, hidden_layer_dim, "relu", 0.0)
        self.output_layer = nn.Linear(hidden_layer_dim, output_features)
        self.pooling = pooling_attention_embeddings


    def forward(self, x):

        att_output = self.attention_layers(x)
        y = self.hidden_layers(att_output)
        y = pooling_func(y, self.pooling)
        y = self.output_layer(y)
        return y
