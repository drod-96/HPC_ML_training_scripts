import torch
import torch.nn as nn

class ClusterConv(nn.Module):
    
    def __init__(self, 
                 input_features, 
                 output_features):
        
        super(ClusterConv, self).__init__()
    
        self.conv_1 = nn.Conv1d(in_channels=input_features, out_channels=48, kernel_size=10)
        self.bn_1 = nn.BatchNorm1d(48)

        self.conv_2 = nn.Conv1d(in_channels=48, out_channels=64, kernel_size=6)
        self.bn_2 = nn.BatchNorm1d(64)

        self.conv_3 = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3)
        self.bn_3 = nn.BatchNorm1d(128)

        self.pool = nn.AvgPool1d(kernel_size=3)
        self.flatten = nn.Flatten()

        self.fc = None
        self.act = nn.ReLU()
        self.output = None  # Define later in forward pass

        self.output_features = output_features
        
    def forward(self, x):
        # X has shape (N, seq, in_feature), need to be change to (N, in_feature, seq)
        x = x.permute(0, 2, 1)
        
        x = self.bn_1(self.conv_1(x))
        x = self.bn_2(self.conv_2(x))
        x = self.bn_3(self.conv_3(x))

        x = self.pool(x)
        x = self.flatten(x)

        if self.fc is None:  # Compute dynamically on first forward pass
            in_features = x.shape[1]  # Get the correct number of input features
            self.fc = nn.Linear(in_features, in_features, bias=True).to(x.device)
            self.output = nn.Linear(in_features, self.output_features, bias=True).to(x.device)

        y = self.output(self.act(self.fc(x)))
        return y