import torch
from torch import nn

class KitsuneAutoencoder(nn.Module):
    def __init__(self):
        super(KitsuneAutoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(115, 75),
            nn.ReLU(True),
            nn.Linear(75, 50),
            nn.ReLU(True),
            nn.Linear(50, 25),
            nn.ReLU(True),
            nn.Linear(25, 8)
        )
        self.decoder = nn.Sequential(
            nn.Linear(8, 25),
            nn.ReLU(True),
            nn.Linear(25, 50),
            nn.ReLU(True),
            nn.Linear(50, 75),
            nn.ReLU(True),
            nn.Linear(75, 115),
            nn.Tanh()
        )
        # Assign layers to attributes for easier weight manipulation
        self.encoder.linear_1 = self.encoder[0]
        self.encoder.linear_2 = self.encoder[2]
        self.encoder.linear_3 = self.encoder[4]
        self.encoder.linear_4 = self.encoder[6]
        self.decoder.linear_1 = self.decoder[0]
        self.decoder.linear_2 = self.decoder[2]
        self.decoder.linear_3 = self.decoder[4]
        self.decoder.linear_4 = self.decoder[6]

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x