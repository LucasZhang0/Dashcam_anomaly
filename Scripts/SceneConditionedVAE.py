import torch
import torch.nn as nn

class SceneConditionedVAE(nn.Module):
    def __init__(self, num_scenes=365, latent_dim=128):
        super().__init__()
        self.latent_dim = latent_dim
        self.label_embed = nn.Embedding(num_scenes, 32)

        # === Encoder ===
        self.encoder_conv = nn.Sequential(
            nn.Conv2d(3 + 1, 64, 4, 2, 1),  # add 1 channel for label
            nn.ReLU(),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.ReLU(),
            nn.Flatten()
        )
        self.fc_mu = nn.Linear(128 * 32 * 32, latent_dim)
        self.fc_logvar = nn.Linear(128 * 32 * 32, latent_dim)

        # === Decoder ===
        self.decoder_fc = nn.Linear(latent_dim, 128 * 32 * 32)
        self.decoder_deconv = nn.Sequential(
            nn.ReLU(),
            nn.Unflatten(1, (128, 32, 32)),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 3, 4, 2, 1),
            nn.Sigmoid()  # use Sigmoid for normalized images
        )

    def encode(self, x, labels):
        b, _, h, w = x.size()
        embed = self.label_embed(labels).unsqueeze(-1).unsqueeze(-1)
        embed = embed.expand(-1, -1, h, w)
        label_channel = embed[:, 0:1, :, :]
        x = torch.cat([x, label_channel], dim=1)
        h = self.encoder_conv(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        h = self.decoder_fc(z)
        out = self.decoder_deconv(h)
        return out

    def forward(self, x, labels):
        mu, logvar = self.encode(x, labels)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar
