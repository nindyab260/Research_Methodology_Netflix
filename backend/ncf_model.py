
import torch
import torch.nn as nn


class NCF(nn.Module):
    def __init__(
        self,
        num_users,
        num_movies,
        embedding_dim=32,
        hidden_layers=(64, 32, 16)
    ):
        super(NCF, self).__init__()

        # User and movie embeddings
        self.user_embedding = nn.Embedding(
            num_users,
            embedding_dim
        )

        self.movie_embedding = nn.Embedding(
            num_movies,
            embedding_dim
        )

        # Multi-layer perceptron
        layers = []
        input_dim = embedding_dim * 2

        for hidden_dim in hidden_layers:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            input_dim = hidden_dim

        layers.append(nn.Linear(input_dim, 1))

        self.mlp = nn.Sequential(*layers)

    def forward(self, user_idx, movie_idx):
        user_vector = self.user_embedding(user_idx)
        movie_vector = self.movie_embedding(movie_idx)

        # Concatenate user and movie representations
        combined = torch.cat(
            [user_vector, movie_vector],
            dim=1
        )

        logits = self.mlp(combined).squeeze(1)

        return logits
